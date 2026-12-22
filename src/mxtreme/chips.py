"""The chip inventory: which chips the lab has, what state each is in, and what it has been used for.

A chip outlives the cultures grown on it. It is cleaned and re-plated, batch after batch, until it
is retired, and how many platings it has been through is one of the things that explains a
culture. The recordings tree knows part of that -- every plating a chip was recorded in has a
``chip_*`` directory for it -- but not the rest: the uses before the store existed or outside it,
where the chip is, whether it should still be used. This module keeps the rest, and puts the two
together.

Everything written lives under ``<data_root>/chips/`` (:attr:`~mxtreme.config.Config.chips_dir`)::

    chips/
      inventory.csv         one row per chip; rewritten whole on every change
      transactions.jsonl    the inventory's own journal, append-only

``inventory.csv`` holds only what people record: a chip's type, state, location, notes, the date
of its first use, and its uses in order as ``use_1``, ``use_2``, ... -- free text, because most of
a chip's history is platings that predate the batch-id convention ("Summer 2023 Batch 1"). It
opens in a spreadsheet, which is where it came from.

What the *store* knows is never copied into that file. :func:`store_uses` reads it from the
recordings tree every time, and :func:`track` lays the two side by side: a plating a chip has a
directory in is a use; if a recorded use names that batch (:func:`same_batch`) the two are one
use, otherwise it is one more. So a chip recorded in a new batch gains a use, and a chip nobody
entered appears, without anything being written or anyone remembering to -- and whatever tool put
the recording there. The counterpart is that such a use has no journal record of its own here;
the store's journal (:mod:`mxtreme.transactions`) has the scan that made it.

Corrections follow the journal's rule, loosely: the table is edited in place, and every edit is a
line in ``transactions.jsonl`` carrying the old and new values, so nothing is lost by one.
"""

from __future__ import annotations

import csv
import io
import json
import os
import re
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, replace
from datetime import date
from pathlib import Path

from mxtreme.store import list_platings
from mxtreme.transactions import _append, _clean_chip, _default_actor, _now

#: File names inside :attr:`~mxtreme.config.Config.chips_dir`.
INVENTORY_FILE = "inventory.csv"
TRANSACTIONS_FILE = "transactions.jsonl"

#: What a chip can be. Finer than :data:`mxtreme.transactions.DEVICES`, which only has to tell
#: apart what changes how a recording is read: the inventory also says how many wells a MaxTwo
#: plate has.
TYPES = ("MaxOne", "MaxOne+", "MaxTwo 6 Well", "MaxTwo 24 Well")

#: Whether a chip is in rotation, resting, or retired.
STATES = ("Active", "Non-Active", "Do not use")

#: The type given to a chip the inventory has never been told about, from the system directory
#: it was recorded under. A MaxOne+ is a MaxOne as far as the tree is concerned, so it has to be
#: said by a person.
DEFAULT_TYPES = {"M1": "MaxOne", "M2": "MaxTwo 6 Well"}

#: Every operation the inventory's journal knows. All are about one chip.
OPS = (
    "chip.added",  # data: the row as added: {"type", "state", "location", "notes", "first_use", "uses"}
    "chip.updated",  # data: {"changes": {field: [old, new]}}
    "chip.use_added",  # data: {"use", "number"}
    "chip.use_removed",  # data: {"use", "number"}
)

#: The columns of ``inventory.csv`` before the ``use_<n>`` columns, which run to the longest row.
COLUMNS = ("chip", "type", "state", "location", "notes", "first_use", "added", "updated", "updated_by")

_USE_COLUMN = re.compile(r"^use_(\d+)$")
_FIELDS = ("type", "state", "location", "notes", "first_use")


@dataclass(frozen=True)
class Chip:
    """One row of the inventory.

    :param chip: The chip's serial, as the rig reads it (``P001234``, ``M01234``).
    :param type: One of :data:`TYPES`, or ``""`` when nobody has said.
    :param state: One of :data:`STATES`.
    :param location: Where it is kept, free text (``"bench"``, ``"incubator"``).
    :param notes: Anything worth knowing about it.
    :param first_use: The date of its first plating, ISO (``2026-09-15``), or ``""``.
    :param uses: What it has been used for, oldest first, in the writer's words.
    :param added: When the row was added, ISO 8601.
    :param updated: When it last changed.
    :param updated_by: Who changed it last.
    """

    chip: str
    type: str = ""
    state: str = "Active"
    location: str = ""
    notes: str = ""
    first_use: str = ""
    uses: tuple[str, ...] = ()
    added: str = ""
    updated: str = ""
    updated_by: str = ""

    def to_dict(self) -> dict:
        return {**asdict(self), "uses": list(self.uses)}


@dataclass(frozen=True)
class Use:
    """One use of a chip, as :func:`track` reports it.

    :param label: What the use is called: the recorded text, or the batch id when only the store
        knows of it.
    :param batch_id: The batch, when the use is a plating the store has; ``""`` otherwise.
    :param plate_date: That plating's date (``YYMMDD``), or ``None``.
    :param recorded: Whether the inventory has it written down.
    :param found: Whether the recordings tree has the chip in that plating.
    """

    label: str
    batch_id: str = ""
    plate_date: int | None = None
    recorded: bool = True
    found: bool = False


@dataclass(frozen=True)
class Tracked:
    """A chip as the tracker shows it: its inventory row and every use, recorded or found.

    :param chip: The inventory row, or a row of defaults for a chip only the store knows.
    :param uses: Every use, the recorded ones in their order and then the ones only the store has,
        oldest plating first.
    :param in_inventory: Whether ``chip`` is a row of ``inventory.csv``.
    """

    chip: Chip
    uses: tuple[Use, ...] = ()
    in_inventory: bool = True

    @property
    def n_uses(self) -> int:
        return len(self.uses)

    @property
    def first_use(self) -> str:
        """The recorded date of first use, else the earliest plating the store has it in."""
        if self.chip.first_use:
            return self.chip.first_use
        dates = [u.plate_date for u in self.uses if u.plate_date]
        return _plate_date_iso(min(dates)) if dates else ""


@dataclass(frozen=True)
class ChipTransaction:
    """One line of the inventory's journal.

    :param time: When it was recorded, ISO 8601.
    :param op: One of :data:`OPS`.
    :param chip: The chip it is about.
    :param actor: Who did it.
    :param source: Where it was done from -- the page, an import and the file it read.
    :param note: Why, in the writer's words.
    :param data: Op-specific fields; see :data:`OPS`.
    """

    time: str
    op: str
    chip: str
    actor: str = ""
    source: str = ""
    note: str = ""
    data: dict = field(default_factory=dict)


# --- where things are -----------------------------------------------------------------------------


def _root(config) -> Path:
    """Accept a :class:`~mxtreme.config.Config` or the chips directory itself."""
    root = getattr(config, "chips_dir", None)
    return Path(config) if root is None else Path(root)


def inventory_path(config) -> Path:
    """The inventory table: ``chips/inventory.csv``."""
    return _root(config) / INVENTORY_FILE


def transactions_path(config) -> Path:
    """The inventory's journal: ``chips/transactions.jsonl``."""
    return _root(config) / TRANSACTIONS_FILE


@contextmanager
def _locked(config) -> Iterator[None]:
    """Hold the chips directory's advisory lock for one read-modify-write of the table."""
    root = _root(config)
    root.mkdir(parents=True, exist_ok=True)
    try:
        import fcntl
    except ImportError:  # Windows
        fcntl = None
    with (root / ".lock").open("a") as f:
        if fcntl is not None:
            fcntl.flock(f.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            if fcntl is not None:
                fcntl.flock(f.fileno(), fcntl.LOCK_UN)


# --- the table ------------------------------------------------------------------------------------


def _plate_date_iso(plate_date: int) -> str:
    raw = f"{int(plate_date):06d}"
    return date(2000 + int(raw[:2]), int(raw[2:4]), int(raw[4:6])).isoformat()


def _clean_serial(chip) -> str:
    serial = _clean_chip(str(chip or "").strip())
    if not serial or any(c.isspace() for c in serial):
        raise ValueError(f"Not a chip serial: {chip!r}.")
    return serial


def _clean_fields(fields: Mapping) -> dict:
    """Validate the editable fields a caller passed, leaving out the ones it did not."""
    out: dict = {}
    for key in _FIELDS:
        if key not in fields or fields[key] is None:
            continue
        value = " ".join(str(fields[key]).split()) if key != "notes" else str(fields[key]).strip()
        if key == "type" and value and value not in TYPES:
            raise ValueError(f"type must be one of {TYPES}, got {value!r}.")
        if key == "state" and value not in STATES:
            raise ValueError(f"state must be one of {STATES}, got {value!r}.")
        if key == "first_use" and value:
            try:
                value = date.fromisoformat(value).isoformat()
            except ValueError as exc:
                raise ValueError(f"first_use must be a date like 2026-09-15, got {value!r}.") from exc
        out[key] = value
    return out


def _clean_use(use) -> str:
    use = " ".join(str(use or "").split())
    if not use:
        raise ValueError("A use needs a name: the batch or what the chip was used for.")
    return use


def parse_inventory(text: str) -> list[Chip]:
    """Read a table in ``inventory.csv``'s layout: the :data:`COLUMNS` that are present, then
    ``use_1``, ``use_2``, ... A row with no chip is skipped; a later row for a chip already seen
    replaces the earlier one. Values are taken as written -- this reads the store's own file, and
    a hand edit should show up rather than vanish."""
    rows: dict[str, Chip] = {}
    reader = csv.DictReader(io.StringIO(text))
    use_columns = sorted(
        (c for c in reader.fieldnames or [] if _USE_COLUMN.match(c)), key=lambda c: int(_USE_COLUMN.match(c)[1])
    )
    for row in reader:
        serial = str(row.get("chip") or "").strip()
        if not serial:
            continue
        rows[serial] = Chip(
            chip=serial,
            type=str(row.get("type") or "").strip(),
            state=str(row.get("state") or "").strip() or "Active",
            location=str(row.get("location") or "").strip(),
            notes=str(row.get("notes") or "").strip(),
            first_use=str(row.get("first_use") or "").strip(),
            uses=tuple(u for u in (str(row.get(c) or "").strip() for c in use_columns) if u),
            added=str(row.get("added") or "").strip(),
            updated=str(row.get("updated") or "").strip(),
            updated_by=str(row.get("updated_by") or "").strip(),
        )
    return list(rows.values())


def format_inventory(chips: Iterable[Chip]) -> str:
    """The table as ``inventory.csv`` holds it, the use columns running to the longest row."""
    chips = list(chips)
    width = max((len(c.uses) for c in chips), default=0)
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow([*COLUMNS, *(f"use_{i + 1}" for i in range(width))])
    for c in chips:
        writer.writerow([*(getattr(c, col) for col in COLUMNS), *c.uses, *([""] * (width - len(c.uses)))])
    return out.getvalue()


def read_inventory(config) -> dict[str, Chip]:
    """The inventory, by chip serial, in the table's order; empty when there is no table yet."""
    path = inventory_path(config)
    if not path.is_file():
        return {}
    return {c.chip: c for c in parse_inventory(path.read_text(encoding="utf-8"))}


def _write_inventory(config, chips: Mapping[str, Chip]) -> None:
    """Rewrite the table so a reader sees the old one or the new one. Called with the lock held."""
    path = inventory_path(config)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(format_inventory(chips.values()), encoding="utf-8")
    os.replace(tmp, path)


# --- the journal ----------------------------------------------------------------------------------


def _record(
    config, op: str, chip: str, *, actor: str | None, source: str, note: str, data: dict, time: str
) -> ChipTransaction:
    tx = ChipTransaction(
        time=time,
        op=op,
        chip=chip,
        actor=_default_actor() if actor is None else str(actor),
        source=str(source or ""),
        note=str(note or ""),
        data=data,
    )
    _append(transactions_path(config), json.dumps(asdict(tx), ensure_ascii=False, separators=(",", ":"), default=str))
    return tx


def iter_log(config) -> Iterator[ChipTransaction]:
    """The journal, oldest first. A torn or hand-edited line that does not parse is skipped."""
    path = transactions_path(config)
    if not path.is_file():
        return
    with path.open("r", encoding="utf-8") as f:
        for raw in f:
            raw = raw.strip()
            if not raw:
                continue
            try:
                obj = json.loads(raw)
                if not isinstance(obj, dict) or obj.get("op") not in OPS:
                    continue
                yield ChipTransaction(
                    time=str(obj["time"]),
                    op=str(obj["op"]),
                    chip=str(obj["chip"]),
                    actor=str(obj.get("actor") or ""),
                    source=str(obj.get("source") or ""),
                    note=str(obj.get("note") or ""),
                    data=dict(obj.get("data") or {}),
                )
            except (ValueError, KeyError, TypeError, AttributeError):
                continue


def read_log(config, chip: str | None = None) -> list[ChipTransaction]:
    """The journal, oldest first -- all of it, or one chip's records."""
    log = list(iter_log(config))
    return log if chip is None else [t for t in log if t.chip == chip]


# --- writing --------------------------------------------------------------------------------------


def add_chip(
    config,
    chip: str,
    *,
    type: str = "",
    state: str = "Active",
    location: str = "",
    notes: str = "",
    first_use: str = "",
    uses: Iterable[str] = (),
    actor: str | None = None,
    source: str = "",
    note: str = "",
) -> Chip:
    """Add a chip to the inventory.

    :param chip: The serial, as the rig reads it.
    :param uses: What it has already been used for, oldest first. Leave out the platings the
        store has it in: those are found, not recorded (see :func:`track`).
    :param actor: Who is adding it; ``None`` records the OS user.
    :param source: Where from: the page or tool.
    :returns: The row as written.
    :raises ValueError: If the serial or a field is malformed, or the chip is already there.
    """
    serial = _clean_serial(chip)
    fields = _clean_fields({"type": type, "state": state, "location": location, "notes": notes, "first_use": first_use})
    recorded = tuple(_clean_use(u) for u in uses)
    who = _default_actor() if actor is None else str(actor)
    with _locked(config):
        table = read_inventory(config)
        if serial in table:
            raise ValueError(f"Chip {serial} is already in the inventory.")
        now = _now()
        row = Chip(chip=serial, uses=recorded, added=now, updated=now, updated_by=who, **fields)
        table[serial] = row
        _write_inventory(config, table)
        _record(
            config, "chip.added", serial, actor=who, source=source, note=note, time=now,
            data={**{k: getattr(row, k) for k in _FIELDS}, "uses": list(row.uses)},
        )
    return row


def update_chip(
    config,
    chip: str,
    *,
    type: str | None = None,
    state: str | None = None,
    location: str | None = None,
    notes: str | None = None,
    first_use: str | None = None,
    actor: str | None = None,
    source: str = "",
    note: str = "",
) -> Chip:
    """Change a chip's type, state, location, notes or first-use date. ``None`` leaves a field.

    Nothing is written, and nothing journaled, when nothing changes.

    :raises KeyError: If the chip is not in the inventory.
    :raises ValueError: If a field is malformed.
    """
    serial = _clean_serial(chip)
    fields = _clean_fields({"type": type, "state": state, "location": location, "notes": notes, "first_use": first_use})
    who = _default_actor() if actor is None else str(actor)
    with _locked(config):
        table = read_inventory(config)
        old = table.get(serial)
        if old is None:
            raise KeyError(f"Chip {serial} is not in the inventory.")
        changes = {k: [getattr(old, k), v] for k, v in fields.items() if getattr(old, k) != v}
        if not changes:
            return old
        now = _now()
        new = replace(old, **{k: v[1] for k, v in changes.items()}, updated=now, updated_by=who)
        table[serial] = new
        _write_inventory(config, table)
        _record(config, "chip.updated", serial, actor=who, source=source, note=note, time=now, data={"changes": changes})
    return new


def add_use(config, chip: str, use: str, *, actor: str | None = None, source: str = "", note: str = "") -> Chip:
    """Record one more use of a chip, after the ones it has.

    For a use the store cannot know about -- a plating that is never recorded, another lab's
    experiment. A plating the chip is recorded in needs no entry: it is found.

    :raises KeyError: If the chip is not in the inventory.
    :raises ValueError: If the use is empty.
    """
    serial = _clean_serial(chip)
    use = _clean_use(use)
    who = _default_actor() if actor is None else str(actor)
    with _locked(config):
        table = read_inventory(config)
        old = table.get(serial)
        if old is None:
            raise KeyError(f"Chip {serial} is not in the inventory.")
        now = _now()
        new = replace(old, uses=(*old.uses, use), updated=now, updated_by=who)
        table[serial] = new
        _write_inventory(config, table)
        _record(
            config, "chip.use_added", serial, actor=who, source=source, note=note, time=now,
            data={"use": use, "number": len(new.uses)},
        )
    return new


def remove_use(
    config, chip: str, number: int, *, use: str | None = None, actor: str | None = None, source: str = "", note: str = ""
) -> Chip:
    """Take a recorded use back out -- one entered by mistake. The journal keeps what it said.

    :param number: Which recorded use, counting from 1 in the inventory's order.
    :param use: What the caller believes that use says; refused if it says something else, so a
        stale page cannot remove the wrong one.
    :raises KeyError: If the chip is not in the inventory, or has no such use.
    :raises ValueError: If ``use`` does not match.
    """
    serial = _clean_serial(chip)
    who = _default_actor() if actor is None else str(actor)
    with _locked(config):
        table = read_inventory(config)
        old = table.get(serial)
        if old is None:
            raise KeyError(f"Chip {serial} is not in the inventory.")
        index = int(number) - 1
        if not 0 <= index < len(old.uses):
            raise KeyError(f"Chip {serial} has no recorded use number {number}.")
        if use is not None and old.uses[index] != use:
            raise ValueError(f"Use {number} of chip {serial} is {old.uses[index]!r}, not {use!r}. Reload and try again.")
        now = _now()
        new = replace(old, uses=(*old.uses[:index], *old.uses[index + 1 :]), updated=now, updated_by=who)
        table[serial] = new
        _write_inventory(config, table)
        _record(
            config, "chip.use_removed", serial, actor=who, source=source, note=note, time=now,
            data={"use": old.uses[index], "number": int(number)},
        )
    return new


def import_chips(
    config, chips: Iterable[Chip], *, actor: str | None = None, source: str = "", note: str = ""
) -> tuple[list[str], list[str]]:
    """Add many chips at once -- the inventory as it was kept before it was kept here.

    A chip already in the inventory is left exactly as it is, so importing the same table twice
    adds nothing the second time, and a table that has moved on since is never overwritten by an
    older copy of itself. Every chip added gets its own ``chip.added`` record.

    :param chips: The rows to add. ``added`` / ``updated`` stamps on them are ignored.
    :param source: Where they came from: the file's name.
    :returns: ``(added, skipped)``: the serials added, and the ones already there.
    :raises ValueError: If any row is malformed; nothing is written in that case.
    """
    who = _default_actor() if actor is None else str(actor)
    rows = []
    for c in chips:
        fields = _clean_fields({k: getattr(c, k) for k in _FIELDS})
        rows.append(replace(c, chip=_clean_serial(c.chip), uses=tuple(_clean_use(u) for u in c.uses), **fields))
    added: list[str] = []
    skipped: list[str] = []
    with _locked(config):
        table = read_inventory(config)
        now = _now()
        fresh = []
        for row in rows:
            if row.chip in table:
                skipped.append(row.chip)
                continue
            row = replace(row, added=now, updated=now, updated_by=who)
            table[row.chip] = row
            fresh.append(row)
            added.append(row.chip)
        if fresh:
            _write_inventory(config, table)
        for row in fresh:
            _record(
                config, "chip.added", row.chip, actor=who, source=source, note=note, time=now,
                data={**{k: getattr(row, k) for k in _FIELDS}, "uses": list(row.uses)},
            )
    return added, skipped


# --- what the store knows --------------------------------------------------------------------------


@dataclass(frozen=True)
class Found:
    """One plating the recordings tree has a chip in.

    :param chip: The chip's serial, from its ``chip_*`` directory.
    :param batch_id: The plating's batch.
    :param plate_date: The plating's date (``YYMMDD``).
    :param system: ``M1`` or ``M2``, from the directory.
    """

    chip: str
    batch_id: str
    plate_date: int
    system: str = ""


def store_uses(config) -> list[Found]:
    """Every (chip, plating) the recordings tree holds, oldest plating first.

    A directory walk two levels deep; no file is opened. This is the whole of the inventory's
    tie to the rest of the store: whatever recorded a chip in a plating -- a scan, an ingest,
    another tool writing into the tree -- made the directory this reads.
    """
    found = []
    for plating in sorted(list_platings(config), key=lambda p: (p.plate_date, p.batch.id)):
        for serial, system in sorted(plating.systems().items()):
            found.append(Found(chip=serial, batch_id=plating.batch.id, plate_date=plating.plate_date, system=system))
    return found


def _squash(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(text).lower())


def same_batch(label: str, batch_id: str) -> bool:
    """Whether a recorded use names this batch, however it was typed.

    ``"Fall 2026 - Batch 3"``, ``"fall2026_batch3"`` and ``"Fall 2026 - Batch3?"`` all name
    ``fall2026_batch3_E18``: letters and digits only, case ignored, one a prefix of the other.
    A prefix that stops in the middle of a number does not count, so batch 1 is not batch 10,
    and the label has to get as far as the batch number, so ``"Fall 2026"`` names no batch.
    """
    a, b = _squash(label), _squash(batch_id)
    if not re.search(r"batch\d", a) or not re.search(r"batch\d", b):
        return False
    short, long = (a, b) if len(a) <= len(b) else (b, a)
    if not long.startswith(short):
        return False
    return len(long) == len(short) or not (short[-1].isdigit() and long[len(short)].isdigit())


def track(inventory: Iterable[Chip], found: Iterable[Found]) -> list[Tracked]:
    """Lay the inventory beside what the store knows: every chip, with every use.

    Pure, so the same merge serves one store or several: pass the rows and the findings of every
    store there is. A plating found more than once (a chip recorded on two rigs in one batch) is
    one use.

    For each chip, the recorded uses come first, in their order. A plating the store has the chip
    in is matched to the first recorded use that names its batch (:func:`same_batch`) and not yet
    matched; that use is then both recorded and found. A plating no recorded use names is a use
    of its own, after the recorded ones, oldest first. A chip the inventory does not list gets a
    row of defaults -- its type from the system it was recorded on, state ``Active`` -- after the
    inventory's own rows, in order of first plating.

    :returns: One :class:`Tracked` per chip.
    """
    by_chip: dict[str, list[Found]] = {}
    for f in sorted(found, key=lambda f: (f.plate_date, f.batch_id)):
        seen = by_chip.setdefault(f.chip, [])
        if not any(g.batch_id == f.batch_id and g.plate_date == f.plate_date for g in seen):
            seen.append(f)

    def uses_of(chip: Chip) -> tuple[Use, ...]:
        uses = [Use(label=u) for u in chip.uses]
        extra = []
        for f in by_chip.get(chip.chip, []):
            for i, u in enumerate(uses):
                if not u.found and same_batch(u.label, f.batch_id):
                    uses[i] = replace(u, batch_id=f.batch_id, plate_date=f.plate_date, found=True)
                    break
            else:
                extra.append(Use(label=f.batch_id, batch_id=f.batch_id, plate_date=f.plate_date, recorded=False, found=True))
        return (*uses, *extra)

    out = []
    listed = set()
    for chip in inventory:
        listed.add(chip.chip)
        out.append(Tracked(chip=chip, uses=uses_of(chip)))
    unlisted = [serial for serial in by_chip if serial not in listed]
    for serial in sorted(unlisted, key=lambda s: (by_chip[s][0].plate_date, s)):
        first = by_chip[serial][0]
        chip = Chip(chip=serial, type=DEFAULT_TYPES.get(first.system, ""))
        out.append(Tracked(chip=chip, uses=uses_of(chip), in_inventory=False))
    return out


def tracker(config) -> list[Tracked]:
    """The chip tracker for one store: :func:`track` over its inventory and its recordings tree."""
    return track(read_inventory(config).values(), store_uses(config))
