"""Tests for the chip inventory (``mxtreme.chips``)."""

import json

import pytest

from mxtreme import chips
from mxtreme.chips import Chip, Found
from mxtreme.config import Config


@pytest.fixture
def config(tmp_path):
    return Config(data_root=tmp_path / "store")


def _plate(config, plate_date, batch_id, *chip_dirs):
    """Give the recordings tree a plating with these ``chip_*`` directories."""
    for name in chip_dirs:
        (config.recordings_dir / f"plating_{plate_date}_{batch_id}" / name).mkdir(parents=True)


def test_add_writes_a_row_and_a_journal_record(config):
    row = chips.add_chip(
        config, "P001234", type="MaxOne+", location="incubator", notes="received in October",
        first_use="2026-11-03", uses=["Summer 2026 - Batch 1"], actor="kam", source="test",
    )
    assert row.state == "Active" and row.uses == ("Summer 2026 - Batch 1",) and row.added == row.updated
    assert chips.read_inventory(config) == {"P001234": row}
    header = chips.inventory_path(config).read_text().splitlines()[0]
    assert header == "chip,type,state,location,notes,first_use,added,updated,updated_by,use_1"
    (tx,) = chips.read_log(config)
    assert tx.op == "chip.added" and tx.chip == "P001234" and tx.actor == "kam" and tx.data["uses"] == ["Summer 2026 - Batch 1"]
    assert not config.transactions_path.exists()  # the store's own journal is not touched


def test_add_refuses_duplicates_and_bad_values(config):
    chips.add_chip(config, "P1", actor="")
    with pytest.raises(ValueError, match="already in the inventory"):
        chips.add_chip(config, "P1", actor="")
    with pytest.raises(ValueError, match="type must be one of"):
        chips.add_chip(config, "P2", type="MaxThree", actor="")
    with pytest.raises(ValueError, match="state must be one of"):
        chips.add_chip(config, "P2", state="Broken", actor="")
    with pytest.raises(ValueError, match="first_use must be a date"):
        chips.add_chip(config, "P2", first_use="9/8/26", actor="")
    for bad in ("", "a/b", "..", "two words"):
        with pytest.raises(ValueError, match="Not a chip serial"):
            chips.add_chip(config, bad, actor="")
    assert list(chips.read_inventory(config)) == ["P1"]


def test_update_journals_old_and_new_and_only_what_changed(config):
    chips.add_chip(config, "P1", type="MaxOne", location="bench", actor="")
    same = chips.update_chip(config, "P1", location="bench", state="Active", actor="")
    assert len(chips.read_log(config)) == 1 and same.location == "bench"
    new = chips.update_chip(config, "P1", state="Do not use", location="trash", notes="scratched", actor="kam")
    assert (new.state, new.location, new.notes, new.updated_by) == ("Do not use", "trash", "scratched", "kam")
    tx = chips.read_log(config)[-1]
    assert tx.op == "chip.updated"
    assert tx.data == {"changes": {"state": ["Active", "Do not use"], "location": ["bench", "trash"], "notes": ["", "scratched"]}}
    with pytest.raises(KeyError):
        chips.update_chip(config, "P9", state="Active", actor="")


def test_uses_are_added_and_removed_by_number(config):
    chips.add_chip(config, "P1", uses=["first"], actor="")
    chips.add_use(config, "P1", "second", actor="kam")
    row = chips.add_use(config, "P1", "  third   one ", actor="kam")
    assert row.uses == ("first", "second", "third one")
    assert chips.read_log(config)[-1].data == {"use": "third one", "number": 3}
    with pytest.raises(ValueError, match="Reload"):
        chips.remove_use(config, "P1", 2, use="first", actor="")
    with pytest.raises(KeyError):
        chips.remove_use(config, "P1", 9, actor="")
    row = chips.remove_use(config, "P1", 2, use="second", actor="kam")
    assert row.uses == ("first", "third one")
    assert chips.read_log(config)[-1].data == {"use": "second", "number": 2}
    with pytest.raises(ValueError, match="needs a name"):
        chips.add_use(config, "P1", "  ", actor="")


def test_the_table_widens_with_the_longest_row_and_round_trips(config):
    chips.add_chip(config, "P1", uses=["a", "b", "c"], notes='said "hello", twice', actor="")
    chips.add_chip(config, "P2", uses=["x"], actor="")
    text = chips.inventory_path(config).read_text()
    assert text.splitlines()[0].endswith("use_1,use_2,use_3")
    assert chips.format_inventory(chips.parse_inventory(text)) == text
    table = chips.read_inventory(config)
    assert table["P1"].notes == 'said "hello", twice' and table["P2"].uses == ("x",)


def test_import_adds_new_chips_and_leaves_existing_rows_alone(config):
    chips.add_chip(config, "P1", location="bench", actor="")
    rows = [Chip("P1", location="trash"), Chip("P2", type="MaxOne+", uses=("Fall 2025 - Batch 2",)), Chip("P3", state="Do not use")]
    added, skipped = chips.import_chips(config, rows, actor="kam", source="planning.xlsx")
    assert (added, skipped) == (["P2", "P3"], ["P1"])
    table = chips.read_inventory(config)
    assert table["P1"].location == "bench" and table["P2"].uses == ("Fall 2025 - Batch 2",)
    assert [(t.op, t.chip, t.source) for t in chips.read_log(config)[1:]] == [
        ("chip.added", "P2", "planning.xlsx"), ("chip.added", "P3", "planning.xlsx"),
    ]
    assert chips.import_chips(config, rows, actor="kam") == ([], ["P1", "P2", "P3"])  # twice adds nothing
    with pytest.raises(ValueError):
        chips.import_chips(config, [Chip("P4"), Chip("P5", state="nope")], actor="")
    assert "P4" not in chips.read_inventory(config)  # one bad row and nothing is written


@pytest.mark.parametrize(
    ("label", "batch_id", "same"),
    [
        ("fall2026_batch3_E18", "fall2026_batch3_E18", True),
        ("Fall 2026 - Batch 3", "fall2026_batch3_E18", True),
        ("Fall 2026 - Batch2?", "fall2026_batch2_E18", True),
        ("Summer 2026 - Batch 3 - E18 Rat", "summer2026_batch3_E18", True),
        ("Fall 2026 - Batch 1", "fall2026_batch10_E18", False),
        ("Fall 2025 - Batch 2", "fall2026_batch2_E18", False),
        ("Fall 2026", "fall2026_batch2_E18", False),
        ("Juanita Experiment", "fall2026_batch2_E18", False),
        ("", "fall2026_batch2_E18", False),
    ],
)
def test_same_batch(label, batch_id, same):
    assert chips.same_batch(label, batch_id) is same


def test_store_uses_reads_the_recordings_tree(config):
    _plate(config, 261013, "fall2026_batch3_E18", "chip_M1_P1", "chip_M2_M9")
    _plate(config, 260915, "fall2026_batch2_E18", "chip_M1_P1", "not_a_chip")
    (config.recordings_dir / "stray").mkdir()
    assert chips.store_uses(config) == [
        Found("P1", "fall2026_batch2_E18", 260915, "M1"),
        Found("M9", "fall2026_batch3_E18", 261013, "M2"),
        Found("P1", "fall2026_batch3_E18", 261013, "M1"),
    ]


def test_track_matches_recorded_uses_and_adds_the_ones_only_the_store_has():
    inventory = [Chip("P1", first_use="2025-09-25", uses=("Fall 2025 - Batch 2", "Fall 2026 - Batch2", "Juanita"))]
    found = [Found("P1", "fall2026_batch2_E18", 260915, "M1"), Found("P1", "fall2026_batch3_E18", 261013, "M1")]
    (row,) = chips.track(inventory, found)
    assert row.in_inventory and row.n_uses == 4 and row.first_use == "2025-09-25"
    assert [(u.label, u.batch_id, u.recorded, u.found) for u in row.uses] == [
        ("Fall 2025 - Batch 2", "", True, False),
        ("Fall 2026 - Batch2", "fall2026_batch2_E18", True, True),  # one use, not two
        ("Juanita", "", True, False),
        ("fall2026_batch3_E18", "fall2026_batch3_E18", False, True),  # the store's alone: one more
    ]


def test_track_lists_a_chip_the_inventory_has_never_heard_of():
    found = [
        Found("M01234", "fall2026_batch4_E18", 261103, "M2"),
        Found("P005678", "fall2026_batch4_E18", 261103, "M1"),
        Found("P005678", "fall2026_batch4_E18", 261103, "M1"),  # the same plating from a second rig
    ]
    rows = chips.track([Chip("P1", type="MaxOne+")], found)
    assert [(r.chip.chip, r.in_inventory, r.chip.type, r.n_uses, r.first_use) for r in rows] == [
        ("P1", True, "MaxOne+", 0, ""),
        ("M01234", False, "MaxTwo 6 Well", 1, "2026-11-03"),
        ("P005678", False, "MaxOne", 1, "2026-11-03"),
    ]


def test_tracker_follows_the_store_without_anything_being_written(config):
    chips.add_chip(config, "P1", uses=["fall2026_batch2_E18"], actor="")
    _plate(config, 260915, "fall2026_batch2_E18", "chip_M1_P1")
    assert [r.n_uses for r in chips.tracker(config)] == [1]
    before = chips.inventory_path(config).read_text()

    _plate(config, 261013, "fall2026_batch3_E18", "chip_M1_P1", "chip_M1_P2")  # the next batch is recorded
    p1, p2 = chips.tracker(config)
    assert p1.n_uses == 2 and p1.uses[-1].label == "fall2026_batch3_E18"
    assert (p2.chip.chip, p2.in_inventory, p2.n_uses) == ("P2", False, 1)
    assert chips.inventory_path(config).read_text() == before and len(chips.read_log(config)) == 1


def test_log_skips_lines_that_do_not_parse(config):
    chips.add_chip(config, "P1", actor="")
    with chips.transactions_path(config).open("a") as f:
        f.write("{torn\n" + json.dumps({"time": "x", "op": "chip.melted", "chip": "P1"}) + "\n")
    chips.add_chip(config, "P2", actor="")
    assert [t.chip for t in chips.read_log(config)] == ["P1", "P2"]
    assert [t.chip for t in chips.read_log(config, "P2")] == ["P2"]
