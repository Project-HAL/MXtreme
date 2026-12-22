# Configuration

MXtreme needs one piece of local information: **where to store its outputs.** 

## The managed store

The *managed store* is a single directory tree the package owns. Every output goes there, and every
later stage reads back from there. The structure is as follows:

```
<data_root>/
├── recordings/                    raw .h5 — scans and ingested experiments, as the rig wrote them
│   └── plating_<plate_date>_<batch_id>/
│       └── chip_<M1|M2>_<chip>/
│           └── DIV_<d>/
│               ├── plating_…_chip_<chip>_well_<wells>_DIV_<d>_activity_scan.raw.h5
│               ├── plating_…_chip_<chip>_well_<wells>_DIV_<d>_network_scan.raw.h5
│               ├── plating_…_chip_<chip>_well_<wells>_DIV_<d>_network_scan_<i>.raw.h5   (several on one DIV: numbered from 0)
│               ├── plating_…_chip_<chip>_well_<wells>_DIV_<d>_<experiment>.raw.h5
│               └── electrode_selection/      figures and electrode lists a network scan was planned from
├── preprocessed/                  cleaned .npz, one per well per recording
│   └── <batch_id>/<chip>/well<N>/DIV<d>_<plate_date>_<chip>_<batch_id>_well<N>[_<experiment>]_exp_data.npz
├── burst_data/                    per-recording burst CSVs + per-batch burst logs
│   └── <batch_id>/<chip>/well<N>/DIV<d>_<plate_date>_<chip>_<batch_id>_well<N>[_<experiment>]_burst_data.csv
├── analysis/                      per-culture summary CSVs, plots, PDF reports
│   ├── <category>/<batch_id>/<chip>/well<N>/<culture_id>_<name>.csv
│   └── reports/<slug>_report.pdf
├── chips/                         the chip inventory
│   ├── inventory.csv              one row per chip: type, state, location, notes, recorded uses
│   └── transactions.jsonl         the inventory's own journal
├── incoming/                      a front end's staging area for files on their way in (not registered)
├── trash/                         what remove_recording took out, at its store-relative path
├── registry.csv                   index of every raw file and recording in the store
└── transactions.jsonl             append-only journal of everything that changed the store
```

The recordings tree is keyed by **plating batch** — one plating event, named at the bench — then by
chip and by DIV. A file is kept exactly as the rig wrote it: a MaxOne recording holds its one well,
a MaxTwo recording holds every well recorded together, and the `well_<wells>` token in the name
(`well_0`, `well_0-1-2-3-4-5`) says which, so a culture's files are found without opening any. The
other trees stay per well. (Stores written before 2026-10-28 had a `well_<N>/` directory between
the chip and the DIV and one file per well; {func}`mxtreme.store.relayout_by_div` converts them.)

A scan MXtreme ran itself lands there automatically. A raw `.h5` acquired **outside** MXtreme joins
the same tree through {func}`mxtreme.store.ingest_recording`, which files and registers it under the
batch you name, with an `experiment` name you supply as the free-string tail of its file name.

The batch id is the identity everything downstream is keyed by: the preprocessed and burst trees,
the registry, the burst logs, the analysis outputs. An ingested experiment's name is carried beside
it, as `experiment`, only to tell its recordings apart from a scan of the same culture on the same
DIV.

## Batches

A *batch id* names one plating event, following a fixed convention:

```
<semester><year>_batch<n>_<cell_type>      e.g.  fall2026_batch1_DRG
```

{class}`mxtreme.store.Batch` generates and validates them — construct one at the start of a batch
(`Batch(semester="fall", year=2026, number=1, cell_type="DRG")`), or pass the id string
anywhere a `batch` is accepted and it is parsed and validated on the way in. Every new activity or
network scan headed for the store requires one, as does every ingest.

The system a culture is recorded on -- MaxOne (`M1`) or MaxTwo (`M2`) -- is not part of the id: a
plating can put cultures on both. It is recorded one level down, in the chip directory
(`chip_<M1|M2>_<chip>`), from what the rig reports when a scan is run or what an ingested file
says about its plate. Ids written before September 2026 ended in `_M1`/`_M2`; those were renamed
with {func}`mxtreme.store.rename_batch`.

## `mxtreme.toml`

The root comes from a small TOML file so it never has to be hard-coded in library code:

```toml
# mxtreme.toml
[data]
root = "/abs/path/to/managed/store"
```

The file may also name a directory of simulated recordings:

```toml
[simulations]
dir = "/abs/path/to/simulations"
```

That is {attr}`~mxtreme.config.Config.simulations_dir`, and it is deliberately not under the root:
simulations are not cultures, are never registered, and nothing in MXtreme writes there.
{func}`mxtreme.io.load_simulation` reads one, filling the identity a simulation's file lacks
(batch `sim`, the file's name as the chip, well 0, DIV 0) so the analysis functions take it like
any recording.

`root` may be relative or use `~`; it is expanded when loaded. `examples/mxtreme.toml` in the
repository is a working template.

Load it into a {class}`~mxtreme.config.Config`:

```python
from mxtreme.config import Config

config = Config.from_toml("mxtreme.toml")
```

{meth}`~mxtreme.config.Config.from_toml` raises {exc}`FileNotFoundError` if the file is missing and
{exc}`KeyError` if `[data].root` is absent — it will not fall back to a default.

## What `Config` gives you

`Config` is a frozen dataclass holding one field, `data_root`, plus derived properties for each
subtree:

| Property | Directory |
|---|---|
| {attr}`~mxtreme.config.Config.recordings_dir` | `data_root/recordings` |
| {attr}`~mxtreme.config.Config.preprocessed_dir` | `data_root/preprocessed` |
| {attr}`~mxtreme.config.Config.burst_data_dir` | `data_root/burst_data` |
| {attr}`~mxtreme.config.Config.analysis_dir` | `data_root/analysis` |
| {attr}`~mxtreme.config.Config.registry_path` | `data_root/registry.csv` |
| {attr}`~mxtreme.config.Config.incoming_dir` | `data_root/incoming` |
| {attr}`~mxtreme.config.Config.trash_dir` | `data_root/trash` |
| {attr}`~mxtreme.config.Config.transactions_path` | `data_root/transactions.jsonl` |
| {attr}`~mxtreme.config.Config.chips_dir` | `data_root/chips` |

These are what you hand to the functions that write.

## Naming a recording

Three small frozen dataclasses in {mod}`mxtreme.identity` name things without touching the
filesystem:

- {class}`~mxtreme.identity.CultureID` — `batch_id`, `chip`, `well`. One culture across all its DIVs.
- {class}`~mxtreme.identity.RecordingID` — a `CultureID` plus a `div`, and optionally an
  `experiment` label (`None`, the default, takes whichever label that DIV's recording has). One
  recording. Its `.culture` property drops back to the culture.
- {class}`~mxtreme.identity.CultureSelector` — a *query*: whole batches by `batch_ids`, an explicit
  `cultures` list (which takes precedence), an optional `divs` filter (`None` means all), and an
  `experiment` label filter (`None`, the default, matches any label; `""` matches unlabelled
  recordings only).

```python
from mxtreme.identity import CultureID, RecordingID, CultureSelector

one_rec  = RecordingID("fall2026_batch1_DRG", "M07459", "0", div=14)
culture  = one_rec.culture
group    = CultureSelector(batch_ids=["fall2026_batch1_DRG"], divs=[7, 14, 21])
```

## Turning names into files

{mod}`mxtreme.paths` resolves any of those against a `Config`. Two entry points, for the two shapes
callers actually need:

**{func}`~mxtreme.paths.resolve_paths` mirrors the selection's own structure** — what reporting and
per-batch grouping want:

| Input | Output |
|---|---|
| `RecordingID` | `RecordingPaths` |
| `CultureID` | `CulturePaths` (every recording, by DIV then `experiment` label) |
| `CultureSelector` | `dict[batch_id, BatchPaths]` |

**{func}`~mxtreme.paths.resolve_paths_flat` flattens** any of those into a
{class}`~mxtreme.paths.RecordingSet` — an ordered, iterable list with `.npz` and `.burst_stats`
accessors, for the common "just give me the files to loop over" case:

```python
from mxtreme.paths import resolve_paths_flat

recs = resolve_paths_flat(group, config)
for rp in recs:
    ...
print(recs.npz)          # list[Path] of the cleaned .npz files
print(recs.to_frame())   # tidy DataFrame of the selection
```

Because resolution is driven entirely by the `Config`, nothing here is coupled to a particular
machine. Move the store, edit one line of TOML, and every path follows.

## The registry

`registry.csv` indexes what is in the store. It is upserted on **every** `.npz` write by
{func}`mxtreme.io.register` (called from {func}`~mxtreme.io.save_preprocessed`), on every scan by
{func}`mxtreme.io.register_scan`, and on every ingest by {func}`mxtreme.store.ingest_recording`.

Rows are keyed by `(batch_id, chip, well, div, kind, experiment)`:

| Column | |
|---|---|
| `batch_id`, `plate_date` | which plating batch: the identity of every row |
| `chip`, `well`, `div` | which culture, on which day |
| `kind` | `preprocessed`, `activity_scan`, `network_scan`, or `experiment` (an ingested raw file with its own name; an ingested *scan* registers as the scan kind) |
| `experiment` | an ingested experiment's name, on its raw and preprocessed rows — blank for scans |
| `conditions` | the well's experimental condition, when it has one |
| `timestamp` | when the row was written |

`kind` is part of the key, so a scan and the recordings later preprocessed from the same well and DIV
are separate rows rather than one overwriting the other; `batch_id` is part of it because a chip is
re-plated across batches, so `(chip, well, div)` alone recurs batch after batch.

A scan is registered once per well it recorded, so "what do I have for this culture" stays a single
query over a single table. Path resolution ({mod}`mxtreme.paths`) reads only the `preprocessed` rows —
a raw `.h5` has no cleaned `.npz` behind it, so counting those rows would resolve to files that do
not exist. An older registry (no `kind`, or no `batch_id`/`plate_date`) is migrated on read and gains
the columns on its next write. So is one with an `exp_id` column, from before the batch id was the
identity: a row's `exp_id` becomes its `batch_id` where that was blank (what preprocessing used to
write), and its `experiment` where the row had both and they differ.

If the registry is deleted or drifts out of sync with the files on disk,
{func}`mxtreme.io.rebuild_registry` reconstructs it by walking the store — the preprocessed `.npz`
files and the recordings tree — and returns how many it found. A recording is rebuilt from inside its
`.npz`; a raw file's identity is read back from its *path*, since the recordings tree's fixed-format
directory names carry the batch, plating date, chip, well and DIV in full (its `/assay/metadata`
blob, when readable, supplies the condition label). A file whose path does not follow the layout is
reported rather than guessed at.

## The transaction log

`transactions.jsonl` is the store's journal: one JSON record per line, appended and never
rewritten, for everything that changed the store and every decision made about the data
({mod}`mxtreme.transactions`). The registry says *what is there*; the log says *what happened,
when, and by whom*.

MXtreme writes to it itself, from the function that made the change, right after the change is on
disk: a scan registered (`activity_scan.registered`, `network_scan.registered`, one per well), an
outside recording ingested (`recording.ingested`), a well preprocessed (`preprocessed.saved`), its
spike order repaired (`preprocessed.repaired`), bursts detected (`bursts.saved`), a report written
(`report.written`, one per culture in it), the registry rebuilt (`registry.rebuilt`), a recording
removed (`recording.removed`), a batch renamed (`batch.renamed`). A front end
records people's decisions in the same file: `culture.mark_dead` / `culture.mark_alive`,
`batch.mark_dead` / `batch.mark_alive`, `chip.set_device`, `note`, and what was done to a culture
at the bench that no recording captures -- `treatment.applied`, one line per well, carrying when
it went on (`applied_at`, distinct from when it was written down), what and how much (`name`,
`dose`, `units`) and the DIV that day. The full vocabulary is {data}`mxtreme.transactions.OPS`.

Every record carries as much identity as the writer had — `batch_id`, `plate_date`, `chip`,
`well`, `div`, and `experiment` for an ingested experiment's recordings — plus `actor` (the OS user, for MXtreme's own entries), a `note` and
op-specific `data` (paths written, counts). One culture's history is
{func}`mxtreme.transactions.for_culture`; the alive/dead state of the decision records is a fold,
{func}`~mxtreme.transactions.batch_states` / {func}`~mxtreme.transactions.culture_states` /
{func}`~mxtreme.transactions.is_dead`, computed on read, and what each culture has been exposed to
is another, {func}`~mxtreme.transactions.treatments`.

Nothing is edited or deleted; a correction is another line. A store that predates the log gets a
history once from its registry and burst logs with {func}`mxtreme.transactions.backfill`, which
skips what is already journaled and marks what it adds as back-filled.

## Renaming a batch

A batch id is written into far more than its plating directory: every file name under
`recordings/`, `preprocessed/`, `burst_data/` and `analysis/`, the registry rows, the metadata
blob inside every raw `.h5`, the identity inside every preprocessed `.npz`, and the burst-log and
summary CSV rows. {func}`mxtreme.store.rename_batch` rewrites all of them (contents first, then
paths deepest-first, so a file held open fails before anything has moved) and journals a
`batch.renamed` against the new id. The log is not rewritten: its readers apply the rename to the
records before it, so a culture's history and its alive/dead marks follow the batch to its new
name. The plate date stays, the system (`M1`/`M2`) cannot change, and `dry_run=True` shows the
plan. Nothing checks for a scan still recording into the batch; the caller must.

## Removing a recording

Deleting a raw file by hand leaves the store lying: registry rows for a recording that is gone, a
preprocessed `.npz` and burst table computed from it, a burst-log row counting its bursts.
{func}`mxtreme.store.remove_recording` takes all of that out together — the recording, what was
derived from it ({func}`mxtreme.store.derived_files`: an activity scan's electrode-selection
outputs; a network scan's or experiment's `.npz` and burst CSV), their registry rows and burst-log
rows — prunes the DIV directory if that emptied it, and journals a `recording.removed`.

Nothing is destroyed by default: the files are moved under `trash/<when>_<recording>/` at their
store-relative paths, so a removal is undone by moving them back and running
{func}`mxtreme.io.rebuild_registry`. Pass `purge=True` to delete outright, `dry_run=True` to see
what would go, `derived=False` to keep the derivatives. The usual reason is an aborted or empty
scan that would otherwise sit in the tree forever and fail every analysis pointed at it.

## The chip inventory

A chip is re-plated batch after batch until it is retired. `chips/inventory.csv`
({mod}`mxtreme.chips`) holds what people record about each one: type, state, location, notes, the
date of its first use, and its uses in order as free text. `chips/transactions.jsonl` journals
every change to that table with the old and new values.

What the store itself knows is never copied into the table. Every plating a chip was recorded in
has a `chip_*` directory for it, and {func}`mxtreme.chips.tracker` reads those on every call and
lays them beside the recorded uses: a plating a recorded use already names
({func}`mxtreme.chips.same_batch`) is that use, any other is one more, and a chip nobody entered
appears with a row of defaults. So recording a chip in a new batch is what counts the use.
