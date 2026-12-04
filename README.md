# lsdb-foundation-model

Tokenizing large astronomical catalogs with the [AION-1](https://github.com/PolymathicAI/AION)
codecs, starting from the [Multimodal Universe](https://github.com/MultimodalUniverse/MultimodalUniverse)
HATS catalogs hosted on Hugging Face (`UniverseTBD/mmu_*`).

This repository ships `aion-hats`, a small library and command line tool that turns any MMU
HATS catalog into a HATS catalog of AION tokens:

- **Input**: a HATS catalog on Hugging Face (`UniverseTBD/mmu_ssl_legacysurvey_north`), on disk,
  or behind any fsspec URL.
- **Output**: the same partitions (`Norder=k/Dir=d/Npix=p.parquet`), with the raw modality columns
  (images, spectra) replaced by token columns named after AION's token keys (`tok_image`,
  `tok_spectrum_desi`, `tok_flux_g`, ...). Multi-token columns are stored as
  `struct<token: list<int64>>`, which [`lsdb`](https://lsdb.io) loads as a nested column
  (`nested<token: [int64]>`, i.e. `df["tok_image.token"]`); single-token scalars are plain
  integers, and missing inputs become nulls. Every other column is kept, so the result opens with
  `lsdb` and joins back to its source on `_healpix_29` / `object_id`. It also
  loads with `datasets.load_dataset("parquet", data_files=".../dataset/**/*.parquet")` and can be uploaded to the
  Hub as is (a `README.md` with the dataset config is generated).
- **Scale-out**: partitions are the unit of work. Workers take a round-robin share, need no
  communication, write each partition atomically and skip partitions that are already done, so a
  job can be resumed by re-running it. One process per GPU (`srun`, `--num-procs`) is all it takes.

## Quick start

```bash
uv sync                      # environment (add --extra dev for tests, notebooks, lsdb)
uv run aion-hats inspect UniverseTBD/mmu_ssl_legacysurvey_north          # schema, detected modalities
uv run aion-hats tokenize UniverseTBD/mmu_ssl_legacysurvey_north data/tokenized_demo \
    --modality image --max-rows 100                                      # 100-object demo
```

or from Python:

```python
from aion_hats import tokenize_catalog

summary = tokenize_catalog(
    "UniverseTBD/mmu_ssl_legacysurvey_north", "data/tokenized_demo",
    modalities=["image"], max_rows=100,
)
```

`--modality` (or `modalities=`) takes a column name (`image`), an AION modality (`LegacySurveyImage`)
or an explicit pair (`z_spec=Z`); without it, every column AION has a codec for is tokenized
(`aion-hats inspect` lists them). Images and spectra are dropped from the output by default,
scalars are kept next to their token.

The same walkthrough as a Colab notebook:
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/astronomy-commons/lsdb-foundation-model/blob/main/notebooks/tokenize_legacysurvey.ipynb)
(`notebooks/tokenize_legacysurvey.ipynb`, generated with `uv run python scripts/build_notebook.py`).

## Running the full catalog on several GPUs

The worker's rank and world size come from `SLURM_PROCID`/`SLURM_NTASKS`, `RANK`/`WORLD_SIZE`
(torchrun) or MPI variables, or from `--rank/--world-size`. Each worker uses the GPU matching its
local rank. On Perlmutter:

```bash
#!/bin/bash
#SBATCH -C gpu -N 4 --ntasks-per-node=4 --gpus-per-task=1 -c 32 -t 12:00:00
export HF_HOME=$SCRATCH/hf_cache                      # codec weights
srun aion-hats tokenize UniverseTBD/mmu_ssl_legacysurvey_north $SCRATCH/ls_north_tokens \
    --modality image --batch-size 256 --cache-dir $SCRATCH/ls_north_stage --num-prefetch 2
```

then, once every task has finished (re-submit the same job to resume after a time limit):

```bash
aion-hats finalize $SCRATCH/ls_north_tokens         # partition_info.csv, _metadata, hats_nrows
```

Notes:

- Remote partitions (about 2 GB each for Legacy Survey images) are downloaded in a background
  thread while the previous one is tokenized, and deleted afterwards; `--cache-dir` needs
  `(--num-prefetch + 1) x partition size` of free space per worker. With `--max-rows` (demos) row
  groups are streamed straight from the Hub instead. If the catalog is already on a parallel file
  system, pass its path and nothing is copied.
- On a single machine with several GPUs, `--num-procs 4` spawns one worker per GPU; it composes
  with `srun` (`srun -n 2 --ntasks-per-node=1 ... --num-procs 4` is 8 workers).
- A failing partition is logged and reported in the summary (non-zero exit code) without stopping
  the others; `--fail-fast` reverses that. Nothing is ever pushed to the Hub.
- `--token-dtype int32` halves the size of the token columns (every AION codebook fits).
- Set `HF_TOKEN` (a read token) for faster, rate-limit-free downloads from the Hub.

## LSDB-native path (experimental)

`aion_hats.lsdb_tokenize.add_tokens` is a spike of a lazy alternative to the pipeline above:
it turns an `lsdb.Catalog` into another `lsdb.Catalog` with token columns added (via
`Catalog.map_partitions`). It reads and writes nothing itself; what happens next is up to
you. It needs `lsdb>=0.12` (nested-pandas tensor columns) and pyarrow 26 or newer. Token
columns have v1's names, and missing inputs become nulls. Image tokens are a `24x24` tensor
per object (`tensor[int64, (24, 24)]`); spectra stay `nested<token: [int64]>` and scalars
plain integers, as in v1.

A worked example on real data is in `notebooks/lsdb_add_tokens.ipynb` (regenerate it with
`uv run python scripts/build_lsdb_notebook.py`, then execute it with `jupyter nbconvert --execute`).

```python
import lsdb
from aion_hats.lsdb_tokenize import add_tokens

# select columns first, so LSDB only reads what is needed
cat = lsdb.open_catalog("hf://datasets/UniverseTBD/mmu_ssl_legacysurvey_north",
                        columns=["image", "object_id", "ra", "dec"])
tok = add_tokens(cat, ["image"], batch_size=256, drop_source=True)   # lazy, nothing computed

tok.write_catalog("ls_north_tokens", as_collection=False)            # your own write ...
tok.cone_search(ra=150.0, dec=2.2, radius_arcsec=600).compute()      # ... or just a slice
```

- Apply `add_tokens` to each survey's catalog **before** any cross-match (a one-to-many match
  would encode duplicated objects again) and **after** column selection. `map_partitions` also
  runs on the catalog's margin, so margin rows are encoded whenever the margin is used.
- `drop_source`: `False` (default) keeps every column, `True` drops the tokenized ones, `None`
  follows v1 (images and spectra dropped, scalars kept).
- `token_dtype` is `int16`, `int32` or `int64`; a token that does not fit raises an error
  instead of wrapping around.
- `token_storage`: `"auto"` (default) stores image tokens as nested-pandas tensor columns
  (Arrow `fixed_shape_tensor`, `24x24`) and spectra as nested columns. `"tensor"` also makes
  spectra tensors (`(273,)`), and `"nested"` reproduces v1's layout exactly. The image tensor is
  AION's latent grid: the codec flattens its 24x24 grid row-major and decoding reshapes it back
  the same way, so `tokens.reshape(-1)` is the sequence AION's model takes, and v1's list. Each
  token covers 4x4 pixels of the 96x96 center crop. Rows with a missing image are null tensors,
  which write and read back correctly with pyarrow 26 (pyarrow 25 could not read them back).
- Provenance (AION version, weights repo/revision/SHA-256, band set, crop size, dtype, shape,
  layout) is stored as the `aion_hats_tokens` entry of the catalog's properties, which
  `write_catalog` writes to `hats.properties`. Arrow field metadata cannot be used: pandas,
  and therefore LSDB partitions and the writer, drop it. `token_schema(catalog)` rebuilds an
  Arrow schema with it for pyarrow writers. A cross-match keeps the left catalog's entry only.

### One Dask worker per GPU on Perlmutter

Codecs are loaded once per worker process, on the GPU that worker sees. If a
`distributed` client is active, `add_tokens` registers a worker plugin that loads them on
every worker immediately, so a download or weights error is raised before any data is read.
Use one worker process per GPU, with 2 threads so that reading the next partition overlaps
encoding the current one (same allocation as the `srun` example above; untested on
Perlmutter):

```bash
#SBATCH -C gpu -N 4 --ntasks-per-node=4 --gpus-per-task=1 -c 32 -t 12:00:00
export HF_HOME=$SCRATCH/hf_cache
dask scheduler --scheduler-file $SCRATCH/sched.json &          # on the first node
srun dask worker --scheduler-file $SCRATCH/sched.json \
    --nworkers 1 --nthreads 2 --memory-limit 0 &                # 16 workers, 1 GPU each
python my_tokenize.py   # Client(scheduler_file=...), add_tokens(...), write_catalog(...)
```

Each task sees a single GPU, so every worker uses `cuda:0`. Workers started with
`dask-cuda-worker` also work. Otherwise the device is the local rank (`SLURM_LOCALID`,
`LOCAL_RANK`) or the integer worker name, modulo the number of GPUs. Never run two GPUs in one
process: AION caches codec modules process-wide.

Dask starts workers with `OMP_NUM_THREADS=1`, which would leave pyarrow (reads) and torch on a
single CPU thread. `add_tokens` gives each worker its share of the CPU instead: its CPU
affinity under `srun -c 32`, otherwise the host's cores divided by its workers. Override with
`add_tokens(..., cpu_threads=N)`.

Memory and overlap, measured on CPU with a fake codec (lsdb 0.10.4 and 0.12.0 gave the same
results):

- Converting a partition to Arrow is zero-copy. Batching adds about 6–8% of the partition's
  in-memory size, e.g. +40–50 MiB for a 590 MiB partition of 1,500 4x160x160 float32 cutouts.
- Dask reads partitions as separate tasks and reads ahead. With 1 thread per worker, 2
  partitions were in memory at once, and reading never overlapped encoding. With 2 threads,
  reads ran during encoding (codec calls stay serialized), but all 3 test partitions were
  read up front. Budget about (threads + 1) x partition size per worker. Assuming a 2 GB
  Legacy Survey partition is 2.5–3 GB in memory (an estimate), that is 6–9 GB per worker.

### Speed compared with v1

`scripts/benchmark_v1_v2.py` times both on the same partitions and the same codec, writing the
same output. On an M1 Pro laptop, with a synthetic catalog of 4 partitions x 1,000
Legacy-Survey-sized cutouts on a warm local disk, one process each (rows/s; v2 excludes its
~1.5 s of setup):

| Codec | v1 | v2, 1 worker x 1 thread | v2, 1 worker x 2 threads |
| --- | --- | --- | --- |
| none (read, convert and write only) | ~1,500 | ~1,750–2,350 | |
| simulated GPU, 20 ms per 64-row batch | ~1,450 | ~1,100–1,200 | ~1,550–1,750 |
| real AION codec on CPU (400 rows) | 8 | 7 | 8 |

- The pipelines cost about the same. v2 reads a whole partition in one multithreaded call,
  while v1 streams it in batches.
- v1 overlaps reading with encoding in a prefetch thread. v2 overlaps them only with 2 threads
  per worker; with 1 thread, encoding time adds to reading time.
- Not measured: GPU encoding speed (which decides whether either pipeline is the bottleneck)
  and remote reads. v1 downloads whole partition files in the background, while v2 reads
  through fsspec. To compare on a GPU node:

```bash
uv run python scripts/benchmark_v1_v2.py run UniverseTBD/mmu_ssl_legacysurvey_north v1 \
    --partitions 2 --device cuda:0 --batch-size 256
uv run python scripts/benchmark_v1_v2.py run UniverseTBD/mmu_ssl_legacysurvey_north v2 \
    --partitions 2 --workers 1 --threads 2 --batch-size 256
```

### Demo only: feeding a training loop with lsdb-ml

```python
# Demo only: lsdb-ml's API was not checked here.
from lsdb_ml import CatalogDataLoader
loader = CatalogDataLoader(add_tokens(cat, ["image"], drop_source=True), batch_size=512)
```

Each loader worker is a separate process that loads its own copy of the codecs, onto the
same GPU the training loop uses. For anything but a demo, write the tokens once and load them.

### Resume

`write_catalog(..., resume=True)` skips partitions written by an earlier, interrupted run
of the same write. LSDB marks a partition done only after its parquet file is written, so
a half-written file is redone. You can also split the work yourself: `tok.partitions[i::n]`
is shard `i` of `n`, and each shard can be written as a separate catalog.

### What v2 does not replace (yet)

1. **Atomic per-partition writes.** LSDB writes each parquet file in place, with no temp
   file and rename. Readers can see a partial file during the write.
2. **Resume across independent jobs and ranks.** v1 skips any partition whose output exists.
   LSDB's `resume` is a single writer per output directory.
3. Sharding with no scheduler (`srun` ranks that never communicate) and `aion-hats finalize`
   to merge their output.
4. Staged downloads of remote partitions (`--cache-dir`, `--num-prefetch`) and row-group
   streaming for `--max-rows` demos.
5. Isolating failed partitions: v1 logs a failed partition and continues, then reports it.
   With v2, the first error fails the whole compute or write.
6. `aion_hats.json`, the Hugging Face `README.md` and v1's `hats.properties` entries.
7. The CLI, the progress bar and the run summary (rows/s).

## Library layout

| Module | Role |
| --- | --- |
| `aion_hats.catalog` | open HATS catalogs (local, `hf://`, fsspec), list partitions, stream or download them, write and finalize the output catalog |
| `aion_hats.modalities` | `ModalitySpec`, detection of tokenizable columns, adapters from Arrow struct columns to AION `Image`/`Spectrum`/`Scalar` modalities |
| `aion_hats.tokenizer` | `AionTokenizer`: Arrow record batch in, record batch with token columns out (usable on its own, e.g. in `lsdb` `map_partitions`) |
| `aion_hats.pipeline` | `tokenize_catalog`: sharding, prefetching, atomic partition writes, resume, summary |
| `aion_hats.distributed` | rank/GPU discovery from the environment, local multi-process launcher |
| `aion_hats.cli` | `aion-hats tokenize / finalize / inspect` |
| `aion_hats.lsdb_tokenize` | experimental: `add_tokens`, a lazy LSDB catalog -> catalog operation (see above) |

Tests (`uv run pytest`) run on a synthetic HATS catalog with a fake codec, so they need neither
network access nor GPU.
