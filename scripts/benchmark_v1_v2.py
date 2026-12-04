"""Time the v1 pipeline (``tokenize_catalog``) against the LSDB-native path (``add_tokens``).

Both produce the same output: the catalog's partitions with ``image`` replaced by
``tok_image``, written to disk (v1 by itself, v2 with ``Catalog.write_catalog``).

Make a synthetic Legacy-Survey-shaped catalog (4x160x160 float32 cutouts), or use any
HATS catalog (local path, ``hf://`` URL or ``<org>/<name>``)::

    uv run python scripts/benchmark_v1_v2.py make-catalog bench/mmu_bench_legacysurvey \\
        --partitions 4 --rows 1000

    uv run python scripts/benchmark_v1_v2.py run bench/mmu_bench_legacysurvey v1 --codec zero
    uv run python scripts/benchmark_v1_v2.py run bench/mmu_bench_legacysurvey v2 --codec zero \\
        --workers 1 --threads 2

On a GPU node, compare one GPU each on the real catalog (the same first partitions)::

    uv run python scripts/benchmark_v1_v2.py run UniverseTBD/mmu_ssl_legacysurvey_north v1 \\
        --partitions 2 --device cuda:0 --batch-size 256
    uv run python scripts/benchmark_v1_v2.py run UniverseTBD/mmu_ssl_legacysurvey_north v2 \\
        --partitions 2 --workers 1 --threads 2 --batch-size 256

Codecs: ``real`` (AION), ``zero`` (no work: measures read, conversion and write only) and
``sleep`` (a fixed wait per call that releases the GIL, standing in for a GPU).
``--device meta`` skips host-to-device copies (useful with ``zero``/``sleep`` on CPU).
Imports and cluster start-up (including the imports on each worker) are not timed; for
v2, ``setup`` (open + ``add_tokens``, which loads the codecs on every worker) is reported
apart from the write. One ``RESULT`` line and one JSON line are printed per run.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import torch

from aion_hats import tokenize_catalog
from aion_hats.catalog import (
    Partition,
    _normalize_source,
    finalize_catalog,
    format_properties,
    open_catalog,
)
from aion_hats.lsdb_tokenize import add_tokens, default_codec_factory

# --------------------------------------------------------------------------------------
# Codec doubles (defined here; distributed ships them to workers with cloudpickle)
# --------------------------------------------------------------------------------------


class ZeroCodecs:
    """Token 0 for every patch, no computation: everything but the codec is measured."""

    def __init__(self, device="cpu"):
        self.device = device

    def encode(self, *modalities):
        return {
            type(m).token_key: torch.zeros(len(m.flux), type(m).num_tokens, dtype=torch.int64)
            for m in modalities
        }


class SleepCodecs(ZeroCodecs):
    """A fixed wait per codec call that releases the GIL, like waiting on a GPU."""

    seconds = 0.02

    def encode(self, *modalities):
        time.sleep(self.seconds)
        return super().encode(*modalities)


CODECS = {"real": default_codec_factory, "zero": ZeroCodecs, "sleep": SleepCodecs}

# --------------------------------------------------------------------------------------
# Synthetic catalog
# --------------------------------------------------------------------------------------


def _image_column(n: int, rng, bands=("des-g", "des-r", "des-i", "des-z"), size=160):
    """An MMU-style ``struct<band: list, flux: list<list<list<float>>>>`` column."""
    b = len(bands)
    flux = pa.array(rng.normal(size=n * b * size * size).astype(np.float32))
    rows = pa.ListArray.from_arrays(
        pa.array(np.arange(0, n * b * size * size + 1, size, dtype=np.int32)), flux
    )
    planes = pa.ListArray.from_arrays(
        pa.array(np.arange(0, n * b * size + 1, size, dtype=np.int32)), rows
    )
    offsets = pa.array(np.arange(0, n * b + 1, b, dtype=np.int32))
    images = pa.ListArray.from_arrays(offsets, planes)
    labels = pa.ListArray.from_arrays(offsets, pa.array(list(bands) * n))
    return pa.StructArray.from_arrays([labels, images], ["band", "flux"])


def make_catalog(root: Path, n_partitions: int, n_rows: int, row_group_size: int) -> None:
    """Write ``n_partitions`` order-6 partitions of ``n_rows`` objects placed inside them."""
    import pyarrow.parquet as pq
    from hats.pixel_math.healpix_shim import cdshealpix
    from hats.pixel_math.spatial_index import compute_spatial_index

    for k in range(n_partitions):
        partition = Partition(6, 5000 + k)
        rng = np.random.default_rng(k)
        shift = 2 * (29 - partition.order)
        ipix = (partition.pixel << shift) + rng.integers(0, 1 << shift, n_rows)
        lon, lat = cdshealpix.nested.healpix_to_lonlat(ipix.astype(np.uint64), 29)
        ra, dec = np.asarray(lon.deg, np.float64), np.asarray(lat.deg, np.float64)
        table = pa.table(
            {
                "_healpix_29": pa.array(compute_spatial_index(ra, dec), pa.int64()),
                "image": _image_column(n_rows, rng),
                "ra": pa.array(ra),
                "dec": pa.array(dec),
                "object_id": pa.array([f"{k}_{i}" for i in range(n_rows)]),
            }
        ).sort_by("_healpix_29")
        path = root / "dataset" / partition.relpath
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(table, path, row_group_size=row_group_size)
    props = {
        "obs_collection": root.name,
        "dataproduct_type": "object",
        "hats_nrows": n_partitions * n_rows,
        "hats_col_ra": "ra",
        "hats_col_dec": "dec",
        "hats_col_healpix": "_healpix_29",
        "hats_col_healpix_order": 29,
        "hats_order": 6,
    }
    (root / "hats.properties").write_text(format_properties(props))
    finalize_catalog(root, write_readme=False)


# --------------------------------------------------------------------------------------
# Runs
# --------------------------------------------------------------------------------------


def _warm_up() -> None:
    import aion.codecs  # noqa: F401
    import lsdb  # noqa: F401

    import aion_hats.lsdb_tokenize  # noqa: F401


def run(args) -> dict:
    source = args.source
    output = Path(args.output)
    shutil.rmtree(output, ignore_errors=True)
    factory = CODECS[args.codec]
    selected = open_catalog(source).partitions
    if args.partitions:
        selected = selected[: args.partitions]

    client = cluster = None
    cluster_seconds = None
    if args.mode == "v2" and args.workers:
        from distributed import Client, LocalCluster

        start = time.perf_counter()
        cluster = LocalCluster(
            n_workers=args.workers,
            threads_per_worker=args.threads,
            processes=True,
            dashboard_address=None,
            memory_limit=0,
        )
        client = Client(cluster)
        client.run(_warm_up)  # worker imports are a one-off cost, like v1's (untimed) imports
        cluster_seconds = time.perf_counter() - start

    start = time.perf_counter()
    setup = None
    if args.mode == "v1":
        manager = factory(torch.device(args.device or "cpu")) if args.codec != "real" else None
        summary = tokenize_catalog(
            source,
            output,
            ["image"],
            codec_manager=manager,
            device=args.device,
            batch_size=args.batch_size,
            partitions=selected,
            progress=False,
        )
        if not summary.ok:
            raise RuntimeError(f"v1 failed: {summary.failed}")
        rows = summary.rows
    else:
        import lsdb
        from hats.pixel_math import HealpixPixel

        catalog = lsdb.open_catalog(
            _normalize_source(source), columns=["image", "object_id", "ra", "dec"]
        )
        catalog = catalog.partitions[[HealpixPixel(p.order, p.pixel) for p in selected]]
        tokenized = add_tokens(
            catalog,
            ["image"],
            batch_size=args.batch_size,
            drop_source=True,
            device=args.device,
            codec_factory=factory,
        )
        setup = time.perf_counter() - start
        tokenized.write_catalog(output, as_collection=False, progress_bar=False)
        rows = int(lsdb.open_catalog(output).hc_structure.catalog_info.total_rows)
    seconds = time.perf_counter() - start
    if client is not None:
        client.close()
        cluster.close()

    if args.mode == "v1":
        layout = "1 process"
    elif args.workers:
        layout = f"{args.workers} worker(s) x {args.threads} thread(s)"
    else:
        layout = "local threads"
    result = {
        "mode": args.mode,
        "layout": layout,
        "codec": args.codec,
        "device": args.device or "auto",
        "batch_size": args.batch_size,
        "partitions": len(selected),
        "rows": rows,
        "seconds": round(seconds, 2),
        "setup_seconds": None if setup is None else round(setup, 2),
        "rows_per_second": round(rows / seconds, 1) if seconds else None,
        "cluster_start_seconds": None if cluster_seconds is None else round(cluster_seconds, 2),
    }
    detail = "" if setup is None else f" (setup {setup:.1f}s, write {seconds - setup:.1f}s)"
    print(
        f"RESULT {args.mode} [{layout}] codec={args.codec} batch={args.batch_size} "
        f"{rows} rows in {seconds:.1f}s = {rows / seconds:.0f} rows/s{detail}",
        flush=True,
    )
    print(json.dumps(result), flush=True)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)

    make = sub.add_parser("make-catalog", help="write a synthetic Legacy-Survey-shaped catalog")
    make.add_argument("root", type=Path)
    make.add_argument("--partitions", type=int, default=4)
    make.add_argument("--rows", type=int, default=1000, help="objects per partition")
    make.add_argument("--row-group-size", type=int, default=128)

    r = sub.add_parser("run", help="time v1 or v2 on a catalog")
    r.add_argument("source", help="HATS catalog: path, hf:// URL or <org>/<name>")
    r.add_argument("mode", choices=["v1", "v2"])
    r.add_argument("--codec", choices=sorted(CODECS), default="real")
    r.add_argument("--device", help="torch device (default: GPU if any, else CPU)")
    r.add_argument("--batch-size", type=int, default=64)
    r.add_argument("--partitions", type=int, help="only the first N partitions")
    r.add_argument("--workers", type=int, default=0, help="v2: Dask workers (0: local threads)")
    r.add_argument("--threads", type=int, default=1, help="v2: threads per Dask worker")
    r.add_argument("--output", default="benchmark_output", help="scratch output directory")
    args = parser.parse_args(argv)

    if args.command == "make-catalog":
        make_catalog(args.root, args.partitions, args.rows, args.row_group_size)
        print(f"wrote {args.root}")
    else:
        run(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
