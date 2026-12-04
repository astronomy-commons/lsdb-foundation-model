"""Check that the LSDB-native path (v2, ``add_tokens``) reproduces a v1 output catalog.

Given the source catalog and a directory written by ``aion-hats tokenize`` (v1), this
script tokenizes the same objects with :func:`aion_hats.lsdb_tokenize.add_tokens`, writes
them with LSDB's own writer (the library itself never writes), re-opens both catalogs
and compares them:

* token columns must be bit-identical per object (joined on ``_healpix_29`` and the id
  column): same null rows, same integer type and the same token values in the same
  order. v1 stores image tokens as a nested list of 576, v2 by default as a 24x24
  tensor; the tensor is compared in row-major order, which is the order AION uses;
* every other column present in both must be equal (NaN == NaN);
* both catalogs must have the same HEALPix partitions.

The modalities, token dtype and drop-source settings are read from v1's
``aion_hats.json``. Only the v1 objects are tokenized: the source is opened with a
``_healpix_29`` filter, so a ``--max-rows`` v1 demo is compared row for row.

Example (100 objects of Legacy Survey north, on a GPU node)::

    uv run aion-hats tokenize UniverseTBD/mmu_ssl_legacysurvey_north v1_100 \\
        --modality image --max-rows 100
    uv run python scripts/compare_with_v1.py UniverseTBD/mmu_ssl_legacysurvey_north v1_100 \\
        --v2-output v2_100

Exit status: 0 if everything matches, 1 on any mismatch.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from aion_hats.catalog import _normalize_source
from aion_hats.lsdb_tokenize import add_tokens
from aion_hats.modalities import ModalitySpec, get_modality


def load_v1_settings(v1_output: Path) -> tuple[list[ModalitySpec], str]:
    """The specs and token dtype a v1 run used, from its ``aion_hats.json``."""
    prov = json.loads((v1_output / "aion_hats.json").read_text())
    specs = [
        ModalitySpec(
            get_modality(m["modality"]),
            m["column"],
            token_column=m["token_column"],
            drop_source=m["drop_source"],
        )
        for m in prov["modalities"]
    ]
    return specs, prov.get("token_dtype", "int64")


def to_table(df, id_column: str) -> pa.Table:
    """A computed catalog as Arrow (struct-of-lists layout), sorted by object."""
    df = df.reset_index().sort_values(["_healpix_29", id_column], kind="stable")
    return pa.Table.from_pandas(df.to_pandas(list_struct=False), preserve_index=False)


def columns_equal(a: pa.ChunkedArray, b: pa.ChunkedArray) -> bool:
    a, b = a.combine_chunks(), b.combine_chunks()
    if a.type != b.type:
        return False
    if pa.types.is_floating(a.type):
        x, y = a.to_numpy(zero_copy_only=False), b.to_numpy(zero_copy_only=False)
        return bool(np.array_equal(x, y, equal_nan=True))
    return a.equals(b)


def flat_tokens(column: pa.ChunkedArray) -> tuple[np.ndarray, pa.DataType, np.ndarray]:
    """(null mask, integer type, row-major values of the non-null rows) of a token column.

    The same for the v1 nested layout (``struct<token: list<int>>``), a
    ``fixed_shape_tensor`` and a single-token integer column.
    """
    column = column.combine_chunks()
    present = column.filter(column.is_valid())
    if isinstance(column.type, pa.FixedShapeTensorType):
        values = pc.list_flatten(present.storage)
    elif pa.types.is_struct(column.type):
        values = pc.list_flatten(present.field(0))
    else:
        values = present
    nulls = np.asarray(column.is_null().to_numpy(zero_copy_only=False))
    return nulls, values.type, values.to_numpy(zero_copy_only=False)


def tokens_equal(a: pa.ChunkedArray, b: pa.ChunkedArray) -> bool:
    (null_a, type_a, val_a), (null_b, type_b, val_b) = flat_tokens(a), flat_tokens(b)
    return (
        type_a == type_b
        and np.array_equal(null_a, null_b)
        and val_a.shape == val_b.shape
        and np.array_equal(val_a, val_b)
    )


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("source", help="Source HATS catalog (path, hf:// URL or <org>/<name>)")
    p.add_argument("v1_output", type=Path, help="Directory written by 'aion-hats tokenize'")
    p.add_argument("--v2-output", type=Path, help="Where to write v2 (default: a temp dir)")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--device", help="torch device (default: this process's GPU, else CPU)")
    p.add_argument("--id-column", default="object_id")
    p.add_argument(
        "--token-storage",
        choices=["auto", "nested", "tensor"],
        default="auto",
        help="v2 layout of multi-token columns (default: images as 24x24 tensors)",
    )
    p.add_argument("--overwrite", action="store_true", help="Overwrite --v2-output")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    import lsdb

    specs, token_dtype = load_v1_settings(args.v1_output)
    v1 = lsdb.open_catalog(args.v1_output)
    pixels = v1.get_healpix_pixels()
    v1_df = v1.compute()
    keep = sorted({int(i) for i in v1_df.index})
    print(f"v1: {len(v1_df)} rows in {len(pixels)} partitions; specs: {', '.join(map(str, specs))}")

    # Only read what is needed: v1's columns plus the source columns, only v1's objects.
    token_cols = {s.output_column for s in specs}
    columns = [c for c in v1.columns if c not in token_cols]
    columns += [s.column for s in specs if s.column not in columns]
    source = lsdb.open_catalog(
        _normalize_source(args.source),
        columns=columns,
        filters=[("_healpix_29", "in", keep)],
    )
    source = source.partitions[pixels]
    v2 = add_tokens(
        source,
        specs,
        batch_size=args.batch_size,
        token_dtype=token_dtype,
        token_storage=args.token_storage,
        drop_source=None,  # each spec's own setting, as recorded by v1
        device=args.device,
    )

    out = args.v2_output or Path(tempfile.mkdtemp(prefix="aion_hats_v2_")) / "v2"
    start = time.time()
    v2.write_catalog(out, as_collection=False, overwrite=args.overwrite, progress_bar=False)
    print(f"v2: written to {out} in {time.time() - start:.1f}s")
    v2_back = lsdb.open_catalog(out)

    problems: list[str] = []
    if v2_back.get_healpix_pixels() != pixels:
        problems.append(f"partitions differ: v1 {pixels} vs v2 {v2_back.get_healpix_pixels()}")
    a, b = to_table(v1_df, args.id_column), to_table(v2_back.compute(), args.id_column)
    keys_a = list(zip(a.column("_healpix_29").to_pylist(), a.column(args.id_column).to_pylist()))
    keys_b = list(zip(b.column("_healpix_29").to_pylist(), b.column(args.id_column).to_pylist()))
    if keys_a != keys_b:
        missing, extra = set(keys_a) - set(keys_b), set(keys_b) - set(keys_a)
        problems.append(f"objects differ: {len(missing)} only in v1, {len(extra)} only in v2")
    else:
        only = set(a.column_names) ^ set(b.column_names)
        if only:
            problems.append(f"columns in only one catalog: {sorted(only)}")
        for name in a.column_names:
            if name not in b.column_names:
                continue
            if name in token_cols:
                if not tokens_equal(a.column(name), b.column(name)):
                    problems.append(f"token {name!r} differs")
                else:
                    nulls = a.column(name).null_count
                    print(
                        f"  {name}: identical tokens, {a.num_rows - nulls} tokenized, "
                        f"{nulls} null (v2 type: {b.column(name).type})"
                    )
            elif not columns_equal(a.column(name), b.column(name)):
                problems.append(f"column {name!r} differs ({a.column(name).type})")

    print(f"compared {a.num_rows} objects, {len(a.column_names)} columns, {len(pixels)} partitions")
    if problems:
        print("MISMATCH:\n  " + "\n  ".join(problems))
        return 1
    print("OK: v2 matches v1")
    return 0


if __name__ == "__main__":
    sys.exit(main())
