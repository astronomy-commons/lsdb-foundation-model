"""Tests of the experimental LSDB-native path (``aion_hats.lsdb_tokenize``)."""

import json
import math
from typing import ClassVar

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pytest
from aion.modalities import LegacySurveyImage
from conftest import PARTITIONS, FakeCodecManager

lsdb = pytest.importorskip("lsdb")

from aion_hats import tokenize_catalog
from aion_hats.lsdb_tokenize import (
    PROVENANCE_KEY,
    PROVENANCE_PROPERTY,
    add_tokens,
    clear_worker_codecs,
    provenance_from_properties,
    provenance_properties,
    token_schema,
)

SPECS = ["image", "flux_g", "spectrum=DESISpectrum"]
TOKEN_COLUMNS = ["tok_image", "tok_flux_g", "tok_spectrum_desi"]
TOTAL_ROWS = sum(PARTITIONS.values())

pytestmark = pytest.mark.filterwarnings("ignore::UserWarning", "ignore::FutureWarning")


@pytest.fixture(autouse=True)
def fresh_codecs():
    clear_worker_codecs()
    CountingCodecs.created.clear()
    yield
    clear_worker_codecs()


class CountingCodecs(FakeCodecManager):
    """Fake codec manager that records every construction (and the worker it ran on)."""

    created: ClassVar[list[str]] = []

    def __init__(self, device="cpu"):
        super().__init__(device)
        from aion_hats.lsdb_tokenize import _current_worker

        worker = _current_worker()
        CountingCodecs.created.append(worker.address if worker is not None else "local")


class OverflowCodecs(FakeCodecManager):
    def encode(self, *modalities):
        return {k: v + 40_000 for k, v in super().encode(*modalities).items()}


def as_arrow(df) -> pa.Table:
    """A computed partition as an Arrow table sorted by object (index kept)."""
    df = df.reset_index().sort_values(["_healpix_29", "object_id"], kind="stable")
    return pa.Table.from_pandas(df.to_pandas(list_struct=False), preserve_index=False)


def assert_tables_equal(a: pa.Table, b: pa.Table) -> None:
    """Column-wise equality, NaN == NaN (Arrow's ``equals`` treats NaN as unequal)."""
    assert a.column_names == b.column_names
    assert a.num_rows == b.num_rows
    for name in a.column_names:
        x, y = a.column(name).combine_chunks(), b.column(name).combine_chunks()
        assert x.type == y.type, name
        if pa.types.is_floating(x.type):
            np.testing.assert_array_equal(
                x.to_numpy(zero_copy_only=False), y.to_numpy(zero_copy_only=False), err_msg=name
            )
        else:
            assert x.equals(y), name


def flat_tokens(column) -> tuple[np.ndarray, np.ndarray]:
    """(null mask, row-major token values of the non-null rows) of a token column.

    Works for the v1 nested layout and for tensors, so the two can be compared.
    """
    column = column.combine_chunks() if isinstance(column, pa.ChunkedArray) else column
    valid = column.is_valid()
    present = column.filter(valid)
    if isinstance(column.type, pa.FixedShapeTensorType):
        values = pc.list_flatten(present.storage)
    elif pa.types.is_struct(column.type):
        values = pc.list_flatten(present.field(0))
    else:  # single-token scalar
        values = present
    values = values.to_numpy(zero_copy_only=False)
    return np.asarray(column.is_null().to_numpy(zero_copy_only=False)), values


def open_cat(path, **kwargs):
    return lsdb.open_catalog(path, **kwargs)


def tokenized(path, specs=SPECS, **kwargs):
    kwargs.setdefault("codec_factory", FakeCodecManager)
    return add_tokens(open_cat(path), specs, **kwargs)


# --------------------------------------------------------------------------------------


def test_add_tokens_matches_v1(lsdb_catalog, tmp_path, fake_codecs):
    v1_out = tmp_path / "v1"
    summary = tokenize_catalog(
        lsdb_catalog,
        v1_out,
        SPECS,
        codec_manager=fake_codecs,
        device="cpu",
        batch_size=4,
        progress=False,
    )
    assert summary.ok
    v1 = open_cat(v1_out)
    # with v1's layout and per-spec drop_source, v2 is v1 exactly: same schema, same bytes
    v2 = tokenized(lsdb_catalog, drop_source=None, batch_size=5, token_storage="nested")
    assert v2.get_healpix_pixels() == v1.get_healpix_pixels()
    assert list(v2.columns) == list(v1.columns)
    assert v2.dtypes.to_dict() == v1.dtypes.to_dict()
    a, b = as_arrow(v1.compute()), as_arrow(v2.compute())
    assert a.num_rows == TOTAL_ROWS
    assert_tables_equal(a, b)

    # the default layout (image tensors) holds the same tokens in the same order
    c = as_arrow(tokenized(lsdb_catalog, drop_source=None, batch_size=5).compute())
    assert str(c.schema.field("tok_image").type).startswith("extension<arrow.fixed_shape_tensor")
    for name in TOKEN_COLUMNS:
        for x, y in zip(flat_tokens(a.column(name)), flat_tokens(c.column(name)), strict=True):
            np.testing.assert_array_equal(x, y)


def test_missing_inputs_become_null(lsdb_catalog):
    df = tokenized(lsdb_catalog).compute()
    # make_rows: row 1 has no image, row 0 has a NaN flux_g, in each of the 3 partitions
    assert df["tok_image"].isna().sum() == len(PARTITIONS)
    assert df["tok_flux_g"].isna().sum() == len(PARTITIONS)
    assert not df["tok_spectrum_desi"].isna().any()
    assert (df["tok_image"].isna() == df["image"].isna()).all()
    assert all(t.shape == (24, 24) for t in df["tok_image"].dropna())
    nested = tokenized(lsdb_catalog, ["image"], token_storage="nested").compute()
    assert nested["tok_image.token"].shape[0] == (TOTAL_ROWS - 3) * LegacySurveyImage.num_tokens


@pytest.mark.parametrize("storage", ["auto", "nested", "tensor"])
@pytest.mark.parametrize("drop_source", [False, True])
def test_meta_matches_computed(lsdb_catalog, storage, drop_source):
    cat = tokenized(lsdb_catalog, token_storage=storage, drop_source=drop_source)
    df = cat.compute()
    assert list(df.columns) == list(cat.meta.columns)
    assert df.dtypes.to_dict() == cat.meta.dtypes.to_dict()
    assert df.index.name == cat.meta.index.name and df.index.dtype == cat.meta.index.dtype
    assert cat.hc_structure.schema.names[: len(df.columns)] == list(df.columns)
    expected = {
        "auto": ("tensor[int64, (24, 24)]", "nested<token: [int64]>"),
        "nested": ("nested<token: [int64]>", "nested<token: [int64]>"),
        "tensor": ("tensor[int64, (24, 24)]", "tensor[int64, (273,)]"),
    }[storage]
    assert (str(cat.dtypes["tok_image"]), str(cat.dtypes["tok_spectrum_desi"])) == expected
    assert str(cat.dtypes["tok_flux_g"]) == "int64[pyarrow]"


def test_tensor_storage_has_same_tokens(lsdb_catalog):
    nested = as_arrow(tokenized(lsdb_catalog, token_storage="nested").compute())
    tensor = as_arrow(tokenized(lsdb_catalog, token_storage="tensor").compute())
    for name in ("tok_image", "tok_spectrum_desi"):
        for x, y in zip(flat_tokens(nested[name]), flat_tokens(tensor[name]), strict=True):
            np.testing.assert_array_equal(x, y)
    # each image tensor is the v1 token list reshaped row-major to the 24x24 grid
    df_n = tokenized(lsdb_catalog, ["image"], token_storage="nested").compute()
    df_t = tokenized(lsdb_catalog, ["image"]).compute()
    for i in np.flatnonzero(~df_t["tok_image"].isna().to_numpy())[:3]:
        flat = df_n["tok_image"].iloc[i]["token"].to_numpy()
        np.testing.assert_array_equal(df_t["tok_image"].iloc[i], flat.reshape(24, 24))


def test_batch_size_does_not_change_tokens(lsdb_catalog):
    results = [as_arrow(tokenized(lsdb_catalog, batch_size=b).compute()) for b in (1, 3, 1000)]
    for other in results[1:]:
        assert_tables_equal(other, results[0])


class BatchRecordingCodecs(FakeCodecManager):
    sizes: ClassVar[list[int]] = []

    def encode(self, *modalities):
        BatchRecordingCodecs.sizes.append(len(modalities[0].flux))
        return super().encode(*modalities)


def test_batch_size_spans_row_groups(lsdb_catalog):
    # the fixture's parquet files have 4-row row groups: batches must still be batch_size
    BatchRecordingCodecs.sizes.clear()
    cat = tokenized(lsdb_catalog, ["image"], batch_size=6, codec_factory=BatchRecordingCodecs)
    cat.compute()
    sizes = BatchRecordingCodecs.sizes
    # partitions of 10, 7 and 5 rows -> 2 + 2 + 1 batches of at most 6 rows (with 4-row
    # batches there would be 3 + 2 + 2); the 3 missing images are not encoded
    assert len(sizes) == sum(math.ceil(n / 6) for n in PARTITIONS.values())
    assert max(sizes) <= 6 and sum(sizes) == TOTAL_ROWS - len(PARTITIONS)


def test_token_dtype(lsdb_catalog):
    cat = tokenized(lsdb_catalog, token_dtype="int16")
    assert str(cat.dtypes["tok_image"]) == "tensor[int16, (24, 24)]"
    assert str(cat.dtypes["tok_spectrum_desi"]) == "nested<token: [int16]>"
    assert str(cat.dtypes["tok_flux_g"]) == "int16[pyarrow]"
    df = cat.compute()
    assert df["tok_image"].dropna().iloc[0].dtype == np.int16
    assert df["tok_spectrum_desi.token"].dtype == pd.ArrowDtype(pa.int16())
    with pytest.raises(ValueError, match="token_dtype"):
        tokenized(lsdb_catalog, token_dtype="float32")
    too_big = tokenized(lsdb_catalog, ["image"], token_dtype="int16", codec_factory=OverflowCodecs)
    with pytest.raises(RuntimeError, match="wider token_dtype"):
        too_big.compute()


def test_codec_built_once_per_worker_local(lsdb_catalog):
    cat = tokenized(lsdb_catalog, codec_factory=CountingCodecs, preload=False)
    assert CountingCodecs.created == []  # lazy: nothing built yet
    cat.compute()
    assert CountingCodecs.created == ["local"]  # 3 partitions, one construction
    tokenized(lsdb_catalog, codec_factory=CountingCodecs).compute()  # preload reuses it
    assert CountingCodecs.created == ["local"]


def test_codec_built_once_per_worker_distributed(lsdb_catalog):
    distributed = pytest.importorskip("distributed")
    with (
        distributed.LocalCluster(
            n_workers=2, threads_per_worker=1, processes=False, dashboard_address=None
        ) as cluster,
        distributed.Client(cluster) as client,
    ):
        cat = tokenized(lsdb_catalog, codec_factory=CountingCodecs)
        n_workers = len(client.scheduler_info()["workers"])
        assert len(CountingCodecs.created) == n_workers  # the plugin: one per worker
        df = cat.compute()
        assert len(df) == TOTAL_ROWS
        assert len(CountingCodecs.created) == n_workers  # no per-partition builds


class ThreadRecordingCodecs(FakeCodecManager):
    threads: ClassVar[list[int]] = []

    def encode(self, *modalities):
        import torch

        ThreadRecordingCodecs.threads.append(torch.get_num_threads())
        return super().encode(*modalities)


def test_cpu_threads_in_dask_workers(lsdb_catalog):
    import os

    import torch

    distributed = pytest.importorskip("distributed")
    from aion_hats.lsdb_tokenize import TokenizeConfig, worker_cpu_threads

    assert worker_cpu_threads(TokenizeConfig(specs=())) is None  # not a worker: leave as is
    assert worker_cpu_threads(TokenizeConfig(specs=(), cpu_threads=3)) == 3
    saved = pa.cpu_count(), torch.get_num_threads()
    ThreadRecordingCodecs.threads.clear()
    try:
        with (
            distributed.LocalCluster(
                n_workers=2, threads_per_worker=1, processes=False, dashboard_address=None
            ) as cluster,
            distributed.Client(cluster),
        ):
            # Dask would leave torch on 1 thread in tasks; each worker gets half the cores
            expected = max(1, (os.cpu_count() or 1) // 2)
            if hasattr(os, "sched_getaffinity") and len(os.sched_getaffinity(0)) < (
                os.cpu_count() or 1
            ):
                expected = len(os.sched_getaffinity(0))
            tokenized(lsdb_catalog, ["image"], codec_factory=ThreadRecordingCodecs).compute()
            assert ThreadRecordingCodecs.threads
            assert set(ThreadRecordingCodecs.threads) == {expected}
    finally:
        pa.set_cpu_count(saved[0])
        torch.set_num_threads(saved[1])


def test_drop_source_removes_only_sources(lsdb_catalog):
    base = open_cat(lsdb_catalog)
    kept = tokenized(lsdb_catalog)
    dropped = tokenized(lsdb_catalog, drop_source=True)
    assert list(kept.columns) == list(base.columns) + TOKEN_COLUMNS
    sources = {"image", "spectrum"}  # flux_g is a source too but dropped with drop_source
    assert (
        list(dropped.columns)
        == [c for c in base.columns if c not in sources | {"flux_g"}] + TOKEN_COLUMNS
    )
    assert set(dropped.compute().columns) == set(dropped.columns)


def test_composes_with_column_selection(lsdb_catalog):
    full = as_arrow(tokenized(lsdb_catalog, ["image"]).compute())
    opened = add_tokens(
        open_cat(lsdb_catalog, columns=["image", "object_id", "ra", "dec"]),
        ["image"],
        codec_factory=FakeCodecManager,
    )
    selected = add_tokens(
        open_cat(lsdb_catalog)[["image", "object_id"]], ["image"], codec_factory=FakeCodecManager
    )
    for cat in (opened, selected):
        part = as_arrow(cat.compute())
        assert part.column("tok_image").equals(full.column("tok_image"))
    # selecting after tokenizing keeps the token column
    after = tokenized(lsdb_catalog, ["image"])[["tok_image", "object_id"]].compute()
    assert as_arrow(after).column("tok_image").equals(full.column("tok_image"))


def test_composes_with_crossmatch(lsdb_catalog, lsdb_desi_catalog):
    ls = add_tokens(
        open_cat(lsdb_catalog, columns=["image", "object_id", "ra", "dec"]),
        ["image"],
        codec_factory=FakeCodecManager,
        drop_source=True,
    )
    desi = add_tokens(
        open_cat(lsdb_desi_catalog), ["spectrum=DESISpectrum"], codec_factory=FakeCodecManager
    )
    matched = ls.crossmatch(desi, radius_arcsec=1.0, suffix_method="overlapping_columns")
    df = matched.compute()
    assert len(df) == TOTAL_ROWS  # same positions in both catalogs
    assert {"tok_image", "tok_spectrum_desi"} <= set(df.columns)
    ls_df, desi_df = ls.compute(), desi.compute()

    def tokens(frame, column, ids_column, ids):
        table = pa.Table.from_pandas(frame.to_pandas(list_struct=False), preserve_index=False)
        by_id = dict(zip(table.column(ids_column).to_pylist(), table.column(column).to_pylist()))
        return [by_id[i] for i in ids]

    ids_ls, ids_desi = (
        df["object_id_mmu_test_legacysurvey"].tolist(),
        df["object_id_mmu_test_desi"].tolist(),
    )
    assert tokens(df, "tok_image", "object_id_mmu_test_legacysurvey", ids_ls) == tokens(
        ls_df, "tok_image", "object_id", ids_ls
    )
    assert tokens(df, "tok_spectrum_desi", "object_id_mmu_test_desi", ids_desi) == tokens(
        desi_df, "tok_spectrum_desi", "object_id", ids_desi
    )


def test_round_trip_through_lsdb_writer(lsdb_catalog, tmp_path):
    cat = tokenized(lsdb_catalog, drop_source=True)
    out = tmp_path / "v2"
    cat.write_catalog(out, as_collection=False, progress_bar=False)
    back = open_cat(out)
    assert back.get_healpix_pixels() == cat.get_healpix_pixels()
    assert back.dtypes.to_dict() == cat.dtypes.to_dict()
    assert_tables_equal(as_arrow(back.compute()), as_arrow(cat.compute()))

    # provenance: kept in hats.properties, NOT as Arrow field metadata (pandas drops it)
    prov = provenance_from_properties(back)
    assert set(prov) == set(TOKEN_COLUMNS)
    assert prov["tok_image"]["token_shape"] == [24, 24] and prov["tok_image"]["cutout_size"] == 96
    assert prov["tok_image"]["codec_repo"] == "polymathic-ai/aion-base"
    for path in (out / "dataset" / "_common_metadata", next(out.glob("dataset/Norder=*/*/*"))):
        assert not pq.read_schema(path).field("tok_image").metadata
    assert PROVENANCE_KEY in token_schema(back).field("tok_image").metadata
    assert json.loads(provenance_properties(back)[PROVENANCE_PROPERTY]) == prov


def test_provenance_survives_catalog_operations(lsdb_catalog, lsdb_desi_catalog):
    cat = tokenized(lsdb_catalog, ["image"])
    assert set(provenance_from_properties(cat[["tok_image", "ra", "dec"]])) == {"tok_image"}
    assert set(provenance_from_properties(cat.map_partitions(lambda df: df))) == {"tok_image"}
    desi = add_tokens(
        open_cat(lsdb_desi_catalog), ["spectrum=DESISpectrum"], codec_factory=FakeCodecManager
    )
    matched = cat.crossmatch(desi, radius_arcsec=1.0, suffix_method="overlapping_columns")
    # Finding: a crossmatch keeps the LEFT catalog's properties only; the right side's
    # token provenance is lost (and with suffixed columns the keys no longer match).
    assert set(provenance_from_properties(matched)) == {"tok_image"}
    assert "tok_spectrum_desi" in matched.columns


def test_tensor_round_trip_without_nulls(lsdb_catalog, tmp_path):
    cat = tokenized(lsdb_catalog, ["spectrum=DESISpectrum"], token_storage="tensor")
    out = tmp_path / "tensor"
    cat.write_catalog(out, as_collection=False, progress_bar=False)
    back = open_cat(out)
    assert back.dtypes["tok_spectrum_desi"] == cat.dtypes["tok_spectrum_desi"]
    assert_tables_equal(as_arrow(back.compute()), as_arrow(cat.compute()))


def test_tensor_round_trip_with_nulls(lsdb_catalog, tmp_path):
    # needs pyarrow >= 26: older versions wrote null tensor rows they could not read back
    cat = tokenized(lsdb_catalog, ["image"], drop_source=True)
    assert cat.compute()["tok_image"].isna().sum() == len(PARTITIONS)
    out = tmp_path / "tensor_nulls"
    cat.write_catalog(out, as_collection=False, progress_bar=False)
    assert_tables_equal(as_arrow(open_cat(out).compute()), as_arrow(cat.compute()))


def test_auto_detection_and_lazyness(lsdb_catalog, tmp_path):
    cat = add_tokens(open_cat(lsdb_catalog), codec_factory=FakeCodecManager, preload=False)
    assert {"tok_image", "tok_flux_g", "tok_ebv"} <= set(cat.columns)
    assert "tok_spectrum_desi" not in cat.columns  # survey unknown from the name
    assert FakeCodecManager is not None and not list(tmp_path.iterdir())
    with pytest.raises(ValueError, match="token_storage"):
        add_tokens(open_cat(lsdb_catalog), ["image"], token_storage="dense")


def test_compare_with_v1_script(lsdb_catalog, tmp_path, fake_codecs, monkeypatch, capsys):
    import importlib.util
    from pathlib import Path

    path = Path(__file__).parents[1] / "scripts" / "compare_with_v1.py"
    spec = importlib.util.spec_from_file_location("compare_with_v1", path)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    monkeypatch.setattr("aion.codecs.CodecManager", lambda device: fake_codecs)

    v1_out = tmp_path / "v1"
    tokenize_catalog(
        lsdb_catalog,
        v1_out,
        ["image", "flux_g"],
        codec_manager=fake_codecs,
        device="cpu",
        max_rows=12,
        progress=False,
    )
    args = [str(lsdb_catalog), str(v1_out), "--device", "cpu"]
    assert script.main([*args, "--v2-output", str(tmp_path / "v2")]) == 0
    assert "OK: v2 matches v1" in capsys.readouterr().out

    # a corrupted v1 token is reported and fails the run
    part = next((v1_out / "dataset").glob("Norder=*/*/*.parquet"))
    table = pq.read_table(part)
    index = table.schema.get_field_index("tok_flux_g")
    table = table.set_column(index, "tok_flux_g", pc.add(table.column(index), 1))
    pq.write_table(table, part)
    assert script.main([*args, "--v2-output", str(tmp_path / "v2b")]) == 1
    assert "token 'tok_flux_g' differs" in capsys.readouterr().out


def test_benchmark_script(tmp_path, capsys):
    import importlib.util
    from pathlib import Path

    path = Path(__file__).parents[1] / "scripts" / "benchmark_v1_v2.py"
    spec = importlib.util.spec_from_file_location("benchmark_v1_v2", path)
    bench = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bench)

    root = tmp_path / "mmu_bench_legacysurvey"
    args = ["--partitions", "2", "--rows", "5", "--row-group-size", "2"]
    assert bench.main(["make-catalog", str(root), *args]) == 0
    results = []
    for mode in ("v1", "v2"):
        argv = ["run", str(root), mode, "--codec", "zero", "--device", "cpu"]
        assert bench.main([*argv, "--batch-size", "3", "--output", str(tmp_path / mode)]) == 0
        results.append(json.loads(capsys.readouterr().out.strip().splitlines()[-1]))
    assert [r["rows"] for r in results] == [10, 10]
    assert results[1]["setup_seconds"] is not None
    assert lsdb.open_catalog(tmp_path / "v2").dtypes["tok_image"] is not None
