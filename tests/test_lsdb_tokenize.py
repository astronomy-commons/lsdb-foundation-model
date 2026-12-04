"""Tests of the experimental LSDB-native path (``aion_hats.lsdb_tokenize``)."""

import json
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
    v2 = tokenized(lsdb_catalog, drop_source=None, batch_size=5)  # v1's per-spec default

    assert v2.get_healpix_pixels() == v1.get_healpix_pixels()
    assert list(v2.columns) == list(v1.columns)
    assert v2.dtypes.to_dict() == v1.dtypes.to_dict()
    a, b = as_arrow(v1.compute()), as_arrow(v2.compute())
    assert a.num_rows == TOTAL_ROWS
    assert_tables_equal(a, b)


def test_missing_inputs_become_null(lsdb_catalog):
    df = tokenized(lsdb_catalog).compute()
    # make_rows: row 1 has no image, row 0 has a NaN flux_g, in each of the 3 partitions
    assert df["tok_image"].isna().sum() == len(PARTITIONS)
    assert df["tok_flux_g"].isna().sum() == len(PARTITIONS)
    assert not df["tok_spectrum_desi"].isna().any()
    assert (df["tok_image"].isna() == df["image"].isna()).all()
    assert df["tok_image.token"].shape[0] == (TOTAL_ROWS - 3) * LegacySurveyImage.num_tokens


@pytest.mark.parametrize("storage", ["nested", "tensor"])
@pytest.mark.parametrize("drop_source", [False, True])
def test_meta_matches_computed(lsdb_catalog, storage, drop_source):
    cat = tokenized(lsdb_catalog, token_storage=storage, drop_source=drop_source)
    df = cat.compute()
    assert list(df.columns) == list(cat.meta.columns)
    assert df.dtypes.to_dict() == cat.meta.dtypes.to_dict()
    assert df.index.name == cat.meta.index.name and df.index.dtype == cat.meta.index.dtype
    assert cat.hc_structure.schema.names[: len(df.columns)] == list(df.columns)
    if storage == "tensor":
        assert isinstance(cat.dtypes["tok_image"].pyarrow_dtype, pa.FixedShapeTensorType)
        assert cat.dtypes["tok_image"].pyarrow_dtype.shape == [24, 24]
        assert cat.dtypes["tok_spectrum_desi"].pyarrow_dtype.shape == [273]
        assert str(cat.dtypes["tok_flux_g"]) == "int64[pyarrow]"


def test_tensor_storage_has_same_tokens(lsdb_catalog):
    nested = as_arrow(tokenized(lsdb_catalog).compute())
    tensor = as_arrow(tokenized(lsdb_catalog, token_storage="tensor").compute())
    for name in ("tok_image", "tok_spectrum_desi"):
        n, t = nested.column(name).combine_chunks(), tensor.column(name).combine_chunks()
        assert n.is_null().equals(t.is_null())
        valid = n.is_valid()
        flat_n = n.filter(valid).field(0).flatten().to_numpy()
        flat_t = t.filter(valid).storage.flatten().to_numpy()
        np.testing.assert_array_equal(flat_n, flat_t)


def test_batch_size_does_not_change_tokens(lsdb_catalog):
    results = [as_arrow(tokenized(lsdb_catalog, batch_size=b).compute()) for b in (1, 3, 1000)]
    for other in results[1:]:
        assert_tables_equal(other, results[0])


def test_token_dtype(lsdb_catalog):
    cat = tokenized(lsdb_catalog, token_dtype="int16")
    assert str(cat.dtypes["tok_image"]) == "nested<token: [int16]>"
    assert str(cat.dtypes["tok_flux_g"]) == "int16[pyarrow]"
    assert cat.compute()["tok_image.token"].dtype == pd.ArrowDtype(pa.int16())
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


@pytest.mark.xfail(
    strict=True,
    reason="pyarrow writes null fixed-size-list rows to parquet but cannot read them back",
)
def test_tensor_round_trip_with_nulls(lsdb_catalog, tmp_path):
    cat = tokenized(lsdb_catalog, ["image"], token_storage="tensor", drop_source=True)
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
