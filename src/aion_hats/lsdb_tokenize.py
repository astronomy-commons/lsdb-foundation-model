"""Experimental LSDB-native tokenization: a lazy catalog -> catalog operation.

:func:`add_tokens` appends AION token columns to an ``lsdb.Catalog`` with
``Catalog.map_partitions``. Nothing is computed or written: the result is a new lazy
catalog that can be written with ``Catalog.write_catalog``, computed for a slice,
cross-matched or handed to a data loader. This is the "v2" path being evaluated against
the v1 pipeline (:func:`aion_hats.tokenize_catalog`); see the README for what it does
not (yet) replace.

Two rules for using it well:

* Apply :func:`add_tokens` to each survey's catalog **before** any cross-match. A
  one-to-many match duplicates objects, and every duplicate would be encoded again.
  ``Catalog.map_partitions`` also applies the function to the catalog's margin, so margin
  rows are encoded whenever the margin is used (e.g. as the right side of a cross-match).
* Select columns **before** :func:`add_tokens` (``lsdb.open_catalog(..., columns=[...])``
  or ``catalog[[...]]``), so that LSDB reads only what is needed.

Codecs are loaded once per Dask worker (process-wide for the local threaded scheduler),
on the GPU assigned to that worker. Run one worker per GPU, each with its own process.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
import math
import os
import sys
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import torch

from . import __version__
from .distributed import LOCAL_RANK_VARS, env_int
from .modalities import ModalitySpec, resolve_modalities
from .tokenizer import AionTokenizer, CodecManagerLike

if TYPE_CHECKING:
    import lsdb
    import nested_pandas as npd

try:  # distributed ships with lsdb's dask; keep the module importable without it
    from distributed import WorkerPlugin
except ImportError:  # pragma: no cover
    WorkerPlugin = object  # type: ignore[assignment,misc]

log = logging.getLogger(__name__)

TOKEN_STORAGES = ("auto", "nested", "tensor")
TOKEN_DTYPES = ("int16", "int32", "int64")
#: Key of the per-column provenance stored in Arrow field metadata.
PROVENANCE_KEY = b"aion_hats"
#: ``hats.properties`` key holding the provenance of every token column (JSON).
PROVENANCE_PROPERTY = "aion_hats_tokens"

CodecFactory = Callable[[torch.device], CodecManagerLike]


# --------------------------------------------------------------------------------------
# Token column layout
# --------------------------------------------------------------------------------------


def token_shape(spec: ModalitySpec) -> tuple[int, ...]:
    """Shape of one object's tokens: ``(24, 24)`` for a 576-token image, ``(n,)`` otherwise."""
    n = spec.num_tokens
    side = math.isqrt(n)
    if spec.kind == "image" and side * side == n:
        return (side, side)
    return (n,)


def column_storage(spec: ModalitySpec, storage: str) -> str:
    """Layout of one token column: ``"scalar"``, ``"nested"`` or ``"tensor"``.

    ``storage="auto"`` makes image tokens tensors (they are a 2-D grid) and keeps the v1
    nested layout for other multi-token modalities (spectra).
    """
    if spec.num_tokens == 1:
        return "scalar"
    if storage == "auto":
        return "tensor" if spec.kind == "image" else "nested"
    return storage


def token_arrow_type(spec: ModalitySpec, token_dtype: np.dtype, storage: str) -> pa.DataType:
    """Arrow type of the token column of ``spec``.

    Single-token modalities are always a plain integer column. Multi-token ones are the
    v1 nested ``struct<token: list<int>>`` or an Arrow ``fixed_shape_tensor``, chosen by
    :func:`column_storage`. Image tensors are ``24x24``: AION flattens its 24x24 latent
    grid row-major (``aion/codecs/image.py``), so the reshape restores the grid.
    """
    if column_storage(spec, storage) == "tensor":
        return pa.fixed_shape_tensor(pa.from_numpy_dtype(token_dtype), list(token_shape(spec)))
    return spec.arrow_type(token_dtype)


def _compact_nested(array: pa.StructArray) -> pa.StructArray:
    """Rebuild a ``struct<token: list>`` column so that null rows own no list values.

    ``tokens_to_arrow`` casts a fixed-size list to a list, which leaves every null row
    backed by ``num_tokens`` hidden values. Parquet normalises that away (so v1 output is
    fine), but nested-pandas reads the raw buffers in memory and its flat view
    (``df["tok_image.token"]``) would then fail.
    """
    valid = np.asarray(array.is_valid().to_numpy(zero_copy_only=False), dtype=bool)
    if valid.all():
        return array
    field = array.type.field(0)
    lists = array.field(0).filter(pa.array(valid))
    lengths = np.zeros(len(array), dtype=np.int64)
    lengths[valid] = np.asarray(pc.list_value_length(lists).to_numpy(), dtype=np.int64)
    offsets = pa.array(np.concatenate([[0], np.cumsum(lengths)]).astype(np.int32))
    mask = pa.array(~valid)
    values = pc.list_flatten(lists)
    compact = pa.ListArray.from_arrays(offsets, values, type=field.type, mask=mask)
    return pa.StructArray.from_arrays([compact], fields=[field], mask=mask)


def _to_storage(array: pa.Array, arrow_type: pa.DataType) -> pa.Array:
    """Convert a v1-layout token column (nested struct or int) to ``arrow_type``."""
    if array.type == arrow_type:
        return _compact_nested(array) if pa.types.is_struct(arrow_type) else array
    if isinstance(arrow_type, pa.FixedShapeTensorType):
        lists = array.field(0)  # struct<token: list<int>> -> list<int>
        size = math.prod(arrow_type.shape)
        values = lists.flatten()  # nulls (masked rows) contribute no values
        filled = np.zeros((len(array), size), dtype=arrow_type.value_type.to_pandas_dtype())
        valid = np.asarray(array.is_valid().to_numpy(zero_copy_only=False), dtype=bool)
        filled[valid] = np.asarray(values.to_numpy(zero_copy_only=False)).reshape(-1, size)
        storage = pa.FixedSizeListArray.from_arrays(
            pa.array(filled.ravel(), type=arrow_type.value_type), size, mask=pa.array(~valid)
        )
        return pa.ExtensionArray.from_storage(arrow_type, storage)
    raise TypeError(f"Cannot convert {array.type} to {arrow_type}")


def _to_pandas_array(array: pa.Array):
    """Wrap an Arrow token column in the pandas extension array LSDB uses for it."""
    if pa.types.is_struct(array.type):
        from nested_pandas.series.ext_array import NestedExtensionArray

        return NestedExtensionArray(array)
    if isinstance(array.type, pa.FixedShapeTensorType):
        from nested_pandas.tensors.ext_array import TensorExtensionArray

        return TensorExtensionArray(array)
    return pd.arrays.ArrowExtensionArray(array)


# --------------------------------------------------------------------------------------
# Configuration shipped to the workers
# --------------------------------------------------------------------------------------


def default_codec_factory(device: torch.device) -> CodecManagerLike:
    """The real ``aion.codecs.CodecManager`` on ``device``."""
    from aion.codecs import CodecManager

    return CodecManager(device=device)


@dataclass(frozen=True)
class TokenizeConfig:
    """Everything a worker needs to tokenize a partition (picklable, cheap to hash).

    Args:
        specs: the columns to tokenize.
        token_dtype: NumPy dtype name of the tokens (``int16``, ``int32`` or ``int64``).
        token_storage: ``"auto"``, ``"nested"`` (v1 layout) or ``"tensor"``.
        batch_size: rows per codec call inside a partition.
        device: explicit torch device, or ``None`` for the worker's own GPU.
        codec_factory: builds the codec manager on a device (a test double in tests).
        cpu_threads: CPU threads for pyarrow and torch in each worker, or ``None`` for
            automatic (see :func:`worker_cpu_threads`).
        workers_per_host: number of Dask workers on each host (filled in by
            :func:`add_tokens` from the client; used to share a host's cores).
    """

    specs: tuple[ModalitySpec, ...]
    token_dtype: str = "int64"
    token_storage: str = "auto"
    batch_size: int = 64
    device: str | None = None
    codec_factory: CodecFactory = default_codec_factory
    cpu_threads: int | None = None
    workers_per_host: tuple[tuple[str, int], ...] = ()

    def __dask_tokenize__(self):
        # Modality classes and the factory are not deterministically hashable by dask.
        return (
            type(self).__name__,
            tuple(json.dumps(s.to_dict(), sort_keys=True) for s in self.specs),
            self.token_dtype,
            self.token_storage,
            self.batch_size,
            self.device,
            f"{self.codec_factory.__module__}.{self.codec_factory.__qualname__}",
            self.cpu_threads,
            self.workers_per_host,
        )

    def output_types(self) -> dict[str, pa.DataType]:
        dtype = np.dtype(self.token_dtype)
        return {s.output_column: token_arrow_type(s, dtype, self.token_storage) for s in self.specs}


# --------------------------------------------------------------------------------------
# Per-worker codec holder
# --------------------------------------------------------------------------------------


def _current_worker():
    try:
        from distributed import get_worker

        return get_worker()
    except (ImportError, ValueError):
        return None


def worker_device(device: str | torch.device | None = None) -> torch.device:
    """The torch device this process (Dask worker) should encode on.

    In order: an explicit ``device``; CPU without CUDA; ``cuda:0`` when the worker was
    started by dask-cuda or ``CUDA_VISIBLE_DEVICES`` exposes a single GPU (dask-cuda puts
    the worker's own GPU first); otherwise the local rank (``SLURM_LOCALID``,
    ``LOCAL_RANK``, ...) or the integer Dask worker name, modulo the number of GPUs.
    """
    if device is not None:
        return torch.device(device)
    if not torch.cuda.is_available():
        return torch.device("cpu")
    visible = [d for d in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if d.strip()]
    if len(visible) == 1 or "dask_cuda" in sys.modules:
        return torch.device("cuda:0")
    index = env_int(LOCAL_RANK_VARS, -1)
    if index < 0:
        worker = _current_worker()
        name = getattr(worker, "name", None)
        index = name if isinstance(name, int) else int(name) if str(name).isdigit() else 0
    return torch.device(f"cuda:{index % torch.cuda.device_count()}")


class _RangeCheckedCodecs:
    """Wraps a codec manager and refuses tokens that do not fit ``token_dtype``.

    ``AionTokenizer`` writes tokens into a NumPy array of the token dtype, where an
    out-of-range value would silently wrap around (a real risk with ``int16``).
    """

    def __init__(self, manager: CodecManagerLike, token_dtype: np.dtype):
        self.manager = manager
        self.device = manager.device
        self.max_value = np.iinfo(token_dtype).max
        self.token_dtype = token_dtype

    def encode(self, *modalities):
        out = self.manager.encode(*modalities)
        for key, tokens in out.items():
            if tokens.numel() and int(tokens.max()) > self.max_value:
                raise OverflowError(
                    f"{key} has token {int(tokens.max())} > {self.max_value}; "
                    f"use a wider token_dtype than {self.token_dtype}"
                )
        return out

    def __getattr__(self, name):  # _load_codec etc.
        return getattr(self.manager, name)


class WorkerCodecs:
    """The codec manager of one worker, plus a lock serialising its GPU calls.

    Obtain it with :func:`get_worker_codecs`; there is one per (worker, factory, device).
    """

    def __init__(self, manager: CodecManagerLike, device: torch.device):
        self.manager = manager
        self.device = device
        self.encode_lock = threading.Lock()
        self._loaded: set[str] = set()
        self._load_lock = threading.Lock()

    def load(self, specs: Sequence[ModalitySpec]) -> None:
        """Load the codecs of ``specs`` now (download + move to device), once each."""
        with self._load_lock:
            todo = [s for s in specs if s.name not in self._loaded]
            if todo:
                AionTokenizer(todo, device=self.device, codec_manager=self.manager).load_codecs()
                self._loaded.update(s.name for s in todo)

    def tokenizer(self, config: TokenizeConfig) -> AionTokenizer:
        """A (cheap) tokenizer for ``config`` sharing this worker's codecs."""
        self.load(config.specs)
        dtype = np.dtype(config.token_dtype)
        manager = self.manager
        if dtype.itemsize < 8:
            manager = _RangeCheckedCodecs(manager, dtype)
        return AionTokenizer(
            list(config.specs), device=self.device, codec_manager=manager, token_dtype=dtype
        )


_WORKER_CODECS: dict[tuple, WorkerCodecs] = {}
_WORKER_CODECS_LOCK = threading.Lock()


def get_worker_codecs(
    codec_factory: CodecFactory = default_codec_factory,
    device: str | torch.device | None = None,
    worker_key: str | None = None,
) -> WorkerCodecs:
    """The codec holder of the calling worker, built on first use.

    Args:
        codec_factory: builds the codec manager for a device.
        device: explicit device; default :func:`worker_device`.
        worker_key: identity of the worker (default: the Dask worker address, or
            ``"local"`` outside a distributed worker). Several in-process workers each
            get their own holder; note that AION itself caches the codec modules
            process-wide, so one process should only ever drive one GPU.
    """
    if worker_key is None:
        worker = _current_worker()
        worker_key = worker.address if worker is not None else "local"
    resolved = worker_device(device)
    key = (worker_key, codec_factory, str(resolved))
    with _WORKER_CODECS_LOCK:
        holder = _WORKER_CODECS.get(key)
        if holder is None:
            log.info("Creating AION codec manager on %s for worker %s", resolved, worker_key)
            holder = WorkerCodecs(codec_factory(resolved), resolved)
            _WORKER_CODECS[key] = holder
        return holder


def clear_worker_codecs() -> None:
    """Forget every cached codec manager of this process (tests, notebooks)."""
    with _WORKER_CODECS_LOCK:
        _WORKER_CODECS.clear()


class AionCodecPlugin(WorkerPlugin):
    """Dask ``WorkerPlugin`` that loads the codecs on every worker when it starts.

    ``client.register_plugin(AionCodecPlugin(config))`` raises on the client if any
    worker fails to download or load the weights, before any data has been read.
    :func:`add_tokens` registers it automatically when a distributed client is active.
    """

    def __init__(self, config: TokenizeConfig):
        self.config = config
        self.name = "aion-hats-codecs-" + "-".join(s.name for s in config.specs)

    def setup(self, worker):
        # pyarrow's pool is process-wide: set it before the first partition is read.
        # torch's is per thread and is set by tokenize_frame on the task's own thread.
        _apply_cpu_threads(worker_cpu_threads(self.config, worker))
        holder = get_worker_codecs(
            self.config.codec_factory, self.config.device, worker_key=worker.address
        )
        holder.load(self.config.specs)


# --------------------------------------------------------------------------------------
# The partition function
# --------------------------------------------------------------------------------------


def worker_cpu_threads(config: TokenizeConfig, worker=None) -> int | None:
    """CPU threads pyarrow and torch should use in this process, or ``None``: leave as is.

    Dask starts worker processes with ``OMP_NUM_THREADS=1``, which pyarrow takes as its
    thread pool size (partition reads were 3x slower), and torch runs tasks on one
    intra-op thread (the real codec on CPU was ~5x slower). Outside a Dask worker
    nothing is changed unless ``config.cpu_threads`` is set. Inside one, the budget is
    the CPU affinity mask when it is smaller than the machine (``srun -c 32`` binds each
    task to its cores), otherwise the host's cores divided by its number of workers.
    """
    if config.cpu_threads is not None:
        return max(1, config.cpu_threads)
    worker = worker if worker is not None else _current_worker()
    if worker is None:
        return None
    total = os.cpu_count() or 1
    affinity = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else total
    if affinity < total:
        return affinity
    from distributed.comm import get_address_host

    local = dict(config.workers_per_host).get(get_address_host(worker.address), 1)
    return max(1, total // max(1, local))


def _apply_cpu_threads(n: int | None) -> None:
    """Set pyarrow's (process-wide) and torch's (per-thread) CPU thread counts."""
    if n is None:
        return
    if pa.cpu_count() != n:
        pa.set_cpu_count(n)
    if torch.get_num_threads() != n:  # per OS thread: checked on every task
        torch.set_num_threads(n)


def _source_table(df: npd.NestedFrame, columns: list[str]) -> pa.Table:
    """The source columns of a partition as Arrow, in the layout the adapters expect.

    nested-pandas holds an MMU struct-of-lists column (``struct<band: list, flux: list>``)
    as a ``nested`` column; ``to_pandas(list_struct=False)`` gives the struct-of-lists
    layout back (``pa.Table.from_pandas`` on the NestedFrame would give
    ``list<struct>``, one struct per band, which the adapters do not read).
    """
    sub = df[columns]
    if hasattr(sub, "to_pandas"):
        sub = sub.to_pandas(list_struct=False)
    return pa.Table.from_pandas(sub, preserve_index=False)


def tokenize_frame(df: npd.NestedFrame, config: TokenizeConfig) -> npd.NestedFrame:
    """Partition function for ``map_partitions``: add the token columns to ``df``.

    The source columns are converted to Arrow and encoded ``config.batch_size`` rows at
    a time, so only one batch of decoded pixels is on the GPU at once. All other columns
    are kept; source columns are dropped when their spec says so.
    """
    import nested_pandas as npd

    _apply_cpu_threads(worker_cpu_threads(config))
    columns = list(dict.fromkeys(s.column for s in config.specs))
    types = config.output_types()
    table = _source_table(df, columns)
    if table.num_rows == 0:
        tokens = {name: pa.array([], type=t) for name, t in types.items()}
    else:
        holder = get_worker_codecs(config.codec_factory, config.device)
        tokenizer = holder.tokenizer(config)
        chunks: dict[str, list[pa.Array]] = {name: [] for name in types}
        for start in range(0, table.num_rows, config.batch_size):
            # Exact batch_size rows per codec call. table.to_batches(max_chunksize=...)
            # would only split chunks, and a partition read from parquet has one chunk
            # per row group, so small row groups would give small codec calls. Combining
            # a slice copies only when it spans row groups, i.e. at most one batch.
            batch = table.slice(start, config.batch_size).combine_chunks().to_batches()[0]
            if holder.device.type == "cpu":
                # The image adapter cleans NaNs in place (torch.nan_to_num_); on CPU its
                # tensor is a zero-copy view of this partition's Arrow buffers, so it
                # would rewrite the caller's data. Copy one batch at a time to avoid it.
                batch = batch.take(pa.array(np.arange(batch.num_rows)))
            prepared = tokenizer.prepare_batch(batch)  # CPU work, host-to-device copies
            with holder.encode_lock:  # one codec call at a time on this worker's GPU
                out = tokenizer.encode_prepared(prepared)
            for name in types:
                chunks[name].append(out.column(name))
        tokens = {name: _to_storage(pa.concat_arrays(chunks[name]), types[name]) for name in types}
    dropped = [s.column for s in config.specs if s.drops_source]
    out = npd.NestedFrame(df.drop(columns=dropped)) if dropped else df.copy()
    for name, array in tokens.items():
        out[name] = _to_pandas_array(array)
    return out


# --------------------------------------------------------------------------------------
# Provenance
# --------------------------------------------------------------------------------------


def _dist_version(name: str) -> str | None:
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version(name)
    except PackageNotFoundError:
        return None


def _cached_weights(modality) -> dict[str, Any]:
    """Revision and SHA-256 of a codec's weights, if they are in the local HF cache."""
    from aion.codecs.config import HF_REPO_ID
    from huggingface_hub import try_to_load_from_cache

    info: dict[str, Any] = {"codec_repo": HF_REPO_ID}
    name = getattr(modality, "name", None)
    if not isinstance(name, str):
        return info
    filename = f"codecs/{name}/model.safetensors"
    info["codec_file"] = filename
    try:
        path = try_to_load_from_cache(HF_REPO_ID, filename)
    except Exception:  # noqa: BLE001 - provenance is best effort
        path = None
    if isinstance(path, str) and os.path.exists(path):
        parts = path.replace(os.sep, "/").split("/snapshots/")
        if len(parts) == 2:
            info["codec_revision"] = parts[1].split("/")[0]
        digest = hashlib.sha256()
        with open(path, "rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                digest.update(block)
        info["codec_sha256"] = digest.hexdigest()
    return info


def token_provenance(config: TokenizeConfig) -> dict[str, dict[str, Any]]:
    """Provenance of each token column of ``config`` (column name -> plain dict).

    Weights revision and hash are filled in only when the codec weights are in the
    local Hugging Face cache (i.e. after they were loaded once on this machine).
    """
    from aion.codecs.preprocessing.band_to_index import BAND_TO_INDEX

    from .modalities import IMAGE_MIN_SIZE, SURVEY_PREFIX

    out = {}
    dtype = np.dtype(config.token_dtype)
    for spec in config.specs:
        arrow_type = token_arrow_type(spec, dtype, config.token_storage)
        entry: dict[str, Any] = {
            "modality": spec.name,
            "source_column": spec.column,
            "aion_hats_version": __version__,
            "aion_version": _dist_version("polymathic-aion"),
            "token_dtype": str(dtype),
            "num_tokens": spec.num_tokens,
            "token_shape": list(token_shape(spec)) if spec.num_tokens > 1 else [],
            "storage": column_storage(spec, config.token_storage),
            "arrow_type": str(arrow_type),
            **_cached_weights(spec.modality),
        }
        if spec.kind == "image":
            prefix = SURVEY_PREFIX.get(spec.modality)
            entry["codec_bands"] = [b for b in BAND_TO_INDEX if prefix and b.startswith(prefix)]
            entry["cutout_size"] = IMAGE_MIN_SIZE  # AION center-crops images to 96x96
        out[spec.output_column] = entry
    return out


def token_schema(catalog: lsdb.Catalog) -> pa.Schema:
    """Arrow schema of a tokenized catalog with the provenance as field metadata.

    pandas (and therefore LSDB partitions and ``write_catalog``) cannot carry Arrow
    field metadata, so this is reconstructed from the provenance stored in the
    catalog's properties. Use it when writing the token columns with pyarrow directly.
    """
    schema = catalog.hc_structure.schema
    prov = provenance_from_properties(catalog)
    fields = []
    for field in schema:
        if field.name in prov:
            meta = {PROVENANCE_KEY: json.dumps(prov[field.name], sort_keys=True).encode()}
            field = field.with_metadata(meta)
        fields.append(field)
    return pa.schema(fields, metadata=schema.metadata)


def provenance_properties(catalog: lsdb.Catalog) -> dict[str, str]:
    """``hats.properties`` entries to pass to ``write_catalog(addl_hats_properties=...)``."""
    value = catalog.hc_structure.catalog_info.extra_dict().get(PROVENANCE_PROPERTY)
    return {} if value is None else {PROVENANCE_PROPERTY: value}


def provenance_from_properties(catalog: lsdb.Catalog) -> dict[str, dict[str, Any]]:
    """Token provenance stored in a catalog's properties (empty if absent)."""
    value = catalog.hc_structure.catalog_info.extra_dict().get(PROVENANCE_PROPERTY)
    return json.loads(value) if value else {}


# --------------------------------------------------------------------------------------
# add_tokens
# --------------------------------------------------------------------------------------


def _arrow_schema(meta: npd.NestedFrame) -> pa.Schema:
    """Arrow schema of a partition (struct-of-lists layout, no index)."""
    if hasattr(meta, "to_pandas"):
        meta = meta.to_pandas(list_struct=False)
    return pa.Schema.from_pandas(meta, preserve_index=False)


def _build_meta(meta: npd.NestedFrame, schema: pa.Schema, config: TokenizeConfig):
    """Empty NestedFrame describing the output of :func:`tokenize_frame`."""
    import nested_pandas as npd

    schema_tok = AionTokenizer(
        list(config.specs),
        device="cpu",
        codec_manager=_NO_CODECS,
        token_dtype=config.token_dtype,
    )
    out_schema = schema_tok.output_schema(schema)
    types = config.output_types()
    dropped = [s.column for s in config.specs if s.drops_source]
    out = npd.NestedFrame(meta.drop(columns=dropped)) if dropped else meta.copy()
    for field in out_schema:
        if field.name in types:
            out[field.name] = _to_pandas_array(pa.array([], type=types[field.name]))
    return out


class _NoCodecs:
    """Placeholder codec manager for schema-only tokenizers."""

    device = "cpu"

    def encode(self, *modalities):  # pragma: no cover - never called
        raise RuntimeError("schema-only tokenizer")


_NO_CODECS = _NoCodecs()


def _distributed_client():
    try:
        from distributed import default_client

        return default_client()
    except (ImportError, ValueError):
        return None


def add_tokens(
    catalog: lsdb.Catalog,
    specs: str | list[str | ModalitySpec] | None = None,
    *,
    batch_size: int = 64,
    token_dtype: str | np.dtype = "int64",
    token_storage: str = "auto",
    drop_source: bool | None = False,
    device: str | torch.device | None = None,
    codec_factory: CodecFactory = default_codec_factory,
    preload: bool = True,
    cpu_threads: int | None = None,
) -> lsdb.Catalog:
    """Lazily add AION token columns to an LSDB catalog.

    Returns a new catalog whose partitions are the input partitions plus one token
    column per spec. Nothing is computed and nothing is written: write the result with
    ``write_catalog``, ``compute()`` a slice, cross-match it, or feed it to a loader.

    Apply it to each survey's catalog *before* cross-matching (so duplicated objects are
    not encoded twice) and *after* selecting columns (so LSDB only reads what is needed).

    Args:
        catalog: the input ``lsdb.Catalog`` (an MMU HATS catalog or anything with the
            same column layout).
        specs: ``None``/``"auto"`` to detect every column AION has a codec for (from the
            catalog name and schema only; no data is read), or a list of
            :class:`ModalitySpec` / strings as in :func:`aion_hats.tokenize_catalog`.
        batch_size: rows per codec call inside a partition (bounds GPU memory).
        token_dtype: ``"int16"``, ``"int32"`` or ``"int64"`` (default, as v1).
            A token that does not fit raises instead of wrapping around.
        token_storage: ``"auto"`` (default): image tokens as ``24x24`` tensor columns
            (nested-pandas ``TensorDtype``, Arrow ``fixed_shape_tensor``), spectra as
            ``nested<token: [int]>`` like v1. ``"nested"``: every multi-token column as
            in v1. ``"tensor"``: every multi-token column as a tensor (spectra
            ``(273,)``). Single-token scalars are plain integers either way.
        drop_source: ``True`` drops every tokenized source column, ``False`` (default)
            keeps every column, ``None`` follows each spec like v1 (images and spectra
            dropped, scalars kept next to their token).
        device: force a torch device on every worker (default: each worker's own GPU,
            see :func:`worker_device`).
        codec_factory: builds the codec manager on a device (tests pass a fake).
        cpu_threads: CPU threads for pyarrow and torch in each Dask worker. Default:
            the worker's share of its host (its CPU affinity under ``srun -c N``,
            otherwise the host's cores divided by its workers). Dask itself would leave
            pyarrow and torch on a single thread. Outside Dask, nothing is changed
            unless this is set.
        preload: load the codecs now so that download or weight errors surface before
            any data is read: on every worker through :class:`AionCodecPlugin` if a
            ``distributed`` client is active, otherwise in this process (which is where
            the local scheduler will run the partitions).

    Returns:
        A lazy ``lsdb.Catalog`` with the token columns; its properties carry the token
        provenance (see :func:`provenance_properties`).
    """
    if token_storage not in TOKEN_STORAGES:
        raise ValueError(f"token_storage must be one of {TOKEN_STORAGES}, not {token_storage!r}")
    dtype = np.dtype(token_dtype)
    if dtype.name not in TOKEN_DTYPES:
        raise ValueError(f"token_dtype must be one of {TOKEN_DTYPES}, not {dtype.name!r}")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")

    schema = _arrow_schema(catalog.meta)
    resolved = resolve_modalities(schema, specs, catalog_name=catalog.name)
    if drop_source is not None:
        resolved = [dataclasses.replace(s, drop_source=drop_source) for s in resolved]
        resolved = resolve_modalities(schema, resolved, catalog_name=catalog.name)  # clashes
    client = _distributed_client()
    workers_per_host: dict[str, int] = {}
    if client is not None:
        for info in client.scheduler_info(n_workers=-1)["workers"].values():
            workers_per_host[info["host"]] = workers_per_host.get(info["host"], 0) + 1
    config = TokenizeConfig(
        specs=tuple(resolved),
        token_dtype=dtype.name,
        token_storage=token_storage,
        batch_size=batch_size,
        device=None if device is None else str(device),
        codec_factory=codec_factory,
        cpu_threads=cpu_threads,
        workers_per_host=tuple(sorted(workers_per_host.items())),
    )
    log.info("add_tokens: %s", "; ".join(map(str, resolved)))

    if preload:
        if client is not None:
            client.register_plugin(AionCodecPlugin(config))
        else:
            get_worker_codecs(codec_factory, config.device).load(config.specs)

    meta = _build_meta(catalog.meta, schema, config)
    result = catalog.map_partitions(tokenize_frame, config, meta=meta)
    provenance = json.dumps(token_provenance(config), sort_keys=True, separators=(",", ":"))
    info = result.hc_structure.catalog_info
    result.hc_structure.catalog_info = info.copy_and_update(**{PROVENANCE_PROPERTY: provenance})
    return result
