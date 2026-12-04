"""Generate notebooks/lsdb_add_tokens.ipynb, the usage notebook of the LSDB-native path.

uv run python scripts/build_lsdb_notebook.py
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/lsdb_add_tokens.ipynb

The notebook reads ~5 arcmin of the real catalog from the Hugging Face Hub and runs the
real AION image codec (CPU is fine), so executing it needs network access.
"""

from __future__ import annotations

from pathlib import Path

import nbformat

DATASET_ID = "UniverseTBD/mmu_ssl_legacysurvey_north"
NOTEBOOK = Path(__file__).parents[1] / "notebooks" / "lsdb_add_tokens.ipynb"

md = nbformat.v4.new_markdown_cell
code = nbformat.v4.new_code_cell

cells = [
    md(
        "# Tokenizing an LSDB catalog with `add_tokens`\n\n"
        "`aion_hats.lsdb_tokenize.add_tokens` adds [AION-1](https://github.com/PolymathicAI/AION)\n"
        "token columns to an [LSDB](https://lsdb.io) catalog. It is a *lazy* catalog-to-catalog\n"
        "operation: it builds on `Catalog.map_partitions`, reads nothing and writes nothing. You\n"
        "decide what happens to the result: compute a slice, write it, cross-match it, or feed it\n"
        "to a loader.\n\n"
        "This notebook tokenizes the galaxies within 5 arcminutes of one position in\n"
        f"[`{DATASET_ID}`](https://huggingface.co/datasets/{DATASET_ID}) (Legacy Surveys DR9\n"
        "north from the Multimodal Universe). It runs on CPU; the first run downloads the image\n"
        "codec weights from the Hugging Face Hub.\n\n"
        "> **Experimental.** This is the evaluation of a possible successor to the\n"
        "> `aion-hats tokenize` pipeline. See the README for what it does not replace yet.\n\n"
        "Requirements: `aion-hats` with `lsdb>=0.12` (`uv sync --extra dev` in this repository)."
    ),
    code(
        "import tempfile\n"
        "import warnings\n"
        "from pathlib import Path\n\n"
        "import lsdb\n"
        "import matplotlib.pyplot as plt\n"
        "import numpy as np\n\n"
        "from aion_hats.lsdb_tokenize import add_tokens, provenance_from_properties\n\n"
        "# torch warns when it wraps read-only Arrow memory; aion-hats copies before writing to it\n"
        'warnings.filterwarnings("ignore", message="The given NumPy array is not writable")'
    ),
    md(
        "## 1. Open the catalog lazily\n\n"
        "Select the columns you need and the region of the sky *when opening*, so LSDB only\n"
        "reads that. Nothing is downloaded yet apart from the catalog metadata."
    ),
    code(
        "catalog = lsdb.open_catalog(\n"
        f'    "hf://datasets/{DATASET_ID}",\n'
        '    columns=["image", "object_id", "ra", "dec"],\n'
        "    search_filter=lsdb.ConeSearch(ra=150.0, dec=40.0, radius_arcsec=300.0),\n"
        ")\n"
        "catalog"
    ),
    md(
        "## 2. Add token columns\n\n"
        '`add_tokens` takes the columns to tokenize: a column name (`"image"`), an AION\n'
        'modality (`"LegacySurveyImage"`) or an explicit pair (`"z_spec=Z"`). Without it, every\n'
        "column AION has a codec for is detected from the schema.\n\n"
        "It returns a new lazy catalog with one more column, `tok_image`. The codecs are loaded\n"
        "right away (with a Dask cluster: on every worker), so a download or weights problem shows\n"
        "up here, before any data is read. `batch_size` is the number of rows per codec call.\n\n"
        "Apply `add_tokens` *before* any cross-match, so that objects duplicated by a\n"
        "one-to-many match are not encoded twice."
    ),
    code('tokenized = add_tokens(catalog, ["image"], batch_size=32)\ntokenized.dtypes'),
    md(
        "Image tokens are a `24x24` tensor column. Spectra (not in this catalog) would be a\n"
        "nested column, `nested<token: [int64]>`, as in v1. Where the codec, the weights and the\n"
        "settings came from is recorded in the catalog properties, and written to\n"
        "`hats.properties` along with the catalog:"
    ),
    code('provenance_from_properties(tokenized)["tok_image"]'),
    md(
        "## 3. Compute\n\n"
        "`compute()` reads the partitions of the cone, encodes the images and returns a\n"
        "`NestedFrame`. All input columns are still there (`drop_source=True` would drop\n"
        "`image`); objects without an image get a null token."
    ),
    code(
        "df = tokenized.compute()\n"
        "print(f\"{len(df)} objects, {df['tok_image'].isna().sum()} without tokens\")\n"
        'df[["object_id", "ra", "dec", "tok_image"]].head()'
    ),
    md(
        "Each row of `tok_image` is a NumPy array of token IDs (codes of a 4,375-entry codebook).\n"
        "AION's image codec center-crops the cutout to 96x96 pixels and encodes it as a 24x24\n"
        "grid, so each token describes a 4x4-pixel patch. `reshape(-1)` gives the flat sequence of\n"
        "576 tokens that the AION model consumes (the same order as v1's token list)."
    ),
    code(
        'tokens = df["tok_image"].dropna().iloc[0]\n'
        'print(tokens.shape, tokens.dtype, "top-left corner:")\n'
        "print(tokens[:4, :6])\n"
        'print("as a sequence:", tokens.reshape(-1)[:8], "...")'
    ),
    md(
        "The figure shows the 96x96 crop the codec sees for a few objects (z, r, g as red, green,\n"
        "blue), with the 24x24 token grid on top. One patch per object is outlined and labeled with\n"
        "its token ID. The IDs are codes, not intensities, so they are not drawn as colors."
    ),
    code(
        "def crop_rgb(image, size=96):\n"
        '    """Center crop of an MMU image as an asinh-stretched RGB array (z, r, g)."""\n'
        '    bands = list(image["band"])\n'
        '    flux = np.stack([np.stack(f) for f in image["flux"]])\n'
        "    start = (flux.shape[-1] - size) // 2\n"
        "    flux = flux[:, start : start + size, start : start + size]\n"
        '    rgb = np.stack([flux[bands.index(b)] for b in ("des-z", "des-r", "des-g")], axis=-1)\n'
        "    rgb = np.nan_to_num(rgb) / np.nanpercentile(rgb, 99.5)\n"
        "    rgb = np.arcsinh(3 * np.clip(rgb, 0, None)) / np.arcsinh(3)\n"
        "    return np.clip(rgb, 0, 1)\n\n\n"
        'examples = df[df["tok_image"].notna()].head(3)\n'
        "fig, axes = plt.subplots(1, len(examples), figsize=(4 * len(examples), 4.4))\n"
        "for ax, (_, row) in zip(np.atleast_1d(axes), examples.iterrows(), strict=True):\n"
        '    ax.imshow(crop_rgb(row["image"]), origin="lower")\n'
        "    for edge in np.arange(0, 97, 4) - 0.5:\n"
        '        ax.axhline(edge, color="white", lw=0.5, alpha=0.3)\n'
        '        ax.axvline(edge, color="white", lw=0.5, alpha=0.3)\n'
        "    i, j = 12, 12  # the patch at the center of the crop\n"
        '    ax.add_patch(plt.Rectangle((4 * j - 0.5, 4 * i - 0.5), 4, 4, fill=False, ec="white", lw=2))\n'
        "    ax.annotate(\n"
        "        f\"token {row['tok_image'][i, j]}\",\n"
        "        (4 * j + 4, 4 * i + 4),\n"
        "        xytext=(10, 22),\n"
        '        textcoords="offset points",\n'
        '        color="white",\n'
        '        arrowprops={"arrowstyle": "-", "color": "white"},\n'
        "    )\n"
        "    ax.set_title(f\"object {row['object_id']}\", fontsize=10)\n"
        "    ax.set_xticks([])\n"
        "    ax.set_yticks([])\n"
        'fig.suptitle("96x96 crop seen by the codec, with its 24x24 token grid")\n'
        "fig.tight_layout()"
    ),
    md(
        "## 4. Other layouts and dtypes\n\n"
        '`token_storage="nested"` stores image tokens exactly like v1 (a nested column of 576\n'
        'tokens), `token_storage="tensor"` makes spectra tensors too. `token_dtype` can be\n'
        "`int16` (enough for every AION codebook used here, and a quarter of the default size);\n"
        "a token that does not fit raises an error instead of wrapping around. These calls are\n"
        "lazy, so nothing is recomputed:"
    ),
    code(
        'for storage in ("auto", "nested"):\n'
        '    lazy = add_tokens(catalog, ["image"], token_storage=storage, token_dtype="int16")\n'
        "    print(f\"{storage:>6}: {lazy.dtypes['tok_image']}\")"
    ),
    md(
        "## 5. Write it\n\n"
        "The library never writes; LSDB's writer does. Every `compute()` or write re-runs the\n"
        "graph (read + encode), so for anything bigger than a slice, write once and open the\n"
        "written catalog afterwards. Here the image column is dropped before writing.\n\n"
        "A write that is interrupted can be continued with `write_catalog(..., resume=True)`."
    ),
    code(
        'output = Path(tempfile.mkdtemp()) / "ls_north_tokens"\n'
        'add_tokens(catalog, ["image"], drop_source=True).write_catalog(output, as_collection=False)\n\n'
        "written = lsdb.open_catalog(output)\n"
        "back = written.compute()\n"
        "print(written.dtypes)\n"
        "same = all(\n"
        "    np.array_equal(a, b)\n"
        '    for a, b in zip(back["tok_image"].dropna(), df.loc[back.index, "tok_image"].dropna())\n'
        ")\n"
        'print("tokens identical after the round trip:", same)\n'
        'props = (output / "hats.properties").read_text().splitlines()\n'
        'print([line[:90] for line in props if line.startswith("aion_hats_tokens")])'
    ),
    md(
        "## 6. At scale\n\n"
        "With a Dask cluster, `add_tokens` registers a worker plugin that loads the codecs once\n"
        "per worker, on that worker's GPU. Run one single-threaded worker per GPU, then use the\n"
        "same code on the whole catalog:\n\n"
        "```python\n"
        "from dask.distributed import Client\n\n"
        'client = Client(scheduler_file="sched.json")  # one `dask worker --nthreads 1` per GPU\n'
        f'catalog = lsdb.open_catalog("hf://datasets/{DATASET_ID}",\n'
        '                             columns=["image", "object_id", "ra", "dec"])\n'
        'add_tokens(catalog, ["image"], batch_size=256, drop_source=True).write_catalog(\n'
        '    "ls_north_tokens", as_collection=False)\n'
        "```\n\n"
        "To combine surveys, tokenize each catalog first and cross-match the results:\n\n"
        "```python\n"
        'images = add_tokens(legacy_survey, ["image"], drop_source=True)\n'
        'spectra = add_tokens(desi, ["spectrum=DESISpectrum"], drop_source=True)\n'
        "pairs = images.crossmatch(spectra, radius_arcsec=1.0)\n"
        "```\n\n"
        "The README (*LSDB-native path*) covers the Perlmutter setup, memory per worker and\n"
        "what the v1 pipeline still does that this path does not."
    ),
]

nb = nbformat.v4.new_notebook(cells=cells)
nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
nb.metadata["language_info"] = {"name": "python"}
NOTEBOOK.parent.mkdir(exist_ok=True)
nbformat.write(nb, NOTEBOOK)
print(f"wrote {NOTEBOOK}")
