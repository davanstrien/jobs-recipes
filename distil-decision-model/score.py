# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "torch",
#   "transformers>=5.0",
#   "duckdb>=1.1",
#   "pyarrow",
#   "numpy",
#   "huggingface_hub>=1.0",
#   "flashdeberta==0.0.9",
# ]
# [tool.hf-jobs]
# flavor = "rtx-pro-6000"
# python = "3.12"
# timeout = "60m"
# secrets = ["HF_TOKEN"]
# ///
"""Score texts with a trained student (local/bucket dir or Hub model ID) and write per-label probabilities.

    hf jobs uv run --flavor rtx-pro-6000 --timeout 30m --secrets HF_TOKEN -v hf://buckets/<you>/<bucket>:/mnt/b \
        distil-decision-model/score.py -- --model /mnt/b/student --out /mnt/b/scores/cs.parquet \
        --where "primary_category LIKE 'cs.%'"

By default reads CC0 metadata columns from secemp9/arxiv-complete at its pinned tested revision (config `metadata`).
For custom datasets, pass --input <parquet_or_hf_uri> and optionally --id-col / --text-col. Inference batches are
length-sorted; output rows keep the input query order.
"""
import argparse
import json
import os
import shutil
import tempfile
import time
from pathlib import Path

import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ARXIV_REVISION = "cee894837962fede5612cccf2a4c7cacf49b4c3a"
SRC = f"hf://datasets/secemp9/arxiv-complete@{ARXIV_REVISION}/metadata/train-00000-of-00001.parquet"


def setup_hf_secret(con: duckdb.DuckDBPyConnection) -> None:
    try:
        con.execute("CREATE SECRET hf_auth (TYPE huggingface, PROVIDER credential_chain)")
    except Exception:
        pass


def quote_ident(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def atomic_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp")
    shutil.copyfile(src, tmp)
    os.replace(tmp, dst)


def assert_no_output_collisions(meta_cols: list[str], labels: list[str]) -> None:
    reserved = {"label"} | {f"p_{name}" for name in labels}
    collisions = [c for c in meta_cols if c in reserved]
    if collisions:
        raise SystemExit(
            f"output columns {collisions} would overwrite requested metadata/ID columns; "
            "rename them or remove them from --keep-cols"
        )


ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True, help="local/bucket model directory or Hugging Face Hub repo ID")
ap.add_argument("--out", required=True)
ap.add_argument("--input", default=SRC, help="input Parquet path or hf:// URI (default: arXiv metadata)")
ap.add_argument("--where", default=None, help="DuckDB WHERE filter (default: primary_category LIKE 'cs.%%' for arXiv, TRUE for custom)")
ap.add_argument("--id-col", default="paper_id", help="row identifier column (default: paper_id)")
ap.add_argument("--text-col", default=None, help="single text column (default: title + abstract)")
ap.add_argument("--keep-cols", default=None, help="comma-separated extra metadata columns to carry into output Parquet on custom inputs")
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--bs", type=int, default=256)
ap.add_argument("--max-len", type=int, default=512)
ap.add_argument("--flash", action="store_true", help="use FlashDeBERTa (pip flashdeberta); DeBERTa-v2 models only")
a = ap.parse_args()

dev = "cuda" if torch.cuda.is_available() else "cpu"
if dev == "cpu":
    torch.set_num_threads(int(os.environ.get("CPU_CORES", "8")))

t = time.time()
con = duckdb.connect()
setup_hf_secret(con)

is_default_arxiv = a.input == SRC and a.text_col is None and a.id_col == "paper_id"
where_clause = a.where if a.where is not None else ("primary_category LIKE 'cs.%'" if is_default_arxiv else "TRUE")
lim = f"LIMIT {a.limit}" if a.limit else ""

if is_default_arxiv:
    rows = con.execute(
        f"""
        SELECT paper_id, year(CAST(first_version_date AS DATE)) AS year, primary_category, title, abstract
        FROM read_parquet(?)
        WHERE abstract IS NOT NULL AND ({where_clause}) {lim}
        """,
        [a.input],
    ).fetchall()
    meta_cols = ["paper_id", "year", "primary_category"]
    texts = [f"{r[3] or ''}\n\n{r[4] or ''}" for r in rows]
    meta_vals = {c: [r[i] for r in rows] for i, c in enumerate(meta_cols)}
else:
    schema_cols = [c[0] for c in con.execute("DESCRIBE SELECT * FROM read_parquet(?)", [a.input]).fetchall()]
    assert a.id_col in schema_cols, f"--id-col '{a.id_col}' not found in {schema_cols}"
    if a.keep_cols:
        requested = [c.strip() for c in a.keep_cols.split(",") if c.strip() and c.strip() != a.id_col]
        missing = [c for c in requested if c not in schema_cols]
        assert not missing, f"--keep-cols not found in {schema_cols}: {missing}"
        extra_meta = list(dict.fromkeys(requested))
    else:
        extra_meta = [c for c in ("year", "primary_category") if c in schema_cols and c != a.id_col]
    meta_cols = [a.id_col] + extra_meta
    if "label" in meta_cols:
        raise SystemExit(
            "--keep-cols/--id-col cannot retain a column named 'label': it would be overwritten by predictions"
        )
    if a.text_col:
        assert a.text_col in schema_cols, f"--text-col '{a.text_col}' not found in {schema_cols}"
        select_cols = [quote_ident(c) for c in meta_cols + [a.text_col]]
        not_null = f"{quote_ident(a.text_col)} IS NOT NULL"
    else:
        assert "title" in schema_cols and "abstract" in schema_cols, (
            f"expected 'title' and 'abstract' columns (or pass --text-col); got {schema_cols}"
        )
        select_cols = [quote_ident(c) for c in meta_cols + ["title", "abstract"]]
        not_null = '"abstract" IS NOT NULL'
    rows = con.execute(
        f"SELECT {', '.join(select_cols)} FROM read_parquet(?) WHERE {not_null} AND ({where_clause}) {lim}",
        [a.input],
    ).fetchall()
    meta_vals = {c: [r[i] for r in rows] for i, c in enumerate(meta_cols)}
    k = len(meta_cols)
    if a.text_col:
        texts = [str(r[k] or "") for r in rows]
    else:
        texts = [f"{r[k] or ''}\n\n{r[k + 1] or ''}" for r in rows]

assert rows, f"no rows matched filter ({where_clause}) in {a.input}"
print(f"read {len(rows):,} rows in {time.time() - t:.0f}s; device {dev}", flush=True)

with tempfile.TemporaryDirectory(prefix="distil-score-") as tmp_root_str:
    tmp_root = Path(tmp_root_str)
    model_path = Path(a.model)
    if model_path.is_dir():
        local = tmp_root / "model"
        shutil.copytree(model_path, local)
        load_ref = str(local)
    else:
        load_ref = a.model  # Hugging Face Hub model ID

    tok = AutoTokenizer.from_pretrained(load_ref)
    if a.flash:  # Knowledgator FlashDeBERTa (Triton, CUDA only)
        from flashdeberta import FlashDebertaV2ForSequenceClassification as ModelCls
    else:
        ModelCls = AutoModelForSequenceClassification
    model = ModelCls.from_pretrained(load_ref, dtype=torch.float32).to(dev).eval()
    labels = [model.config.id2label[i] for i in range(model.config.num_labels)]
    assert_no_output_collisions(meta_cols, labels)

    order = np.argsort([len(x) for x in texts])
    probs = np.zeros((len(rows), len(labels)), dtype=np.float16)
    amp = dict(device_type="cuda", dtype=torch.bfloat16) if dev == "cuda" else dict(device_type="cpu", enabled=False)
    t0 = time.time()
    with torch.inference_mode():
        for bi, i in enumerate(range(0, len(order), a.bs)):
            idx = order[i:i + a.bs]
            enc = tok([texts[j] for j in idx], truncation=True, max_length=a.max_len, padding=True, return_tensors="pt").to(dev)
            with torch.autocast(**amp):
                p = model(**enc).logits.float().softmax(-1)
            probs[idx] = p.cpu().numpy().astype(np.float16)
            if bi % 200 == 0:
                elapsed = max(time.time() - t0, 1e-6)
                print(f"{i + len(idx):,}/{len(rows):,} {(i + len(idx)) / elapsed:.0f} rec/s", flush=True)
    secs = max(time.time() - t0, 1e-6)

    cols = dict(meta_vals)
    for k, name in enumerate(labels):
        cols[f"p_{name}"] = probs[:, k]
    cols["label"] = [labels[k] for k in probs.argmax(1)]

    local_out = tmp_root / "scores.parquet"
    pq.write_table(pa.table(cols), local_out)
    out_path = Path(a.out)
    atomic_copy(local_out, out_path)

rec = {
    "model": a.model,
    "input": a.input,
    "flavor": os.environ.get("HF_JOB_FLAVOR"),
    "job": os.environ.get("HF_JOB_ID"),
    "n": len(rows),
    "seconds": round(secs, 1),
    "records_per_s": round(len(rows) / secs, 1),
    "bs": a.bs,
    "max_len": a.max_len,
    "flash": a.flash,
}
run_json = Path(str(out_path) + ".run.json")
tmp_json = run_json.with_name(run_json.name + ".tmp")
tmp_json.write_text(json.dumps(rec, indent=1))
os.replace(tmp_json, run_json)
print("DONE", json.dumps(rec), flush=True)
