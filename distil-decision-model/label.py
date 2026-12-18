# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "torch==2.14.0",
#   "torchvision==0.29.0",
#   "transformers==5.17.0",
#   "safetensors==0.8.0",
#   "pillow==12.3.0",
#   "huggingface-hub==1.31.0",
#   "flash-linear-attention==0.5.2",
#   "pyarrow",
# ]
# [tool.hf-jobs]
# flavor = "rtx-pro-6000"
# python = "3.12"
# timeout = "75m"
# secrets = ["HF_TOKEN"]
# ///
"""Label texts with the teacher (pplx-decider-v1.2, in process) and keep the full probability vector.

Resumable: writes one Parquet part per --chunk records to <dir>/<run>/parts/ and skips completed parts, then
merges the expected parts into <dir>/<run>.parquet (every input column, p_<label> per label, label, max_p).
Resume is bound to the input Parquet SHA-256 and teacher revision recorded in meta.json.

    hf jobs uv run --flavor rtx-pro-6000 --timeout 75m --secrets HF_TOKEN -v hf://buckets/<you>/<bucket>:/mnt/b \
        -v ./distil-decision-model:/recipe:ro distil-decision-model/label.py -- \
        --sample /mnt/b/input.parquet --labels /recipe/question.json --dir /mnt/b/labels --run teacher --chunk 2000 --fp8
"""
import argparse
import hashlib
import json
import math
import os
import random
import shutil
import sys
import tempfile
import time
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

DEFAULT_MODEL = "perplexity-ai/pplx-decider-v1.2"
TESTED_TEACHER_REVISION = "9ae201ab9bf1314b805c19ac4e8d58edcae41a0a"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def resolve_teacher_revision(repo_id: str, revision: str | None) -> str:
    if revision is None and repo_id == DEFAULT_MODEL:
        return TESTED_TEACHER_REVISION
    from huggingface_hub import HfApi  # noqa: E402

    return HfApi().model_info(repo_id, revision=revision).sha


def atomic_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp")
    shutil.copyfile(src, tmp)
    os.replace(tmp, dst)


def atomic_write_text(dst: Path, text: str) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, dst)


ap = argparse.ArgumentParser()
ap.add_argument("--sample", type=Path, required=True)
ap.add_argument("--labels", type=Path, required=True, help="JSON file with {instructions, criteria} at top level or --qkey")
ap.add_argument("--qkey", default="none", help="key of the question in --labels; 'none' for a top-level question")
ap.add_argument("--dir", type=Path, required=True)
ap.add_argument("--run", required=True)
ap.add_argument("--model", default=DEFAULT_MODEL)
ap.add_argument("--revision", default=None, help="teacher revision (default: pinned tested commit for the default model, else current head resolved to a commit)")
ap.add_argument("--text-col", default=None, help="single text column to classify (default: Title + Abstract)")
ap.add_argument("--limit", type=int, default=0, help="seeded random sample cap on train rows (keeps all set=='gold' rows when 'set' exists)")
ap.add_argument("--seed", type=int, default=42, help="random seed used when --limit samples rows (default: 42)")
ap.add_argument("--only-gold", action="store_true", help="label only set=='gold' rows (for teacher checks)")
ap.add_argument("--chunk", type=int, default=2000)
ap.add_argument("--fp8", action="store_true")
a = ap.parse_args()

qfile = json.loads(a.labels.read_text())
question = qfile if a.qkey in ("", "none") else qfile[a.qkey]
LABELS = list(question["criteria"])
question_sha = hashlib.sha256(json.dumps(question, sort_keys=True).encode()).hexdigest()[:16]
teacher_revision = resolve_teacher_revision(a.model, a.revision)

local_tmp_ctx = tempfile.TemporaryDirectory(prefix="distil-label-")
local_tmp = Path(local_tmp_ctx.name)
local = local_tmp / "sample.parquet"
shutil.copyfile(a.sample, local)  # one sequential read off the mount
input_sha256 = sha256_file(local)
rows = pq.read_table(local).to_pylist()
rng = random.Random(a.seed)
if a.only_gold:
    assert rows and "set" in rows[0], "--only-gold requires a 'set' column"
    rows = [r for r in rows if r.get("set") == "gold"]
    if a.limit and len(rows) > a.limit:
        idxs = sorted(rng.sample(range(len(rows)), a.limit))
        rows = [rows[i] for i in idxs]
elif a.limit:
    if rows and "set" in rows[0]:
        all_train = [r for r in rows if r.get("set") != "gold"]
        if len(all_train) > a.limit:
            idxs = sorted(rng.sample(range(len(all_train)), a.limit))
            train_rows = [all_train[i] for i in idxs]
        else:
            train_rows = all_train
        gold_rows = [r for r in rows if r.get("set") == "gold"]
        rows = train_rows + gold_rows
    elif len(rows) > a.limit:
        idxs = sorted(rng.sample(range(len(rows)), a.limit))
        rows = [rows[i] for i in idxs]
assert rows, f"empty sample: {a.sample}"
reserved_collisions = [c for c in rows[0] if c in ("label", "max_p") or c.startswith("p_")]
if reserved_collisions:
    raise SystemExit(
        f"Refusing to label {a.sample}: input contains reserved column(s) {reserved_collisions} "
        "('label', 'max_p', or 'p_*' would collide with teacher probability outputs). Rename or drop them first."
    )
if a.text_col:
    assert a.text_col in rows[0], f"--text-col '{a.text_col}' not found in {list(rows[0])}"
else:
    assert "title" in rows[0] and "abstract" in rows[0], (
        f"expected 'title' and 'abstract' columns (or pass --text-col); got {list(rows[0])}"
    )

run_dir = a.dir / a.run
parts = run_dir / "parts"
parts.mkdir(parents=True, exist_ok=True)

meta = {
    "model": a.model,
    "model_revision": teacher_revision,
    "fp8": a.fp8,
    "chunk": a.chunk,
    "limit": a.limit,
    "seed": a.seed if a.limit else None,
    "only_gold": a.only_gold,
    "n_rows": len(rows),
    "input_sha256": input_sha256,
    "labels": LABELS,
    "question_sha256": question_sha,
    "text_col": a.text_col,
}
meta_path = run_dir / "meta.json"
existing_parts = list(parts.iterdir())
if meta_path.exists():
    prev = json.loads(meta_path.read_text())
    if "input_sha256" not in prev:
        raise SystemExit(
            f"Refusing to resume unverified legacy run {run_dir}: meta.json has no input_sha256. "
            "Use a new --run name or delete the old run directory."
        )
    mismatches = {k: (prev.get(k), meta[k]) for k in meta if prev.get(k) != meta[k]}
    if mismatches:
        raise SystemExit(
            f"Refusing to resume {run_dir} with mismatched settings: {mismatches}. "
            "Use a new --run name or delete the old run directory."
        )
    print(f"resuming {run_dir} (meta verified)", flush=True)
else:
    if existing_parts:
        raise SystemExit(
            f"Refusing to resume {run_dir}: found {len(existing_parts)} part file(s) without meta.json. "
            "Use a new --run name or delete the old run directory."
        )
    atomic_write_text(meta_path, json.dumps(meta, indent=1))

print(f"{len(rows)} records, {len(LABELS)} labels, flavor={os.environ.get('HF_JOB_FLAVOR')}, fp8={a.fp8}", flush=True)

n_parts = math.ceil(len(rows) / a.chunk)
expected_parts = [parts / f"part-{i:05d}.parquet" for i in range(n_parts)]
missing_parts = [i for i, p in enumerate(expected_parts) if not p.exists()]

load_s = 0.0
done = 0
run_s = 0.0

if missing_parts:
    from huggingface_hub import snapshot_download  # noqa: E402

    t0 = time.time()
    path = Path(snapshot_download(a.model, revision=teacher_revision))
    sys.path.insert(0, str(path / "source" / "src"))
    from pplx_decider import Decider, FastOptions  # noqa: E402

    decider = Decider.from_pretrained(path, device="cuda", fast=FastOptions(fp8=a.fp8) if a.fp8 else True)
    decider.warmup()
    load_s = time.time() - t0
    print(f"loaded + warmed up in {load_s:.0f}s", flush=True)

    def req(r):
        state = str(r[a.text_col]) if a.text_col else f"Title: {r['title'] or ''}\n\nAbstract: {r['abstract'] or ''}"
        return {
            "state": state,
            "questions": {"q": {"type": "choice", "instructions": question["instructions"], "criteria": question["criteria"]}},
        }

    for part_idx, out in enumerate(expected_parts):
        if out.exists():
            print(f"skip {out.name}", flush=True)
            continue
        start = part_idx * a.chunk
        chunk = rows[start:start + a.chunk]
        t = time.time()
        resp = decider.decide([req(r) for r in chunk])
        dt = time.time() - t
        run_s += dt
        done += len(chunk)
        cols = {k: [r[k] for r in chunk] for k in chunk[0]}  # pass every input column through
        probs = [s["answers"]["q"]["probabilities"] for s in resp]
        for p in probs:
            assert set(p) == set(LABELS) and abs(sum(p.values()) - 1) < 1e-2, p
        for k in LABELS:
            cols[f"p_{k}"] = [float(p[k]) for p in probs]  # label names may contain dots (cs.CV): kept as is
        cols["label"] = [max(p, key=p.get) for p in probs]
        cols["max_p"] = [max(p.values()) for p in probs]
        local_part = local_tmp / "part.parquet"
        part_tbl = pa.table(cols)
        part_meta = dict(part_tbl.schema.metadata or {})
        part_meta[b"distil_labels"] = json.dumps(LABELS).encode("utf-8")
        pq.write_table(part_tbl.replace_schema_metadata(part_meta), local_part)
        atomic_copy(local_part, out)
        print(f"{out.name}: {len(chunk)} in {dt:.1f}s = {len(chunk) / dt:.2f} rec/s; total {done} new", flush=True)
else:
    print(f"all {n_parts} parts already exist; merging", flush=True)

merged = pa.concat_tables([pq.read_table(f) for f in expected_parts], promote_options="permissive")
assert merged.num_rows == len(rows), f"merged rows {merged.num_rows} != expected {len(rows)}"
merged_meta = dict(merged.schema.metadata or {})
merged_meta[b"distil_labels"] = json.dumps(LABELS).encode("utf-8")
merged = merged.replace_schema_metadata(merged_meta)
local_merged = local_tmp / "merged.parquet"
pq.write_table(merged, local_merged)
atomic_copy(local_merged, a.dir / f"{a.run}.parquet")
local_tmp_ctx.cleanup()

gold_acc = None
gold_n = 0
if "set" in merged.column_names and "gold" in merged.column_names:
    m_rows = merged.to_pylist()
    g_rows = [r for r in m_rows if r.get("set") == "gold" and r.get("gold") is not None]
    gold_n = len(g_rows)
    if gold_n:
        gold_acc = round(sum(r["label"] == r["gold"] for r in g_rows) / gold_n, 4)

rec = {
    "model": a.model,
    "model_revision": teacher_revision,
    "fp8": a.fp8,
    "flavor": os.environ.get("HF_JOB_FLAVOR"),
    "job": os.environ.get("HF_JOB_ID"),
    "load_seconds": round(load_s),
    "new_records": done,
    "run_seconds": round(run_s, 1),
    "records_per_s": round(done / run_s, 2) if run_s else None,
    "total_rows": merged.num_rows,
    "gold_rows": gold_n,
    "teacher_gold_acc": gold_acc,
}
atomic_write_text(run_dir / f"run-{os.environ.get('HF_JOB_ID', 'local')}.json", json.dumps(rec, indent=1))
print("DONE", json.dumps(rec), flush=True)
