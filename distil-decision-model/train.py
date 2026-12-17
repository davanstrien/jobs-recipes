# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "torch",
#   "transformers>=5.0",
#   "accelerate",
#   "pyarrow",
#   "numpy",
#   "scikit-learn",
#   "huggingface_hub>=1.0",
#   "flashdeberta==0.0.9",
# ]
# [tool.hf-jobs]
# flavor = "a10g-small"
# python = "3.12"
# timeout = "45m"
# secrets = ["HF_TOKEN"]
# ///
"""Train a small classifier on teacher probabilities and evaluate it on gold and held-out rows.

    hf jobs uv run --flavor a10g-small --timeout 45m --secrets HF_TOKEN -v hf://buckets/<you>/<bucket>:/mnt/b \
        distil-decision-model/train.py -- --data /mnt/b/labels/teacher.parquet --out /mnt/b/student --target soft

--data: Parquet with id column (default paper_id), set ("train" or "gold"), text column(s) (default title + abstract,
or --text-col), p_<label> (teacher probabilities) and optionally gold (also on train rows when available).
--target soft | hard (teacher) | gold (the gold column of train rows).
Holds out up to --heldout train rows (safely capped at 20% of train rows on small samples).
"""
import argparse
import hashlib
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

DEFAULT_BASE = "ibm-granite/granite-embedding-small-english-r2"
TESTED_BASE_REVISION = "2ab6fa8ea2d674564defd37171ae19079b864b33"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def resolve_base_revision(repo_id: str, revision: str | None) -> str:
    if revision is None and repo_id == DEFAULT_BASE:
        return TESTED_BASE_REVISION
    from huggingface_hub import HfApi  # noqa: E402

    return HfApi().model_info(repo_id, revision=revision).sha


def push_private_model(api, repo_id: str, folder_path: Path) -> None:
    def require_private(must_exist: bool) -> None:
        try:
            info = api.model_info(repo_id)
        except Exception as exc:
            if not must_exist and getattr(getattr(exc, "response", None), "status_code", None) == 404:
                return
            raise SystemExit(
                f"Refusing to upload: cannot verify visibility of model repo '{repo_id}': {exc}"
            ) from exc
        if getattr(info, "private", None) is not True:
            raise SystemExit(
                f"Refusing to upload to model repo '{repo_id}' with non-private or unknown visibility. "
                "Use a new or private repo ID."
            )

    require_private(must_exist=False)
    api.create_repo(repo_id, exist_ok=True, private=True)
    require_private(must_exist=True)
    api.upload_folder(
        folder_path=str(folder_path),
        repo_id=repo_id,
        commit_message="Upload distilled student model",
    )


def atomic_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp")
    shutil.copyfile(src, tmp)
    os.replace(tmp, dst)


def build_model_card(repo_id: str, metrics: dict) -> str:
    labels = metrics["labels"]
    lines = [
        "---",
        f"base_model: {metrics['base']}",
        "tags:",
        "- jobs-recipes",
        "- hf_jobs",
        "- text-classification",
        "- distillation",
        "---",
        "",
        f"# {repo_id.split('/')[-1]}",
        "",
        f"Fine-tuned from `{metrics['base']}` using `{metrics['target']}` targets ({metrics['train_rows']:,} training rows, "
        f"{metrics['epochs']} epochs, seed {metrics['seed']}).",
        "",
        "## Metrics",
        "",
        "| Metric | Value |",
        "|---|---|",
    ]
    if "gold_acc" in metrics:
        lines.append(f"| Gold accuracy ({metrics.get('gold_rows', '?')} rows) | {metrics['gold_acc']:.4f} |")
        lines.append(f"| Gold macro F1 | {metrics['gold_macro_f1']:.4f} |")
        lines.append(f"| Gold ECE | {metrics['gold_ece']:.4f} |")
        lines.append(f"| Teacher gold accuracy | {metrics['teacher_gold_acc']:.4f} |")
    if "heldout_teacher_agreement" in metrics:
        lines.append(f"| Held-out teacher agreement ({metrics.get('heldout_rows', '?')} rows) | {metrics['heldout_teacher_agreement']:.4f} |")
    if "heldout_gold_acc" in metrics:
        lines.append(f"| Held-out gold accuracy | {metrics['heldout_gold_acc']:.4f} |")
    lines += ["", "## Labels", "", ", ".join(f"`{k}`" for k in labels)]
    if "gold_recall" in metrics:
        counts = metrics.get("gold_counts", {})
        lines += ["", "### Per-class gold recall", "", "| Label | Recall | Gold count |", "|---|---|---|"]
        for k, v in metrics["gold_recall"].items():
            lines.append(f"| `{k}` | {v:.3f} | {counts.get(k, '?')} |")
    lines += [
        "",
        "## Caveats",
        "",
        "- Single seed run on one gold set. Check per-class gold counts before drawing conclusions on rare labels.",
        "- Distilled probabilities reflect the teacher model and prompt criteria.",
    ]
    return "\n".join(lines) + "\n"


ap = argparse.ArgumentParser()
ap.add_argument("--data", type=Path, required=True)
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--base", default=DEFAULT_BASE)
ap.add_argument("--base-revision", default=None, help="student base revision (default: pinned tested commit for the default base, else current head resolved to a commit)")
ap.add_argument("--target", choices=["soft", "hard", "gold"], default="soft")
ap.add_argument("--text-col", default=None, help="single text column (default: title + abstract)")
ap.add_argument("--id-col", default="paper_id", help="row identifier column (default: paper_id)")
ap.add_argument("--epochs", type=float, default=3)
ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--bs", type=int, default=64)
ap.add_argument("--max-len", type=int, default=512)
ap.add_argument("--heldout", type=int, default=2000)
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--flash", action="store_true", help="use FlashDeBERTa (DeBERTa-v2 models only)")
ap.add_argument("--push-to-hub", default=None, help="optional Hub repo ID to push model + metrics + card (private by default)")
a = ap.parse_args()

torch.manual_seed(a.seed)
dev = "cuda" if torch.cuda.is_available() else "cpu"
base_revision = resolve_base_revision(a.base, a.base_revision)

shutil.copyfile(a.data, "/tmp/data.parquet")
data_sha256 = sha256_file(Path("/tmp/data.parquet"))
rows = pq.read_table("/tmp/data.parquet").to_pylist()
assert rows, f"empty data file: {a.data}"
assert a.id_col in rows[0], f"--id-col '{a.id_col}' not found in {list(rows[0])}"
if a.text_col:
    assert a.text_col in rows[0], f"--text-col '{a.text_col}' not found in {list(rows[0])}"
else:
    assert "title" in rows[0] and "abstract" in rows[0], (
        f"expected 'title' and 'abstract' columns (or pass --text-col); got {list(rows[0])}"
    )

LABELS = [c[2:] for c in rows[0] if c.startswith("p_")]
assert LABELS, f"no p_<label> columns found in {a.data}"
L2I = {k: i for i, k in enumerate(LABELS)}

gold_rows = [r for r in rows if r.get("set") == "gold"]
train_all = [r for r in rows if r.get("set") == "train"]
assert train_all, "no rows with set == 'train'"
assert not ({r[a.id_col] for r in gold_rows} & {r[a.id_col] for r in train_all}), "gold id in train rows"
for r in gold_rows:
    assert r.get("gold") in L2I, f"gold label {r.get('gold')!r} not in {LABELS}"

has_gold_train = "gold" in rows[0] and all(r.get("gold") in L2I for r in train_all)
if a.target == "gold":
    assert has_gold_train, "--target gold needs a valid gold label on every train row"

rng = np.random.default_rng(a.seed)
order = rng.permutation(len(train_all))
n_held = min(a.heldout, max(1, len(train_all) // 5)) if (a.heldout > 0 and len(train_all) >= 2) else 0
if n_held < a.heldout:
    print(f"capped --heldout from {a.heldout} to {n_held} (train_all={len(train_all)})", flush=True)
held = [train_all[i] for i in order[:n_held]]
train = [train_all[i] for i in order[n_held:]]
if a.limit:
    train = train[: a.limit]
assert len(train) > 0, f"no training rows left (train_all={len(train_all)}, heldout={n_held})"
print(f"labels {LABELS}\ntrain {len(train)}  held-out {len(held)}  gold {len(gold_rows)}  target {a.target}  device {dev}", flush=True)

tok = AutoTokenizer.from_pretrained(a.base, revision=base_revision)
if a.flash:
    from flashdeberta import FlashDebertaV2ForSequenceClassification as ModelCls
else:
    ModelCls = AutoModelForSequenceClassification
model = ModelCls.from_pretrained(
    a.base,
    revision=base_revision,
    num_labels=len(LABELS),
    id2label=dict(enumerate(LABELS)),
    label2id=L2I,
    dtype=torch.float32,
).to(dev)
amp = dict(device_type="cuda", dtype=torch.bfloat16) if dev == "cuda" else dict(device_type="cpu", enabled=False)


def fmt(r):
    if a.text_col:
        return str(r[a.text_col] or "")
    return f"{r['title'] or ''}\n\n{r['abstract'] or ''}"


def teacher(r):
    p = np.array([r[f"p_{k}"] for k in LABELS], dtype=np.float32)
    return p / p.sum()


def target(r):
    if a.target == "gold":
        return np.eye(len(LABELS), dtype=np.float32)[L2I[r["gold"]]]
    p = teacher(r)
    return np.eye(len(LABELS), dtype=np.float32)[p.argmax()] if a.target == "hard" else p


def collate(batch):
    enc = tok([fmt(r) for r in batch], truncation=True, max_length=a.max_len, padding=True, return_tensors="pt")
    enc["target"] = torch.tensor(np.array([target(r) for r in batch]))
    return enc


@torch.inference_mode()
def predict(rs, bs=128):
    model.eval()
    out = []
    for i in range(0, len(rs), bs):
        enc = tok([fmt(r) for r in rs[i:i + bs]], truncation=True, max_length=a.max_len, padding=True, return_tensors="pt").to(dev)
        with torch.autocast(**amp):
            out.append(model(**enc).logits.float().softmax(-1).cpu())
    model.train()
    return torch.cat(out).numpy()


def ece(probs, y, bins=15):
    conf, pred = probs.max(1), probs.argmax(1)
    e = 0.0
    for lo in np.linspace(0, 1, bins + 1)[:-1]:
        m = (conf > lo) & (conf <= lo + 1 / bins)
        if m.any():
            e += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(e)


def evaluate():
    res = {}
    if gold_rows:
        pg = predict(gold_rows)
        y = np.array([L2I[r["gold"]] for r in gold_rows])
        present = sorted(set(y))
        res.update({
            "gold_acc": float((pg.argmax(1) == y).mean()),
            "gold_macro_f1": float(f1_score(y, pg.argmax(1), labels=present, average="macro")),
            "gold_ece": ece(pg, y),
            "gold_recall": {LABELS[i]: float((pg.argmax(1)[y == i] == i).mean()) for i in present},
            "gold_counts": {LABELS[i]: int((y == i).sum()) for i in present},
            "gold_rows": len(gold_rows),
        })
        tg = np.array([teacher(r) for r in gold_rows])
        res["teacher_gold_acc"] = float((tg.argmax(1) == y).mean())
    if held:
        ph = predict(held)
        th = np.array([teacher(r) for r in held])
        res["heldout_teacher_agreement"] = float((ph.argmax(1) == th.argmax(1)).mean())
        res["heldout_rows"] = len(held)
        if has_gold_train:
            yh = np.array([L2I[r["gold"]] for r in held])
            res["heldout_gold_acc"] = float((ph.argmax(1) == yh).mean())
            res["teacher_heldout_gold_acc"] = float((th.argmax(1) == yh).mean())
    return res


dl = DataLoader(train, batch_size=a.bs, shuffle=True, collate_fn=collate, num_workers=0)
steps = max(1, int(len(dl) * a.epochs))
opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
sched = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
model.train()
step, t0 = 0, time.time()
for ep in range(int(np.ceil(a.epochs))):
    for batch in dl:
        if step >= steps:
            break
        tgt = batch.pop("target").to(dev)
        batch = {k: v.to(dev) for k, v in batch.items()}
        with torch.autocast(**amp):
            logits = model(**batch).logits
        loss = -(tgt * F.log_softmax(logits.float(), -1)).sum(-1).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        if step % 100 == 0 or step == 1:
            assert torch.isfinite(loss), loss
            print(f"step {step}/{steps} loss {loss.item():.4f} {(time.time() - t0) / step:.3f}s/step", flush=True)
    print(f"epoch {ep + 1} done; eval: {json.dumps(evaluate())}", flush=True)

metrics = evaluate()
metrics.update({
    "data": str(a.data),
    "data_sha256": data_sha256,
    "base": a.base,
    "base_revision": base_revision,
    "target": a.target,
    "flash": a.flash,
    "labels": LABELS,
    "epochs": a.epochs,
    "lr": a.lr,
    "bs": a.bs,
    "train_rows": len(train),
    "seed": a.seed,
    "train_seconds": round(time.time() - t0),
    "flavor": os.environ.get("HF_JOB_FLAVOR"),
    "job": os.environ.get("HF_JOB_ID"),
})

local_model = Path("/tmp/model")
if local_model.exists():
    shutil.rmtree(local_model)
local_model.mkdir(parents=True)
model.save_pretrained(local_model)
tok.save_pretrained(local_model)
(local_model / "metrics.json").write_text(json.dumps(metrics, indent=1))

a.out.mkdir(parents=True, exist_ok=True)
for f in local_model.iterdir():
    if f.is_file():
        atomic_copy(f, a.out / f.name)

if a.push_to_hub:
    from huggingface_hub import HfApi  # noqa: E402

    (local_model / "README.md").write_text(build_model_card(a.push_to_hub, metrics))
    api = HfApi()
    push_private_model(api, a.push_to_hub, local_model)
    metrics["hub_repo"] = a.push_to_hub
    print(f"pushed private model to https://huggingface.co/{a.push_to_hub}", flush=True)

print("DONE", json.dumps(metrics), flush=True)
