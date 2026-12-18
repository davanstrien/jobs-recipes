# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "datasets>=3.1.0",
#     "huggingface-hub>=1.0",
#     "pillow",
#     "jiwer",
#     "tqdm",
# ]
# [tool.hf-jobs]
# image = "cr.hf.co/uv-scripts/tesseract:5-bookworm"
# flavor = "cpu-upgrade"
# timeout = "1h"
# secrets = ["HF_TOKEN"]
# ///
"""Fine-tune Tesseract 5 LSTM on a line-image + text dataset and evaluate against the stock base model.

    hf jobs uv run tesseract-train/train.py -- \
        --dataset Riksarkivet/swedish_fraktur --output-repo <you>/tesseract-swedish-fraktur

Runs on `cr.hf.co/uv-scripts/tesseract:5-bookworm`, which ships Tesseract 5.3.0 and the
LSTM training tools (`lstmtraining`, `lstmeval`, `combine_tessdata`, `combine_lang_model`,
`text2image`, `unicharset_extractor`, `merge_unicharsets`, `set_unicharset_properties`).
No `apt-get` and no custom image.

The script:
  1. downloads a float base model from `tessdata_best` (`--base-lang`) or uses a local
     float `.traineddata` (`--base-traineddata`); `tessdata_fast` cannot be fine-tuned;
  2. writes grayscale line PNGs, `.gt.txt` and WordStr `.box` files (`lstm.train` reads
     `.box`, not `.gt.txt`), then builds `.lstmf` records;
  3. compares the ground-truth charset with the base unicharset and picks the same-charset
     or merged-charset (`combine_lang_model`) training path;
  4. runs `lstmtraining` and `--stop_training` to finalise `<model-lang>.traineddata`;
  5. scores the stock base model and the fine-tune on held-out lines (CER/WER raw and
     whitespace-normalised), prints a JSON summary, and prints `METRIC` lines;
  6. pushes `<model-lang>.traineddata`, `metrics.json`, `missing_chars.json`,
     `eval_predictions.jsonl` and a model card to the output model repo, then downloads
     the pushed model and runs Tesseract with it to verify the uploaded artefact.

Defaults are smoke-friendly (200 train lines, 50 eval lines, 200 iterations). For a full
fine-tune on `Riksarkivet/swedish_fraktur`, see `README.md`.
"""

import argparse
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import unicodedata
import urllib.error
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import jiwer  # noqa: E402
from datasets import load_dataset  # noqa: E402
from huggingface_hub import HfApi, hf_hub_download  # noqa: E402
from PIL import Image  # noqa: E402
from tqdm import tqdm  # noqa: E402

TESSDATA_BEST = "https://github.com/tesseract-ocr/tessdata_best/raw/main"
RADICAL_STROKE = "https://github.com/tesseract-ocr/langdata_lstm/raw/main/radical-stroke.txt"

# Training tools shipped by cr.hf.co/uv-scripts/tesseract:5-bookworm. Checked up
# front so a wrong image fails in seconds, not after forty minutes of setup.
REQUIRED_TOOLS = [
    "tesseract",
    "lstmtraining",
    "combine_tessdata",
    "unicharset_extractor",
    "merge_unicharsets",
    "combine_lang_model",
]
MIN_LSTMF_RECORDS = 50

START = time.time()


def log(msg):
    """Timestamped stdout line. Jobs logs are the only view we get."""
    print(f"[{time.time() - START:8.1f}s] {msg}", flush=True)


def metric(name, value):
    """One machine-readable number per line, for scraping out of the job log."""
    print(f"METRIC {name} {value}", flush=True)


def run(cmd, **kwargs):
    """Run a command, raise on failure, return CompletedProcess with text output."""
    return subprocess.run(
        [str(c) for c in cmd],
        check=True,
        capture_output=True,
        text=True,
        **kwargs,
    )


# --------------------------------------------------------------------------
# environment setup
# --------------------------------------------------------------------------


def check_tools():
    """Verify Tesseract and the LSTM training binaries are present."""
    missing = [t for t in REQUIRED_TOOLS if shutil.which(t) is None]
    if missing:
        log(
            "FATAL: missing Tesseract tools: "
            f"{missing}. Run this script on cr.hf.co/uv-scripts/tesseract:5-bookworm "
            "(the `[tool.hf-jobs]` header sets it by default)."
        )
        sys.exit(1)

    version = subprocess.run(
        ["tesseract", "--version"], capture_output=True, text=True
    ).stdout.splitlines()[0]
    log(f"tesseract ready: {version}")
    return version


def system_tessdata_dir():
    """Find the installed tessdata directory that tesseract reads by default."""
    candidates = [
        Path("/usr/share/tesseract-ocr/5/tessdata"),
        Path("/usr/share/tesseract-ocr/4.00/tessdata"),
        Path("/usr/share/tessdata"),
    ]
    env = os.environ.get("TESSDATA_PREFIX")
    if env:
        candidates = [Path(env), Path(env) / "tessdata"] + candidates
    for c in candidates:
        if c.is_dir() and (c / "eng.traineddata").exists():
            return c
    for c in candidates:
        if c.is_dir():
            return c
    log("FATAL: could not locate a tessdata directory")
    sys.exit(1)


def download(url, dest):
    """Fetch a URL to a path with urllib (the 5-bookworm image has no curl)."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        with urllib.request.urlopen(url, timeout=180) as resp, open(dest, "wb") as out:
            shutil.copyfileobj(resp, out)
    except urllib.error.HTTPError as exc:
        dest.unlink(missing_ok=True)
        raise FileNotFoundError(f"HTTP {exc.code} for {url}") from exc
    log(f"downloaded {url} -> {dest} ({dest.stat().st_size} bytes)")
    return dest


def fetch_base_traineddata(base_lang, tessdata_dir):
    """Download a float base model from tessdata_best into the system tessdata dir.

    Script models (`Fraktur`, `Latin`, ...) live under `script/`; language models
    (`swe`, `eng`, ...) live at the repo root. Try the root first, then `script/`.
    Only tessdata_best (float) models can be fine-tuned; tessdata_fast is integer
    quantised and `lstmtraining --continue_from` cannot train on it.
    """
    dest = tessdata_dir / f"{base_lang}.traineddata"
    candidates = [
        f"{TESSDATA_BEST}/{base_lang}.traineddata",
        f"{TESSDATA_BEST}/script/{base_lang}.traineddata",
    ]
    errors = []
    for url in candidates:
        try:
            download(url, dest)
            return dest, url
        except Exception as exc:  # noqa: BLE001 - report both failed URLs at once
            errors.append(f"{url}: {exc}")
    log(
        f"FATAL: could not download base model '{base_lang}' from tessdata_best. "
        f"Tried: {'; '.join(errors)}"
    )
    sys.exit(1)


def resolve_base_model(args, tessdata_dir):
    """Return (base_lang, base_traineddata_path, source) for the stock model."""
    base_lang = args.base_lang
    if args.base_traineddata:
        src = Path(args.base_traineddata)
        if not src.is_file():
            log(f"FATAL: --base-traineddata file not found: {src}")
            sys.exit(1)
        if base_lang is None:
            base_lang = src.stem
        dest = tessdata_dir / f"{base_lang}.traineddata"
        if src.resolve() != dest.resolve():
            shutil.copy(src, dest)
        log(f"base model: {dest} (copied from {src})")
        return base_lang, dest, str(src)

    if base_lang is None:
        base_lang = "Fraktur"
    dest, url = fetch_base_traineddata(base_lang, tessdata_dir)
    return base_lang, dest, url


# --------------------------------------------------------------------------
# text normalisation and scoring
# --------------------------------------------------------------------------


def norm_raw(text):
    """Trim leading/trailing whitespace only. Internal spacing is left alone."""
    return (text or "").strip()


def norm_ws(text):
    """Trim and collapse every run of whitespace to a single space."""
    return re.sub(r"\s+", " ", (text or "")).strip()


def score(references, hypotheses):
    """CER and WER over aligned lists. Empty references are dropped (they break
    the ratio) and the drop count is returned so nothing is hidden."""
    pairs = [(r, h) for r, h in zip(references, hypotheses) if r.strip()]
    dropped = len(references) - len(pairs)
    if not pairs:
        return {"cer": None, "wer": None, "n": 0, "dropped_empty_ref": dropped}
    refs = [p[0] for p in pairs]
    hyps = [p[1] for p in pairs]
    return {
        "cer": float(jiwer.cer(refs, hyps)),
        "wer": float(jiwer.wer(refs, hyps)),
        "n": len(pairs),
        "dropped_empty_ref": dropped,
    }


# --------------------------------------------------------------------------
# data preparation
# --------------------------------------------------------------------------


def to_pil_image(value):
    """Coerce a dataset image cell to a PIL image."""
    if isinstance(value, Image.Image):
        return value
    if isinstance(value, dict):
        if value.get("bytes") is not None:
            return Image.open(io.BytesIO(value["bytes"]))
        if value.get("path"):
            return Image.open(value["path"])
    if isinstance(value, str):
        return Image.open(value)
    raise ValueError(f"Unsupported image cell type: {type(value)}")


def write_box_file(base, text, width, height):
    """Write the WordStr box file that `lstm.train` reads as ground truth.

    A .gt.txt on its own is NOT enough: tesseract's lstm.train config looks for
    <basename>.box and silently produces no .lstmf without one. This is the
    format tesstrain's generate_wordstr_box.py emits - one WordStr box spanning
    the whole line image, then an end-of-textline marker box just outside it.
    """
    lines = []
    for part in text.splitlines():
        part = part.strip()
        if part:
            lines.append(f"WordStr 0 0 {width} {height} 0 #{part}")
    lines.append(f"{width} {height} {width + 1} {height + 1} 0")
    Path(str(base) + ".box").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_line_files(rows, out_dir, prefix, image_column, text_column):
    """Write each row as <prefix>_<i>.png (grayscale), .gt.txt and .box.

    Returns (base paths, normalised ground-truth strings), in order.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    bases = []
    gts = []
    for i, row in enumerate(rows):
        base = out_dir / f"{prefix}_{i:06d}"
        image = to_pil_image(row[image_column])
        if image.mode != "L":
            image = image.convert("L")
        image.save(str(base) + ".png")
        gt = norm_raw(row[text_column])
        Path(str(base) + ".gt.txt").write_text(gt + "\n", encoding="utf-8")
        write_box_file(base, gt, image.width, image.height)
        bases.append(base)
        gts.append(gt)
    return bases, gts


def make_lstmf(base):
    """Build one .lstmf training record from a PNG + .box pair.

    Matches the tesstrain Makefile: no -l flag, --psm 13 (raw single line),
    lstm.train config. Returns (lstmf_path, None) on success or (None, stderr)
    when tesseract refuses the line, so the caller can report the real reason
    instead of a silent zero count.
    """
    env = {**os.environ, "OMP_THREAD_LIMIT": "1"}
    try:
        subprocess.run(
            ["tesseract", str(base) + ".png", str(base), "--psm", "13", "lstm.train"],
            check=True,
            capture_output=True,
            text=True,
            env=env,
        )
    except subprocess.CalledProcessError as exc:
        return None, (exc.stderr or exc.stdout or "")[-400:]
    lstmf = Path(str(base) + ".lstmf")
    if lstmf.exists() and lstmf.stat().st_size > 0:
        return lstmf, None
    return None, "tesseract exited 0 but wrote no .lstmf"


def recognise(base, lang, tessdata_dir):
    """OCR one line image and return the recognised text (stdout)."""
    env = dict(os.environ)
    env["TESSDATA_PREFIX"] = str(tessdata_dir)
    # One OMP thread per process: we fan out across images ourselves, and
    # tesseract's internal threading fights the pool otherwise.
    env["OMP_THREAD_LIMIT"] = "1"
    try:
        proc = subprocess.run(
            ["tesseract", str(base) + ".png", "-", "-l", lang, "--psm", "13"],
            check=True,
            capture_output=True,
            text=True,
            env=env,
        )
        return proc.stdout
    except subprocess.CalledProcessError as exc:
        return f"[OCR ERROR] {exc.stderr[:200]}"


def recognise_all(bases, lang, tessdata_dir, workers, label):
    """Fan recognition out over a thread pool. Order is preserved."""
    log(f"recognising {len(bases)} lines with lang={lang} ({label})")
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(
            tqdm(
                pool.map(lambda b: recognise(b, lang, tessdata_dir), bases),
                total=len(bases),
                desc=label,
            )
        )
    log(f"{label}: {len(bases)} lines in {time.time() - t0:.1f}s")
    return results


# --------------------------------------------------------------------------
# unicharset inspection
# --------------------------------------------------------------------------


def read_unicharset_chars(path):
    """Parse a .unicharset file and return the set of unichars it covers.

    Line 1 is the entry count. Every later line starts with the unichar itself.
    Tesseract escapes a few characters as \\<char>; NULL is a control entry.
    """
    chars = set()
    lines = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
    for line in lines[1:]:
        if not line.strip():
            continue
        token = line.split(" ")[0]
        if token in ("NULL", "Joined", "|Broken|0|1"):
            continue
        if token.startswith("\\") and len(token) == 2:
            token = token[1:]
        chars.add(token)
    return chars


def charset_gap(gt_texts, base_chars):
    """Compare ground-truth characters against the base model's unicharset.

    Returns (report dict, sorted list of missing characters). Spaces are ignored:
    tesseract handles word spacing outside the unicharset.
    """
    counts = Counter()
    for text in gt_texts:
        for ch in text:
            if ch.isspace():
                continue
            counts[ch] += 1
    total = sum(counts.values())
    missing = {ch: n for ch, n in counts.items() if ch not in base_chars}
    missing_total = sum(missing.values())
    report = {
        "gt_chars_total": total,
        "gt_distinct_chars": len(counts),
        "missing_distinct": len(missing),
        "missing_occurrences": missing_total,
        "missing_fraction": (missing_total / total) if total else 0.0,
        "missing_detail": [
            {
                "char": ch,
                "codepoint": f"U+{ord(ch):04X}" if len(ch) == 1 else "",
                "name": unicodedata.name(ch, "?") if len(ch) == 1 else "",
                "count": n,
            }
            for ch, n in sorted(missing.items(), key=lambda kv: -kv[1])
        ],
    }
    return report, sorted(missing)


# --------------------------------------------------------------------------
# training
# --------------------------------------------------------------------------


def extract_base_components(base_traineddata, work_dir, stem):
    """Unpack a .traineddata: returns (lstm_path, unicharset_path)."""
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    prefix = work_dir / f"{stem}."
    run(["combine_tessdata", "-u", str(base_traineddata), str(prefix)])
    unicharset = Path(str(prefix) + "lstm-unicharset")
    if not unicharset.exists():
        alt = Path(str(prefix) + "unicharset")
        unicharset = alt if alt.exists() else unicharset
    lstm_path = work_dir / f"{stem}.lstm"
    if not lstm_path.exists():
        run(["combine_tessdata", "-e", str(base_traineddata), str(lstm_path)])
    log(f"base lstm: {lstm_path} ({lstm_path.stat().st_size} bytes)")
    log(f"base unicharset: {unicharset}")
    return lstm_path, unicharset


def build_starter_traineddata(gt_texts, base_unicharset, work_dir, lang):
    """New-charset path: merge the GT charset into the base one and build a
    starter traineddata that the fine-tune can grow into."""
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    gt_file = work_dir / "all_gt.txt"
    gt_file.write_text("\n".join(gt_texts) + "\n", encoding="utf-8")

    gt_unicharset = work_dir / "gt.unicharset"
    run(
        [
            "unicharset_extractor",
            "--output_unicharset",
            str(gt_unicharset),
            "--norm_mode",
            "2",
            str(gt_file),
        ]
    )

    merged = work_dir / "merged.unicharset"
    run(["merge_unicharsets", str(base_unicharset), str(gt_unicharset), str(merged)])

    script_dir = work_dir / "script_dir"
    script_dir.mkdir(exist_ok=True)
    download(RADICAL_STROKE, script_dir / "radical-stroke.txt")

    out_dir = work_dir / "starter"
    out_dir.mkdir(exist_ok=True)
    run(
        [
            "combine_lang_model",
            "--input_unicharset",
            str(merged),
            "--script_dir",
            str(script_dir),
            "--output_dir",
            str(out_dir),
            "--lang",
            lang,
        ]
    )
    starter = out_dir / lang / f"{lang}.traineddata"
    if not starter.exists():
        log(f"FATAL: combine_lang_model produced no {starter}")
        sys.exit(1)
    log(f"starter traineddata: {starter}")
    return starter


def train(
    list_file,
    base_lstm,
    traineddata,
    old_traineddata,
    out_prefix,
    iterations,
    learning_rate,
):
    """Run lstmtraining and stream its progress to the log.

    lstmtraining prints one line per iteration group; we keep the last lines and
    the char-error trace so the report can say whether it actually converged.
    """
    cmd = [
        "lstmtraining",
        "--continue_from",
        str(base_lstm),
        "--traineddata",
        str(traineddata),
    ]
    if old_traineddata is not None:
        cmd += ["--old_traineddata", str(old_traineddata)]
    cmd += [
        "--train_listfile",
        str(list_file),
        "--model_output",
        str(out_prefix),
        "--max_iterations",
        str(iterations),
    ]
    if learning_rate is not None:
        # tesstrain uses 1e-4 when continuing from an existing model and 2e-3
        # from scratch. The from-scratch rate can wreck a pretrained net.
        cmd += ["--learning_rate", str(learning_rate)]
    log("lstmtraining: " + " ".join(cmd))

    tail = []
    errors = []
    proc = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1
    )
    for line in proc.stdout:
        line = line.rstrip()
        tail.append(line)
        if len(tail) > 40:
            tail.pop(0)
        # Tesseract 5.3 prints "BCER train="; older builds print "char train=".
        match = re.search(
            r"At iteration (\d+)\D.*?(?:BCER|char) train=([0-9.]+)%", line
        )
        if match:
            errors.append((int(match.group(1)), float(match.group(2))))
            if len(errors) % 20 == 1:
                log(line)
    proc.wait()
    if proc.returncode != 0:
        log("lstmtraining FAILED. Last output:")
        for line in tail:
            log("  " + line)
        sys.exit(1)
    log(f"lstmtraining finished, {len(errors)} progress points recorded")
    for line in tail[-8:]:
        log("  " + line)
    return errors, tail


def finalise(checkpoint, traineddata, out_model):
    """Convert the training checkpoint into a usable .traineddata."""
    run(
        [
            "lstmtraining",
            "--stop_training",
            "--continue_from",
            str(checkpoint),
            "--traineddata",
            str(traineddata),
            "--model_output",
            str(out_model),
        ]
    )
    out_model = Path(out_model)
    if not out_model.exists():
        log(f"FATAL: no finalised model at {out_model}")
        sys.exit(1)
    log(f"finalised model: {out_model} ({out_model.stat().st_size} bytes)")
    return out_model


def verify_downloaded_model(repo_id, model_lang, image_base, work_dir):
    """Download the pushed .traineddata and run Tesseract with it in a clean dir."""
    verify_dir = Path(work_dir) / "verify_tessdata"
    verify_dir.mkdir(parents=True, exist_ok=True)
    downloaded = hf_hub_download(
        repo_id=repo_id,
        filename=f"{model_lang}.traineddata",
        local_dir=verify_dir,
        token=os.environ.get("HF_TOKEN"),
    )
    tessdata_dir = Path(downloaded).parent
    # --tessdata-dir is exclusive: point it at the clean directory containing
    # only the downloaded model, so this proves the artefact itself loads.
    env = {**os.environ, "OMP_THREAD_LIMIT": "1"}
    proc = subprocess.run(
        [
            "tesseract",
            str(image_base) + ".png",
            "-",
            "-l",
            model_lang,
            "--psm",
            "13",
            "--tessdata-dir",
            str(tessdata_dir),
        ],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    )
    sample = norm_ws(proc.stdout)
    log(f"VERIFY uploaded model loads: {downloaded} ({Path(downloaded).stat().st_size} bytes)")
    log(f"VERIFY sample OCR: {sample[:120]!r}")
    return sample


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--dataset", default="Riksarkivet/swedish_fraktur")
    parser.add_argument("--split", default="train")
    parser.add_argument("--image-column", default="image")
    parser.add_argument("--text-column", default="text")
    parser.add_argument(
        "--max-train-samples",
        type=int,
        default=200,
        help="Training lines to use (default 200, smoke-friendly; 10000 for a full run).",
    )
    parser.add_argument(
        "--max-eval-samples",
        type=int,
        default=50,
        help="Held-out eval lines to use (default 50; 500 for a full run).",
    )
    parser.add_argument(
        "--max-iterations",
        type=int,
        default=200,
        help="lstmtraining iterations (default 200; 8000 for a full run).",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=0.0001,
        help="lstmtraining learning rate. 1e-4 is the tesstrain fine-tune default.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--base-lang",
        default=None,
        help="tessdata_best float pack to start from (default Fraktur). "
        "Script models (Fraktur, Latin, ...) are fetched from script/.",
    )
    parser.add_argument(
        "--base-traineddata",
        default=None,
        help="Path to a local float .traineddata to start from instead of --base-lang. "
        "tessdata_fast models are integer-quantised and cannot be fine-tuned.",
    )
    parser.add_argument(
        "--missing-threshold",
        type=float,
        default=0.01,
        help="Fraction of GT characters missing from the base unicharset above "
        "which the new-charset training path is used.",
    )
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 4)
    parser.add_argument(
        "--model-lang",
        default="ft",
        help="Filename stem of the output .traineddata (and the `-l` code for inference).",
    )
    parser.add_argument(
        "--output-repo",
        default=None,
        help="Hub model repo to push the .traineddata, metrics and card to.",
    )
    parser.add_argument(
        "--private",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Keep the output model repo private (default: true; use --no-private to publish).",
    )
    parser.add_argument("--no-push", action="store_true")
    args = parser.parse_args()

    if args.no_push is False and not args.output_repo:
        parser.error("--output-repo is required unless --no-push is set")
    if not re.fullmatch(r"[A-Za-z0-9_]+", args.model_lang):
        parser.error("--model-lang must be letters, digits or underscores")
    if args.max_eval_samples < 1 or args.max_train_samples < 1:
        parser.error("--max-eval-samples and --max-train-samples must be positive")

    log(f"args: {vars(args)}")
    tess_version = check_tools()
    tessdata = system_tessdata_dir()
    log(f"tessdata dir: {tessdata}")

    base_lang, base_td, base_source = resolve_base_model(args, tessdata)
    if base_lang == args.model_lang:
        parser.error("--model-lang must differ from the base model lang")
    log(f"base model lang={base_lang} source={base_source}")

    work = Path(tempfile.gettempdir()) / "tesseract-train"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)

    # -- dataset -----------------------------------------------------------
    log(f"loading {args.dataset} split={args.split}")
    t0 = time.time()
    dataset = load_dataset(args.dataset, split=args.split)
    log(f"loaded {len(dataset)} rows in {time.time() - t0:.1f}s")
    for column in (args.image_column, args.text_column):
        if column not in dataset.column_names:
            log(
                f"FATAL: column '{column}' not in dataset; available: {dataset.column_names}"
            )
            sys.exit(1)
    dataset = dataset.shuffle(seed=args.seed)

    n_eval = min(args.max_eval_samples, len(dataset))
    n_train = min(args.max_train_samples, len(dataset) - n_eval)
    eval_rows = [dataset[i] for i in range(n_eval)]
    train_rows = [dataset[i] for i in range(n_eval, n_eval + n_train)]
    log(f"held-out eval lines: {len(eval_rows)}, training lines: {len(train_rows)}")

    t0 = time.time()
    eval_bases, eval_gt = write_line_files(
        eval_rows, work / "eval", "eval", args.image_column, args.text_column
    )
    train_bases, train_gt = write_line_files(
        train_rows, work / "train", "train", args.image_column, args.text_column
    )
    log(f"wrote line images in {time.time() - t0:.1f}s")

    # -- charset decision --------------------------------------------------
    base_lstm, base_unicharset = extract_base_components(
        base_td, work / "base", base_lang
    )
    base_chars = read_unicharset_chars(base_unicharset)
    log(f"base unicharset covers {len(base_chars)} unichars")

    missing_report, _ = charset_gap(train_gt + eval_gt, base_chars)
    missing_report["base_model"] = base_lang
    missing_report["base_model_source"] = base_source
    missing_report["base_unicharset_size"] = len(base_chars)
    log(
        f"GT chars missing from base unicharset: "
        f"{missing_report['missing_distinct']} distinct, "
        f"{missing_report['missing_occurrences']} occurrences "
        f"({missing_report['missing_fraction'] * 100:.3f}% of GT chars)"
    )
    for item in missing_report["missing_detail"][:20]:
        log(
            f"  missing {item['codepoint']} {item['char']!r} "
            f"x{item['count']} {item['name']}"
        )
    metric("missing_char_fraction", f"{missing_report['missing_fraction']:.6f}")
    metric("missing_distinct_chars", missing_report["missing_distinct"])

    use_new_charset = missing_report["missing_fraction"] >= args.missing_threshold
    charset_path = "new-charset" if use_new_charset else "same-charset"
    missing_report["training_path"] = charset_path
    missing_report["threshold"] = args.missing_threshold
    log(
        f"training path: {charset_path} "
        f"(missing fraction {missing_report['missing_fraction']:.4%} vs threshold "
        f"{args.missing_threshold:.2%})"
    )

    # -- lstmf generation --------------------------------------------------
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        results = list(
            tqdm(pool.map(make_lstmf, train_bases), total=len(train_bases), desc="lstmf")
        )
    good = [str(p) for p, _ in results if p is not None]
    failures = [err for p, err in results if p is None]
    log(f"generated {len(good)}/{len(train_bases)} lstmf files in {time.time() - t0:.1f}s")
    for err in failures[:3]:
        log(f"  lstmf failure: {err}")
    if len(good) < MIN_LSTMF_RECORDS:
        log(f"FATAL: only {len(good)} lstmf files (need at least {MIN_LSTMF_RECORDS})")
        sys.exit(1)
    list_file = work / "train.listfile"
    list_file.write_text("\n".join(good) + "\n", encoding="utf-8")
    metric("lstmf_files", len(good))

    # -- training ----------------------------------------------------------
    out_dir = work / "out"
    out_dir.mkdir(exist_ok=True)
    if use_new_charset:
        starter = build_starter_traineddata(
            train_gt + eval_gt, base_unicharset, work / "starter_build", args.model_lang
        )
        train_traineddata = starter
        old_traineddata = base_td
    else:
        train_traineddata = base_td
        old_traineddata = None

    t0 = time.time()
    error_trace, _ = train(
        list_file,
        base_lstm,
        train_traineddata,
        old_traineddata,
        out_dir / "ft",
        args.max_iterations,
        args.learning_rate,
    )
    train_seconds = time.time() - t0
    log(f"training wall time: {train_seconds:.1f}s")
    metric("train_seconds", f"{train_seconds:.1f}")

    checkpoint = out_dir / "ft_checkpoint"
    if not checkpoint.exists():
        candidates = sorted(out_dir.glob("ft*checkpoint"))
        if not candidates:
            log(f"FATAL: no checkpoint in {out_dir}: {list(out_dir.iterdir())}")
            sys.exit(1)
        checkpoint = candidates[-1]
    model_path = finalise(checkpoint, train_traineddata, work / f"{args.model_lang}.traineddata")
    shutil.copy(model_path, tessdata / f"{args.model_lang}.traineddata")

    # -- evaluation --------------------------------------------------------
    arms = {"stock": base_lang, "finetuned": args.model_lang}
    predictions = {}
    for arm, lang in arms.items():
        predictions[arm] = recognise_all(eval_bases, lang, tessdata, args.workers, arm)

    metrics = {
        "tesseract_version": tess_version,
        "dataset": args.dataset,
        "split": args.split,
        "image_column": args.image_column,
        "text_column": args.text_column,
        "seed": args.seed,
        "train_samples_requested": args.max_train_samples,
        "train_records_used": len(good),
        "eval_samples": len(eval_bases),
        "max_iterations": args.max_iterations,
        "learning_rate": args.learning_rate,
        "base_model": base_lang,
        "base_model_source": base_source,
        "model_lang": args.model_lang,
        "charset_path": charset_path,
        "missing_char_fraction": missing_report["missing_fraction"],
        "train_seconds": round(train_seconds, 1),
        "final_train_char_error_pct": error_trace[-1][1] if error_trace else None,
        "iterations_logged": error_trace[-1][0] if error_trace else None,
        "arms": {},
    }

    for arm, preds in predictions.items():
        raw = score([norm_raw(g) for g in eval_gt], [norm_raw(p) for p in preds])
        ws = score([norm_ws(g) for g in eval_gt], [norm_ws(p) for p in preds])
        metrics["arms"][arm] = {"raw": raw, "ws_normalised": ws}
        metric(f"{arm}.cer_raw", f"{raw['cer']:.5f}" if raw["cer"] is not None else "null")
        metric(f"{arm}.wer_raw", f"{raw['wer']:.5f}" if raw["wer"] is not None else "null")
        metric(f"{arm}.cer_ws", f"{ws['cer']:.5f}" if ws["cer"] is not None else "null")
        metric(f"{arm}.wer_ws", f"{ws['wer']:.5f}" if ws["wer"] is not None else "null")

    base_cer = metrics["arms"]["stock"]["ws_normalised"]["cer"]
    ft_cer = metrics["arms"]["finetuned"]["ws_normalised"]["cer"]
    if base_cer and ft_cer is not None:
        metrics["relative_cer_reduction_ws"] = (base_cer - ft_cer) / base_cer
        metric(
            "relative_cer_reduction_ws",
            f"{metrics['relative_cer_reduction_ws']:.4f}",
        )

    metrics["total_wall_seconds"] = round(time.time() - START, 1)
    metric("total_wall_seconds", f"{metrics['total_wall_seconds']:.1f}")

    # -- artefacts ---------------------------------------------------------
    pred_path = work / "eval_predictions.jsonl"
    with pred_path.open("w", encoding="utf-8") as f:
        for i, gt in enumerate(eval_gt):
            row = {"gt": norm_raw(gt)}
            for arm in arms:
                row[f"pred_{arm}"] = norm_raw(predictions[arm][i])
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    metrics_path = work / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False))
    missing_path = work / "missing_chars.json"
    missing_path.write_text(json.dumps(missing_report, indent=2, ensure_ascii=False))

    print("\n=== SUMMARY ===", flush=True)
    print(json.dumps(metrics, indent=2, ensure_ascii=False), flush=True)

    print("\n=== EXAMPLES ===", flush=True)
    for i in range(min(10, len(eval_gt))):
        print(f"--- line {i}", flush=True)
        print(f"  GT    : {eval_gt[i]}", flush=True)
        for arm in arms:
            print(f"  {arm:9s}: {norm_ws(predictions[arm][i])}", flush=True)

    readme = build_readme(args, metrics, missing_report, base_lang)
    readme_path = work / "README.md"
    readme_path.write_text(readme, encoding="utf-8")

    if args.no_push:
        log("--no-push set, skipping upload")
        return

    api = HfApi(token=os.environ.get("HF_TOKEN"))
    api.create_repo(
        args.output_repo, repo_type="model", private=args.private, exist_ok=True
    )
    if args.private:
        info = api.model_info(args.output_repo)
        if getattr(info, "private", None) is not True:
            log(
                f"FATAL: {args.output_repo} exists and is not private; "
                "refusing to upload to a non-private repo (pass --no-private to allow)"
            )
            sys.exit(1)
    for path in [model_path, metrics_path, missing_path, pred_path, readme_path]:
        api.upload_file(
            path_or_fileobj=str(path),
            path_in_repo=path.name,
            repo_id=args.output_repo,
            repo_type="model",
        )
        log(f"uploaded {path.name}")

    verify_sample = verify_downloaded_model(
        args.output_repo, args.model_lang, eval_bases[0], work
    )
    log(
        f"DONE repo=https://huggingface.co/{args.output_repo} "
        f"verified_sample={verify_sample[:80]!r}"
    )


def build_readme(args, metrics, missing_report, base_lang):
    """Short model card with the numbers and the honest caveats."""
    rows = []
    for arm in ("stock", "finetuned"):
        data = metrics["arms"].get(arm)
        if not data:
            continue
        label = f"{base_lang} (stock)" if arm == "stock" else f"fine-tuned ({args.model_lang})"
        rows.append(
            f"| {label} | {data['raw']['cer']:.4f} | {data['raw']['wer']:.4f} | "
            f"{data['ws_normalised']['cer']:.4f} | {data['ws_normalised']['wer']:.4f} | "
            f"{data['raw']['n']} |"
        )
    table = "\n".join(rows)
    reduction = metrics.get("relative_cer_reduction_ws")
    reduction_line = (
        f"{reduction:.1%} relative CER reduction against the stock `{base_lang}` model "
        "(whitespace-normalised)."
        if reduction is not None
        else ""
    )
    return f"""---
library_name: tesseract
tags:
- ocr
- tesseract
- tesseract-training
datasets:
- {args.dataset}
---

# Tesseract 5 fine-tune: {args.dataset}

A short LSTM fine-tune of Tesseract 5 on `{args.dataset}` line images, generated by the
`tesseract-train` recipe in `davanstrien/jobs-recipes`.

{reduction_line}

## Results

Evaluated on {metrics['eval_samples']} held-out lines with `--psm 13`.

| arm | CER (raw) | WER (raw) | CER (ws-norm) | WER (ws-norm) | n |
|---|---|---|---|---|---|
{table}

## Setup

- Tesseract: `{metrics['tesseract_version']}`
- Base model: `{base_lang}.traineddata` from `{metrics['base_model_source']}` (float; `tessdata_fast` cannot be fine-tuned)
- Training lines: {metrics['train_records_used']} (shuffle seed {args.seed})
- Iterations: {args.max_iterations} at learning rate {args.learning_rate}
- Charset path: **{metrics['charset_path']}** - {missing_report['missing_occurrences']} of {missing_report['gt_chars_total']} ground-truth characters ({missing_report['missing_fraction']:.4%}) were absent from the base unicharset
- Training wall time: {metrics['train_seconds']:.0f} s on an HF Jobs CPU flavor
- Final reported char train error: {metrics['final_train_char_error_pct']}%

## Use it

Download `{args.model_lang}.traineddata` into a tessdata directory and run Tesseract with
`-l {args.model_lang}`:

```bash
hf download {args.output_repo or '<repo>'} {args.model_lang}.traineddata --local-dir tessdata
tesseract line.png - -l {args.model_lang} --tessdata-dir tessdata --psm 13
```

`--tessdata-dir` is exclusive: copy or symlink any other language packs you need (for
example the stock `{base_lang}` pack) into the same directory. The same command works
inside `cr.hf.co/uv-scripts/tesseract:5-bookworm` on an HF Jobs CPU Job.

## Files

- `{args.model_lang}.traineddata` - the fine-tuned model.
- `metrics.json` - all numbers, both normalisations.
- `missing_chars.json` - the charset comparison that chose the training path.
- `eval_predictions.jsonl` - ground truth and both arms' predictions per held-out line.

## Caveats

- One corpus, one seed, one training length. No confidence intervals.
- The eval lines come from the same collection as the training lines, so this
  measures in-domain gain only.
- Line images are pre-segmented ground truth. A page-level pipeline adds layout
  and line-detection error that this recipe does not measure.
- Check the licence of the training data and base model before making the repo public,
  and credit the data as its licence asks.
"""


if __name__ == "__main__":
    main()
