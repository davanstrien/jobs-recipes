# Fine-tune Tesseract 5 on Hugging Face Jobs

Fine-tune Tesseract 5's LSTM line recogniser on any Hugging Face dataset of pre-segmented line images and
ground-truth text, evaluate the CER/WER gain over the stock base model, and push the `.traineddata`, metrics and a
model card to a Hub model repo — all on CPU Jobs. No GPU, no `apt-get`, no custom image.

Runs in [`cr.hf.co/uv-scripts/tesseract:5-bookworm`](https://huggingface.co/containers/uv-scripts/tesseract)
(Debian Bookworm, Tesseract 5.3.0, Python 3.12, `uv`, nine language packs). Checked on 2026-12-18: the image
ships every LSTM training binary this recipe uses (`lstmtraining`, `lstmeval`, `combine_tessdata`,
`combine_lang_model`, `text2image`, `unicharset_extractor`, `merge_unicharsets`, `set_unicharset_properties`)
under `/usr/bin`, so no separate training image is needed.

Cost: the smoke test is 50 s of `cpu-upgrade` (under $0.01; $0.03 per hour — `hf jobs hardware` has live prices).
The 2026-09 probe's full 10,000-line / 8,000-iteration run took 18 min on `cpu-upgrade` (about $0.01).

## Tested run

Smoke run on 2026-12-18, Job `6b253f4c1ba84414f28353f7` (`cpu-upgrade`, 8 s scheduling + 50 s running = 58 s,
under $0.01):

```bash
hf jobs uv run --flavor cpu-upgrade --timeout 5m --secrets HF_TOKEN \
  tesseract-train/train.py -- \
  --dataset Riksarkivet/swedish_fraktur \
  --max-train-samples 200 --max-eval-samples 50 --max-iterations 200 \
  --output-repo davanstrien/tess-train-smoke-20261218 --private
```

| dataset | train / eval lines | iterations | Tesseract | base model | charset path | stock CER (ws) | fine-tuned CER (ws) | stock WER (ws) | fine-tuned WER (ws) |
|---|---|---|---|---|---|---|---|---|---|
| `Riksarkivet/swedish_fraktur` | 200 requested / 199 usable; 50 held-out | 200 | 5.3.0 | `Fraktur` from `tessdata_best` | new-charset (1.58 % of GT chars missing) | 22.31 % | 7.12 % | 53.60 % | 29.39 % |

- 68.1 % relative CER reduction (whitespace-normalised); training wall time 22.7 s; final reported `BCER train=13.404 %`.
- One of the 200 training lines failed `.lstmf` conversion (`Bad box coordinates in boxfile string`) and was dropped;
  199 records trained.
- 10,000 lines were used in the 2026-09 probe (not re-run here): 10,000 train lines and 8,000 iterations on Tesseract
  5.3.4 cut CER from 16.2 % (stock `Fraktur+swe`) to 2.6 % on 499 held-out lines.
- The Job pushed `ft.traineddata` (7.7 MB), `metrics.json`, `missing_chars.json`, `eval_predictions.jsonl` and
  `README.md` to the private repo, then downloaded `ft.traineddata` back into a clean tessdata directory and ran
  Tesseract with it. The recognised line matched the ground truth:
  `VERIFY sample OCR: 'wäl torde böra antagas, att denna inſtruktion kommer'`. The smoke repo was deleted after
  verification.

## Before you start

- A Hugging Face account that can run Jobs, and the `hf` CLI (`pip install -U huggingface_hub`) logged in with a
  token that can write (`--secrets HF_TOKEN` passes it to the Job).
- A Hub dataset with an image column and a text column of line-level ground truth (`--dataset`, `--split`,
  `--image-column`, `--text-column`). The documented example is `Riksarkivet/swedish_fraktur`: 24,508 Swedish
  Fraktur lines, columns `image` and `text`, split `train` (card metadata says Apache-2.0 — confirm the licence and
  credit the data before publishing a model).
- A **float** base model: `--base-lang` downloads one from
  [tessdata_best](https://github.com/tesseract-ocr/tessdata_best) (default `Fraktur`; script models live under
  `script/`, language models such as `swe` at the root), or `--base-traineddata` takes a local float
  `.traineddata`. `tessdata_fast` models are integer-quantised and **cannot** be fine-tuned.
- An output model repo (`--output-repo`). It stays private unless you pass `--no-private`.

## Run it

Run from the root of this repository. The script's `[tool.hf-jobs]` header sets the container image, `cpu-upgrade`,
a 1 h timeout and the `HF_TOKEN` secret; CLI flags override them. Put `--` before the script's options.

**1. Smoke test** (about 1 min, under $0.01). Train 200 lines for 200 iterations, evaluate on 50 held-out lines,
push to a private repo and verify the pushed model loads:

```bash
hf jobs uv run --flavor cpu-upgrade --timeout 5m --secrets HF_TOKEN \
  tesseract-train/train.py -- \
  --dataset Riksarkivet/swedish_fraktur \
  --max-train-samples 200 --max-eval-samples 50 --max-iterations 200 \
  --output-repo <you>/tesseract-smoke --private
```

Check the log ends with `VERIFY uploaded model loads`, `VERIFY sample OCR: ...` and `DONE repo=...`. The smoke repo is
private and contains `<model-lang>.traineddata` (default `ft.traineddata`), `metrics.json`, `missing_chars.json`,
`eval_predictions.jsonl` and `README.md`.

**2. Full fine-tune** (about 18-25 min on `cpu-upgrade`, about $0.01). Use a new output repo:

```bash
hf jobs uv run --flavor cpu-upgrade --timeout 1h --secrets HF_TOKEN \
  tesseract-train/train.py -- \
  --dataset Riksarkivet/swedish_fraktur \
  --max-train-samples 10000 --max-eval-samples 500 --max-iterations 8000 \
  --output-repo <you>/tesseract-swedish-fraktur
```

The defaults are smoke-friendly; pass `--max-*` for a real model. Compare `arms.stock` and `arms.finetuned` in
`metrics.json` (or the model card). The script refuses to upload when `--private` (the default) is set and the
output repo already exists as public.

**3. Run inference with the fine-tuned model.** The repo's `ft.traineddata` (or `<--model-lang>.traineddata`) is a
normal Tesseract model. Download it into a tessdata directory and run Tesseract with `-l <model-lang>`:

```bash
hf download <you>/tesseract-swedish-fraktur ft.traineddata --local-dir tessdata
tesseract line.png - -l ft --tessdata-dir tessdata --psm 13
```

`--tessdata-dir` is exclusive: copy or symlink any other language pack you need (for example the stock
`Fraktur.traineddata`) into the same directory as `ft.traineddata`. The same command works on HF Jobs inside the
same container:

```bash
hf jobs run --flavor cpu-basic --timeout 10m \
  -v ./tessdata:/tessdata:ro -v ./line.png:/line.png:ro \
  cr.hf.co/uv-scripts/tesseract:5-bookworm \
  tesseract /line.png - -l ft --tessdata-dir /tessdata --psm 13
```

[`uv-scripts/ocr/tesseract-ocr.py`](https://huggingface.co/datasets/uv-scripts/ocr) uses the same container for
dataset/page OCR; if your version accepts a custom `--traineddata`, point it at the model repo. On its `main`
(2026-12-18) there is no `--traineddata` flag, so use the direct `tesseract --tessdata-dir` command above for now.

### Settings

| flag | default | meaning |
|---|---|---|
| `--dataset` | `Riksarkivet/swedish_fraktur` | Hub dataset with line images + ground-truth text |
| `--split` | `train` | dataset split |
| `--image-column`, `--text-column` | `image`, `text` | column names for the line image and transcription |
| `--max-train-samples` | `200` | training lines (10,000 for a full run) |
| `--max-eval-samples` | `50` | held-out eval lines (500 for a full run) |
| `--max-iterations` | `200` | `lstmtraining` iterations (8,000 for a full run) |
| `--learning-rate` | `0.0001` | `lstmtraining` learning rate (tesstrain's fine-tune default) |
| `--seed` | `42` | shuffle seed before the held-out/train split |
| `--base-lang` | `Fraktur` | tessdata_best float pack to start from |
| `--base-traineddata` | unset | local float `.traineddata` path; overrides `--base-lang` |
| `--missing-threshold` | `0.01` | missing-character fraction above which the merged-charset path is used |
| `--workers` | CPU count | threads for `.lstmf` creation and line OCR |
| `--model-lang` | `ft` | output `.traineddata` stem, and the `-l` code for inference |
| `--output-repo` | required unless `--no-push` | Hub model repo to push to |
| `--private` / `--no-private` | private | keep the model repo private (refuses to upload to an existing public repo) |
| `--no-push` | off | run locally without uploading |

## How it works

1. **Base model.** Downloads the float base `.traineddata` from `tessdata_best` (or copies `--base-traineddata`)
   into the system tessdata directory and unpacks its LSTM network and unicharset with `combine_tessdata -u/-e`.
2. **Charset check.** Compares the ground-truth characters with the base unicharset. If more than
   `--missing-threshold` of characters are missing, it extracts the GT unicharset (`unicharset_extractor`), merges it
   with the base (`merge_unicharsets`) and builds a starter model with `combine_lang_model` (the new-charset path);
   otherwise it fine-tunes the base directly (same-charset path).
3. **Line records.** Writes each line as a grayscale PNG, `.gt.txt` and WordStr `.box` file (`lstm.train` reads
   `.box` files, not `.gt.txt`, and silently produces nothing without one), then creates `.lstmf` records with
   `tesseract <img> <base> --psm 13 lstm.train`.
4. **Training.** Runs `lstmtraining --continue_from <base.lstm>` for `--max-iterations` (logging `BCER train=` progress
   points), then `lstmtraining --stop_training` to write `<model-lang>.traineddata`.
5. **Evaluation.** Recognises the held-out lines with both the stock base model and the fine-tune (`--psm 13`) and
   computes CER/WER raw and whitespace-normalised with `jiwer`; empty references are dropped and counted.
6. **Publish and verify.** Pushes `<model-lang>.traineddata`, `metrics.json`, `missing_chars.json`,
   `eval_predictions.jsonl` and a model card to the output repo, then downloads the pushed model into a clean
   tessdata directory and runs Tesseract with it to prove the uploaded artefact loads and recognises a line.

## Output

| file | content |
|---|---|
| `<model-lang>.traineddata` | fine-tuned Tesseract model (default `ft.traineddata`, about 7.7 MB) |
| `README.md` | model card with the results table, setup and usage |
| `metrics.json` | all numbers: config, charset path, training time, both arms raw and whitespace-normalised |
| `missing_chars.json` | the charset comparison that chose the training path |
| `eval_predictions.jsonl` | ground truth and both arms' predictions per held-out line |

## Caveats

- One corpus, one seed, one training length. There are no confidence intervals.
- Eval lines come from the same dataset split as the training lines, so this measures in-domain gain only.
- Line images are pre-segmented ground truth; a page-level pipeline adds layout and line-detection error.
- The 200-line smoke run's numbers are a wiring check, not a quality benchmark. The full 10,000-line run with this
  recipe has not been re-run yet; the 2026-09 single-file probe's numbers are quoted for reference only.
- Check the licence of the training data and base model before publishing a model, and credit the data as its
  licence asks.
