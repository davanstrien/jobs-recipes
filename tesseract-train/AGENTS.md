# Agent guide: fine-tune Tesseract 5 on Hugging Face Jobs

Read `README.md` in this folder first; it has the commands and the tested smoke run. This file is the procedure,
the checks and the stop rules for an agent that runs the recipe for a user.

## Ask the user before you start

1. **The dataset.** A Hub dataset with an image column and a text column of line-level ground-truth transcriptions
   (`--dataset`, `--split`, `--image-column`, `--text-column`). The documented example is
   `Riksarkivet/swedish_fraktur` (`image`, `text`, split `train`). Check its licence and credit it: the card metadata
   says Apache-2.0, but confirm before publishing a model publicly.
2. **The base model.** `--base-lang` starts from a float model on `tessdata_best` (default `Fraktur`; script models
   such as `Fraktur` or `Latin` live under `script/`, language models such as `swe` or `eng` at the root), or
   `--base-traineddata` takes a local float `.traineddata`. Never use a `tessdata_fast` model: it is integer-quantised
   and `lstmtraining --continue_from` cannot fine-tune it.
3. **The sample sizes and iterations.** The defaults are smoke-friendly: 200 train lines, 50 held-out eval lines,
   200 `lstmtraining` iterations. A full run on `Riksarkivet/swedish_fraktur` used 10,000 train lines, 500 eval lines
   and 8,000 iterations (about 18 min on `cpu-upgrade` in the 2026-09 probe). Time grows with training lines and
   iterations.
4. **The output model repo and visibility.** `--output-repo <you>/<name>`. The script keeps the repo private by
   default (`--private`, and it refuses to upload into an existing public repo while `--private` is set). Only pass
   `--no-private` if the user explicitly approves a public model, after checking the data and base model licences.
5. **Budget.** `cpu-upgrade` costs $0.03/hr (`hf jobs hardware` has live prices). The smoke test takes about 1 min
   end to end (under $0.01). A full run takes about 18-25 min (about $0.01). The script's 1 h default timeout caps a
   Job at about $0.03.

## Procedure

Run from the root of this repository. Launch every Job with `--detach` and follow it with `hf jobs inspect` and
`hf jobs logs` (root `README.md`, "Watch, cost and stop a Job"). The `[tool.hf-jobs]` header of `train.py` sets
`image = cr.hf.co/uv-scripts/tesseract:5-bookworm`, `flavor = cpu-upgrade`, `timeout = 1h` and
`secrets = [HF_TOKEN]`; CLI flags override them. Put `--` before the script's options.

| step | run | timeout | check before going on |
|---|---|---|---|
| smoke | `hf jobs uv run --flavor cpu-upgrade --timeout 5m --secrets HF_TOKEN tesseract-train/train.py -- --dataset Riksarkivet/swedish_fraktur --max-train-samples 200 --max-eval-samples 50 --max-iterations 200 --output-repo <you>/tesseract-smoke-<date> --private` | 5m | Job `COMPLETED`; log has `METRIC stock.cer_ws`, `METRIC finetuned.cer_ws`, `VERIFY uploaded model loads`, `VERIFY sample OCR`, and `DONE repo=...`. The repo is private and contains `<model-lang>.traineddata` (default `ft.traineddata`), `metrics.json`, `missing_chars.json`, `eval_predictions.jsonl` and `README.md`. Smoke numbers only check the wiring, not quality. |
| full | the same command with the agreed `--max-train-samples`, `--max-eval-samples`, `--max-iterations` and a new `--output-repo` | 1h | Job `COMPLETED`; read `arms.stock` and `arms.finetuned` in `metrics.json` (or the uploaded model card). Fine-tuned CER should be lower than the stock base model on the held-out lines. Check `charset_path`, `missing_char_fraction` and `final_train_char_error_pct`. |

Delete smoke repos after verification if the user does not want to keep them (`hf repos delete <repo> --repo-type model --yes`).

## Is the model good?

- Compare `arms.stock` and `arms.finetuned` in `metrics.json`; use the `ws_normalised` CER/WER as the headline and
  report `raw` alongside. The smoke run on 200 lines moved CER from 22.31 % to 7.12 % (ws-normalised, 50 held-out
  lines), but that is a wiring check, not a quality claim.
- `charset_path` is `new-charset` when more than `--missing-threshold` (default 1 %) of ground-truth characters are
  absent from the base unicharset. Characters the base model cannot emit are a hard CER floor; the merged-charset
  path (`combine_lang_model`) fixes that.
- `final_train_char_error_pct` is the last `BCER train=` progress point logged by `lstmtraining`. If it is much lower
  than the held-out CER, the model is overfitting: use more training lines or fewer iterations.
- These are held-out lines from the same collection as training, one seed, one run. They do not measure page-level
  layout/line-detection error or generalisation to other collections.

## Stop and ask the user when

- the spend would pass the agreed budget
- the Job fails: report the last Python error or `FATAL` line
- `tesseract` or a training binary is reported missing: the Job did not use `cr.hf.co/uv-scripts/tesseract:5-bookworm`
- a full run's fine-tuned CER does not beat the stock base model
- the output repo exists and is not private while `--private` is set (the script refuses to upload)
- a Job waits in `SCHEDULING` for more than 10 minutes

## Rules

- Keep the output model repo private unless the user explicitly approves making it public.
- Use `cr.hf.co/uv-scripts/tesseract:5-bookworm`: it ships Tesseract 5.3.0 and every training binary
  (`lstmtraining`, `lstmeval`, `combine_tessdata`, `combine_lang_model`, `text2image`, `unicharset_extractor`,
  `merge_unicharsets`, `set_unicharset_properties`). Do not add `apt-get` steps or a custom image.
- Use a float (`tessdata_best`) base model; `tessdata_fast` cannot be fine-tuned.
- Check the licence of the training data and base model before publishing, and credit the data as its licence asks.
- Log every launched Job (ID, flavor, runtime, cost) for the user, and verify no stray Jobs of yours remain running
  at exit. Cost = running time × the flavor's price.
