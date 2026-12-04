# Agent guide: distil a decision model into a small classifier on Hugging Face Jobs

Read `README.md` in this folder first; it has the commands and reference numbers. This file is the procedure, the checks and the stop rules for an agent that runs the recipe for a user.

## First step: check live hardware prices and availability

Before proposing flavors or a budget, run:

```bash
hf jobs hardware
```

Check both hourly price and the `AVAILABILITY` column (`available` vs `low`). Prefer flavors currently marked `available`:
- **Teacher labelling (`label.py --fp8`, 26B):** `rtx-pro-6000` (cheapest) or `h200` (faster; fallback if `rtx-pro-6000` is `low`).
- **Student training (`train.py`, 17M–47M):** `a10g-small` or `l4x1` (pick whichever is `available`).
- **Bulk scoring (`score.py`):** `rtx-pro-6000`, `a10g-small`, or `l4x1` depending on row count and availability.

## Ask the user before you start

1. **The question and its labels:** one short question and one description per label, frozen in a JSON file (`{"instructions": "...", "criteria": {"label": "description", ...}}`) before any model runs. Do not tune the wording on the gold set.
2. **Gold labels that no model made:** a few hundred texts labelled by people or by source metadata (venues, indexers, product queues). Without gold you can only report agreement with the teacher, which does not measure accuracy: tell the user before starting.
3. **The input texts:** a Parquet file with an id column (`--id-col`), `set` (`train`/`gold`), `gold`, and a text column (`--text-col`, or `title` + `abstract` for the arXiv worked example). If the user wants to reproduce the arXiv `cs.*` example, `sample.py` builds that Parquet for them.
4. **Their bucket and a budget:** a private bucket (`hf://buckets/<user>/<bucket>`) and a spend cap, priced from `hf jobs hardware`. Typical: about $0.30–$0.35 for the smoke test, about $2.50–$4.00 for a full run (50k FP8 teacher labels, one 47M student, and bulk scoring).

## Procedure

Run commands from the root of this repository with `--detach` and `--scheduling-timeout 10m`, and follow each Job with `hf jobs inspect`, `hf jobs logs` (`-f` to stream, `--tail N` for the end) and `hf jobs wait` (see [Watch, cost and stop a Job](../README.md#watch-cost-and-stop-a-job)). Run one step, check its output, then run the next.

| step | run | timeout | check before going on |
|---|---|---|---|
| 0. hardware check | `hf jobs hardware` | — | pick `available` GPU flavors and confirm budget with the user before launching anything. |
| 1. teacher check (optional) | `label.py` on gold rows only (`--limit <gold_n>`) across 2–3 open decision models | 20m | compare `teacher_gold_acc` in the `DONE` line. Teacher quality dominates student quality. |
| 2. smoke sample (arXiv example only) | `sample.py --n 2000` (skip for custom Parquet; take a 2k-row slice + all gold rows) | 30m | the `RESULT` line: `duplicate ids 0`, `gold ids in the training rows 0`, and the gold count matches the user's file. |
| 3. smoke label | `label.py --chunk 1000 --fp8` on the smoke sample | 25m | `DONE` line (`teacher_gold_acc`, `records_per_s`). Open the Parquet and read 20 rows (text, `label`, `max_p`) with the user. If gold accuracy is low on a label, stop and review the criteria. |
| 4. smoke train | `train.py --epochs 1` | 20m | `DONE` line and `metrics.json` exist (`--heldout` is capped automatically at 20% of train rows on small sets). |
| 5. smoke score | `score.py --limit 5000` | 20m | `DONE` line: `n` equals `--limit`, output Parquet is readable. |
| 6. full label | `label.py --chunk 2000 --fp8` on the full sample (25k–50k) | `rows / rec_per_s + 20m` (75m for 50k on `rtx-pro-6000`) | `total_rows` equals sample rows. If timed out, re-run with identical `--dir`, `--run`, `--chunk` and `--fp8` to resume safely (`meta.json` blocks mismatched resumes). |
| 7. student sweep | `train.py` (default `ibm-granite/granite-embedding-small-english-r2`; optionally also `jhu-clsp/ettin-encoder-17m` for speed or a multilingual backbone) | 45m | check `metrics.json` against "Is the model good?". Extra student backbones cost $0.04–$0.18 each on the same teacher Parquet. |
| 8. bulk score | `score.py` on the bucket model or `--push-to-hub` repo ID | `rows / rec_per_s + 15m` | `n` in `DONE` equals the expected row count. |

## Is the model good?

Read `metrics.json` from `train.py`:

- **`gold_acc` vs `teacher_gold_acc`:** expect the student within 0–3 points of the teacher on 6–8 classes (`granite-embedding-small-english-r2` landed within 0.5–1.2 points of the 26B teacher on arXiv paper type and 0.1 points on PubMed). A gap above ~10 points points to too few teacher labels, too many fine-grained classes, or a weaker student backbone.
- **`gold_recall` and `gold_counts`:** always report the gold count alongside each class recall. Recall on fewer than ~30 gold rows is noisy.
- **`heldout_teacher_agreement`:** expect ~0.90+ on 4–8 classes. Low agreement with high gold accuracy signals a noisy teacher on the unlabeled distribution.
- **`gold_ece`:** below ~0.06 means probabilities are usable directly; above ~0.10 means overconfident — do not set thresholds without calibrating first.
- **Variance:** one run is one seed and one gold set. Report seed spread if you ran multiple seeds, or state "1 seed" explicitly.

## Stop and ask the user when

- projected spend would pass the agreed budget
- teacher gold accuracy in the smoke test is below what the user expects (never scale a weak teacher)
- a Job hits `--scheduling-timeout 10m` (re-check `hf jobs hardware` and switch to an `available` flavor: e.g. `a10g-small` ↔ `l4x1` for train/score, or `rtx-pro-6000` ↔ `h200` for label)
- a step fails twice for the same error

## Rules

- Keep the bucket and any `--push-to-hub` model repo private unless the user explicitly asks to make it public (`train.py --push-to-hub` creates private repos by default).
- Never treat teacher predictions as gold, and never edit `question.json` after inspecting gold errors without noting the contamination.
- For arXiv, read CC0 metadata only (`title`, `abstract`, categories) — never full texts with mixed licences.
- Check teacher and student licences before running (both `pplx-decider-v1.2` and `granite-embedding-small-english-r2` are Apache-2.0).
- Log every Job launched (Job ID, flavor, runtime, cost) for the user, and confirm `hf jobs ls` has none of your Jobs left running before finishing.
