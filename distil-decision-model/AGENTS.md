# Agent guide: `distil-decision-model`

Read `README.md` first for commands and reference runtimes. Run `hf jobs --help` (and `hf jobs <cmd> --help`) for CLI flags.

## Before launching

1. Run `hf jobs hardware` to check live prices and `AVAILABILITY` (`available` vs `low`). Estimate spend from live rates × `README.md` runtimes rather than guessing.
   - If the user wants fast turnaround, pick `available` flavors (`rtx-pro-6000` or `h200` for `label.py --fp8`; `a10g-small` or `l4x1` for `train.py`) and pass `--scheduling-timeout 10m`.
   - If they are happy to wait for a cheaper `low` flavor, omit or raise `--scheduling-timeout`.
2. Confirm with the user:
   - **Frozen schema:** `question.json` (`{"instructions": "...", "criteria": {"label": "description"}}`) written before any model runs; do not tune wording on gold.
   - **Non-model gold:** a few hundred human- or metadata-labelled rows. Without gold you can only report teacher agreement — warn the user first.
   - **Input Parquet:** ID column (`--id-col`), text column (`--text-col`, or `title`+`abstract`), `set` (`train`/`gold`), `gold`. Skip `sample.py` unless reproducing the arXiv example.
   - **Private bucket & budget cap.**

## Procedure

Run from repo root with `--detach`. Check each step before launching the next:

| step                      | command / focus                                                                                         | check before continuing                                                                                                    |
| :------------------------ | :------------------------------------------------------------------------------------------------------ | :------------------------------------------------------------------------------------------------------------------------- |
| 0. teacher check *(opt.)* | `label.py --only-gold` on 2–3 decision models                                                           | Compare `teacher_gold_acc`; teacher quality dominates student quality.                                                     |
| 1. smoke *(2k rows)*      | `label.py --limit 2000 --chunk 1000 --fp8` → `train.py --epochs 1` → `score.py --limit 5000`            | `--limit` keeps all `gold` rows. Read 20 labelled rows with the user and check `teacher_gold_acc`; fix criteria if weak.   |
| 2. full label *(25k–50k)* | `label.py --chunk 2000 --fp8` (`timeout ≈ rows / rec_per_s + 20m`)                                      | `total_rows` matches sample. On timeout, re-run with identical flags to resume (`meta.json` guards mismatches).            |
| 3. train / sweep          | `train.py --target soft` (default `granite-47m`; optionally sweep `--base` on the same teacher Parquet) | Evaluate `metrics.json` below.                                                                                             |
| 4. bulk score             | `score.py` from bucket dir or `--push-to-hub` repo ID                                                   | `n` in `DONE` matches expected rows.                                                                                       |

## Evaluating `metrics.json`

- **`gold_acc` vs `teacher_gold_acc`:** expect within ~0–3 pts on 6–8 classes; >10 pts points to too few labels, too many classes, or a weak backbone.
- **`gold_recall`:** always report alongside `gold_counts` (<30 rows is noisy).
- **`gold_ece`:** <0.06 is usable directly; >0.10 is overconfident (calibrate before thresholding).
- **`heldout_teacher_agreement`:** expect ~0.90+ on 4–8 classes. Always state seed count (`1 seed` unless multiple ran).

## Stop rules & constraints

- Stop and ask if spend would exceed budget, smoke `teacher_gold_acc` disappoints, a step fails twice on the same error, or `--scheduling-timeout` triggers (re-check `hf jobs hardware` and offer an `available` flavor).
- Keep buckets and `--push-to-hub` repos private unless explicitly asked to make them public.
- Never treat teacher predictions as gold; never edit `question.json` after reading gold errors without flagging contamination.
- For arXiv, read CC0 metadata only (`title`, `abstract`, categories). Check model/data licences before running.
- Log every launched Job (ID, flavor, runtime, cost) and verify `hf jobs ls` shows no stray running Jobs at exit.
