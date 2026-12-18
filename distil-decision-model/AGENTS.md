# Agent guide: `distil-decision-model`

Read `README.md` first for commands and reference runtimes. Run `hf jobs --help` (and `hf jobs <cmd> --help`) for CLI flags.

## Before launching

1. Run `hf jobs hardware` to check live prices and `AVAILABILITY` (`available` vs `low`). Estimate spend from live rates × `README.md` runtimes rather than guessing.
   - If the user wants fast turnaround, pick `available` flavors (`rtx-pro-6000` or `h200` for `label.py --fp8`; `a10g-small` or `l4x1` for `train.py`) and pass `--scheduling-timeout 10m`.
   - If they are happy to wait for a cheaper `low` flavor, omit or raise `--scheduling-timeout`.
2. Confirm with the user:
   - **Frozen schema:** `question.json` (`{"instructions": "...", "criteria": {"label": "description"}}`) written before any model runs; do not tune wording on gold.
   - **Non-model gold:** a few hundred human- or metadata-labelled rows. Without gold you can only report teacher agreement — warn the user first.
   - **Input Parquet:** ID column (`--id-col`), text column (`--text-col`, or `title`+`abstract`), `set` (`train`/`gold`), `gold`. Stage a dev-only `/mnt/b/probe.parquet` (dev gold + train) for smoke tests/selection, and reserve `/mnt/b/input.parquet` (blind gold) for the frozen final run. Skip `sample.py` unless reproducing the arXiv example.
   - **Private buckets & budget cap:** Run the README preflight to confirm both `<you>/<bucket>` and `<you>/jobs-artifacts` (which stages local `.py` scripts and `-v ./folder` mounts) report `"private": true` before uploading or launching.
   - **Pinned revisions:** Defaults pin the tested teacher, student base, and arXiv metadata commits (`meta.json` and `metrics.json` record the resolved SHAs).

## Upstream checks (before `label.py`)

- **Raw sample:** Eyeball 100–500 real rows for length (512-token truncation), noise, skew, and metadata shortcuts (year/source/venue/title).
- **Criteria & dev probe:** Tighten ambiguous `question.json` criteria against 20–50 rows on `/mnt/b/probe.parquet`, then freeze them before running models. Never tune criteria or select teachers/students on blind gold.
- **Blind gold coverage:** Keep gold disjoint from train by domain/source/time/ID and check per-class counts (arXiv venue gold has 0 `method` / 0 `other` — add a 30–50 row human audit before per-class claims). Reserve blind gold for one final evaluation.
- **Cheap teacher probe:** Run `label.py --sample /mnt/b/probe.parquet --labels /mnt/b/question.json --text-col text --dir /mnt/b/labels --model <repo> --run probe-<slug> --only-gold --fp8` (plus a few adversarial shortcut rows) before paying for 50k labels. Note that `label.py --model` imports Python code from the downloaded teacher repo with `HF_TOKEN` present — restrict probes to reviewed, pinned revisions.

## Procedure

Run from repo root with `--detach`. Check each step before launching the next:

| step                      | command / focus                                                                                         | check before continuing                                                                                                    |
| :------------------------ | :------------------------------------------------------------------------------------------------------ | :------------------------------------------------------------------------------------------------------------------------- |
| 0. teacher check *(opt.)* | `label.py --sample /mnt/b/probe.parquet --labels /mnt/b/question.json --text-col text --dir /mnt/b/labels --model <repo> --run probe-<slug> --only-gold --fp8` on 2–3 reviewed models | Compare `teacher_gold_acc` on the dev probe (confirm acceptance bar, e.g., ≥ 0.80–0.85); teacher quality dominates student quality. |
| 1. smoke *(2k rows)*      | `label.py --sample /mnt/b/probe.parquet --labels /mnt/b/question.json --text-col text --dir /mnt/b/labels --run smoke --limit 2000 --chunk 1000 --fp8` → `train.py --data /mnt/b/labels/smoke.parquet --labels /mnt/b/question.json --id-col id --text-col text --out /mnt/b/smoke_model --epochs 1` → `score.py --model /mnt/b/smoke_model --input /mnt/b/probe.parquet --id-col id --text-col text --out /mnt/b/smoke_scores.parquet --limit 5000` | `--limit` samples train rows randomly (`--seed`) and keeps all probe gold rows. Use a separate `--run` name; omit `--push-to-hub`. Read 20 labelled rows and confirm `teacher_gold_acc` clears your acceptance threshold. |
| 2. full label *(25k–50k)* | `label.py --sample /mnt/b/input.parquet --labels /mnt/b/question.json --text-col text --dir /mnt/b/labels --run teacher --chunk 2000 --fp8` (`timeout ≈ rows / rec_per_s + 20m`) | Run only after criteria/teacher freeze. `total_rows` matches sample; resume checks settings + input SHA-256 in `meta.json`. |
| 3. train / sweep          | `train.py --labels /mnt/b/question.json --target soft` (sweep `--base` on dev probe labels first; train final student on `teacher.parquet`) | `train.py` evaluates held-out teacher agreement per epoch and blind gold once at the end. Check `metrics.json` below.      |
| 4. bulk score             | `score.py` from bucket dir or `--push-to-hub` repo ID (always pass `--input`/`--id-col`/`--text-col` on custom data) | `n` in `DONE` matches expected rows.                                                                                       |

## Evaluating `metrics.json`

- **`gold_acc` vs `teacher_gold_acc`:** expect within ~0–3 pts on 6–8 classes; >10 pts points to too few labels, too many classes, or a weak backbone.
- **`gold_recall`:** always report alongside `gold_counts` (<30 rows is noisy).
- **`gold_ece`:** <0.06 is a good starting signal, though low aggregate ECE alone does not guarantee safe per-class thresholds; >0.10 indicates miscalibration (inspect reliability / over- or under-confidence before thresholding).
- **`heldout_teacher_agreement`:** expect ~0.90+ on 4–8 classes. Always state seed count (`1 seed` unless multiple ran).

## Stop rules & constraints

- Stop and ask if spend would exceed budget, smoke/probe `teacher_gold_acc` disappoints, a step fails twice on the same error, or `--scheduling-timeout` triggers (re-check `hf jobs hardware` and offer an `available` flavor).
- Keep buckets (`$B` and `<you>/jobs-artifacts`) and `--push-to-hub` repos private unless explicitly asked to make them public; run the README preflight before launching.
- Never use blind-gold `/mnt/b/input.parquet` for smoke tests, prompt tuning, or model selection — iterate on `/mnt/b/probe.parquet` and flag contamination if blind gold was consulted.
- Never treat teacher predictions as gold.
- For arXiv, read CC0 metadata only (`paper_id`, `title`, `abstract`, `primary_category`, `first_version_date`). Check model/data licences before running.
- Log every launched Job (ID, flavor, runtime, cost) and verify `hf jobs ls` shows no stray running Jobs at exit.
