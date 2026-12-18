# Distil a decision model into a small classifier on Hugging Face Jobs

Distil an open 26B decision model ([perplexity-ai/pplx-decider-v1.2](https://huggingface.co/perplexity-ai/pplx-decider-v1.2),
Apache-2.0) into a 47M encoder classifier ([ibm-granite/granite-embedding-small-english-r2](https://huggingface.co/ibm-granite/granite-embedding-small-english-r2),
ModernBERT, Apache-2.0) on Hugging Face Jobs. Give it a frozen question, a set of labels, unlabelled texts, and a few
hundred gold examples for evaluation: the teacher labels a sample with soft probabilities in your bucket, and a tiny
student trains on those probabilities and scores at ~100× lower GPU inference cost (~$0.42/1M vs ~$43–$45/1M on
`rtx-pro-6000`; also runs on CPU).

Use [decision-model](../decision-model/) instead if you already have labelled training data and want to fine-tune a
general 4B decision model. Use this recipe when you have **no training set** and want a fast, cheap 17M–47M encoder for
a fixed classification schema, trained one GPU at a time via a bucket with no live teacher server or cluster setup.

Three core Jobs, from an unlabelled Parquet file to a Hub model and scored dataset:

| step     | script     | default flavor              | what it does                                                                                                                      |
| :------- | :--------- | :-------------------------- | :-------------------------------------------------------------------------------------------------------------------------------- |
| 1. label | `label.py` | `rtx-pro-6000` (`--fp8`)    | runs `pplx-decider-v1.2` in process on your sample + gold rows; saves full probability vectors in resumable Parquet parts         |
| 2. train | `train.py` | `a10g-small`                | fine-tunes a 47M ModernBERT student on soft probabilities; writes `metrics.json` and optionally pushes a private Hub model + card |
| 3. score | `score.py` | `rtx-pro-6000` | bulk-scores any Parquet (or Hub dataset URI) from a bucket dir or Hub model ID                                                    |

Optional worked-example scripts: `sample.py` (`cpu-upgrade`) samples CC0 metadata from `secemp9/arxiv-complete` and
appends a gold JSONL; `chart.py` runs locally to plot yearly shares from the arXiv scores.

## Before you start

- Check live GPU prices and availability first with `hf jobs hardware` — pick flavors marked `available` (`rtx-pro-6000` or `h200` for labelling; `a10g-small` or `l4x1` for training; `rtx-pro-6000`, `a10g-small`, or `l4x1` for bulk scoring).
- A Hugging Face account that can run Jobs, and the `hf` CLI (`pip install -U huggingface_hub`), logged in with a write token.
- A private bucket (`hf buckets create <you>/<bucket> --private`). Jobs also stage local `.py` scripts and `-v ./folder` mounts in `<you>/jobs-artifacts` — create it privately first if it does not exist yet (`hf buckets create <you>/jobs-artifacts --private`); the preflight below verifies both buckets report `"private": true` before any upload or Job launch.
- A frozen question JSON (`{"instructions": "...", "criteria": {"label": "description", ...}}` — see `question.json`). Tune descriptions only on a dev probe, never on blind gold.
- Input Parquet(s) with an ID column (`--id-col`), text column (`--text-col`, or `title` + `abstract`), `set` (`"train"` or `"gold"`), and `gold` (a few hundred non-model labels). Do not include reserved input columns named `label`, `max_p`, or `p_*` (`label.py` fails closed if they are present). Stage a dev-only `$B/probe.parquet` for smoke/selection, `$B/input.parquet` for the frozen final run, and optionally `$B/pool.parquet` for Step 3 bulk scoring.
- **Teacher trust boundary:** `label.py --model` imports Python code from the downloaded teacher repository while `HF_TOKEN` is in the Job environment. Keep the default pinned revision or restrict `--model` / `--revision` probes to reviewed commits.

## Before `label.py`: from raw data to credible supervision

Before spending GPU time on 25k–50k labels:

1. **Eyeball 100–500 raw rows** for 512-token truncation, formatting noise, class skew, and metadata shortcuts (year/source/venue/title).
2. **Tighten boundaries on a dev probe, not blind gold:** check 20–50 rows against `question.json` on `$B/probe.parquet`, then freeze it (`label.py` hashes `question.json` into `meta.json`).
3. **Keep blind gold independent and check coverage:** keep gold disjoint from train by domain/source/time/ID and verify per-class counts (arXiv venue gold has 0 `method` and 0 `other` — add a 30–50 row human audit before trusting per-class recall). Reserve blind gold for one final evaluation.
4. **Probe the teacher first:** run `label.py --sample /mnt/b/probe.parquet --labels /mnt/b/question.json --text-col text --dir /mnt/b/labels --model <repo> --run probe-<slug> --only-gold --fp8` (plus a few adversarial shortcut rows), inspect 20 outputs, and check `teacher_gold_acc` against your acceptance bar (e.g., ≥ 0.80–0.85) before paying for 50k labels.

## Run it

Run from the root of this repository. Dependencies and default `[tool.hf-jobs]` settings live in each script's PEP 723
header.

### 0. Preflight, stage files, and run a ~$0.30 smoke test first

Run the smoke test on dev-only `$B/probe.parquet` (never blind-gold `input.parquet`) with a separate `--run smoke` name
so `meta.json` doesn't collide with `--run teacher`.

```bash
set -euo pipefail

# Check live GPU prices/availability; ensure both buckets exist and report "private": true
hf jobs hardware
# If <you>/jobs-artifacts does not exist yet: hf buckets create <you>/jobs-artifacts --private

B="hf://buckets/<you>/<bucket>"
for BUCKET in "$B" "hf://buckets/<you>/jobs-artifacts"; do
    hf buckets info "$BUCKET" --json \
        | python3 -c 'import json, sys; sys.exit(0 if json.load(sys.stdin).get("private") is True else 1)' \
        || { echo "Refusing to continue: $BUCKET is not confirmed private" >&2; exit 1; }
done

hf buckets cp distil-decision-model/question.json "$B/question.json"
hf buckets cp probe.parquet "$B/probe.parquet"   # dev-only probe (dev gold + train): smoke/probes only

# Optional: compare candidate teachers on dev gold before the smoke run
# hf jobs uv run --flavor rtx-pro-6000 --timeout 20m --scheduling-timeout 10m --secrets HF_TOKEN -v "$B:/mnt/b" \
#     distil-decision-model/label.py -- \
#     --sample /mnt/b/probe.parquet --labels /mnt/b/question.json --text-col text \
#     --dir /mnt/b/labels --model perplexity-ai/pplx-decider-v1.2 --run probe-pplx --only-gold --fp8

# Smoke 1: label 2k dev train rows + all probe gold (~5m, ~$0.23)
hf jobs uv run --flavor rtx-pro-6000 --timeout 20m --scheduling-timeout 10m --secrets HF_TOKEN -v "$B:/mnt/b" \
    distil-decision-model/label.py -- \
    --sample /mnt/b/probe.parquet --labels /mnt/b/question.json \
    --text-col text --dir /mnt/b/labels --run smoke --limit 2000 --chunk 1000 --fp8

# Smoke 2: 1-epoch student check (~1m, ~$0.02; omit --push-to-hub)
hf jobs uv run --flavor a10g-small --timeout 20m --scheduling-timeout 10m --secrets HF_TOKEN -v "$B:/mnt/b" \
    distil-decision-model/train.py -- \
    --data /mnt/b/labels/smoke.parquet --labels /mnt/b/question.json --out /mnt/b/smoke_model \
    --id-col id --text-col text --target soft --epochs 1

# Smoke 3: score custom probe rows (~1m, ~$0.05)
hf jobs uv run --flavor rtx-pro-6000 --timeout 15m --scheduling-timeout 10m --secrets HF_TOKEN -v "$B:/mnt/b" \
    distil-decision-model/score.py -- \
    --model /mnt/b/smoke_model --input /mnt/b/probe.parquet \
    --id-col id --text-col text --out /mnt/b/smoke_scores.parquet --limit 5000 --bs 512
```

Read 20 labelled rows and confirm `teacher_gold_acc` clears your acceptance threshold (e.g., ≥ 0.80–0.85, and student
within ~3–5 pts even after 1 epoch) before launching the full run.

### Full run (frozen blind-gold `input.parquet`)

```bash
set -euo pipefail
B="hf://buckets/<you>/<bucket>"

hf buckets cp input.parquet "$B/input.parquet"   # frozen blind-gold input: final run only
# Optional (if Step 3 scores a separate unlabelled pool):
# hf buckets cp pool.parquet "$B/pool.parquet"

# 1. Teacher labels with FP8 (resumable; ~$2.30 for 50k ~550-token texts on rtx-pro-6000)
hf jobs uv run --flavor rtx-pro-6000 --timeout 75m --scheduling-timeout 10m --secrets HF_TOKEN -v "$B:/mnt/b" \
    distil-decision-model/label.py -- \
    --sample /mnt/b/input.parquet --labels /mnt/b/question.json \
    --text-col text --dir /mnt/b/labels --run teacher --chunk 2000 --fp8

# 2. Train 47M student (~10 min, $0.18 on a10g-small) and push privately to the Hub
hf jobs uv run --flavor a10g-small --timeout 45m --scheduling-timeout 10m --secrets HF_TOKEN -v "$B:/mnt/b" \
    distil-decision-model/train.py -- \
    --data /mnt/b/labels/teacher.parquet --labels /mnt/b/question.json --out /mnt/b/student \
    --id-col id --text-col text --target soft --push-to-hub "<you>/<model-name>"

# 3. Bulk-score your full dataset (from the bucket dir or the private Hub repo ID)
hf jobs uv run --flavor rtx-pro-6000 --timeout 30m --scheduling-timeout 10m --secrets HF_TOKEN -v "$B:/mnt/b" \
    distil-decision-model/score.py -- \
    --model "<you>/<model-name>" --input /mnt/b/pool.parquet \
    --id-col id --text-col text --out /mnt/b/scores.parquet --bs 512
```

Defaults pin the tested upstream revisions: teacher
`perplexity-ai/pplx-decider-v1.2@9ae201ab9bf1314b805c19ac4e8d58edcae41a0a`, student base
`ibm-granite/granite-embedding-small-english-r2@2ab6fa8ea2d674564defd37171ae19079b864b33`, and arXiv metadata
`secemp9/arxiv-complete@cee894837962fede5612cccf2a4c7cacf49b4c3a`. Override with `label.py --revision` or
`train.py --base-revision`; the resolved teacher revision is saved in `meta.json`, and the student base revision and
data hash in `metrics.json`.

Add `--detach` to get the Job ID immediately, then follow with `hf jobs inspect`, `hf jobs logs -f`, and `hf jobs wait`
(see [Watch, cost and stop a Job](../README.md#watch-cost-and-stop-a-job)). To let a coding agent run the hardware
check, smoke test, sanity checks, and student sweep for you, point it at [AGENTS.md](AGENTS.md).

<details>
<summary>Reproduce the arXiv worked example (includes <code>sample.py</code> and <code>question.json</code>)</summary>

The 653-paper venue-gold file used for the verified receipts is **not shipped in this repo**. Before Step 0, stage your
own `$B/gold.jsonl` (one JSON object per line with `paper_id` or `id: "arxiv:<id>"`, `title`, `abstract`, and `gold`).
The exact 653-paper receipts require the original gold set; reusing or redistributing venue gold may be subject to
terms beyond the CC0 metadata — check provenance and terms first.

```bash
set -euo pipefail
B="hf://buckets/<you>/<bucket>"
# Fail closed unless $B and the local-script staging bucket explicitly report "private": true.
for BUCKET in "$B" "hf://buckets/<you>/jobs-artifacts"; do
    hf buckets info "$BUCKET" --json \
        | python3 -c 'import json, sys; sys.exit(0 if json.load(sys.stdin).get("private") is True else 1)' \
        || { echo "Refusing to continue: $BUCKET is not confirmed private" >&2; exit 1; }
done
hf buckets cp gold.jsonl "$B/gold.jsonl"   # caller-supplied venue gold (not shipped)

# 0. Sample 50,000 cs.* abstracts + append venue gold JSONL (12s, <$0.01)
hf jobs uv run --flavor cpu-upgrade --timeout 30m --secrets HF_TOKEN -v "$B:/mnt/b" \
    distil-decision-model/sample.py -- --n 50000 --gold /mnt/b/gold.jsonl --out /mnt/b/input.parquet

# 1. Label with pplx-decider-v1.2 FP8 (50m 15s, $2.30)
hf jobs uv run --flavor rtx-pro-6000 --timeout 75m --scheduling-timeout 10m --secrets HF_TOKEN -v "$B:/mnt/b" -v ./distil-decision-model:/recipe:ro \
    distil-decision-model/label.py -- --sample /mnt/b/input.parquet --labels /recipe/question.json \
    --dir /mnt/b/labels --run teacher --chunk 2000 --fp8

# 2. Train granite-47m (10m 41s, $0.18)
hf jobs uv run --flavor a10g-small --timeout 45m --scheduling-timeout 10m --secrets HF_TOKEN -v "$B:/mnt/b" \
    distil-decision-model/train.py -- --data /mnt/b/labels/teacher.parquet --labels /recipe/question.json --out /mnt/b/student --target soft

# 3. Score all 807k cs.* abstracts (8m 06s, $0.37; use --where "TRUE" for all 3.15M arXiv, 28m 51s, $1.32)
hf jobs uv run --flavor rtx-pro-6000 --timeout 30m --scheduling-timeout 10m --secrets HF_TOKEN -v "$B:/mnt/b" \
    distil-decision-model/score.py -- --model /mnt/b/student --out /mnt/b/scores/cs.parquet \
    --where "primary_category LIKE 'cs.%'" --bs 512
```

</details>

## Results (tested example: arXiv `cs.*` paper types + 3 transfer checks)

Worked example: *"What is the main contribution of this paper?"*, 8 labels (`method`, `empirical`, `benchmark_dataset`,
`software`, `theory`, `survey`, `position`, `other`) in `question.json`, evaluated on 653 arXiv papers labelled by
publication venue (NeurIPS Datasets & Benchmarks, JOSS/SoftwareX/MLOSS, COLT/STOC/FOCS, ACM Computing Surveys, ICML
Position Track, reproducibility tracks). **Coverage caveat:** the 653-paper venue gold has **0 `method` and 0 `other`**
rows, so those two classes are unmeasured by venue gold (macro F1 below is computed over the 6 classes present). Cover
them with a **30–50 item random human audit across all 8 classes** before trusting per-class recall or deploying on
method-heavy inputs. On a separate 50-paper check against 3 independent Claude subagents, `pplx-decider-v1.2` matched
majority on 45/50.

### Verified full-run receipts (`v2-granite`, 2026-12-02)

| step                     | Job ID                     | flavor         | runtime |   cost | key output                                                                                  |
| :----------------------- | :------------------------- | :------------- | ------: | -----: | :------------------------------------------------------------------------------------------ |
| 0. sample                | `6b1022b12568543f63dd1bf0` | `cpu-upgrade`  |     12s | <$0.01 | 50,653 rows (50,000 train + 653 gold), 0 duplicates, 0 leakage                              |
| 1. label (`--fp8`)       | `6b1022db219d723235d427eb` | `rtx-pro-6000` | 50m 15s |  $2.30 | 17.69 rec/s avg, **91.6%** teacher gold accuracy                                            |
| 2. train (`granite-47m`) | `6b102f1a219d723235d43f1b` | `a10g-small`   | 10m 41s |  $0.18 | **90.4%** gold acc, **0.870** macro F1, **0.051** ECE, **93.4%** held-out teacher agreement |
| 3a. score (`cs.*`)       | `6b1037eb219d723235d44a5c` | `rtx-pro-6000` |  8m 06s |  $0.37 | 807,347 rows (`1,836 rec/s` inference loop; `--bs 512`)                                     |
| 3b. score (all arXiv)    | `6b1037ec2568543f63dd3b7d` | `rtx-pro-6000` | 28m 51s |  $1.32 | 3,148,796 rows (`1,878 rec/s` inference loop; **$0.42 / 1M** billed)                        |

End-to-end cost: **$2.85** for 50k labels + training + 807k `cs.*` abstracts (`$2.30 + $0.18 + $0.37`), or **$3.80** with all 3.15M arXiv abstracts (replacing 3a with 3b: `$2.30 + $0.18 + $1.32`). Runtime/cost columns reflect total billed Job time; `rec/s` figures are steady-state inference-loop rates excluding model load and Parquet I/O.
Across all 807,347 `cs.*` abstracts, this FP8 + `granite-47m` run agreed with an earlier `h200` bf16 + `EdgeCoder-31M`
run on **94.93%** of papers (every class share within ±0.26 pts; `benchmark_dataset` 0.1% in 2010 → 7.1% in partial 2026 [latest pinned submission `2026-08-27`],
`theory` 43.8% → 7.2%, `empirical` 5.0% → 13.2%, `survey` 3.5% → 1.4% after Oct 2025).

### Student choices (separate 3-seed bf16 sweep, same 48,000 teacher labels, 3 epochs)

These rows are a **separate 3-seed bf16 student sweep** on 48k train rows (default `granite-47m`: **91.1%** mean venue-gold accuracy, 90.8–91.4%, macro F1 0.883–0.890), not the verified FP8 `v2-granite` full-run receipt above (**90.4%** gold acc, 0.870 macro F1, 0.051 ECE). Do not conflate the two receipts. Because the bucket decouples labelling from training, testing extra student backbones (`--base`) costs **$0.04–$0.18** each:

| model                                              | params | licence    | venue gold acc (653)            | macro F1        | ECE         | train time                        | scoring speed                                    | est. cost / 1M              |
| :------------------------------------------------- | -----: | :--------- | :------------------------------ | :-------------- | :---------- | :-------------------------------- | :----------------------------------------------- | :-------------------------- |
| `pplx-decider-v1.2` (teacher)                      |    26B | Apache-2.0 | **91.6%**                       | —               | —           | —                                 | 17.7 rec/s (`rtx-pro-6000 --fp8`)                | ~$43–$45                    |
| **`granite-embedding-small-english-r2` (default)** |    47M | Apache-2.0 | **91.1%** (90.8–91.4%, 3 seeds) | **0.883–0.890** | 0.053–0.057 | 9.6 min (`a10g-small`, $0.16)     | 1,836 rec/s (`rtx-pro-6000`), 699 (`a10g-small`) | ~$0.40–$0.42                |
| `ettin-encoder-32m`                                |    32M | MIT        | 89.7% (1 seed)                  | 0.853           | 0.052       | 11.0 min (`l4x1`, $0.15)          | 717 rec/s (`l4x1`)                               | $0.31                       |
| `EdgeCoder-31M` (`--flash`)                        |    31M | Apache-2.0 | 89.1% (88.7–89.4%, 3 seeds)     | 0.830           | 0.048       | 7.2 min (`l4x1`, $0.10)           | 946–1,014 rec/s (`l4x1`)                         | $0.24 (`l4x1`), $0.59 (CPU) |
| **`ettin-encoder-17m` (fastest)**                  |    17M | MIT        | 87.7% (1 seed)                  | 0.834           | **0.041**   | **2.6 min** (`a10g-small`, $0.04) | **1,572 rec/s** (`a10g-small`)                   | **$0.18**                   |
| `GLiNER2.5-Decide` (zero-shot)                     |   340M | Apache-2.0 | 74.0%                           | —               | —           | —                                 | 0.5 rec/s (`cpu-upgrade`)                        | —                           |

- **When distillation breaks even:** teacher costs ~$43–$45/1M vs ~$0.42/1M (`granite-47m`) or $0.18/1M (`ettin-17m`). A 25k run (~$1.25 upfront, within ~1 pt of 48k) breaks even at **~30k texts**; a 50k run (~$2.48 upfront) at **~60k texts**.
- **Why `granite-47m` is the default:** contrastively pretrained ModernBERT ([arXiv:2508.21085](https://arxiv.org/abs/2508.21085)), native in `transformers` with zero custom code. On three 1-seed transfer tests it avoided the rare-class collapse seen in `EdgeCoder-31M`: **arXiv `cs.*` category** (20 classes, 18k train: **70.6% / 77.9%** vs 59.9% / 70.8%), **PubMed pub type** (6 classes, 20k train: **89.9% / 96.4%**, ECE 0.026 vs teacher 90.0% / 96.1%), and **CFPB complaints** (6 classes, 2k skewed train: **78.3% / 84.8%** vs 25.0% / 72.4%). Also verified on **AG News** (`doc_id` / `article_text`, 640 rows: 83.0% vs 90.0% teacher).
- **Multilingual text:** `granite-embedding-small-english-r2` is English-only; pass `--base jhu-clsp/mmBERT-small` or `--base knowledgator/EdgeCoder-Multilingual-61M`.
- **Key ablations (1 seed unless noted):** teacher quality dominates (`clef-flash` 9B → `pplx-decider-v1.2` 26B was +7.5 student pts on 20k rows); soft teacher probabilities beat hard teacher labels and noisy source labels (arXiv 20-class +4.7 pts over author categories; PubMed +14.3 pts over NLM labels with ~3× lower ECE); FP8 on `rtx-pro-6000` matched `h200` bf16 at 91.6% gold (99.4% label agreement, 0.0016 prob MAE) for 38% less cost. *(For benchmarking many teachers on gold or multi-question runs, [OmniJev/Flide](https://github.com/OmniJev/Flide) is also worth watching — matched 91.6% gold in an 853-row FP8 probe, though `pplx_decider` was faster in steady state on 1 question/row and is what we tested at 50k.)*

## Use the model

The trained student is a standard `transformers` sequence classifier — no custom code, runs on GPU or CPU:

```python
from transformers import pipeline

clf = pipeline("text-classification", model="<you>/<model-name>", top_k=None)
clf("Your text to classify here.")
```

## Credits and licences

- arXiv example metadata (`paper_id`, `title`, `abstract`, `primary_category`, `first_version_date`) is CC0 from [secemp9/arxiv-complete](https://huggingface.co/datasets/secemp9/arxiv-complete). `sample.py` reads only those columns and only appends the caller-supplied `--gold` JSONL; the 653-paper venue-gold file is not shipped in this repo and its publication/reuse assumes the same CC0 metadata base plus whatever terms apply to the venue provenance labels — check both before redistributing gold rows.
- `perplexity-ai/pplx-decider-v1.2` (Apache-2.0), `ibm-granite/granite-embedding-small-english-r2` (Apache-2.0, [arXiv:2508.21085](https://arxiv.org/abs/2508.21085)), `knowledgator/EdgeCoder-31M` and `flashdeberta` (Apache-2.0), `jhu-clsp/ettin-encoder-17m` and `ettin-encoder-32m` (MIT), `GLiNER2.5-Decide` (Apache-2.0).
