# /// script
# requires-python = ">=3.11"
# dependencies = ["duckdb>=1.1", "huggingface_hub>=1.0"]
# [tool.hf-jobs]
# flavor = "cpu-upgrade"
# timeout = "30m"
# secrets = ["HF_TOKEN"]
# ///
"""Sample cs.* arXiv abstracts for teacher labelling, spread over years, excluding gold paper_ids.

    hf jobs uv run --flavor cpu-upgrade --timeout 30m --secrets HF_TOKEN -v hf://buckets/<you>/<bucket>:/mnt/b \
        distil-decision-model/sample.py -- --n 50000 --gold /mnt/b/gold.jsonl --out /mnt/b/input.parquet

--gold: JSONL with paper_id (or id "arxiv:<id>"), title, abstract, gold. Gold rows are appended with set="gold" and
their ids are removed from the sample. Sampled rows get set="train".

Reads only CC0 metadata columns (paper_id, title, abstract, primary_category, first_version_date) from
secemp9/arxiv-complete at its pinned tested revision (config `metadata`). Year quota is proportional to sqrt(papers in
that year), so old years are not drowned out by the last few years and recent years still get most rows.
"""
import argparse
import json
import math
import os
import shutil
from pathlib import Path

import duckdb

ARXIV_REVISION = "cee894837962fede5612cccf2a4c7cacf49b4c3a"
SRC = f"hf://datasets/secemp9/arxiv-complete@{ARXIV_REVISION}/metadata/train-00000-of-00001.parquet"


def setup_hf_secret(con: duckdb.DuckDBPyConnection) -> None:
    try:
        con.execute("CREATE SECRET hf_auth (TYPE huggingface, PROVIDER credential_chain)")
    except Exception:
        pass


ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=50000)
ap.add_argument("--gold", default=None, help="JSONL gold file; its ids are excluded from the sample")
ap.add_argument("--out", required=True)
ap.add_argument("--seed", type=float, default=0.42)
ap.add_argument("--min-year", type=int, default=1993)
a = ap.parse_args()

con = duckdb.connect()
con.execute("SET threads TO 4")
setup_hf_secret(con)

gold = []
if a.gold:
    with open(a.gold) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            pid = str(r.get("paper_id") or r["id"].split(":", 1)[-1])
            gold.append({"paper_id": pid, "title": r["title"], "abstract": r["abstract"], "gold": r["gold"]})

con.execute("CREATE TABLE ex (paper_id VARCHAR)")
if gold:
    con.executemany("INSERT INTO ex VALUES (?)", [[g["paper_id"]] for g in gold])

con.execute(
    """
    CREATE TABLE cs AS
    SELECT paper_id, title, abstract, primary_category, year(CAST(first_version_date AS DATE)) AS year
    FROM read_parquet(?)
    WHERE primary_category LIKE 'cs.%' AND abstract IS NOT NULL AND length(abstract) > 100
      AND paper_id NOT IN (SELECT paper_id FROM ex)
    """,
    [SRC],
)

counts = dict(
    con.execute("SELECT year, count(*) FROM cs WHERE year >= ? GROUP BY 1 ORDER BY 1", [a.min_year]).fetchall()
)
assert counts, f"no rows found with year >= {a.min_year}"
total = sum(counts.values())
w = {y: math.sqrt(c) for y, c in counts.items()}
w_sum = sum(w.values())
quota = {y: min(counts[y], round(a.n * w[y] / w_sum)) for y in counts}

# Adjust rounding shortfall or overshoot from the largest years so total equals min(a.n, total)
target_n = min(a.n, total)
diff = target_n - sum(quota.values())
for y in sorted(counts, key=lambda y: -counts[y]):
    if diff == 0:
        break
    if diff > 0:
        add = min(diff, counts[y] - quota[y])
        quota[y] += add
        diff -= add
    else:
        sub = min(-diff, quota[y])
        quota[y] -= sub
        diff += sub

excluded_n = con.execute("SELECT count(DISTINCT paper_id) FROM ex").fetchone()[0]
print(f"cs.* abstracts after exclusions: {total:,}; excluded ids: {excluded_n}")
print("year  available  quota")
for y in counts:
    print(f"{y}  {counts[y]:>9,}  {quota[y]:>5,}")

con.execute("CREATE TABLE q (year INTEGER, k INTEGER)")
con.executemany("INSERT INTO q VALUES (?, ?)", list(quota.items()))
con.execute(
    """
    CREATE TABLE sample AS (
      SELECT paper_id, year, primary_category, title, abstract FROM (
        SELECT cs.*, row_number() OVER (PARTITION BY cs.year ORDER BY hash(cs.paper_id || ?)) AS r
        FROM cs JOIN q USING (year)
      ) t JOIN q USING (year) WHERE r <= q.k ORDER BY paper_id
    )
    """,
    [str(a.seed)],
)

con.execute("CREATE TABLE g (paper_id VARCHAR, title VARCHAR, abstract VARCHAR, gold VARCHAR)")
if gold:
    con.executemany(
        "INSERT INTO g VALUES (?, ?, ?, ?)",
        [[x["paper_id"], x["title"], x["abstract"], x["gold"]] for x in gold],
    )

local_out = Path("/tmp/sample.parquet")
con.execute(
    f"""
    COPY (
      SELECT paper_id, 'gold' AS set, gold, NULL::BIGINT AS year, NULL::VARCHAR AS primary_category, title, abstract FROM g
      UNION ALL
      SELECT paper_id, 'train' AS set, NULL::VARCHAR AS gold, year, primary_category, title, abstract FROM sample
    ) TO '{local_out}' (FORMAT parquet)
    """
)

n, dup = con.execute(
    "SELECT count(*), count(*) - count(DISTINCT paper_id) FROM read_parquet(?)", [str(local_out)]
).fetchone()
leak = con.execute(
    "SELECT count(*) FROM read_parquet(?) WHERE set = 'train' AND paper_id IN (SELECT paper_id FROM ex)",
    [str(local_out)],
).fetchone()[0]
assert dup == 0 and leak == 0, f"integrity check failed: dup={dup}, leak={leak}"

out_path = Path(a.out)
out_path.parent.mkdir(parents=True, exist_ok=True)
tmp_out = out_path.with_name(out_path.name + ".tmp")
shutil.copyfile(local_out, tmp_out)
os.replace(tmp_out, out_path)
print(f"RESULT rows {n:,} (gold {len(gold)}); duplicate ids {dup}; gold ids in the training rows {leak}")
