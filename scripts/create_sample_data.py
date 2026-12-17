"""
Create the sample dataset and check that Athena works.

Writes 100,000 fake subscription events to S3 as Parquet, registers the table
`events` in the Glue database ATHENA_DB, and runs one test query.

Before running: `aws configure` is done, your S3 bucket exists, and .env has
S3_BUCKET and ATHENA_DB.

    python scripts/create_sample_data.py
"""
import os

import awswrangler as wr
import numpy as np
import pandas as pd
from dotenv import load_dotenv

load_dotenv()
BUCKET = os.environ["S3_BUCKET"]               # e.g. s3://agent-orchestrator-yourname
DB = os.environ.get("ATHENA_DB", "agent_demo")
WORKGROUP = os.environ.get("ATHENA_WORKGROUP", "primary")
PRICE_PER_TB = 5.0                            # Athena: $5 per TB scanned

# 1. Make fake subscription events (100,000 rows)
rng = np.random.default_rng(0)
n = 100_000
df = pd.DataFrame({
    "customer_id": rng.integers(1, 5000, n),
    "plan": rng.choice(["monthly", "annual"], n),
    "event_date": pd.to_datetime("2026-01-01")
        + pd.to_timedelta(rng.integers(0, 270, n), unit="D"),
    "churned": rng.random(n) < 0.05,
})
print(f"Created {len(df):,} rows of sample data")

# 2. Write them to S3 as Parquet and register the table in the Glue catalog
wr.catalog.create_database(DB, exist_ok=True)
wr.s3.to_parquet(
    df,
    path=f"{BUCKET}/events/",
    dataset=True,
    database=DB,
    table="events",
    mode="overwrite",
)
print(f"Wrote table {DB}.events to {BUCKET}/events/")

# 3. Query it through Athena
sql = """
SELECT plan,
       count(*)                   AS events,
       sum(cast(churned AS int))  AS churned
FROM events
GROUP BY plan
"""
out = wr.athena.read_sql_query(
    sql,
    database=DB,
    s3_output=f"{BUCKET}/athena-results/",
    workgroup=WORKGROUP,
    ctas_approach=False,
)
print("\nQuery result:")
print(out)

# 4. Show what the query cost (this is what the cost agent will use later)
meta = getattr(out, "query_metadata", None) or {}
scanned = meta.get("Statistics", {}).get("DataScannedInBytes")
if scanned is not None:
    billed = max(scanned, 10 * 1024**2)            # Athena bills at least 10 MB
    cost = billed / 1024**4 * PRICE_PER_TB
    print(f"\nData scanned: {scanned / 1024**2:.2f} MB  ->  cost about ${cost:.6f}")
