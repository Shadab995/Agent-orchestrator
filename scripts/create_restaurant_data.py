"""
Restaurant demo dataset: "La Table", a restaurant with 3 branches (Paris, Lyon, Marseille),
January to November 2026. About 300,000 orders.

Tables created in the Glue/Athena database ATHENA_DB (use restaurant_demo):
  menu_items   20 dishes: price, food cost, prep time, vegetarian or not
  orders       one row per order: when, where, channel, guests, timings, rating, total
               (partitioned by order_month)
  order_items  what each order contained

Usage:
    python scripts/create_restaurant_data.py            # generate + upload to S3/Athena
    python scripts/create_restaurant_data.py --local    # only write CSVs to ./restaurant_data/
"""
import os
import sys

import numpy as np
import pandas as pd

SEED = 42
START, END = "2026-01-01", "2026-11-30"

# ---------------------------------------------------------------- the menu

MENU = [
    # item_id, name, category, price_eur, food_cost_eur, prep_minutes, is_vegetarian, popularity
    (1, "French onion soup", "starter", 8.0, 1.9, 8, True, 1.0),
    (2, "Burrata & tomatoes", "starter", 11.0, 4.1, 5, True, 1.1),
    (3, "Duck rillettes", "starter", 9.5, 2.6, 4, False, 0.7),
    (4, "Tuna tartare", "starter", 13.0, 5.6, 7, False, 0.8),
    (5, "Steak frites", "main", 24.0, 8.9, 18, False, 1.6),
    (6, "Roast chicken", "main", 19.0, 5.2, 22, False, 1.3),
    (7, "Lobster linguine", "main", 34.0, 24.5, 20, False, 1.2),
    (8, "Sea bass, lemon butter", "main", 26.0, 10.4, 16, False, 1.0),
    (9, "Mushroom risotto", "main", 18.0, 3.6, 20, True, 0.9),
    (10, "Margherita pizza", "main", 12.0, 2.6, 12, True, 1.4),
    (11, "Vegan buddha bowl", "main", 16.0, 3.9, 10, True, 0.6),
    (12, "Classic burger", "main", 17.0, 5.4, 14, False, 1.5),
    (13, "Crème brûlée", "dessert", 8.0, 1.3, 3, True, 1.3),
    (14, "Chocolate fondant", "dessert", 9.0, 1.8, 12, True, 1.2),
    (15, "Tarte tatin", "dessert", 8.5, 1.6, 4, True, 0.8),
    (16, "Cheese plate", "dessert", 12.0, 5.9, 3, True, 0.5),
    (17, "House red wine (glass)", "drink", 7.0, 1.6, 1, True, 1.3),
    (18, "Craft beer", "drink", 6.5, 1.7, 1, True, 1.1),
    (19, "Sparkling water", "drink", 4.0, 0.5, 1, True, 1.2),
    (20, "Espresso", "drink", 2.5, 0.3, 2, True, 1.4),
]
menu = pd.DataFrame(MENU, columns=["item_id", "name", "category", "price_eur", "food_cost_eur",
                                   "prep_minutes", "is_vegetarian", "popularity"])

BRANCH_BASE = {"Paris": 450, "Lyon": 260, "Marseille": 180}        # orders per normal day
DOW = np.array([0.70, 0.80, 0.90, 1.00, 1.30, 1.45, 1.10])         # Mon..Sun


def generate(rng) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    days = pd.date_range(START, END, freq="D")
    n_days = len(days)
    year_pos = np.arange(n_days) / (n_days - 1)                     # 0 in January -> 1 in November

    # ---- how many orders per branch per day
    rows = []
    for branch, base in BRANCH_BASE.items():
        mult = DOW[days.dayofweek] * (1 + 0.10 * year_pos)          # slow growth over the year
        if branch == "Lyon":                                        # PATTERN: closed for renovation
            closed = (days >= "2026-08-03") & (days <= "2026-08-16")
            mult = np.where(closed, 0, mult)
            mult = np.where(days > "2026-08-16", mult * 1.12, mult) # busier after reopening
        counts = rng.poisson(base * mult)
        rows.append(pd.DataFrame({"day": np.repeat(days, counts), "branch": branch}))
    orders = pd.concat(rows, ignore_index=True)
    n = len(orders)

    # ---- time of day: lunch and dinner peaks
    lunch = rng.random(n) < 0.42
    minutes = np.where(lunch, rng.normal(13 * 60, 45, n), rng.normal(20 * 60 + 15, 70, n))
    minutes = np.clip(minutes, 11 * 60 + 30, 23 * 60).astype(int)
    orders["order_ts"] = orders["day"] + pd.to_timedelta(minutes, unit="m") \
        + pd.to_timedelta(rng.integers(0, 60, n), unit="s")

    # ---- channel: PATTERN: delivery grows from ~18% to ~35% over the year
    pos = (orders["day"] - pd.Timestamp(START)).dt.days.to_numpy() / (n_days - 1)
    p_delivery = 0.18 + 0.17 * pos
    u = rng.random(n)
    orders["channel"] = np.where(u < p_delivery, "delivery",
                         np.where(u < p_delivery + 0.12, "takeaway", "dine_in"))
    dine = orders["channel"].to_numpy() == "dine_in"
    deliv = orders["channel"].to_numpy() == "delivery"

    orders["guests"] = np.where(dine, rng.choice([1, 2, 2, 2, 3, 4, 4, 5, 6], n),
                                rng.choice([1, 1, 2, 2, 3], n))
    orders["order_id"] = np.arange(1, n + 1, dtype=np.int64) + 1_000_000

    # ---- items: per guest one main, maybe starter / dessert / drink
    g = orders["guests"].to_numpy()
    order_ids = orders["order_id"].to_numpy()
    veg_boost = 1 + 0.8 * pos                                       # PATTERN: vegetarian rising

    def pick(category, prob):
        items = menu[menu["category"] == category]
        take = rng.random(g.sum()) < prob
        owner = np.repeat(np.arange(n), g)[take]
        w = items["popularity"].to_numpy()[None, :] * np.where(
            items["is_vegetarian"].to_numpy()[None, :], veg_boost[owner][:, None], 1.0)
        w = w / w.sum(axis=1, keepdims=True)
        choice = (w.cumsum(axis=1) > rng.random(len(owner))[:, None]).argmax(axis=1)
        return pd.DataFrame({"row": owner, "item_id": items["item_id"].to_numpy()[choice]})

    parts = [
        pick("main", 1.0),
        pick("starter", 0.40),
        pick("dessert", 0.40),
        pick("drink", 0.85),
    ]
    items = pd.concat(parts, ignore_index=True)
    # desserts and drinks are mostly a dine-in thing: thin them out for delivery/takeaway
    is_extra = items["item_id"].isin(menu.loc[menu["category"].isin(["dessert", "drink"]), "item_id"])
    not_dine = ~dine[items["row"].to_numpy()]
    items = items[~(is_extra & not_dine & (rng.random(len(items)) < 0.55))]

    items = items.groupby(["row", "item_id"], as_index=False).size().rename(columns={"size": "quantity"})
    items["order_id"] = order_ids[items["row"].to_numpy()]
    items = items.merge(menu[["item_id", "price_eur", "prep_minutes"]], on="item_id")
    items = items.rename(columns={"price_eur": "unit_price_eur"})

    # ---- totals and kitchen time
    items["line_eur"] = items["quantity"] * items["unit_price_eur"]
    per_order = items.groupby("row").agg(total_eur=("line_eur", "sum"), prep=("prep_minutes", "max"))
    orders["total_eur"] = per_order["total_eur"].reindex(range(n)).fillna(0).round(2).to_numpy()

    hour = orders["order_ts"].dt.hour.to_numpy()
    rush = (orders["order_ts"].dt.dayofweek.isin([4, 5]).to_numpy()) & (hour >= 19) & (hour <= 21)
    prep = per_order["prep"].reindex(range(n)).fillna(10).to_numpy() + rng.normal(6, 3, n) + rush * 9
    orders["prep_minutes"] = np.clip(prep, 4, None).round().astype(int)

    # ---- delivery time: PATTERN: Marseille driver shortage from September
    marseille_autumn = (orders["branch"].to_numpy() == "Marseille") & (orders["day"] >= "2026-09-01").to_numpy()
    dtime = rng.normal(32, 8, n) + rush * 6 + marseille_autumn * 19
    orders["delivery_minutes"] = pd.array(np.where(deliv, np.clip(dtime, 12, 120).round(), np.nan), dtype="Int64")

    # ---- rating (only ~40% of customers leave one)
    wait = orders["prep_minutes"].to_numpy() + np.where(deliv, orders["delivery_minutes"].fillna(0).to_numpy(), 0)
    score = 4.6 - 0.035 * np.clip(wait - 25, 0, None) - deliv * 0.15 + rng.normal(0, 0.5, n)
    rating = np.clip(np.round(score), 1, 5)
    rated = rng.random(n) < 0.40
    orders["rating"] = pd.array(np.where(rated, rating, np.nan), dtype="Int64")

    orders["payment"] = np.where(deliv, rng.choice(["app", "card"], n, p=[0.8, 0.2]),
                                 rng.choice(["card", "cash", "app"], n, p=[0.75, 0.15, 0.10]))
    orders["order_date"] = orders["day"].dt.date
    orders["order_month"] = orders["day"].dt.strftime("%Y-%m")

    orders = orders[["order_id", "order_ts", "order_date", "branch", "channel", "guests",
                     "prep_minutes", "delivery_minutes", "rating", "payment", "total_eur", "order_month"]]
    order_items = items[["order_id", "item_id", "quantity", "unit_price_eur"]].sort_values(["order_id", "item_id"])
    menu_items = menu.drop(columns="popularity")
    return menu_items, orders.sort_values("order_id"), order_items


def upload(menu_items, orders, order_items):
    import awswrangler as wr
    from dotenv import load_dotenv

    load_dotenv()
    bucket = os.environ["S3_BUCKET"].rstrip("/")
    db = os.environ.get("ATHENA_DB", "restaurant_demo")
    if db == "agent_demo":
        print("Tip: set ATHENA_DB=restaurant_demo in .env to keep this separate. Using restaurant_demo.")
        db = "restaurant_demo"
    root = f"{bucket}/{db}"

    wr.catalog.create_database(db, exist_ok=True)
    wr.s3.to_parquet(menu_items, f"{root}/menu_items/", dataset=True, database=db,
                     table="menu_items", mode="overwrite")
    wr.s3.to_parquet(orders, f"{root}/orders/", dataset=True, database=db, table="orders",
                     mode="overwrite", partition_cols=["order_month"])
    wr.s3.to_parquet(order_items, f"{root}/order_items/", dataset=True, database=db,
                     table="order_items", mode="overwrite")

    check = wr.athena.read_sql_query(
        "SELECT branch, count(*) AS orders, round(sum(total_eur)) AS revenue_eur "
        "FROM orders GROUP BY branch ORDER BY revenue_eur DESC",
        database=db, s3_output=f"{bucket}/athena-results/",
        workgroup=os.environ.get("ATHENA_WORKGROUP", "primary"), ctas_approach=False)
    print(f"\nUploaded to database '{db}'. Test query:\n{check}")
    print(f"\nNow set ATHENA_DB={db} in .env and start the app.")


if __name__ == "__main__":
    menu_items, orders, order_items = generate(np.random.default_rng(SEED))
    print(f"menu_items: {len(menu_items):,} rows | orders: {len(orders):,} rows | "
          f"order_items: {len(order_items):,} rows")
    if "--local" in sys.argv:
        os.makedirs("restaurant_data", exist_ok=True)
        for name, df in [("menu_items", menu_items), ("orders", orders), ("order_items", order_items)]:
            df.to_csv(f"restaurant_data/{name}.csv", index=False)
        print("Wrote CSVs to ./restaurant_data/")
    else:
        upload(menu_items, orders, order_items)
