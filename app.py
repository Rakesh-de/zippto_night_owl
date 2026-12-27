"""Streamlit dashboard for Zippto Night Owl (8-week launch cohort)."""
from pathlib import Path
import json
import pandas as pd
import numpy as np
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parent
DATA_CSV = ROOT / "data" / "processed" / "since_launch_delivered_orders.csv"
DATA_GZIP = ROOT / "data" / "processed" / "since_launch_delivered_orders.csv.gz"
# GitHub's browser uploader limits individual files to 25 MB. The compressed
# CSV is the deployment-friendly copy; keep the plain CSV as a local fallback.
DATA = DATA_CSV if DATA_CSV.exists() else DATA_GZIP
STORES = ROOT / "data" / "processed" / "store_master.csv"
COST_SHEET = ROOT / "data" / "raw" / "cost_sheet.json"

st.set_page_config(page_title="Zippto Night Owl | Unit Economics", page_icon="🌙", layout="wide")
st.title("Zippto Night Owl | Unit Economics Dashboard")
st.caption("Delivered orders only | 28 Sep-22 Nov 2026 IST | Rs unless stated")

@st.cache_data
def load_data():
    df = pd.read_csv(DATA, parse_dates=["created_at_ist", "order_date"])
    stores = pd.read_csv(STORES)
    cost = json.loads(COST_SHEET.read_text())
    df["week"] = df["week"].astype(int)
    return df, stores, cost

@st.cache_data
def city_store_counts(store_df):
    return store_df[store_df["night_enabled"].astype(bool)].groupby("city")["store_id"].nunique().to_dict()

def add_dynamic_store_cost(base, store_df, cost_per_store_night):
    """Allocate fixed cost to active store-nights, and idle cells to city night orders.

    All experiment groups remain in `base` while calculating the pool. The group filter is
    applied only after allocation so a treatment/control slice receives only its share.
    """
    out = base.copy()
    out["night_store_cost_alloc"] = 0.0
    night_mask = out["hour"] < 4
    night = out[night_mask].copy()
    if night.empty:
        out["contribution_margin"] = out["net_revenue"] - out["rider_cost"] - out["packaging_cost"]
        return out

    counts = night.groupby(["store_id", "order_date"]).size()
    idx = pd.MultiIndex.from_frame(night[["store_id", "order_date"]])
    per_order = cost_per_store_night / idx.map(counts).to_numpy()
    out.loc[night.index, "night_store_cost_alloc"] = per_order

    selected_weeks = sorted(base["week"].unique())
    selected_dates = set()
    launch = pd.Timestamp("2026-09-28")
    for wk in selected_weeks:
        selected_dates.update(pd.date_range(launch + pd.Timedelta(days=7*(int(wk)-1)), periods=7, freq="D"))
    store_counts = city_store_counts(store_df)
    night_by_city = night.groupby("city").size().to_dict()
    active_by_city = night.groupby("city")[["store_id", "order_date"]].apply(
        lambda x: x.drop_duplicates().shape[0]
    ).to_dict()
    for city, nstores in store_counts.items():
        expected = int(nstores * len(selected_dates))
        active = int(active_by_city.get(city, 0))
        empty_cells = max(0, expected - active)
        idle_cost = empty_cells * cost_per_store_night
        city_night_orders = int(night_by_city.get(city, 0))
        if idle_cost and city_night_orders:
            city_mask = night_mask & out["city"].eq(city)
            out.loc[city_mask, "night_store_cost_alloc"] += idle_cost / city_night_orders

    out["contribution_margin"] = out["net_revenue"] - out["rider_cost"] - out["packaging_cost"] - out["night_store_cost_alloc"]
    return out

missing_assets = [p.relative_to(ROOT).as_posix() for p in (DATA, STORES, COST_SHEET) if not p.exists()]
if missing_assets:
    st.error("Required dashboard data file(s) not found: " + ", ".join(missing_assets))
    st.info("Upload the compressed processed CSV and the small store/cost reference files using the repository paths shown above.")
    st.stop()

# The pipeline is the source of truth for cleaning; dashboard data already has one row/order.
df, stores, cost = load_data()
all_cities = sorted(df["city"].dropna().unique())
all_weeks = sorted(df["week"].dropna().unique())
all_bands = ["Night (00-03)", "Morning (04-11)", "Afternoon (12-17)", "Evening (18-23)"]
all_groups = ["control", "free_delivery"]

with st.sidebar:
    st.header("Filters")
    cities = st.multiselect("City", all_cities, default=all_cities)
    hour_bands = st.multiselect("Hour band", all_bands, default=all_bands)
    weeks = st.multiselect("Week since launch", all_weeks, default=all_weeks, format_func=lambda x: f"Week {x}")
    groups = st.multiselect("Experiment group", all_groups, default=all_groups)
    st.caption("Store-night fixed cost is recalculated for the selected cities and weeks, including empty store-nights.")

if not cities or not weeks or not groups or not hour_bands:
    st.info("Select at least one city, week, hour band and experiment group.")
    st.stop()

# Do not apply the experiment filter before calculating shared store-night cost.
base = df[df["city"].isin(cities) & df["week"].isin(weeks)].copy()
base = add_dynamic_store_cost(base, stores, float(cost["night_store_cost_per_store_per_night_inr"]))
filtered = base[base["experiment_group"].isin(groups) & base["hour_band"].isin(hour_bands)].copy()

if filtered.empty:
    st.warning("No delivered orders match the current filters.")
    st.stop()

orders_n = len(filtered)
gmv = filtered["gmv"].sum()
aov = filtered["gmv"].mean()
cm_total = filtered["contribution_margin"].sum()
cm_per_order = filtered["contribution_margin"].mean()
on_time = (filtered["delivered_minutes"] <= filtered["promised_minutes"]).mean() * 100
customers_n = filtered["customer_id"].nunique()
repeat_rate = (filtered.groupby("customer_id").size().ge(2).mean() * 100) if customers_n else 0
night_orders_n = int((filtered["hour"] < 4).sum())
refund_rate = filtered["refund_gmv"].sum() / gmv * 100 if gmv else 0

k1,k2,k3,k4,k5,k6 = st.columns(6)
k1.metric("Delivered orders", f"{orders_n:,}")
k2.metric("GMV", f"Rs {gmv/1e6:,.2f}m")
k3.metric("AOV", f"Rs {aov:,.2f}")
k4.metric("CM / order", f"Rs {cm_per_order:,.2f}")
k5.metric("Repeat rate", f"{repeat_rate:.1f}%")
k6.metric("On-time", f"{on_time:.1f}%")

st.divider()
left, right = st.columns(2)
with left:
    trend = filtered.groupby(["week", "experiment_group"], as_index=False).agg(orders=("order_id", "size"))
    fig = px.line(trend, x="week", y="orders", color="experiment_group", markers=True,
                  title="Delivered orders by week and experiment group")
    fig.update_layout(xaxis_title="Week since launch", yaxis_title="Orders")
    st.plotly_chart(fig, use_container_width=True)
with right:
    city_margin = filtered.groupby("city", as_index=False).agg(
        orders=("order_id", "size"), cm=("contribution_margin", "sum")
    )
    city_margin["cm_per_order"] = city_margin["cm"] / city_margin["orders"]
    fig = px.bar(city_margin.sort_values("cm_per_order"), x="city", y="cm_per_order",
                 title="Contribution margin per order by city", color="cm_per_order")
    fig.add_hline(y=0, line_dash="dash", line_color="gray")
    fig.update_layout(xaxis_title="City", yaxis_title="Rs / order")
    st.plotly_chart(fig, use_container_width=True)

left, right = st.columns(2)
with left:
    hour_summary = filtered.groupby("hour_band", as_index=False).agg(
        orders=("order_id", "size"), gmv=("gmv", "sum"), cm=("contribution_margin", "sum")
    )
    hour_summary["cm_per_order"] = hour_summary["cm"] / hour_summary["orders"]
    fig = px.bar(hour_summary, x="hour_band", y="orders", title="Order volume by hour band")
    fig.update_layout(xaxis_title="Hour band (IST)", yaxis_title="Orders")
    st.plotly_chart(fig, use_container_width=True)
with right:
    city_period = filtered.groupby(["city", "hour_band"], as_index=False).agg(
        orders=("order_id", "size"), cm=("contribution_margin", "sum"), gmv=("gmv", "sum")
    )
    city_period["cm_per_order"] = city_period["cm"] / city_period["orders"]
    fig = px.bar(city_period, x="city", y="cm_per_order", color="hour_band", barmode="group",
                 title="Contribution margin per order: city x hour band")
    fig.add_hline(y=0, line_dash="dash", line_color="gray")
    fig.update_layout(xaxis_title="City", yaxis_title="Rs / order")
    st.plotly_chart(fig, use_container_width=True)

st.subheader("City and hour-band drill-down")
st.dataframe(city_period.sort_values(["city", "hour_band"]), use_container_width=True, hide_index=True)

st.subheader("Order-level drill-down")
show_cols = ["order_id", "customer_id", "city", "created_at_ist", "hour", "hour_band", "week",
             "experiment_group", "gmv", "discount", "delivery_fee", "refund_gmv", "rider_cost",
             "packaging_cost", "night_store_cost_alloc", "contribution_margin",
             "promised_minutes", "delivered_minutes"]
st.dataframe(filtered[show_cols].sort_values("created_at_ist", ascending=False).head(1000),
             use_container_width=True, height=420)
st.download_button("Download filtered orders (CSV)", filtered[show_cols].to_csv(index=False).encode("utf-8"),
                   file_name="zippto_filtered_orders.csv", mime="text/csv")
st.caption(f"Refunded GMV / GMV in this selection: {refund_rate:.2f}%. Repeat rate is customers with 2+ orders divided by customers with 1+ order in the selected slice.")
