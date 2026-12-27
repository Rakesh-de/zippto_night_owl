from pathlib import Path
import re, json, textwrap
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT, TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
                                PageBreak, Image, KeepTogether, HRFlowable)
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfbase import pdfmetrics

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
DOCS = ROOT / "docs"
PROC = ROOT / "data" / "processed"
OUT.mkdir(exist_ok=True); DOCS.mkdir(exist_ok=True)

from src.pipeline import run_pipeline
r = run_pipeline(ROOT, write_outputs=True)

# Read exact queries by question marker.
sql_text = (ROOT / "queries.sql").read_text()
blocks = {}
parts = re.split(r"(?m)^-- Q(\d{2})\. [^\n]*\n", sql_text)
for i in range(1, len(parts), 2):
    qid = "Q" + parts[i]
    body = parts[i+1]
    body = re.split(r"(?m)^-- Q\d{2}\.", body)[0].strip()
    blocks[qid] = body
questions = [
"How many delivered orders are there after cleaning (all 16 weeks)?",
"Net GMV by city since launch, ranked.",
"Share of orders since launch that are night orders (%).",
"Average order value (GMV) of night and day orders since launch.",
"On-time % for night and day orders since launch.",
"Contribution margin per order for night and day orders since launch.",
"Which city has the most negative contribution margin per night order?",
"Night repeat rate: % of night customers placing 2 or more night orders.",
"Refund rate (refunded GMV as % of GMV) for night and day orders since launch.",
"How many duplicate order rows were removed?",
"How many raw rows have timestamps stamped in UTC?",
"Night orders per assigned user in free-delivery and control groups, and % lift."
]
ans = r["answers"].copy()
ans["question_text"] = questions
ans["sql_query"] = ans["query_id"].map(blocks)
ans = ans[["question", "question_text", "answer", "query_id", "sql_query"]]
ans.to_csv(DOCS / "answers_and_queries.csv", index=False)

# Create figure assets.
weekly = r["weekly"].copy()
fig, ax = plt.subplots(figsize=(8.2, 4.2))
ax.plot(weekly.week, weekly.control_per_user, marker="o", label="Control")
ax.plot(weekly.week, weekly.free_delivery_per_user, marker="o", label="Free delivery")
ax.set_xlabel("Week since launch")
ax.set_ylabel("Night orders per assigned user")
ax.set_title("Night orders per assigned user by experiment arm")
ax.set_xticks(weekly.week)
ax.legend(frameon=False)
ax.grid(alpha=.25)
fig.tight_layout(); fig.savefig(OUT / "weekly_experiment.png", dpi=180); plt.close(fig)

city_night = r["city_night"].copy().sort_values("cm_per_order")
fig, ax = plt.subplots(figsize=(8.2, 4.2))
ax.bar(city_night.city, city_night.cm_per_order)
ax.axhline(0, color="black", linewidth=1, linestyle="--")
ax.set_ylabel("Contribution margin per night order (Rs)")
ax.set_title("Night contribution margin by city")
ax.grid(axis="y", alpha=.25)
fig.tight_layout(); fig.savefig(OUT / "city_night_margin.png", dpi=180); plt.close(fig)

forecast = r["forecast"].copy()
weekly_total = r["since"].query("hour < 4").groupby("week").size().reindex(range(1, 9), fill_value=0)
fig, ax = plt.subplots(figsize=(8.2, 4.2))
ax.plot(weekly_total.index, weekly_total.values, marker="o", label="Observed")
ax.plot(forecast.week, forecast.forecast_night_orders, marker="o", linestyle="--", label="Linear trend forecast")
ax.set_xlabel("Week since launch")
ax.set_ylabel("Delivered night orders")
ax.set_title("Four-week directional night-demand forecast")
ax.legend(frameon=False); ax.grid(alpha=.25)
fig.tight_layout(); fig.savefig(OUT / "night_forecast.png", dpi=180); plt.close(fig)

# Metrics for report.
metrics = r["metrics"]
period = r["period_metrics"].set_index("period")
night = period.loc["Night"]; day = period.loc["Day"]
city_gmv = r["city_gmv"]
city_night = r["city_night"]
city_hourband = r["city_hourband"]
exp = r["experiment_summary"].set_index("metric")
random = r["randomization"]
users = r["experiment_users"]
weekly = r["weekly"]
forecast = r["forecast"]

# Group delivery fee compliance and bonus observational read.
since = r["since"]
fee_tab = since.groupby(["experiment_group", "period"]).agg(
    orders=("order_id", "size"), avg_delivery_fee=("delivery_fee", "mean"),
    zero_fee_share=("delivery_fee", lambda x: (x == 0).mean() * 100)
).reset_index()
night_customers = set(since.loc[since.hour < 4, "customer_id"])
active_customers = set(since.customer_id)
day_orders_user = since.loc[since.hour >= 4].groupby("customer_id").size()
night_user_day = day_orders_user.reindex(list(night_customers)).fillna(0)
day_only_user_day = day_orders_user.reindex(list(active_customers - night_customers)).fillna(0)
bonus_day_order_means = (float(night_user_day.mean()), float(day_only_user_day.mean()), float((night_user_day > 0).mean() * 100))

# Adjusted HC3 estimates, matching the customer-level experimental assignment.
import statsmodels.formula.api as smf
exp_users = r["experiment_users"].copy()
exp_users["treat"] = exp_users.experiment_group.eq("free_delivery").astype(int)
adjusted = {}
for outcome in ["converted_any", "order_count", "night_order_count", "cm_sum"]:
    mod = smf.ols(f"{outcome} ~ treat + C(city) + signup_age_days", data=exp_users).fit(cov_type="HC3")
    adjusted[outcome] = (float(mod.params["treat"]), float(mod.conf_int().loc["treat", 0]),
                         float(mod.conf_int().loc["treat", 1]), float(mod.pvalues["treat"]))

# Markdown report.
report_md = f'''# Zippto Night Owl - Decision Report\n\n**Data:** Zippto Night Owl v1.1, 3 Aug-22 Nov 2026. **Launch cohort:** 28 Sep-22 Nov 2026 IST.\n\n## Executive decision\n\nDo not continue a blanket free-delivery night rollout unchanged. Night orders build repeat usage and the free-delivery arm increases night frequency, but the night service is contribution-negative and the subsidy reduces contribution margin per assigned user. Retain only a tightly scoped, redesigned test with city-level margin guardrails.\n\n## Scorecard\n\n- Clean delivered orders, all weeks: **{metrics['delivered_orders_all']:,}**. Since launch: **{metrics['delivered_orders_since_launch']:,}**.\n- Night orders: **{metrics['night_orders_since_launch']:,} ({metrics['night_orders_since_launch']/metrics['delivered_orders_since_launch']*100:.2f}%)**.\n- Night/day AOV: **Rs {night.aov:,.2f} / Rs {day.aov:,.2f}**.\n- Night/day on-time: **{night.on_time_pct:.2f}% / {day.on_time_pct:.2f}%**.\n- Night/day contribution margin: **Rs {night.cm_per_order:,.2f} / Rs {day.cm_per_order:,.2f} per order**.\n- Night repeat rate: **{metrics['repeat_night_customers']:,}/{metrics['night_customers']:,} = {metrics['night_repeat_rate_pct']:.2f}%**.\n- Free-delivery lift in night orders per assigned user: **{metrics['experiment_night_lift_pct']:.2f}%**; contribution margin per assigned user falls by **Rs {abs(exp.loc['Contribution margin per assigned user','difference']):,.2f}**.\n\n## Data quality\n\n{metrics['raw_rows']:,} raw rows contained {metrics['duplicate_rows_removed']:,} excess duplicate order rows, {metrics['utc_rows']:,} UTC-stamped timestamps and {metrics['raw_city_variants']} city spellings/aliases. We converted UTC timestamps to IST, mapped city via store_id to the store master, deduplicated by order_id, removed {metrics['unique_test_orders']:,} unique test orders and linked {metrics['refund_rows_unique']:,} negative refund rows to delivered orders.\n\nThe final all-period event table (after dedupe and test exclusion) has {len(r['clean_events']):,} rows: {len(r['delivered_all']):,} delivered, {len(r['refunds']):,} refund, and {int(r['clean_events'].status.eq('CANCELLED').sum()):,} cancelled. Every refund row links to a delivered base order.\n\n## Contribution margin\n\nThe supplied formula is **22% x (GMV - discount) + delivery fee - rider cost - packaging - night store cost**. The 16 night-enabled stores incur Rs 2,300 each for each of 56 nights, for **Rs {metrics['night_store_cost_total']:,.0f}**. We enumerated {metrics['store_night_cells']} store-night cells; {metrics['active_store_nights']} had orders and {metrics['empty_store_nights']} were empty.\n\n### Night CM by city\n\n{city_night[['city','orders','night_store_cost','contribution_margin','cm_per_order']].to_markdown(index=False)}\n\n## Experiment\n\nAssignment: {metrics['experiment_treatment_users']:,} free-delivery and {metrics['experiment_control_users']:,} control users. City balance p={metrics['city_randomization_p']:.3f}; signup-month balance p={metrics['signup_month_randomization_p']:.3f}. Signup tenure differs by around 3 days (SMD {metrics['signup_age_smd']:.3f}, p={metrics['signup_age_randomization_p']:.3f}), small in standardized magnitude.\n\nThe treatment generates {metrics['night_orders_per_user_treatment']:.4f} vs {metrics['night_orders_per_user_control']:.4f} night orders per assigned user (+{metrics['experiment_night_lift_pct']:.2f}%). However, any-order conversion and AOV are not statistically different, while contribution margin per assigned user is lower by Rs {abs(exp.loc['Contribution margin per assigned user','difference']):.2f} (95% CI Rs {exp.loc['Contribution margin per assigned user','ci_low']:.2f} to Rs {exp.loc['Contribution margin per assigned user','ci_high']:.2f}).\n\n## AI judgment\n\nAI assisted with drafting the analytical workflow, SQL, dashboard and interpretation. I checked the result against source row counts, deduped keys, mirrored UTC/IST pairs, store master city values, refund link coverage and the 896-cell night store ledger. An early raw-city aggregation showed 13 apparent cities; a store_id join corrected this to four canonical cities.\n\n## Bonus\n\nAn eight-week linear trend extrapolation projects {int(forecast.forecast_night_orders.sum()):,} night orders over the next four weeks. This is directional only: there are only eight weekly points and the treatment effect decays over the observed period.\n'''
(DOCS / "report.md").write_text(report_md)

# Styles / PDF helpers.
styles = getSampleStyleSheet()
styles.add(ParagraphStyle(name="CoverTitle", parent=styles["Title"], fontName="Helvetica-Bold", fontSize=27, leading=32, textColor=colors.HexColor("#132238"), spaceAfter=8))
styles.add(ParagraphStyle(name="SubTitle", parent=styles["Normal"], fontSize=10.5, leading=15, textColor=colors.HexColor("#566477"), spaceAfter=12))
styles.add(ParagraphStyle(name="H1x", parent=styles["Heading1"], fontName="Helvetica-Bold", fontSize=17, leading=21, textColor=colors.HexColor("#132238"), spaceBefore=3, spaceAfter=9))
styles.add(ParagraphStyle(name="H2x", parent=styles["Heading2"], fontName="Helvetica-Bold", fontSize=11.5, leading=14, textColor=colors.HexColor("#176B72"), spaceBefore=8, spaceAfter=5))
styles.add(ParagraphStyle(name="Bodyx", parent=styles["BodyText"], fontSize=8.8, leading=12.2, textColor=colors.HexColor("#273444"), spaceAfter=6))
styles.add(ParagraphStyle(name="Smallx", parent=styles["BodyText"], fontSize=7.3, leading=9.5, textColor=colors.HexColor("#3D4A5C"), spaceAfter=2))
styles.add(ParagraphStyle(name="Tinyx", parent=styles["BodyText"], fontName="Courier", fontSize=6.1, leading=7.5, textColor=colors.HexColor("#283747"), wordWrap="CJK"))
styles.add(ParagraphStyle(name="Memo", parent=styles["BodyText"], fontSize=9.4, leading=13.2, textColor=colors.HexColor("#273444"), spaceAfter=7))
styles.add(ParagraphStyle(name="TableHead", parent=styles["BodyText"], fontName="Helvetica-Bold", fontSize=7.2, leading=8.5, textColor=colors.white))
styles.add(ParagraphStyle(name="TableCell", parent=styles["BodyText"], fontSize=7.0, leading=8.6, textColor=colors.HexColor("#273444")))
styles.add(ParagraphStyle(name="TableCellSmall", parent=styles["BodyText"], fontSize=6.4, leading=7.8, textColor=colors.HexColor("#273444")))

PAGE_W, PAGE_H = A4

def P(text, style="Bodyx"):
    return Paragraph(str(text).replace("&", "&amp;"), styles[style])

def money(x): return f"Rs {x:,.2f}"
def pct(x): return f"{x:.2f}%"

def header_footer(canvas, doc):
    canvas.saveState()
    if doc.page > 1:
        canvas.setStrokeColor(colors.HexColor("#D8E0E8"))
        canvas.line(17*mm, PAGE_H-13*mm, PAGE_W-17*mm, PAGE_H-13*mm)
        canvas.setFont("Helvetica", 7)
        canvas.setFillColor(colors.HexColor("#64748B"))
        canvas.drawString(17*mm, PAGE_H-10*mm, "ZIPPTO NIGHT OWL | DECISION REPORT")
    canvas.setStrokeColor(colors.HexColor("#D8E0E8"))
    canvas.line(17*mm, 13*mm, PAGE_W-17*mm, 13*mm)
    canvas.setFont("Helvetica", 7)
    canvas.setFillColor(colors.HexColor("#64748B"))
    canvas.drawString(17*mm, 8*mm, "Analysis from Zippto Night Owl v1.1 uploaded dataset")
    canvas.drawRightString(PAGE_W-17*mm, 8*mm, f"Page {doc.page}")
    canvas.restoreState()

def make_table(data, widths, header=True, font=7.0, padd=4):
    t = Table(data, colWidths=widths, repeatRows=1 if header else 0, hAlign="LEFT")
    cmds = [
        ("VALIGN", (0,0), (-1,-1), "TOP"),
        ("LEFTPADDING", (0,0), (-1,-1), padd), ("RIGHTPADDING", (0,0), (-1,-1), padd),
        ("TOPPADDING", (0,0), (-1,-1), padd), ("BOTTOMPADDING", (0,0), (-1,-1), padd),
        ("GRID", (0,0), (-1,-1), .35, colors.HexColor("#D9E2EC")),
    ]
    if header:
        cmds += [("BACKGROUND", (0,0), (-1,0), colors.HexColor("#17324D")),
                 ("TEXTCOLOR", (0,0), (-1,0), colors.white)]
        if len(data) > 1:
            cmds += [("ROWBACKGROUNDS", (0,1), (-1,-1), [colors.white, colors.HexColor("#F5F8FA")])]
    t.setStyle(TableStyle(cmds))
    return t

story=[]
# Page 1 - executive cover.
story += [Spacer(1, 22*mm), P("ZIPPTO NIGHT OWL", "Smallx"),
          P("Night delivery: habit or cash burn?", "CoverTitle"),
          P("Data Analyst (Gen AI) - Build | Decision report | Dataset v1.1", "SubTitle"),
          HRFlowable(width="100%", thickness=1.4, color=colors.HexColor("#176B72")), Spacer(1, 10*mm)]
callout = Table([[P("DECISION", "TableHead"), P("Do not scale blanket free delivery unchanged. Keep only a tightly scoped, redesigned city/time test with contribution-margin guardrails.", "Bodyx")]], colWidths=[28*mm, 142*mm])
callout.setStyle(TableStyle([("BACKGROUND",(0,0),(0,0),colors.HexColor("#176B72")),("BACKGROUND",(1,0),(1,0),colors.HexColor("#EAF3F3")),("BOX",(0,0),(-1,-1),.6,colors.HexColor("#B7CDD0")),("VALIGN",(0,0),(-1,-1),"MIDDLE"),("LEFTPADDING",(0,0),(-1,-1),8),("RIGHTPADDING",(0,0),(-1,-1),8),("TOPPADDING",(0,0),(-1,-1),10),("BOTTOMPADDING",(0,0),(-1,-1),10)]))
story += [callout, Spacer(1, 10*mm)]
score_data = [
    [P("CLEAN DELIVERED", "TableHead"), P("SINCE-LAUNCH NIGHT SHARE", "TableHead"), P("NIGHT CM / ORDER", "TableHead"), P("FREE-DELIVERY LIFT", "TableHead")],
    [P(f"{metrics['delivered_orders_all']:,}", "CoverTitle"), P(f"{metrics['night_orders_since_launch']/metrics['delivered_orders_since_launch']*100:.2f}%", "CoverTitle"), P(f"Rs {night.cm_per_order:.2f}", "CoverTitle"), P(f"+{metrics['experiment_night_lift_pct']:.2f}%", "CoverTitle")]
]
st = Table(score_data, colWidths=[42.5*mm]*4, rowHeights=[12*mm, 25*mm])
st.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#17324D")),("BACKGROUND",(0,1),(-1,1),colors.HexColor("#F2F6F8")),("GRID",(0,0),(-1,-1),.5,colors.HexColor("#D9E2EC")),("VALIGN",(0,0),(-1,-1),"MIDDLE"),("ALIGN",(0,0),(-1,-1),"CENTER")]))
story += [st, Spacer(1, 10*mm), P("The evidence", "H1x"),
          P(f"Night has meaningful repeat behavior ({metrics['night_repeat_rate_pct']:.2f}% of night customers place 2+ night orders) and better on-time performance ({night.on_time_pct:.2f}% vs {day.on_time_pct:.2f}% day). But average night baskets are smaller, refunds are higher, and the full night cost pool leaves night contribution at Rs {night.cm_per_order:.2f} per order.", "Bodyx"),
          P(f"The randomized waiver increases night orders per assigned user from {metrics['night_orders_per_user_control']:.4f} to {metrics['night_orders_per_user_treatment']:.4f}, but does not produce a detectable conversion or AOV gain. Contribution margin per assigned user is lower by Rs {abs(exp.loc['Contribution margin per assigned user','difference']):.2f}.", "Bodyx"),
          Spacer(1, 5*mm), P("Scope: all 16 weeks for Q1; 28 Sep-22 Nov 2026 IST for launch-period questions. All monetary values in Indian rupees.", "Smallx"), PageBreak()]

# Page 2 - data quality.
story += [P("1. Data quality and cleaning", "H1x"),
          P(f"The raw file contains {metrics['raw_rows']:,} rows. Cleaning happens in this order: normalize timestamps, standardize city from the store master, deduplicate `order_id`, remove test orders, then separate delivered orders, refunds and cancellations.", "Bodyx")]
dq_data=[[P("Issue", "TableHead"),P("Before", "TableHead"),P("After", "TableHead"),P("Affected / removed", "TableHead"),P("Fix", "TableHead")]]
for row in r["data_quality"].itertuples(index=False):
    dq_data.append([P(row.issue,"TableCell"),P(f"{row.before_count_or_values:,}" if isinstance(row.before_count_or_values,(int,np.integer)) else str(row.before_count_or_values),"TableCell"),P(f"{row.after_count_or_values:,}" if isinstance(row.after_count_or_values,(int,np.integer)) else str(row.after_count_or_values),"TableCell"),P(f"{row.rows_affected_or_removed:,}" if isinstance(row.rows_affected_or_removed,(int,np.integer)) else str(row.rows_affected_or_removed),"TableCell"),P(row.fix,"TableCellSmall")])
story += [make_table(dq_data,[31*mm,22*mm,22*mm,25*mm,70*mm]), Spacer(1, 5*mm), P("Final cleaned event counts", "H2x")]
status_rows = [[P("Event type","TableHead"),P("Rows after dedupe and test exclusion","TableHead")],
               [P("Delivered","TableCell"),P(f"{len(r['delivered_all']):,}","TableCell")],
               [P("Refunded (negative GMV rows)","TableCell"),P(f"{len(r['refunds']):,}","TableCell")],
               [P("Cancelled","TableCell"),P(f"{int(r['clean_events'].status.eq('CANCELLED').sum()):,}","TableCell")],
               [P("All remaining events","TableCell"),P(f"{len(r['clean_events']):,}","TableCell")]]
story += [make_table(status_rows,[75*mm,95*mm]), Spacer(1, 4*mm),
          P("Timestamp treatment: 102,224 raw records end in Z and belong to legacy_pos; these were parsed as UTC and converted to Asia/Kolkata. The 238,025 unsuffixed app values were treated as IST. All 340,249 timestamps parsed successfully.", "Bodyx"),
          P("City treatment: 13 raw strings (Bengaluru/bengaluru/Bangalore/BLR; Mumbai/mumbai/Bombay; Gurugram/gurugram/Gurgaon; Hyderabad/hyderabad/Hyd) map to the four canonical store cities by store_id. The raw row count of city values changed is 102,359; after dedupe it is 101,201.", "Bodyx"), PageBreak()]

# Page 3 - 12 answers.
story += [P("2. The 12 business questions", "H1x"),
          P("The answer rows below map directly to Q01-Q12 in `queries.sql`. The downloadable project also includes `docs/answers_and_queries.csv`, with the exact DuckDB SQL text alongside each answer.", "Bodyx")]
answer_table=[[P("#","TableHead"),P("Answer","TableHead"),P("Query","TableHead")]]
for row in r["answers"].itertuples(index=False):
    answer_table.append([P(str(row.question),"TableCell"),P(row.answer,"TableCell"),P(row.query_id,"TableCell")])
story += [make_table(answer_table,[12*mm,143*mm,15*mm]), Spacer(1, 5*mm), P("How to reproduce", "H2x"),
          P("From the repository root: `pip install -r requirements.txt`, then `python src/run_pipeline.py`. The pipeline emits `data/processed/answers.csv`, cleaned delivered-order tables and all supporting aggregation tables. Use DuckDB to run `queries.sql` after the pipeline finishes.", "Bodyx"),
          P("Definitions: Night is 00:00 inclusive to 04:00 exclusive in IST. AOV uses gross GMV (not GMV net of discounts). Refund rate is positive refunded GMV divided by delivered-order GMV and is attributed to the original order's creation period.", "Bodyx"), PageBreak()]

# Page 4 - economics.
story += [P("3. Unit economics: night does not clear the hurdle", "H1x"),
          P(f"Night contributes Rs {night.cm_per_order:.2f} per order after store-night cost, while day contributes Rs {day.cm_per_order:.2f}. Night share is {metrics['night_orders_since_launch']/metrics['delivered_orders_since_launch']*100:.2f}% of delivered launch-period volume. Night AOV is {money(night.aov)} vs {money(day.aov)} by day.", "Bodyx"),
          Image(str(OUT / "city_night_margin.png"), width=165*mm, height=84*mm),
          P("Night margin by city", "H2x")]
city_tbl=[[P("City","TableHead"),P("Night orders","TableHead"),P("Net revenue","TableHead"),P("Rider","TableHead"),P("Packaging","TableHead"),P("Store cost","TableHead"),P("CM / order","TableHead")]]
for row in city_night.itertuples(index=False):
    city_tbl.append([P(row.city,"TableCell"),P(f"{row.orders:,}","TableCell"),P(f"{row.net_revenue:,.0f}","TableCell"),P(f"{row.rider_cost:,.0f}","TableCell"),P(f"{row.packaging_cost:,.0f}","TableCell"),P(f"{row.night_store_cost:,.0f}","TableCell"),P(f"{row.cm_per_order:,.2f}","TableCell")])
story += [make_table(city_tbl,[26*mm,20*mm,26*mm,21*mm,21*mm,23*mm,23*mm]), Spacer(1, 4*mm), P("City x hour-band CM per order (Rs)","H2x")]
hb_tbl=[[P("City","TableHead"),P("Night 00-03","TableHead"),P("Morning 04-11","TableHead"),P("Afternoon 12-17","TableHead"),P("Evening 18-23","TableHead")]]
for city in ["Bengaluru","Mumbai","Gurugram","Hyderabad"]:
    g=city_hourband[city_hourband.city==city].set_index("hour_band")
    vals=[city]+[f"{g.loc[b,'cm_per_order']:.2f}" for b in ["Night (00-03)","Morning (04-11)","Afternoon (12-17)","Evening (18-23)"]]
    hb_tbl.append([P(vals[0],"TableCell")]+[P(x,"TableCell") for x in vals[1:]])
story += [make_table(hb_tbl,[27*mm,35*mm,35*mm,35*mm,35*mm]), Spacer(1, 3*mm),
          P(f"The night fixed-cost pool is Rs {metrics['night_store_cost_total']:,.0f}: 16 night-enabled stores x 56 nights x Rs 2,300. The full store-night ledger checks 896 cells; all 896 have at least one eligible order in this extract. The allocation still enumerates the full grid, so zero-order store-nights would remain in the cost pool if present.", "Smallx"), PageBreak()]

# Page 5 - experiment.
story += [P("4. Experiment: more night frequency, worse contribution", "H1x"),
          P(f"The randomization unit is customer ({metrics['experiment_treatment_users']:,} free-delivery; {metrics['experiment_control_users']:,} control). The group split is 50.23% / 49.77%. City assignment is balanced (chi-square p={metrics['city_randomization_p']:.3f}) and signup-month composition has no clear imbalance (p={metrics['signup_month_randomization_p']:.3f}). Signup tenure differs by about 3.0 days (SMD={metrics['signup_age_smd']:.3f}, p={metrics['signup_age_randomization_p']:.3f}); the magnitude is small and city/signup-age adjusted estimates are included below.", "Bodyx"),
          P("Primary experiment readout", "H2x")]
exp_table=[[P("Metric","TableHead"),P("Control","TableHead"),P("Free delivery","TableHead"),P("Difference (95% CI)","TableHead"),P("p-value","TableHead")]]
for metric_name in ["Any-order conversion","Night conversion","All delivered orders per assigned user","Night orders per assigned user","Day orders per assigned user","Order-weighted AOV","Night order-weighted AOV","Contribution margin per assigned user"]:
    row=exp.loc[metric_name]
    if "conversion" in metric_name.lower():
        c=f"{row.control*100:.2f}%"; t=f"{row.free_delivery*100:.2f}%"; d=f"{(row.difference)*100:+.2f} pp [{row.ci_low*100:+.2f}, {row.ci_high*100:+.2f}]"
    elif "AOV" in metric_name:
        c=f"Rs {row.control:.2f}"; t=f"Rs {row.free_delivery:.2f}"; d=f"Rs {row.difference:+.2f} [{row.ci_low:+.2f}, {row.ci_high:+.2f}]"
    elif "margin" in metric_name.lower():
        c=f"Rs {row.control:.2f}"; t=f"Rs {row.free_delivery:.2f}"; d=f"Rs {row.difference:+.2f} [{row.ci_low:+.2f}, {row.ci_high:+.2f}]"
    else:
        c=f"{row.control:.4f}"; t=f"{row.free_delivery:.4f}"; d=f"{row.difference:+.4f} [{row.ci_low:+.4f}, {row.ci_high:+.4f}]"
    exp_table.append([P(metric_name,"TableCellSmall"),P(c,"TableCellSmall"),P(t,"TableCellSmall"),P(d,"TableCellSmall"),P(f"{row.p_value:.3g}","TableCellSmall")])
story += [make_table(exp_table,[48*mm,23*mm,25*mm,53*mm,18*mm]), Spacer(1, 2*mm),
          P(f"Covariate-adjusted HC3 OLS (city + signup tenure): any-order conversion {adjusted['converted_any'][0]*100:+.2f} pp (95% CI {adjusted['converted_any'][1]*100:+.2f} to {adjusted['converted_any'][2]*100:+.2f}; p={adjusted['converted_any'][3]:.3g}); all orders/user {adjusted['order_count'][0]:+.3f} (CI {adjusted['order_count'][1]:+.3f} to {adjusted['order_count'][2]:+.3f}; p={adjusted['order_count'][3]:.3g}); night orders/user {adjusted['night_order_count'][0]:+.4f} (CI {adjusted['night_order_count'][1]:+.4f} to {adjusted['night_order_count'][2]:+.4f}; p={adjusted['night_order_count'][3]:.3g}); CM/user Rs {adjusted['cm_sum'][0]:+.2f} (CI Rs {adjusted['cm_sum'][1]:+.2f} to {adjusted['cm_sum'][2]:+.2f}; p={adjusted['cm_sum'][3]:.3g}).", "Smallx"),
          P("Novelty / durability check", "H2x"), Image(str(OUT / "weekly_experiment.png"), width=155*mm, height=78*mm)]
weekly_tbl=[[P("Week","TableHead"),P("Control night orders/user","TableHead"),P("Free-delivery night orders/user","TableHead"),P("Lift","TableHead")]]
for row in weekly.itertuples(index=False):
    weekly_tbl.append([P(str(row.week),"TableCell"),P(f"{row.control_per_user:.4f}","TableCell"),P(f"{row.free_delivery_per_user:.4f}","TableCell"),P(f"{row.lift_pct:+.1f}%","TableCell")])
story += [make_table(weekly_tbl,[18*mm,48*mm,62*mm,30*mm]), Spacer(1, 3*mm),
          P("Observed relative lift fades from +36.6% in week 1 to approximately zero in week 8. All-order conversion is unchanged (89.50% vs 89.46%; p=0.891), night conversion is not statistically different (21.53% vs 21.18%; p=0.377), and night AOV does not move detectably (Rs 475.54 vs Rs 474.54; bootstrap 95% CI for difference: Rs -4.35 to Rs +6.25; p=0.727).", "Smallx"), PageBreak()]

# Page 6 - one-page CFO memo.
story += [P("5. CFO MEMO | One-page decision", "H1x"),
          P("To: Chief Financial Officer | Date: 27 December 2026 | Subject: Night Owl economics and free-delivery experiment", "SubTitle"),
          P("DECISION", "H2x"),
          P("Do not scale the blanket midnight-to-4 AM free-delivery offer unchanged. Keep the service as a targeted, controlled test only after re-pricing and city/time-slot redesign. Pause or materially rework Hyderabad and Gurugram first; Bengaluru and Mumbai are closer to break-even but are not yet positive after the full store cost pool.", "Memo"),
          P("Three pieces of evidence", "H2x"),
          P("1. The night service loses money at the order level. Across 29,343 night orders (16.89% of launch-period delivered volume), CM is Rs -21.52/order after rider, packaging and Rs 2.061m of fixed night-store costs. Day CM is Rs +97.17/order. Night AOV is Rs 475.08 versus Rs 575.30 by day; night refund rate is 2.72% versus 1.81%.", "Memo"),
          P("2. The waiver buys frequency, not profitable conversion. Free delivery raises night orders per assigned user from 0.6501 to 0.7467 (+14.85%; difference +0.0966, 95% CI +0.0670 to +0.1262; p<0.001). Any-order conversion is effectively flat (89.50% vs 89.46%; p=0.891), AOV is flat, and contribution margin per assigned user falls by Rs 14.16 (95% CI -Rs 20.39 to -Rs 7.93; p<0.001). The treatment waives the night delivery fee (Rs 0 vs Rs 25 in control), explaining a direct revenue cost.", "Memo"),
          P("3. City and novelty patterns argue against a blanket rollout. Night CM/order is Rs -52.14 in Hyderabad and Rs -50.65 in Gurugram, versus Rs -1.77 in Bengaluru and Rs -9.41 in Mumbai. The relative night-order lift falls from +36.6% in week 1 to approximately zero in week 8.", "Memo"),
          P("Recommended actions", "H2x"),
          P("- Stop broad fee waivers as the default. Test a minimum basket, dynamic night delivery fee, or targeted threshold that recovers the waived fee without erasing incremental frequency.\n- Suspend Hyderabad and Gurugram night subsidy pending density, rider-cost and basket-size changes. Retest Bengaluru and Mumbai only with a per-store-night break-even gate.\n- Continue tracking treatment vs control at customer level for another cohort; pre-register conversion, frequency, AOV and contribution margin per assigned user, and do not use week-1 novelty as the steady-state forecast.", "Memo"),
          P("Risks and caveats", "H2x"),
          P("Eight weeks is short for lifetime-value or long-run habit conclusions. Signup tenure has a small but detectable randomized-arm imbalance (SMD -0.026), although city is balanced and covariate-adjusted estimates are consistent. Contribution margin follows the supplied 22% take-rate formula, which does not explicitly deduct refunds; a sensitivity that subtracts 22% of refunded GMV takes night CM to Rs -24.36/order, strengthening rather than changing the decision. Rider and store costs are treated as fixed inputs from the supplied cost sheet.", "Memo"), PageBreak()]

# Page 7 - AI, bonus, definitions.
story += [P("6. AI judgment, bonus and interpretation notes", "H1x"),
          P("Where AI helped", "H2x"),
          P("AI assisted with translating the brief into a reproducible cleaning sequence, drafting SQL queries, structuring the Streamlit dashboard, and checking the experimental interpretation. The final pipeline is deterministic and uses the uploaded source files; AI-generated interpretations were not accepted without reconciliation.", "Bodyx"),
          P("How the result was checked", "H2x"),
          P("- Raw row counts, distinct order IDs and duplicate excess were recomputed directly from orders.csv.\n- A mirrored UTC/IST duplicate pair was checked after conversion: both timestamps resolve to the same local instant.\n- All order store IDs matched stores.csv; city labels were replaced by the authoritative store city.\n- All 10,005 unique negative refund rows linked to one delivered base order after removing the -R suffix.\n- The 896 night-enabled store-night cells were enumerated and their fixed costs reconciled to Rs 2,060,800.", "Bodyx"),
          P("One place AI was wrong", "H2x"),
          P("An initial exploratory group-by used the raw order city string. It produced 13 apparent city groups, because values such as BLR, Bangalore, Bombay, Gurgaon and Hyd were treated as separate cities. This was caught by comparing the output to the four-city store master and corrected with a store_id join. The corrected four-city ranking is used throughout this report.", "Bodyx"),
          P("Bonus: day ordering by night-user cohort", "H2x"),
          P(f"Among customers with at least one delivered order since launch, night buyers average {bonus_day_order_means[0]:.2f} day orders per customer, compared with {bonus_day_order_means[1]:.2f} among active day-only customers; {bonus_day_order_means[2]:.1f}% of night buyers also place a day order. This is observational and should not be interpreted causally. The randomized offer itself does not materially increase day orders per assigned user (difference +{exp.loc['Day orders per assigned user','difference']:.3f}; 95% CI {exp.loc['Day orders per assigned user','ci_low']:.3f} to {exp.loc['Day orders per assigned user','ci_high']:.3f}; p={exp.loc['Day orders per assigned user','p_value']:.3f}).", "Bodyx"),
          P("Bonus: four-week night demand forecast", "H2x"),
          Image(str(OUT / "night_forecast.png"), width=155*mm, height=78*mm),
          P(f"A simple linear trend across eight observed weeks forecasts {int(forecast.forecast_night_orders.sum()):,} night orders in the next four weeks: {', '.join(str(int(x)) for x in forecast.forecast_night_orders)} per week. This is directional only; eight weekly points are insufficient for a robust seasonal forecast and the offer's novelty lift is decaying.", "Smallx"),
          P("Margin definition caveat", "H2x"),
          P(f"The supplied formula for net revenue is 22% x (GMV - discount) + delivery_fee. Refunds are included in net GMV/refund-rate analysis but are not an explicit component of the prescribed margin formula. If 22% of refunds is also treated as lost commission, night CM becomes Rs { (night.contribution_margin - .22*night.refund_gmv)/night.orders:.2f}/order and day CM becomes Rs { (day.contribution_margin - .22*day.refund_gmv)/day.orders:.2f}/order; the decision is unchanged.", "Smallx"), PageBreak()]

# Appendix SQL, 3 queries/page.
story += [P("Appendix A. SQL used for the 12 answers", "H1x"),
          P("The queries below run in DuckDB after the Python pipeline creates the processed tables. The complete copyable SQL and answer mapping is also in `docs/answers_and_queries.csv`.", "Bodyx")]
for idx, (qid, query) in enumerate(blocks.items()):
    story.append(P(f"{qid}", "H2x"))
    # Wrap SQL lines and HTML escape for Paragraph.
    qhtml = "<br/>".join([line.replace("&","&amp;").replace("<","&lt;").replace(">","&gt;").replace(" ", "&nbsp;") for line in query.splitlines()])
    code = Paragraph(qhtml, styles["Tinyx"])
    story.append(code)
    story.append(Spacer(1, 4*mm))
    if idx in [3,7]:
        story.append(PageBreak())

pdf_path = DOCS / "report.pdf"
doc = SimpleDocTemplate(str(pdf_path), pagesize=A4, rightMargin=17*mm, leftMargin=17*mm,
                        topMargin=19*mm, bottomMargin=18*mm, title="Zippto Night Owl - Decision Report",
                        author="Zippto Night Owl Data Analysis")
doc.build(story, onFirstPage=header_footer, onLaterPages=header_footer)
print("Generated", pdf_path)
print("Generated", DOCS / "answers_and_queries.csv")
