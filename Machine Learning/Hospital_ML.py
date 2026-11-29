import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix,
    ConfusionMatrixDisplay
)

sns.set_theme(style="whitegrid")
RANDOM_STATE = 42


# =========================
# 1. Load Data
# =========================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "Data", "dbo_Hospital_Clean.csv")

df = pd.read_csv(DATA_PATH, encoding="utf-8-sig")

OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

for c in ["VisitDate", "ActualArrivalTime", "ProviderStartTime"]:
    df[c] = pd.to_datetime(df[c])

df["VisitDate"] = df["VisitDate"].dt.normalize()

print("Dataset Shape:", df.shape)


# =========================
# 2. Helper Functions
# =========================

def reg_metrics(y, p):
    return {
        "MAE": mean_absolute_error(y, p),
        "RMSE": np.sqrt(mean_squared_error(y, p)),
        "R2": r2_score(y, p)
    }


def show_regression(y, p, title):
    plt.figure(figsize=(6, 4))
    plt.scatter(y, p, alpha=.4)
    lim = [0, max(y.max(), np.max(p))]
    plt.plot(lim, lim, "r--")
    plt.xlabel("Actual")
    plt.ylabel("Predicted")
    plt.title(title)
    plt.tight_layout()
    plt.show()


# =====================================================
# PROBLEM 1: Predict Patient Waiting Time
# Regression
# =====================================================

cat_cols = [
    "Department", "AppointmentType", "InsuranceType",
    "ArrivalMethod", "ReasonForVisit", "AgeGroup", "BookingType"
]

num_cols = [
    "ArrivalHour", "ArrivalDayOfWeek", "IsWeekend",
    "ArrivalDelayTime", "FacilityOccupancyRate",
    "ProvidersOnShift", "NursesOnShift", "StaffToPatientRatio"
]

X = pd.get_dummies(
    df[cat_cols + num_cols],
    columns=cat_cols,
    drop_first=True
).astype(float)

y = df["TotalWaitingTime"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=.2, random_state=RANDOM_STATE
)

models1 = {
    "Linear Regression": LinearRegression(),
    "Decision Tree": DecisionTreeRegressor(
        max_depth=5, min_samples_leaf=30,
        random_state=RANDOM_STATE
    )
}

predictions1 = {}

for name, model in models1.items():
    model.fit(X_train, y_train)
    predictions1[name] = model.predict(X_test)

predictions1["Baseline"] = np.full(len(y_test), y_train.mean())

res1 = pd.DataFrame({
    name: reg_metrics(y_test, p)
    for name, p in predictions1.items()
}).T.round(3)

print("\nProblem 1 - Waiting Time Results")
print(res1)

best1 = res1["MAE"].idxmin()
pred1 = predictions1[best1]

print("\nBest Model:", best1)

show_regression(y_test, pred1, "Actual vs Predicted Waiting Time")

# Feature importance
imp = pd.Series(
    models1["Decision Tree"].feature_importances_,
    index=X.columns
).nlargest(8)

imp.sort_values().plot.barh(figsize=(7, 4))
plt.title("Top Waiting Time Factors - Decision Tree")
plt.tight_layout()
plt.show()


# =====================================================
# PROBLEM 2: Long Waiting Time Prediction
# Classification
# =====================================================

yc = df["LongWait"]

Xc_train, Xc_test, yc_train, yc_test = train_test_split(
    X, yc, test_size=.2, random_state=RANDOM_STATE,
    stratify=yc
)

models2 = {
    "Logistic Regression": make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=2000)
    ),
    "Decision Tree": DecisionTreeClassifier(
        max_depth=5, min_samples_leaf=30,
        random_state=RANDOM_STATE
    )
}

results2 = {}

for name, model in models2.items():
    model.fit(Xc_train, yc_train)

    p = model.predict(Xc_test)
    prob = model.predict_proba(Xc_test)[:, 1]

    results2[name] = {
        "Accuracy": accuracy_score(yc_test, p),
        "Precision": precision_score(yc_test, p),
        "Recall": recall_score(yc_test, p),
        "F1": f1_score(yc_test, p),
        "ROC-AUC": roc_auc_score(yc_test, prob)
    }

res2 = pd.DataFrame(results2).T.round(3)

print("\nProblem 2 - Long Wait Results")
print(res2)

best2 = res2["ROC-AUC"].idxmax()
clf = models2[best2]

print("\nBest Model:", best2)

ConfusionMatrixDisplay(
    confusion_matrix(yc_test, clf.predict(Xc_test)),
    display_labels=["Normal", "Long"]
).plot(cmap="Blues")

plt.title("Long Wait Confusion Matrix")
plt.tight_layout()
plt.show()

prob = clf.predict_proba(Xc_test)[:, 1]

risk = pd.cut(
    prob, [0, .33, .66, 1],
    labels=["Low", "Medium", "High"],
    include_lowest=True
)

risk_summary = pd.DataFrame({
    "Risk": risk,
    "Actual Long Wait": yc_test.values
}).groupby("Risk", observed=False).agg(
    Patients=("Actual Long Wait", "size"),
    Long_Wait_Rate=("Actual Long Wait", "mean")
).round(3)

print("\nRisk Groups")
print(risk_summary)


# =====================================================
# PROBLEM 3: Patient Demand per Department
# Regression
# =====================================================

hours = range(7, 17)

dates = pd.date_range(
    df["VisitDate"].min(),
    df["VisitDate"].max()
)

departments = df["Department"].dropna().unique()

grid = pd.MultiIndex.from_product(
    [departments, dates, hours],
    names=["Department", "VisitDate", "ArrivalHour"]
).to_frame(index=False)

cnt = df.groupby(
    ["Department", "VisitDate", "ArrivalHour"]
).size().rename("Arrivals").reset_index()

dem = grid.merge(
    cnt,
    how="left",
    on=["Department", "VisitDate", "ArrivalHour"]
)

dem["Arrivals"] = dem["Arrivals"].fillna(0)

dem["DayOfWeek"] = dem["VisitDate"].dt.dayofweek
dem["IsWeekend"] = (dem["DayOfWeek"] >= 5).astype(int)
dem["Month"] = dem["VisitDate"].dt.month
dem["WeekOfYear"] = dem["VisitDate"].dt.isocalendar().week.astype(int)

# Demand charts
fig, ax = plt.subplots(1, 3, figsize=(14, 4))

dem.groupby("ArrivalHour")["Arrivals"].mean().plot.bar(ax=ax[0])
ax[0].set_title("Average Arrivals by Hour")

dem.groupby("DayOfWeek")["Arrivals"].mean().plot.bar(ax=ax[1])
ax[1].set_title("Average Arrivals by Weekday")

dem.groupby("VisitDate")["Arrivals"].sum().plot(ax=ax[2])
ax[2].set_title("Daily Arrivals")

plt.tight_layout()
plt.show()

# Time-based split
cut = dates[int(len(dates) * .75)]

tr = dem[dem["VisitDate"] < cut].copy()
te = dem[dem["VisitDate"] >= cut].copy()

features3 = [
    "Department", "ArrivalHour", "DayOfWeek",
    "IsWeekend", "Month", "WeekOfYear"
]

Xd_tr = pd.get_dummies(
    tr[features3],
    columns=["Department", "ArrivalHour", "DayOfWeek"],
    drop_first=True
).astype(float)

Xd_te = pd.get_dummies(
    te[features3],
    columns=["Department", "ArrivalHour", "DayOfWeek"],
    drop_first=True
).astype(float).reindex(
    columns=Xd_tr.columns, fill_value=0
)

models3 = {
    "Linear Regression": LinearRegression(),
    "Decision Tree": DecisionTreeRegressor(
        max_depth=4, min_samples_leaf=10,
        random_state=RANDOM_STATE
    )
}

predictions3 = {}

for name, model in models3.items():
    model.fit(Xd_tr, tr["Arrivals"])
    predictions3[name] = model.predict(Xd_te)

# Baseline: average arrivals per department and hour
avg = tr.groupby(
    ["Department", "ArrivalHour"]
)["Arrivals"].mean()

keys = pd.MultiIndex.from_frame(
    te[["Department", "ArrivalHour"]]
)

base = pd.Series(
    avg.reindex(keys).to_numpy(),
    index=te.index
).fillna(tr["Arrivals"].mean())

predictions3["Baseline"] = base.to_numpy()

res3 = pd.DataFrame({
    name: reg_metrics(te["Arrivals"], p)
    for name, p in predictions3.items()
}).T.round(3)

print("\nProblem 3 - Demand Results")
print(res3)

best3 = res3["MAE"].idxmin()
p3 = predictions3[best3]

print("\nBest Model:", best3)

te["Predicted"] = p3

daily = te.groupby("VisitDate")[
    ["Arrivals", "Predicted"]
].sum()

daily.plot(figsize=(10, 4), marker="o")
plt.title("Actual vs Predicted Daily Arrivals")
plt.tight_layout()
plt.show()

# Peak hours per department
peak = dem.groupby(
    ["Department", "ArrivalHour"]
)["Arrivals"].mean().round(2).to_frame("Average Arrivals")

mx = peak.groupby(level="Department")[
    "Average Arrivals"
].transform("max")

peak["Level"] = np.where(
    peak["Average Arrivals"] < .8 * mx,
    "Low", "Busy"
)

rank = peak.groupby(level="Department")[
    "Average Arrivals"
].rank(method="first", ascending=False)

peak.loc[rank <= 3, "Level"] = "Peak"

print("\nDepartment Demand Profile")
print(peak)


# =====================================================
# PROBLEM 4: Patient Flow Bottlenecks
# Descriptive Analytics
# =====================================================

stages = {
    "CheckInToNurseTime": "Check-in to Nurse",
    "NurseToTriageCompleteTime": "Nurse to Triage",
    "TriageToProviderStartTime": "Triage to Doctor (WAIT)",
    "ConsultationDurationTime": "Consultation",
    "ProviderEndToTestsCompleteTime": "Doctor to Tests",
    "TestsToDischargeTime": "Tests to Discharge"
}

st = df[list(stages)].rename(columns=stages)

summary = pd.DataFrame({
    "Average": st.mean(),
    "Median": st.median(),
    "90th Percentile": st.quantile(.9)
})

summary["% of selected stages"] = (
    summary["Average"] / summary["Average"].sum() * 100
)

print("\nProblem 4 - Journey Stages")
print(summary.round(1))

summary["Average"].sort_values().plot.barh(
    figsize=(8, 4), color="#e76f51"
)

plt.title("Average Time per Patient Journey Stage")
plt.tight_layout()
plt.show()

# Department bottlenecks
dept = df.groupby("Department")[list(stages)].mean()
dept = dept.rename(columns=stages)

plt.figure(figsize=(10, 5))
sns.heatmap(dept, annot=True, fmt=".0f", cmap="YlOrRd")
plt.title("Average Stage Time by Department")
plt.tight_layout()
plt.show()

# Department and arrival hour
hour_dept = df.pivot_table(
    index="Department",
    columns="ArrivalHour",
    values="TotalWaitingTime",
    aggfunc="mean"
)

plt.figure(figsize=(10, 5))
sns.heatmap(hour_dept, annot=True, fmt=".0f", cmap="YlOrRd")
plt.title("Waiting Time: Department vs Arrival Hour")
plt.tight_layout()
plt.show()

# Department ranking
ranking = df.groupby("Department").agg(
    Average_Wait=("TotalWaitingTime", "mean"),
    Long_Wait_Rate=("LongWait", "mean"),
    Visits=("LongWait", "size")
).sort_values("Average_Wait", ascending=False)

ranking["Long_Wait_Rate"] *= 100

print("\nDepartment Bottleneck Ranking")
print(ranking.round(2))

# Triage and occupancy analysis
print("\nWaiting Time by Triage")
print(
    df.groupby("TriageCategory")["TotalWaitingTime"]
    .agg(["mean", "count"]).round(1)
)

print("\nWaiting Time by Occupancy")
print(
    df.groupby(
        pd.cut(df["FacilityOccupancyRate"], [0, .3, .5, .7, .9, 1])
    )["TotalWaitingTime"].mean().round(1)
)

# Long wait hotspots
hot = df.pivot_table(
    index="Department",
    columns="TriageCategory",
    values="LongWait",
    aggfunc="mean"
) * 100

plt.figure(figsize=(9, 5))
sns.heatmap(hot, annot=True, fmt=".0f", cmap="YlOrRd")
plt.title("Long Waiting Rate by Department and Triage (%)")
plt.tight_layout()
plt.show()


# # BUSINESS INTERPRETATION & HOSPITAL DECISIONS
# Everything below is calculated from the data and from the model results above.

def _title(t):
    print("\n" + "=" * 70)
    print(t)
    print("=" * 70)


def _pct(x):
    return f"{x * 100:.0f}%"


triage_order = [t for t in ["Immediate", "Emergency", "Urgent", "Semi-urgent", "Non-urgent"] if t in df["TriageCategory"].dropna().unique()]
_wait_by_triage = df.groupby("TriageCategory")["TotalWaitingTime"].mean().reindex(triage_order)
_long_by_triage = df.groupby("TriageCategory")["LongWait"].mean().reindex(triage_order)
_long_share = df[df["LongWait"] == 1]["TriageCategory"].value_counts(normalize=True)
_dept_wait = df.groupby("Department")["TotalWaitingTime"].mean().sort_values(ascending=False)
dept_demand = df.groupby("Department").size().sort_values(ascending=False).to_frame("Total visits")

_op_cols = ["FacilityOccupancyRate", "ProvidersOnShift", "NursesOnShift",
            "StaffToPatientRatio", "ArrivalHour"]
_op_corr = df[_op_cols + ["TotalWaitingTime"]].corr()["TotalWaitingTime"].drop("TotalWaitingTime")


# ---------- Problem 1 ----------
_title("PROBLEM 1 - Waiting Time: what it means & hospital decisions")

_mae_best = res1.loc[best1, "MAE"]
_mae_base = res1.loc["Baseline", "MAE"]
_gain = (_mae_base - _mae_best) / _mae_base * 100

print("WHAT THE DATA SAYS")
print(f"- Average wait before seeing a doctor = {df['TotalWaitingTime'].mean():.0f} min "
      f"(median {df['TotalWaitingTime'].median():.0f}, 90th percentile {df['TotalWaitingTime'].quantile(.9):.0f}).")
print("- Average wait by triage level (min):")
for t, v in _wait_by_triage.items():
    print(f"    {t:<12}: {v:.0f}")
print(f"- Best model: {best1} | typical error = +/-{_mae_best:.0f} min "
      f"({_gain:.0f}% better than predicting the average, R2 = {res1.loc[best1, 'R2']:.2f}).")
if _gain < 5:
    print("  Note: the model is NOT clearly better than the simple average, "
          "so its predictions should not be used for decisions yet.")
else:
    print("  The model performs better than the simple average using information available at patient arrival.")

print("- Operational factors vs waiting time (correlation):")
for k, v in _op_corr.items():
    print(f"    {k:<24}: {v:+.2f}")
print("  Values close to 0 mean that factor barely changes the wait.")

print("\nHOSPITAL DECISIONS")
if _gain >= 5:
    print(f"1. Show the patient an expected waiting time at check-in (estimate only, error about {_mae_best:.0f} min).")
else:
    print("1. Do not publish model-based waiting times yet; use the average wait of each triage level instead.")
print(f"2. Gap between the slowest and fastest triage group = "
      f"{_wait_by_triage.max() - _wait_by_triage.min():.0f} min -> review how low-priority patients are queued.")
print("3. Do not rely only on adding staff: the staffing/occupancy columns have a weak "
      "relation with waiting time in this data.")


# ---------- Problem 2 ----------
_title("PROBLEM 2 - Long Waiting Time: what it means & hospital decisions")

_top2 = _long_share.head(2)

print("WHAT THE DATA SAYS")
print(f"- {_pct(df['LongWait'].mean())} of visits wait 60 min or more.")
print("- Long-wait rate by triage level:")
for t, v in _long_by_triage.items():
    print(f"    {t:<12}: {_pct(v)}")
print(f"- {_pct(_top2.sum())} of all long waits come from: {', '.join(_top2.index)}.")
print(f"- Best model: {best2} | ROC-AUC = {res2.loc[best2, 'ROC-AUC']:.2f} | "
      f"Recall = {res2.loc[best2, 'Recall']:.2f} (share of long waits the model catches).")
if res2.loc[best2, "ROC-AUC"] < 0.65:
    print("  Note: AUC is low, the model separates long/short waits only slightly better than a coin flip.")
elif res2.loc[best2, "ROC-AUC"] < 0.8:
    print("  The model is reasonable: useful as an early warning, not a perfect detector.")
else:
    print("  The model is strong at separating long and short waits.")

print("- Risk groups (from the model):")
print(risk_summary.to_string())
if (risk_summary["Patients"] == 0).any():
    _empty = ", ".join(risk_summary.index[risk_summary["Patients"] == 0].astype(str))
    print(f"  Note: the '{_empty}' group is empty, so the Low/Medium/High thresholds need adjusting.")

print("\nHOSPITAL DECISIONS")
print(f"1. Build a fast-track for {', '.join(_top2.index)} patients: they create most of the long waits.")
if res2.loc[best2, "ROC-AUC"] >= 0.65 and not (risk_summary["Patients"] == 0).any():
    print("2. Alert the reception when a new patient is predicted as high risk, "
          "so they can be redirected or informed early.")
else:
    print("2. Use the triage level itself as the early-warning rule until the model improves.")
print("3. Set a maximum waiting limit (e.g. 60 min) after which the case is escalated.")


# ---------- Problem 3 ----------
_title("PROBLEM 3 - Patient Demand: what it means & hospital decisions")

_daily = df.groupby("VisitDate").size()
_hourly = dem.groupby("ArrivalHour")["Arrivals"].sum() / len(dates)
_low_hours = _hourly[_hourly < 0.8 * _hourly.max()].index.tolist()
_busy_hours = _hourly[_hourly >= 0.8 * _hourly.max()].index.tolist()
_dept_visits = df["Department"].value_counts()
_wk = dem.groupby("IsWeekend")["Arrivals"].sum() / dem.groupby("IsWeekend")["VisitDate"].nunique()

print("WHAT THE DATA SAYS")
print(f"- Average daily visits = {_daily.mean():.0f} (min {_daily.min()}, max {_daily.max()}, "
      f"variation {_daily.std() / _daily.mean() * 100:.0f}%).")
print(f"- Busy hours (steady flow): {min(_busy_hours)}:00 - {max(_busy_hours) + 1}:00 "
      f"| Low hours: {_low_hours}.")
print(f"- Busiest department: {_dept_visits.index[0]} ({_dept_visits.iloc[0]} visits), "
      f"quietest: {_dept_visits.index[-1]} ({_dept_visits.iloc[-1]} visits).")
print(f"- Weekday vs weekend daily visits: {_wk.get(0, float('nan')):.0f} vs {_wk.get(1, float('nan')):.0f}.")
print(f"- Best model: {best3} (R2 = {res3.loc[best3, 'R2']:.2f}, MAE = {res3.loc[best3, 'MAE']:.2f} patients).")
if best3 == "Baseline" or res3.loc[best3, "R2"] < 0.1:
    print("  Note: per department per hour the counts are very small (mostly 0 or 1), so demand "
          "is almost random. The historical average is as good as the models.")

print("\nHOSPITAL DECISIONS")
print(f"1. Keep a steady staffing plan during {min(_busy_hours)}:00-{max(_busy_hours) + 1}:00; "
      "there is no strong peak that needs extra shifts.")
print(f"2. Use the low hours {_low_hours} for admin work, training, or fewer staff.")
print("3. Plan capacity at the whole-hospital level, not per department per hour.")
print("4. Re-run this model when more months of data are available (this data covers only one quarter).")


# ---------- Problem 4 ----------
_title("PROBLEM 4 - Patient Flow Bottlenecks: what it means & hospital decisions")

_avg = summary["Average"]
_top_stage = _avg.idxmax()
_rank_stage = _avg.sort_values(ascending=False)
_after_tests_long = (df["TestsToDischargeTime"] > 60).mean()
_tests_long = (df["ProviderEndToTestsCompleteTime"] > 60).mean()
_tests_by_type = (
    df[df["TestsOrdered"].notna() & (df["TestsOrdered"] != "Not Recorded")]
    .groupby("TestsOrdered")["ProviderEndToTestsCompleteTime"].mean()
    .sort_values(ascending=False)
)
_hot = hot.stack().sort_values(ascending=False)
_slow_depts = _dept_wait.head(3)

print("WHAT THE DATA SAYS")
print(f"- Average full journey = {_avg.sum():.0f} min across the 6 stages.")
print("- Biggest stages:")
for name, v in _rank_stage.head(3).items():
    print(f"    {name:<26}: {v:.0f} min ({v / _avg.sum() * 100:.0f}% of the journey)")
print(f"- Check-in + Nurse/Triage take only {_avg.iloc[0] + _avg.iloc[1]:.0f} min together: not a bottleneck.")
print(f"- {_pct(_tests_long)} of patients wait over 60 min for tests to finish, "
      f"and {_pct(_after_tests_long)} wait over 60 min between tests and discharge.")
print("- Slowest tests (avg minutes from doctor end to tests done):")
for t, v in _tests_by_type.head(3).items():
    print(f"    {t:<18}: {v:.0f} min")
print("  Fastest:", ", ".join(f"{t} ({v:.0f})" for t, v in _tests_by_type.tail(2).items()))
print("- Departments with the longest waiting time before the doctor:")
for d_, v in _slow_depts.items():
    print(f"    {d_:<18}: {v:.0f} min")
print("- Worst hot spots (department + triage) by long-wait rate:")
for (d_, t_), v in _hot.head(3).items():
    print(f"    {d_} / {t_}: {_pct(v / 100)}")

print("\nHOSPITAL DECISIONS")
print(f"1. Priority 1: reduce the '{_top_stage}' queue, starting with {', '.join(_slow_depts.index)} "
      "(extra doctor hours or a clinic for low-priority cases).")
print("2. Review the discharge process (paperwork, approvals, payment) - "
      f"{_pct(_after_tests_long)} of patients wait over 60 min after their tests.")
print(f"3. Schedule heavy tests ({', '.join(_tests_by_type.head(3).index)}) in booked slots "
      "so patients do not wait for the machines.")
print("4. Do not spend on speeding up check-in or triage; they are already fast.")


# ---------- Limitation ----------
_title("IMPORTANT NOTE FOR THE REPORT")
_weak = _op_corr.abs().max()
print(f"- The strongest relation between a staffing/occupancy/hour column and waiting time is only {_weak:.2f}.")
print("- Therefore decisions based on 'add more staff' are not supported by this dataset; "
      "the data supports reviewing patient flow stages and triage groups descriptively.")
print("- The data covers one quarter only, so seasonal patterns cannot be confirmed.")

# Save result tables for the project report
res1.to_csv(os.path.join(OUTPUT_DIR, "results_problem1_waiting_time.csv"))
res2.to_csv(os.path.join(OUTPUT_DIR, "results_problem2_long_wait.csv"))
res3.to_csv(os.path.join(OUTPUT_DIR, "results_problem3_demand.csv"))
summary.round(2).to_csv(os.path.join(OUTPUT_DIR, "results_problem4_stages.csv"))
ranking.round(2).to_csv(os.path.join(OUTPUT_DIR, "results_problem4_department_ranking.csv"))
risk_summary.to_csv(os.path.join(OUTPUT_DIR, "results_problem2_risk_groups.csv"))

# =====================================================
# FINAL SUMMARY
# =====================================================

print("\n========== FINAL RESULTS ==========")

print("\n1. Waiting Time:")
print(res1)

print("\n2. Long Waiting Classification:")
print(res2) 

print("\n3. Department Demand:")
print(res3)

print("\n4. Patient Flow:")
print(summary.round(1))