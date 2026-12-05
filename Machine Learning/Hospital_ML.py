import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path as _P
from sqlalchemy import create_engine

_FIG_DIR = _P.cwd() / "outputs" / "figures"
_FIG_DIR.mkdir(parents=True, exist_ok=True)
_fig_no = [0]
_orig_show = plt.show
def _show_and_save(*a, **k):
    _fig_no[0] += 1
    plt.gcf().savefig(_FIG_DIR / f"figure_{_fig_no[0]:02d}.png", dpi=150, bbox_inches="tight")
    plt.close("all")
plt.show = _show_and_save

def display(obj):
    print(obj.to_string() if hasattr(obj, "to_string") else obj)
    print()


# | Problem 1 | Predict waiting time (regression) | `ML_Predictions[PredictedWaitingTime]` |
# | Problem 2 | Predict long wait ≥ 60 min + risk groups | `ML_Predictions[LongWaitProbability / RiskGroup]` |
# | Problem 3 | Predict hourly demand per department | `ML_Demand` |

# ## 1. Setup & configuration


import warnings
from pathlib import Path
from urllib.parse import quote_plus
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import KFold, StratifiedKFold, cross_val_predict
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.dummy import DummyRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (mean_absolute_error, mean_squared_error, r2_score,
                             accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix,
                             ConfusionMatrixDisplay)

sns.set_theme(style="whitegrid")
RANDOM_STATE = 42


SOURCE = "csv"                     
                                    
BASE_DIR = Path(__file__).resolve().parent
CSV_PATH = BASE_DIR / "Data" / "dbo_Hospital_Clean.csv"
OUTPUT_DIR = BASE_DIR / "outputs"

SQL_SERVER = r"YoussifAdly\SQLEXPRESS"  
SQL_DB     = "SmartHospitalDB"
SQL_TABLE  = "dbo.Hospital_Clean"
WRITE_TO_SQL = False               
STRICT_CHECK = True                
DECISION_THRESHOLD = 0.40           # probability >= this  => "predicted long wait"
RISK_BINS = [0, 0.30, 0.60, 1.0]    # Low / Medium / High
LONG_WAIT_MINUTES = 60              # same rule as the SSIS package: TotalWaitingTime >= 60
# ---------------------------------------------------------------------------
OUTPUT_DIR.mkdir(exist_ok=True)


# ## 2. Load the data (same table Power BI is built from)


def get_engine():
    from sqlalchemy import create_engine
    odbc = (f"DRIVER={{ODBC Driver 17 for SQL Server}};SERVER={SQL_SERVER};"
            f"DATABASE={SQL_DB};Trusted_Connection=yes;")
    return create_engine("mssql+pyodbc:///?odbc_connect=" + quote_plus(odbc))

def load_data():
    if SOURCE == "sql":
        return pd.read_sql(f"SELECT * FROM {SQL_TABLE}", get_engine())
    return pd.read_csv(CSV_PATH, encoding="utf-8-sig")

def to_bool(s):
    return s.astype(str).str.strip().str.lower().isin(["true", "1", "1.0"])

df = load_data()
for c in ["VisitDate", "ActualArrivalTime", "ProviderStartTime"]:
    df[c] = pd.to_datetime(df[c])
df["VisitDate"]       = df["VisitDate"].dt.normalize()
df["LongWait"]        = df["LongWait"].astype(int)
df["IsWeekend"]       = to_bool(df["IsWeekend"]).astype(int)
df["IsOnlineBooking"] = to_bool(df["IsOnlineBooking"])

# ---- data-quality guards -------------------------------------------------
assert df["PatientID"].is_unique, "PatientID must be unique (it is the join key to DimPatient in Power BI)"
assert df["TotalWaitingTime"].notna().all() and (df["TotalWaitingTime"] >= 0).all()
assert ((df["TotalWaitingTime"] >= LONG_WAIT_MINUTES).astype(int) == df["LongWait"]).all(), \
    "LongWait does not follow the TotalWaitingTime >= 60 rule used in SSIS"
print("Rows x columns:", df.shape, "| source:", SOURCE)
df.head(3)


# ## 3. Reconcile with Power BI (DAX equivalents)

def dax_measures(d):
    hr = (d.groupby("ArrivalHour")
            .agg(Visits=("TotalWaitingTime", "size"), AvgWait=("TotalWaitingTime", "mean"))
            .reset_index())
    busiest = hr.sort_values(["Visits", "ArrivalHour"], ascending=[False, True]).iloc[0]["ArrivalHour"]
    return {
        "Total Visits":      len(d),                                              # SUM(VisitCount)
        "Avg Waiting Time":  d["TotalWaitingTime"].mean(),                        # AVERAGE(TotalWaitingTime)
        "Avg Total Time":    d["TotalTimeInHospital"].mean(),                     # AVERAGE(TotalTimeInHospital)
        "Long Wait %":       d["LongWait"].mean() * 100,                          # DIVIDE([Long Wait Visits],[Total Visits])
        "Avg Occupancy %":   d["FacilityOccupancyRate"].mean() * 100,             # AVERAGE(FacilityOccupancyRate)
        "Late Arrival %":    (d["ArrivalStatus"] == "Late").mean() * 100,         # DimAppointment[ArrivalStatus]="Late"
        "Online Booking %":  d["IsOnlineBooking"].mean() * 100,                   # DimAppointment[IsOnlineBooking]=TRUE
        "Peak Hour Wait":    hr.loc[hr["Visits"] >= 10, "AvgWait"].max(),         # hours with >= 10 visits
        "Busiest Hour":      int(busiest),
    }

# value shown on the dashboard, number of decimals shown
EXPECTED = {                        # Overview page, no slicers
    "Total Visits":     (4059,  0),
    "Avg Waiting Time": (63.11, 2),
    "Avg Total Time":   (166,   0),
    "Long Wait %":      (41.44, 2),
    "Avg Occupancy %":  (62.44, 2),
    "Late Arrival %":   (25.1,  1),
    "Online Booking %":  (72.26, 2),
    "Peak Hour Wait":    (67.71, 2),
    "Busiest Hour":      (15, 0),
}

kpis = dax_measures(df)
rows = []
for name, val in kpis.items():
    exp, dec = EXPECTED.get(name, (None, None))
    ok = None if exp is None else bool(round(val, dec) == exp)
    rows.append({"Measure": name, "Python": round(val, 2), "Power BI card": exp,
                 "Match": "n/a (check visual)" if ok is None else ("PASS" if ok else "FAIL")})
recon = pd.DataFrame(rows)
recon.to_csv(OUTPUT_DIR / "ML_Reconciliation_KPIs.csv", index=False)
display(recon)
if STRICT_CHECK:
    assert not (recon["Match"] == "FAIL").any(), "Python and Power BI KPIs differ - check the data source / EXPECTED values"
print("All checked KPIs match the Power BI dashboard." if not (recon["Match"] == "FAIL").any() else "Some KPIs differ!")


def kpi_by(d, col):
    g = d.groupby(col)
    return pd.DataFrame({
        "Total Visits":     g.size(),
        "Avg Waiting Time": g["TotalWaitingTime"].mean(),
        "Long Wait %":      g["LongWait"].mean() * 100,
        "Avg Total Time":   g["TotalTimeInHospital"].mean(),
    }).round(2)

df["MonthNo"] = df["VisitDate"].dt.month
by_dept   = kpi_by(df, "Department").sort_values("Avg Waiting Time", ascending=False)
by_triage = kpi_by(df, "TriageCategory").sort_values("Avg Waiting Time")
by_month  = kpi_by(df, "MonthNo")
by_hour   = kpi_by(df, "ArrivalHour")

for name, t in [("Department", by_dept), ("TriageCategory", by_triage), ("Month", by_month), ("ArrivalHour", by_hour)]:
    t.to_csv(OUTPUT_DIR / f"ML_KPI_by_{name}.csv")

print("Top 5 departments by Avg Waiting Time (Overview page bar chart):")
display(by_dept.head(5))
print("Visits and Avg Waiting Time by month (Overview combo chart):")
display(by_month)
print("Avg Waiting Time by triage:")
display(by_triage)


# ## 4. Patient-flow stages – *where does the patient's time go?*
#
# Stage names are **exactly** the DAX measure names (`Check-in to Nurse`, `Nurse to Triage`, `Triage to Provider`, `Consultation`, `Tests`, `Tests to Discharge`).
#
# > **Two different "waits" exist in the project – do not mix them:**
# > * `Avg Waiting Time` = **63.11 min** → arrival → provider start (`TotalWaitingTime`, the ML target).
# > * `Triage to Provider` = **51.96 min** → only the queue *after triage* (one of the six stages).
# >
# > The share (%) is shown against two denominators: the sum of the six stages (162.7 min) and `Avg Total Time` (165.7 min). In DAX use the same denominator you choose here.


STAGES = {
    "CheckInToNurseTime":             "Check-in to Nurse",
    "NurseToTriageCompleteTime":      "Nurse to Triage",
    "TriageToProviderStartTime":      "Triage to Provider",
    "ConsultationDurationTime":       "Consultation",
    "ProviderEndToTestsCompleteTime": "Tests",
    "TestsToDischargeTime":           "Tests to Discharge",
}
st = df[list(STAGES)].rename(columns=STAGES)
stage_summary = pd.DataFrame({
    "Stage":   st.columns,
    "Average": st.mean().values,
    "Median":  st.median().values,
    "P90":     st.quantile(.9).values,
})
stage_summary["Share of 6 stages %"]      = stage_summary["Average"] / stage_summary["Average"].sum() * 100
stage_summary["Share of Avg Total Time %"] = stage_summary["Average"] / df["TotalTimeInHospital"].mean() * 100
stage_summary = stage_summary.round(2)
stage_summary.to_csv(OUTPUT_DIR / "ML_Stage_Summary.csv", index=False)
display(stage_summary)
print(f"Sum of the 6 stages = {stage_summary['Average'].sum():.1f} min | Avg Total Time = {df['TotalTimeInHospital'].mean():.1f} min")

fig, ax = plt.subplots(1, 2, figsize=(14, 4.5))
stage_summary.set_index("Stage")["Average"].sort_values().plot.barh(ax=ax[0], color="#7B4A23")
ax[0].set_title("Average minutes per stage (same as Power BI stage measures)")
sns.heatmap(df.groupby("Department")[list(STAGES)].mean().rename(columns=STAGES),
            annot=True, fmt=".0f", cmap="YlOrBr", ax=ax[1])
ax[1].set_title("Average stage time by department")
plt.tight_layout(); plt.show()


# ## 5. Feature set for the models
#
# Only information known **by the end of triage** is used (nothing that happens after the doctor starts).
#
# **`TriageCategory` is now included.** The dashboard shows it is the strongest driver of waiting time (*Immediate* ≈ 16 min vs *Non-urgent* ≈ 87 min). The previous notebook left it out, which is why the models looked no better than the average (R² ≈ 0) and contradicted the dashboard.


cat_cols = ["Department", "AppointmentType", "InsuranceType", "ArrivalMethod",
            "ReasonForVisit", "AgeGroup", "BookingType", "TriageCategory"]
num_cols = ["ArrivalHour", "ArrivalDayOfWeek", "IsWeekend", "ArrivalDelayTime",
            "FacilityOccupancyRate", "ProvidersOnShift", "NursesOnShift", "StaffToPatientRatio"]

X  = pd.get_dummies(df[cat_cols + num_cols], columns=cat_cols, drop_first=True).astype(float)
y  = df["TotalWaitingTime"]
yc = df["LongWait"]

def reg_metrics(y_true, y_pred):
    return {"MAE": mean_absolute_error(y_true, y_pred),
            "RMSE": np.sqrt(mean_squared_error(y_true, y_pred)),
            "R2": r2_score(y_true, y_pred)}
print("Feature matrix:", X.shape)


# ## 6. Problem 1 – Predict waiting time (Regression)
#
# 5-fold cross-validation → one **out-of-fold** prediction per visit. Metrics are therefore computed on **all 4,059 visits**, exactly like a DAX measure with no filter (e.g. `Wait MAE = AVERAGE(ML_Predictions[AbsError])`).


kf = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
reg_models = {
    "Linear Regression": LinearRegression(),
    "Decision Tree": DecisionTreeRegressor(max_depth=5, min_samples_leaf=30, random_state=RANDOM_STATE),
    "Baseline (mean)": DummyRegressor(strategy="mean"),
}
oof_reg = {n: np.clip(cross_val_predict(m, X, y, cv=kf), 0, None) for n, m in reg_models.items()}

res1 = pd.DataFrame({n: reg_metrics(y, p) for n, p in oof_reg.items()}).T.round(3)
display(res1)

best_reg = res1.drop(index="Baseline (mean)")["MAE"].idxmin()
pred_wait = oof_reg[best_reg]
gain = (res1.loc["Baseline (mean)", "MAE"] - res1.loc[best_reg, "MAE"]) / res1.loc["Baseline (mean)", "MAE"] * 100
print(f"Best model: {best_reg} | MAE = {res1.loc[best_reg, 'MAE']:.1f} min "
      f"({gain:.0f}% better than predicting the average) | R2 = {res1.loc[best_reg, 'R2']:.2f}")
print(f"Average actual wait = {y.mean():.2f} | average predicted wait = {pred_wait.mean():.2f}  (should be ~equal)")

# --- plots -----------------------------------------------------------------
fig, ax = plt.subplots(1, 3, figsize=(17, 4.5))
ax[0].scatter(y, pred_wait, alpha=.3, s=12)
lim = [0, max(y.max(), pred_wait.max())]
ax[0].plot(lim, lim, "r--"); ax[0].set_xlabel("Actual"); ax[0].set_ylabel("Predicted")
ax[0].set_title(f"Actual vs predicted wait ({best_reg})")

tri = pd.DataFrame({"Triage": df["TriageCategory"], "Actual": y, "Predicted": pred_wait}).groupby("Triage").mean()
tri = tri.loc[["Immediate", "Emergency", "Urgent", "Semi-urgent", "Non-urgent"]]
tri.plot.bar(ax=ax[1], color=["#7B4A23", "#C98B3C"]); ax[1].set_title("Avg wait by triage: actual vs predicted")
ax[1].tick_params(axis="x", rotation=30)

imp = pd.Series(DecisionTreeRegressor(max_depth=5, min_samples_leaf=30, random_state=RANDOM_STATE)
                .fit(X, y).feature_importances_, index=X.columns).nlargest(8)
imp.sort_values().plot.barh(ax=ax[2], color="#7B4A23"); ax[2].set_title("Top waiting-time factors (Decision Tree)")
plt.tight_layout(); plt.show()


# ## 7. Problem 2 – Predict long wait ≥ 60 min (Classification) + risk groups
#
# * A visit is a **predicted long wait** when its probability ≥ `DECISION_THRESHOLD` (0.40). A threshold below 0.5 is used on purpose: the hospital prefers catching long waits (high recall) over missing them. The sweep below shows the trade-off.
# * **Risk groups:** Low `< 0.30`, Medium `0.30–0.60`, High `≥ 0.60`. (In the old notebook the *High* group was empty.)


skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
clf_models = {
    "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)),
    "Decision Tree": DecisionTreeClassifier(max_depth=5, min_samples_leaf=30, random_state=RANDOM_STATE),
}
oof_prob = {n: cross_val_predict(m, X, yc, cv=skf, method="predict_proba")[:, 1] for n, m in clf_models.items()}

def clf_metrics(y_true, prob, thr):
    pred = (prob >= thr).astype(int)
    return {"Accuracy": accuracy_score(y_true, pred), "Precision": precision_score(y_true, pred),
            "Recall": recall_score(y_true, pred), "F1": f1_score(y_true, pred),
            "ROC-AUC": roc_auc_score(y_true, prob)}

res2 = pd.DataFrame({n: clf_metrics(yc, p, DECISION_THRESHOLD) for n, p in oof_prob.items()}).T.round(3)
display(res2)
best_clf  = res2["ROC-AUC"].idxmax()
prob_long = oof_prob[best_clf]
pred_long = (prob_long >= DECISION_THRESHOLD).astype(int)
print(f"Best model: {best_clf} | ROC-AUC = {res2.loc[best_clf, 'ROC-AUC']:.3f} | threshold = {DECISION_THRESHOLD}")

print("\nThreshold sweep (best model):")
sweep = pd.DataFrame({t: {k: v for k, v in clf_metrics(yc, prob_long, t).items() if k != "ROC-AUC"}
                      for t in [0.30, 0.35, 0.40, 0.45, 0.50, 0.60]}).T.round(3)
sweep.index.name = "Threshold"; display(sweep)

# --- risk groups ------------------------------------------------------------
risk = pd.cut(prob_long, RISK_BINS, labels=["Low", "Medium", "High"], include_lowest=True)
risk_summary = (pd.DataFrame({"RiskGroup": risk, "ActualLongWait": yc.values})
                .groupby("RiskGroup", observed=False)
                .agg(Visits=("ActualLongWait", "size"), Actual_Long_Wait_Rate=("ActualLongWait", "mean")).round(3))
display(risk_summary)
assert (risk_summary["Visits"] > 0).all(), "A risk group is empty - adjust RISK_BINS"

fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
ConfusionMatrixDisplay(confusion_matrix(yc, pred_long), display_labels=["Normal", "Long"]).plot(ax=ax[0], cmap="YlOrBr", colorbar=False)
ax[0].set_title(f"Confusion matrix @ {DECISION_THRESHOLD}")
(risk_summary["Actual_Long_Wait_Rate"] * 100).plot.bar(ax=ax[1], color=["#C98B3C", "#A8672B", "#7B4A23"])
ax[1].axhline(yc.mean() * 100, color="k", ls="--", label="Overall long-wait %"); ax[1].legend()
ax[1].set_title("Actual long-wait % by predicted risk group"); ax[1].set_ylabel("%"); ax[1].tick_params(axis="x", rotation=0)
plt.tight_layout(); plt.show()


# ## 7b. Train / test split (80% / 20%) for Problems 1 and 2
#
# The models above are validated with 5-fold cross-validation (every visit is predicted by a model that did not see it). Here the same models are also evaluated the classic way: **fit on 80% of the visits (training set) and measure on the unseen 20% (test set)**. The split is stratified on `LongWait`, with the same random seed. Existing outputs and Power BI files are not changed; results are saved to `outputs/ML_Holdout_Metrics.csv`.


from sklearn.model_selection import train_test_split
from sklearn.base import clone

idx_train, idx_test = train_test_split(df.index, test_size=0.20, random_state=RANDOM_STATE, stratify=yc)
Xtr, Xte = X.loc[idx_train], X.loc[idx_test]
print(f"Train: {len(idx_train)} visits (80%) | Test: {len(idx_test)} visits (20%)")

# Problem 1 - waiting time (regression)
ho_reg = {}
for n, m in reg_models.items():
    m = clone(m).fit(Xtr, y.loc[idx_train])
    ho_reg[n] = reg_metrics(y.loc[idx_test], np.clip(m.predict(Xte), 0, None))
ho1 = pd.DataFrame(ho_reg).T.round(3)
print("Problem 1 - hold-out test metrics:")
display(ho1)

# Problem 2 - long wait (classification, same threshold as above)
ho_clf = {}
for n, m in clf_models.items():
    m = clone(m).fit(Xtr, yc.loc[idx_train])
    ho_clf[n] = clf_metrics(yc.loc[idx_test], m.predict_proba(Xte)[:, 1], DECISION_THRESHOLD)
ho2 = pd.DataFrame(ho_clf).T.round(3)
print(f"Problem 2 - hold-out test metrics (threshold = {DECISION_THRESHOLD}):")
display(ho2)

holdout = pd.concat([
    ho1.reset_index(names="Model").melt("Model", var_name="Metric", value_name="Value").assign(Problem="1 - Waiting time"),
    ho2.reset_index(names="Model").melt("Model", var_name="Metric", value_name="Value").assign(Problem="2 - Long wait"),
])[["Problem", "Model", "Metric", "Value"]]
holdout.to_csv(OUTPUT_DIR / "ML_Holdout_Metrics.csv", index=False, encoding="utf-8-sig")


# ## 8. Problem 3 – Predict hourly demand per department
#
# Fixes vs. the old version: the hour grid now covers **every hour that exists in the data (7 → 17)**. The old grid stopped at 16 and silently dropped 4 visits, so the total no longer matched Power BI's `Total Visits`. A check below enforces `sum(arrivals) = Total Visits`.


hours  = sorted(df["ArrivalHour"].unique())
dates  = pd.date_range(df["VisitDate"].min(), df["VisitDate"].max())
depts  = sorted(df["Department"].unique())

grid = pd.MultiIndex.from_product([depts, dates, hours], names=["Department", "VisitDate", "ArrivalHour"]).to_frame(index=False)
cnt  = df.groupby(["Department", "VisitDate", "ArrivalHour"]).size().rename("Arrivals").reset_index()
dem  = grid.merge(cnt, how="left", on=["Department", "VisitDate", "ArrivalHour"])
dem["Arrivals"]   = dem["Arrivals"].fillna(0).astype(int)
dem["DayOfWeek"]  = dem["VisitDate"].dt.dayofweek
dem["IsWeekend"]  = (dem["DayOfWeek"] >= 5).astype(int)
dem["Month"]      = dem["VisitDate"].dt.month
dem["WeekOfYear"] = dem["VisitDate"].dt.isocalendar().week.astype(int)

assert dem["Arrivals"].sum() == len(df) == kpis["Total Visits"], "Demand total must equal Power BI Total Visits"
print("Demand rows:", len(dem), "| total arrivals:", dem["Arrivals"].sum(), "(= Total Visits)")

# time-based split: first 75% of days = train, last 25% = test
cut = dates[int(len(dates) * .75)]
dem["Split"] = np.where(dem["VisitDate"] < cut, "Train", "Test")
tr, te = dem[dem["Split"] == "Train"], dem[dem["Split"] == "Test"]

f3 = ["Department", "ArrivalHour", "DayOfWeek", "IsWeekend", "Month", "WeekOfYear"]
dums = ["Department", "ArrivalHour", "DayOfWeek"]
Xd_all = pd.get_dummies(dem[f3], columns=dums, drop_first=True).astype(float)
Xd_tr, Xd_te = Xd_all.loc[tr.index], Xd_all.loc[te.index]

models3 = {"Linear Regression": LinearRegression(),
           "Decision Tree": DecisionTreeRegressor(max_depth=4, min_samples_leaf=10, random_state=RANDOM_STATE)}
pred3 = {}
for n, m in models3.items():
    m.fit(Xd_tr, tr["Arrivals"]); pred3[n] = np.clip(m.predict(Xd_all), 0, None)

# baseline = historical average per department & hour (train period only)
avg = tr.groupby(["Department", "ArrivalHour"])["Arrivals"].mean().rename("avg").reset_index()
pred3["Baseline (hist. avg)"] = (dem.merge(avg, on=["Department", "ArrivalHour"], how="left")["avg"]
                                 .fillna(tr["Arrivals"].mean()).to_numpy())

res3 = pd.DataFrame({n: reg_metrics(te["Arrivals"], p[te.index]) for n, p in pred3.items()}).T.round(3)
display(res3)
best_dem = res3["MAE"].idxmin()
dem["PredictedArrivals"] = pred3[best_dem].round(3)
dem["AbsError"] = (dem["PredictedArrivals"] - dem["Arrivals"]).abs().round(3)
print(f"Best model: {best_dem} (test MAE = {res3.loc[best_dem, 'MAE']:.3f}, R2 = {res3.loc[best_dem, 'R2']:.3f})")

# --- profile identical to Power BI "Arrivals by hour" -----------------------------
hourly = df.groupby("ArrivalHour").size().rename("Total Visits").to_frame()
hourly["Avg per day"] = (hourly["Total Visits"] / len(dates)).round(1)
display(hourly.T)
print("Busiest hour (DAX [Busiest Hour]):", kpis["Busiest Hour"])

fig, ax = plt.subplots(1, 2, figsize=(14, 4))
hourly["Total Visits"].plot.bar(ax=ax[0], color="#7B4A23"); ax[0].set_title("Total visits by arrival hour"); ax[0].tick_params(axis="x", rotation=0)
dd = dem[dem["Split"] == "Test"].groupby("VisitDate")[["Arrivals", "PredictedArrivals"]].sum()
dd.plot(ax=ax[1], marker="o", color=["#7B4A23", "#C98B3C"]); ax[1].set_title(f"Test period: actual vs predicted daily arrivals ({best_dem})")
plt.tight_layout(); plt.show()


# ## 9. Export everything Power BI needs
#
# | File / SQL table | Grain | Relationship in Power BI |
# |---|---|---|
# | `ML_Predictions` | 1 row per visit (4,059) | `ML_Predictions[PatientID]` → `DimPatient[PatientID]` (one-to-one, both directions) |
# | `ML_Demand` | department × date × hour | `Department`→`DimDepartment[Department]`, `VisitDate`→`DimDate[FullDate]`, `ArrivalHour`→`DimTime[HourKey]` |
# | `ML_Department_Summary` | 1 row per department | standalone table (cross-check) |
# | `ML_Model_Metrics` | model × metric | standalone table (model-quality card) |
# | `ML_Stage_Summary`, `ML_KPI_by_*`, `ML_Reconciliation_KPIs` | reference tables | cross-check with visuals |


pred_df = pd.DataFrame({
    "RawRowID":            df["RawRowID"],
    "PatientID":           df["PatientID"],
    "VisitDate":           df["VisitDate"].dt.date,
    "Department":          df["Department"],
    "TriageCategory":      df["TriageCategory"],
    "ArrivalHour":         df["ArrivalHour"],
    "ActualWaitingTime":   y.values,
    "PredictedWaitingTime": pred_wait.round(1),
    "AbsError":            np.abs(pred_wait - y.values).round(1),
    "ActualLongWait":      yc.values,
    "LongWaitProbability": prob_long.round(3),
    "PredictedLongWait":   pred_long,
    "RiskGroup":           risk.astype(str),
})
pred_df["RiskOrder"] = pred_df["RiskGroup"].map({"Low": 1, "Medium": 2, "High": 3})   # use "Sort by column" in Power BI
assert len(pred_df) == kpis["Total Visits"] and pred_df["PatientID"].is_unique

demand_df = dem.rename(columns={"Arrivals": "ActualArrivals"})[
    ["Department", "VisitDate", "ArrivalHour", "ActualArrivals", "PredictedArrivals", "AbsError", "Split"]].copy()
demand_df["VisitDate"] = demand_df["VisitDate"].dt.date

g = pred_df.groupby("Department")
dept_summary = pd.DataFrame({
    "Visits":              g.size(),
    "AvgActualWait":       g["ActualWaitingTime"].mean(),
    "AvgPredictedWait":    g["PredictedWaitingTime"].mean(),
    "WaitMAE":             g["AbsError"].mean(),
    "ActualLongWaitPct":   g["ActualLongWait"].mean() * 100,
    "PredictedLongWaitPct": g["PredictedLongWait"].mean() * 100,
    "HighRiskVisits":      g["RiskGroup"].apply(lambda s: (s == "High").sum()),
}).round(2).reset_index().sort_values("AvgActualWait", ascending=False)

metrics_long = pd.concat([
    res1.reset_index(names="Model").melt("Model", var_name="Metric", value_name="Value").assign(Problem="1 - Waiting time"),
    res2.reset_index(names="Model").melt("Model", var_name="Metric", value_name="Value").assign(Problem="2 - Long wait"),
    res3.reset_index(names="Model").melt("Model", var_name="Metric", value_name="Value").assign(Problem="3 - Demand"),
])[["Problem", "Model", "Metric", "Value"]]
metrics_long["IsBest"] = metrics_long.apply(lambda r: r["Model"] in (best_reg, best_clf, best_dem), axis=1)

exports = {
    "ML_Predictions": pred_df, "ML_Demand": demand_df,
    "ML_Department_Summary": dept_summary, "ML_Model_Metrics": metrics_long,
}
for name, t in exports.items():
    t.to_csv(OUTPUT_DIR / f"{name}.csv", index=False, encoding="utf-8-sig")
    print(f"saved outputs/{name}.csv  ({len(t):,} rows)")
risk_summary.to_csv(OUTPUT_DIR / "ML_Risk_Groups.csv", encoding="utf-8-sig")

if WRITE_TO_SQL:
    eng = get_engine()
    for name, t in exports.items():
        t.to_sql(name, eng, schema="dbo", if_exists="replace", index=False)
        print(f"written dbo.{name} to SQL Server")
dept_summary


# ## 10. Check against the new DAX ML measures
#
# These are the **same formulas** as the DAX measures in `DAX_ML_Measures.md`, calculated on all visits.
# After loading `ML_Predictions` in Power BI, the cards on the *ML Insights* page (no slicers) must show these values.


tp = int(((pred_df["ActualLongWait"] == 1) & (pred_df["PredictedLongWait"] == 1)).sum())
ss_res = ((pred_df["ActualWaitingTime"] - pred_df["PredictedWaitingTime"]) ** 2).sum()
ss_tot = ((pred_df["ActualWaitingTime"] - pred_df["ActualWaitingTime"].mean()) ** 2).sum()

check = pd.DataFrame([
    ("ML Visits",                    len(pred_df),                                                  "= [Total Visits]"),
    ("Avg Actual Wait",              pred_df["ActualWaitingTime"].mean(),                           "= [Avg Waiting Time]"),
    ("Avg Predicted Wait",           pred_df["PredictedWaitingTime"].mean(),                        "[Avg Predicted Wait]"),
    ("Wait MAE",                     pred_df["AbsError"].mean(),                                    "[Wait MAE]"),
    ("Wait RMSE",                    np.sqrt(((pred_df["ActualWaitingTime"] - pred_df["PredictedWaitingTime"]) ** 2).mean()), "[Wait RMSE]"),
    ("Wait R2",                      1 - ss_res / ss_tot,                                           "[Wait R2]"),
    ("Actual Long Wait %",           pred_df["ActualLongWait"].mean() * 100,                        "= [Long Wait] x 100"),
    ("Predicted Long Wait %",        pred_df["PredictedLongWait"].mean() * 100,                     "[Predicted Long Wait %]"),
    ("Classification Accuracy %",    (pred_df["ActualLongWait"] == pred_df["PredictedLongWait"]).mean() * 100, "[Classification Accuracy]"),
    ("Precision %",                  tp / pred_df["PredictedLongWait"].sum() * 100,                 "[Precision]"),
    ("Recall %",                     tp / pred_df["ActualLongWait"].sum() * 100,                    "[Recall]"),
    ("High Risk Visits",             int((pred_df["RiskGroup"] == "High").sum()),                   "[High Risk Visits]"),
    ("High Risk - actual long wait %", pred_df.loc[pred_df["RiskGroup"] == "High", "ActualLongWait"].mean() * 100, "[High Risk Actual Long Wait %]"),
    ("Demand: sum of actual arrivals", int(demand_df["ActualArrivals"].sum()),                      "= [Total Visits] (ML_Demand)"),
], columns=["Measure", "Python value", "Power BI measure"])
check["Python value"] = check["Python value"].astype(float).round(2)
check.to_csv(OUTPUT_DIR / "ML_PowerBI_Check.csv", index=False)
display(check)


# ## 11. Business interpretation (calculated from the data)


tri_wait = df.groupby("TriageCategory")["TotalWaitingTime"].mean()
long_share = df.loc[df["LongWait"] == 1, "TriageCategory"].value_counts(normalize=True)
top_stage = stage_summary.loc[stage_summary["Average"].idxmax()]
slow = by_dept.head(3)
high = risk_summary.loc["High"]

print("WHAT THE DATA SAYS")
print(f"- Average wait {kpis['Avg Waiting Time']:.1f} min; {kpis['Long Wait %']:.1f}% of visits wait >= 60 min.")
print(f"- Triage drives the wait: {tri_wait.min():.0f} min ({tri_wait.idxmin()}) vs {tri_wait.max():.0f} min ({tri_wait.idxmax()}).")
print(f"- {long_share.head(2).sum()*100:.0f}% of all long waits come from: {', '.join(long_share.head(2).index)}.")
print(f"- Biggest stage: {top_stage['Stage']} = {top_stage['Average']:.0f} min ({top_stage['Share of 6 stages %']:.0f}% of the journey).")
print(f"- Slowest departments: " + ", ".join(f"{d} ({v:.0f} min)" for d, v in slow["Avg Waiting Time"].items()) + ".")
print(f"- Model ({best_reg}): typical error +/-{res1.loc[best_reg,'MAE']:.0f} min, R2 = {res1.loc[best_reg,'R2']:.2f} "
      f"({gain:.0f}% better than the plain average).")
print(f"- Long-wait model ({best_clf}): ROC-AUC = {res2.loc[best_clf,'ROC-AUC']:.2f}, recall = {res2.loc[best_clf,'Recall']:.2f} at threshold {DECISION_THRESHOLD}.")
print(f"- High-risk group: {int(high['Visits'])} visits, {high['Actual_Long_Wait_Rate']*100:.0f}% of them really waited >= 60 min "
      f"(vs {kpis['Long Wait %']:.0f}% overall).")
print(f"- Demand per department per hour is mostly 0/1 (best model: {best_dem}, R2 = {res3.loc[best_dem,'R2']:.2f}) -> plan at hospital level.")

print("\nHOSPITAL DECISIONS")
print(f"1. Fast-track / extra capacity for {', '.join(slow.index)}.")
print(f"2. Redesign the Triage -> Provider queue first ({top_stage['Average']:.0f} min on average), especially for Non-urgent and Semi-urgent patients.")
print("3. Flag High-risk patients at triage (reception alert / patient information) and escalate anyone passing 60 minutes.")
print("4. Review tests and discharge: together they are about half of the journey.")
print("5. Occupancy and staffing columns show weak relation with the wait in this data -> do not decide on 'add staff' alone.")

print("\nLIMITATIONS")
print("- One quarter of data (Jan-Mar 2024): seasonality cannot be confirmed.")
print("- Triage level is known only after triage, so predictions are made at triage time, not at arrival.")
print(f"- R2 = {res1.loc[best_reg,'R2']:.2f}: the model explains part of the wait; individual predictions stay approximate (+/-{res1.loc[best_reg,'MAE']:.0f} min).")
