# Problems:
# 1. Predict Patient Waiting Time - Regression
# 2. Long Waiting Time Prediction - Classification
# 3. Patient Demand Prediction per Department - Regression
# 4. Patient Flow Bottlenecks - Descriptive Analytics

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


