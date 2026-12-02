# 🏥 Smart Hospital – Patient Flow Optimization

> An end-to-end Business Intelligence & Predictive Analytics project for the **Healthcare** domain:
> **CSV → SSIS (ETL) → SQL Server (Star Schema) → Power BI (DAX) → Machine Learning (Python)**

![SSIS](https://img.shields.io/badge/ETL-SSIS-blue) ![SQL Server](https://img.shields.io/badge/DB-SQL%20Server-red) ![Power BI](https://img.shields.io/badge/BI-Power%20BI-yellow) ![Python](https://img.shields.io/badge/ML-Python%20%7C%20scikit--learn-green)

---

## 📑 Table of Contents
1. [Project Overview](#-project-overview)
2. [Business Problem & Questions](#-business-problem--questions)
3. [Dataset](#-dataset)
4. [Architecture & Workflow](#-architecture--workflow)
5. [ETL with SSIS](#-etl-with-ssis)
6. [Database Design (Star Schema)](#-database-design-star-schema)
7. [Power BI Dashboard & DAX](#-power-bi-dashboard--dax)
8. [Machine Learning](#-machine-learning)
9. [Key Findings & Recommendations](#-key-findings--recommendations)
10. [Repository Structure](#-repository-structure)
11. [How to Run](#-how-to-run)
12. [Tech Stack](#-tech-stack)
13. [Team](#-team)

---

## 📌 Project Overview

| Item | Details |
|---|---|
| **Course** | Power BI Course – Team Project |
| **Assigned Domain** | Healthcare |
| **Business Problem** | Reduce patient waiting time and find bottlenecks in the hospital patient journey |
| **Data Period** | 1 Jan 2024 – 31 Mar 2024 |
| **Volume** | ~4,059 clean patient visits · 10 departments · 50 providers |

The project takes raw hospital visit logs, cleans and loads them into SQL Server using **SSIS**, models them as a **Star Schema**, visualizes them in an interactive **Power BI** dashboard with **DAX** measures, and finally applies **basic ML models** to predict waiting time and long-wait risk.

---

## 🎯 Business Problem & Questions

Long waiting times hurt patient satisfaction, overload staff, and reduce hospital efficiency. The project answers:

1. What is the average waiting time, and how many visits suffer a **long wait (≥ 60 min)**?
2. Which **departments** and **triage categories** wait the longest?
3. **Where does the patient's time go?** (which stage of the journey is the bottleneck)
4. Which **hours / days** are the busiest, and does occupancy or staffing explain the wait?
5. Does **arriving early** or **booking online** actually shorten the wait?
6. Can we **predict** waiting time and the risk of a long wait from information known at arrival?

---

## 📂 Dataset

- **File:** `Hospital Wait Time Data 2.csv` (uncleaned structured CSV)
- **Source:** _<add dataset link / Kaggle URL here>_
- **Cleaned output:** `dbo.Hospital_Clean` → exported to `Machine Learning/Data/dbo_Hospital_Clean.csv` (4,059 rows × 62 columns)

**Main columns**

| Group | Columns |
|---|---|
| Patient | `PatientID`, `AgeGroup`, `InsuranceType` |
| Visit | `Department`, `AppointmentType`, `ArrivalMethod`, `BookingType`, `ReasonForVisit`, `TriageCategory`, `TestsOrdered`, `ConsultationNeeded` |
| Timestamps | `AppointmentTime`, `ActualArrivalTime`, `CheckInTime`, `TriageCompleteTime`, `ProviderStartTime`, `ProviderEndTime`, `TestsCompleteTime`, `DischargeTime` |
| Capacity | `FacilityOccupancyRate`, `ProvidersOnShift`, `NursesOnShift`, `StaffToPatientRatio` |
| Stage durations (min) | `CheckInToNurseTime`, `NurseToTriageCompleteTime`, `TriageToProviderStartTime`, `ConsultationDurationTime`, `ProviderEndToTestsCompleteTime`, `TestsToDischargeTime` |
| **Targets** | `TotalWaitingTime` (regression) · `LongWait` (classification) |

---

## 🔄 Architecture & Workflow

```mermaid
flowchart LR
    A[Hospital Wait Time Data.csv] -->|01_Data_Extraction.dtsx| B[(staging.HospitalRaw)]
    B -->|02_Data_Cleaning.dtsx| C[(dbo.Hospital_Clean)]
    B -->|invalid rows| D[(Hospital_Invalid_Records)]
    C --> E[(Star Schema<br/>Fact + Dim tables)]
    E --> F[Power BI Dashboard + DAX]
    C --> G[Python ML Notebook]
```

---

## 🛠 ETL with SSIS

The ETL is split into two SSIS packages inside the `SmartHospital_PatientFlow_Optimization` solution (server `localhost`, database `SmartHospitalDB`).

### `01_Data_Extraction.dtsx`
| Component | Purpose |
|---|---|
| Flat File Source (`SRC_Hospital_WaitTime_CSV`) | Reads the raw CSV |
| Row Count (`RC_Raw_Hospital_Rows`) | Counts the extracted rows |
| OLE DB Destination (`DEST_Staging_HospitalRaw`) | Loads raw data into `staging.HospitalRaw` |

### `02_Data_Cleaning.dtsx`
| Component | Transformation |
|---|---|
| OLE DB Source | Reads `staging.HospitalRaw` |
| Derived Column | `InsuranceType = "None"` → `"No Insurance"` · `TestsOrdered = "None"` → `"Not Recorded"` |
| Data Conversion | Converts text columns to proper date/time and numeric types |
| Sort (remove duplicates) | Eliminates duplicate records |
| Conditional Split | Valid rows: `CheckInToNurseTime > 0` · Invalid rows: `< 0` → sent to `Hospital_Invalid_Records` |
| Derived Column (`DRV_Clean_Hospital_Data`) | `TotalWaitingTime` = minutes between `ActualArrivalTime` and `ProviderStartTime` · `LongWait` = `TotalWaitingTime >= 60 ? 1 : 0` · `ArrivalStatus` = Early / On Time / Late / Unknown (from `ArrivalDelayTime`) |
| OLE DB Destination | Loads clean data into `dbo.Hospital_Clean` |

---

## 🗄 Database Design (Star Schema)

`dbo.Hospital_Clean` is modeled into one fact table and seven dimensions:

```mermaid
erDiagram
    FactPatientVisit }o--|| DimDate : DateKey
    FactPatientVisit }o--|| DimTime : ArrivalHourKey
    FactPatientVisit ||--|| DimPatient : PatientKey
    FactPatientVisit }o--|| DimDepartment : DepartmentKey
    FactPatientVisit }o--|| DimProvider : ProviderKey
    FactPatientVisit }o--|| DimAppointment : AppointmentKey
    FactPatientVisit }o--|| DimVisitClinical : ClinicalKey
```

| Table | Type | Key columns |
|---|---|---|
| `FactPatientVisit` | Fact | `VisitKey`, FKs, `VisitCount`, `TotalWaitingTime`, `TotalTimeInHospital`, `LongWait`, stage durations, occupancy & staffing metrics |
| `DimDate` | Dimension | `DateKey`, `FullDate`, `Year`, `Quarter`, `Month`, `MonthName`, `DayName`, `IsWeekend` |
| `DimTime` | Dimension | `HourKey`, `HourLabel`, `TimeOfDay` |
| `DimPatient` | Dimension | `PatientKey`, `PatientID`, `AgeGroup`, `InsuranceType` |
| `DimDepartment` | Dimension | `DepartmentKey`, `Department` |
| `DimProvider` | Dimension | `ProviderKey`, `ProviderID` |
| `DimAppointment` | Dimension | `AppointmentKey`, `AppointmentType`, `BookingType`, `IsOnlineBooking`, `ArrivalMethod`, `ArrivalStatus`, `IsRegistered` |
| `DimVisitClinical` | Dimension | `ClinicalKey`, `TriageCategory`, `ReasonForVisit`, `TestsOrdered`, `ConsultationNeeded` |

---

## 📊 Power BI Dashboard & DAX

The dashboard (`Power BI Dashboard/power bi Version2.0.pbix`) connects to SQL Server and has **4 interactive pages** with a custom theme (`Light_Theme.json` / `Dark_Theme.json`).

### 1️⃣ Overview
KPIs: Total Visits · Avg Total Time · Avg Waiting Time · Long Wait % · Avg Occupancy.
Slicers: Department, AppointmentType, InsuranceType.

![Overview](images/Screenshot%202026-11-30%20125932.png)

### 2️⃣ Departments and Patients
Visit reasons, waiting time by age group & triage priority, and patient volume vs. waiting time per department.
Slicers: Department, AgeGroup, TriageCategory.

![Departments and Patients](images/Screenshot%202026-11-30%20125944.png)

### 3️⃣ Time and Capacity
Peak-hour KPIs, day × hour waiting-time heatmap, "where does the patient's time go" stage breakdown, and occupancy vs. waiting time.
Slicers: MonthName, IsWeekend, TimeOfDay.

![Time and Capacity](images/Screenshot%202026-11-30%20125955.png)

### 4️⃣ Arrivals
Late-arrival analysis, early vs. late and online vs. walk-in comparison, arrival methods, and arrivals by hour.
Slicers: Department, MonthName, InsuranceType.

![Arrivals](images/Screenshot%202026-11-30%20130005.png)

### Main DAX Measures

```DAX
Total Visits      = SUM(FactPatientVisit[VisitCount])
Avg Waiting Time  = AVERAGE(FactPatientVisit[TotalWaitingTime])
Avg Total Time    = AVERAGE(FactPatientVisit[TotalTimeInHospital])
Avg Occupancy     = AVERAGE(FactPatientVisit[FacilityOccupancyRate])

Long Wait Visits  = CALCULATE([Total Visits], FactPatientVisit[LongWait] = 1)
Long Wait         = DIVIDE([Long Wait Visits], [Total Visits])

Late Arrival %    = DIVIDE(
                        CALCULATE([Total Visits], DimAppointment[ArrivalStatus] = "Late"),
                        [Total Visits])
Online Booking %  = DIVIDE(
                        CALCULATE([Total Visits], DimAppointment[IsOnlineBooking] = TRUE()),
                        [Total Visits])

Peak Hour Wait    = MAXX(
                        FILTER(
                            ADDCOLUMNS(ALLSELECTED(DimTime[HourKey]),
                                "@Wait", [Avg Waiting Time],
                                "@Visits", [Total Visits]),
                            [@Visits] >= 10),
                        [@Wait])

Busiest Hour      = VAR HourTable =
                        ADDCOLUMNS(ALLSELECTED(DimTime[HourKey], DimTime[HourLabel]),
                                   "VisitCount", CALCULATE([Total Visits]))
                    VAR TopHour = TOPN(1, HourTable, [VisitCount], DESC, DimTime[HourKey], ASC)
                    RETURN MAXX(TopHour, DimTime[HourLabel])
```

Other measures: `Avg Early Minutes`, `Avg Late Minutes`, `Avg Arrival Delay`, `Peak Occupancy`, `Peak Hour Visits`, `Avg Providers on Shift`, `Avg Nurses on Shift`, `Avg Staff Ratio`, and one measure per journey stage (`Check-in to Nurse`, `Nurse to Triage`, `Triage to Provider`, `Consultation`, `Tests`, `Tests to Discharge`).

---

## 🤖 Machine Learning

**Files:** `Machine Learning/Hospital_ML.ipynb` (notebook) · `Hospital_ML.py` (script) · `outputs/` (result CSVs)

**Setup:** Python · pandas · scikit-learn · matplotlib · seaborn · `random_state = 42`

| # | Problem | Type | Target | Models | Split |
|---|---|---|---|---|---|
| 1 | Predict waiting time | Regression | `TotalWaitingTime` | Linear Regression, Decision Tree (+ mean baseline) | 80 / 20 random |
| 2 | Predict long wait (≥ 60 min) | Classification | `LongWait` | Logistic Regression, Decision Tree | 80 / 20 stratified |
| 3 | Predict hourly demand per department | Regression | `Arrivals` | Linear Regression, Decision Tree (+ historical-average baseline) | 75 / 25 time-based |
| 4 | Find patient-flow bottlenecks | Descriptive | stage durations | – | – |

**Input features:** department, appointment type, insurance, arrival method, reason for visit, age group, booking type, arrival hour/day, weekend flag, arrival delay, occupancy rate, providers & nurses on shift, staff-to-patient ratio.

### Results

**Problem 1 – Waiting time (Regression)**

| Model | MAE | RMSE | R² |
|---|---|---|---|
| Linear Regression | 34.69 | 47.09 | 0.008 |
| Decision Tree | 34.83 | 47.48 | -0.009 |
| Baseline (mean) | 34.82 | 47.34 | -0.002 |

**Problem 2 – Long wait (Classification)**

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.575 | 0.468 | 0.193 | 0.274 | 0.553 |
| Decision Tree | 0.591 | 0.518 | 0.173 | 0.259 | 0.531 |

**Problem 3 – Demand (Regression)**

| Model | MAE | RMSE | R² |
|---|---|---|---|
| Linear Regression | 0.569 | 0.676 | 0.025 |
| Decision Tree | 0.579 | 0.690 | -0.015 |
| Baseline | 0.563 | 0.679 | 0.017 |

**Problem 4 – Where the time goes (average minutes per stage)**

| Stage | Avg | Median | P90 | Share |
|---|---|---|---|---|
| Triage → Doctor (**WAIT**) | 51.96 | 38.20 | 112.04 | **31.9%** |
| Tests → Discharge | 44.99 | 23.18 | 109.33 | 27.7% |
| Doctor → Tests | 38.95 | 33.38 | 87.96 | 23.9% |
| Consultation | 18.68 | 18.03 | 30.82 | 11.5% |
| Check-in → Nurse | 4.28 | 3.90 | 8.07 | 2.6% |
| Nurse → Triage | 3.84 | 3.75 | 5.48 | 2.4% |

### 🧠 Interpretation
- The models perform **about the same as a simple average** (R² ≈ 0, ROC-AUC ≈ 0.53–0.55). The available features (department, staffing, occupancy, arrival info) have **weak predictive power** for individual waiting time.
- So predicted waiting times should **not** be used for operational decisions yet. The descriptive analysis (Problem 4 + dashboard) is far more actionable.
- Demand per department per hour is mostly 0 or 1 patients, so it is close to random; planning should be done at the whole-hospital level.

---

## 💡 Key Findings & Recommendations

**Findings** (from the dashboard & ML analysis)
- Average waiting time ≈ **63 min**, and **41.4%** of visits wait 60 min or more.
- The waiting stage between **Triage and Doctor** is the biggest bottleneck (~32% of the journey).
- Slowest departments: **Neurology (75 min)**, **Internal Medicine (74 min)**, **Orthopedics (70 min)**. Fastest: **Obstetrics (51 min)**.
- **Non-urgent** patients wait ~87 min vs. ~16 min for **Immediate** cases, so triage prioritization works as designed.
- Arriving early or booking online **does not** shorten the wait; **Urgent Care** waits almost as long as routine visits.
- Occupancy and staffing levels show a weak relation with waiting time in this data.

**Recommendations**
1. Add a **fast-track** or extra capacity for Neurology, Internal Medicine and Orthopedics.
2. Redesign the **Triage → Doctor** queue (e.g., a flow coordinator, scheduling slots by department).
3. Review the **post-consultation** stages (tests and discharge), which together are ~50% of the journey.
4. Set a **maximum waiting limit** (e.g., 60 min) with escalation, especially for Urgent Care.
5. Revisit the value of early arrival / online booking, since the current process gives no wait-time benefit.
6. Enrich future data (staff skill mix, bed availability, case complexity) to improve prediction quality.

---

## 🗂 Repository Structure

```
Healthcare_BI_System/
├── 01_Data_Extraction.dtsx                       # SSIS: CSV → staging
├── 02_Data_Cleaning.dtsx                         # SSIS: staging → clean tables
├── SmartHospital_PatientFlow_Optimization.sln    # SSIS solution
├── SmartHospital_PatientFlow_Optimization.dtproj
├── Project.params
├── Power BI Dashboard/
│   ├── power bi Version1.0.pbix
│   ├── power bi Version2.0.pbix                  # final version
│   ├── Light_Theme.json
│   └── Dark_Theme.json
├── Machine Learning/
│   ├── Hospital_ML.ipynb
│   ├── Hospital_ML.py
│   ├── Data/dbo_Hospital_Clean.csv
│   └── outputs/                                  # result CSVs
└── images/                                       # dashboard screenshots
```

---

## ▶️ How to Run

1. **Database:** create a SQL Server database named `SmartHospitalDB` (with a `staging` schema).
2. **ETL:** open the `.sln` in Visual Studio (SSDT), update the CSV path in the Flat File connection, then run `01_Data_Extraction.dtsx` followed by `02_Data_Cleaning.dtsx`.
3. **Star Schema:** run the SQL scripts that build the Dim/Fact tables from `dbo.Hospital_Clean`.
4. **Power BI:** open `power bi Version2.0.pbix` and update the data source to your SQL Server instance (it currently points to `YoussifAdly\SQLEXPRESS`).
5. **Machine Learning:**
   ```bash
   pip install pandas numpy scikit-learn matplotlib seaborn jupyter
   jupyter notebook "Machine Learning/Hospital_ML.ipynb"
   ```

---

## 🧰 Tech Stack

SQL Server · SSIS (SSDT) · Power BI Desktop · DAX · Python · pandas · scikit-learn · GitHub

---

## 📚 References
- Dataset: _<add source link>_
- Microsoft Docs – SSIS, SQL Server, Power BI & DAX
- scikit-learn documentation