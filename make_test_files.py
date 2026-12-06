"""Builds the sample 'Risk Data' CSVs used to test the drift logic gate.
All four start from the 30% holdout of the original file (rows the model never trained on)."""
import numpy as np
import pandas as pd
from engine import Baseline, TARGET, FEATURES, KNOWN_COLS

rng = np.random.default_rng(7)
bl = Baseline("data/heart_disease_baseline.csv")
ho = bl.holdout.copy().reset_index(drop=True)

# 1) STABLE: holdout as-is (same population, real outcomes)
ho.to_csv("sample_data/1_stable_new_clinic.csv", index=False)

# 2) DATA DRIFT: an older, heavier-smoking, higher-BP clinic. Real rows, real outcomes,
#    just a different mix of patients (weighted resample), so the risk relationships are unchanged.
w = np.exp(0.12 * (ho.age - 50)) * np.where(ho.cigsPerDay.fillna(0) > 0, 1.8, 1.0) * np.exp(0.02 * (ho.sysBP - 130))
w = w / w.sum()
drift = ho.iloc[rng.choice(len(ho), size=500, replace=False, p=w.values)].reset_index(drop=True)
drift.to_csv("sample_data/2_data_drift_older_clinic.csv", index=False)

# 3) MODEL DECAY: same kind of patients (bootstrap of holdout) but outcomes follow NEW rules,
#    e.g. a later era where BP and cholesterol are treated (their effect shrinks) and
#    diabetes/glucose and BMI matter much more. Labels are simulated from the new rules.
dec = ho.copy()
x = dec[KNOWN_COLS].fillna(bl.medians)
logit = (-1.9 + 0.00 * (x.age - 50) + 0.0 * x.male + 0.0 * x.cigsPerDay
         + 0.000 * (x.sysBP - 130) + 0.000 * (x.totChol - 235)
         + 0.03 * (x.glucose - 80) + 1.5 * x.diabetes + 0.20 * (x.BMI - 25.8))
dec[TARGET] = rng.binomial(1, 1 / (1 + np.exp(-logit)))
dec.to_csv("sample_data/3_model_decay_new_era.csv", index=False)

# 4) MESSY: stable population but with the problems the cleaner must handle
messy = ho.sample(n=600, random_state=11).reset_index(drop=True)
messy.insert(0, "PatientID", [f"P{100000+i}" for i in range(len(messy))])
messy["VisitDate"] = pd.date_range("2026-01-01", periods=len(messy), freq="D").strftime("%m/%d/%Y")
messy["DoctorNotes"] = rng.choice(["", "follow up", "refer to cardio", "n/a"], len(messy))
messy = messy.rename(columns={TARGET: "TenYearCVD", "heartRate": "Heart Rate"})  # name used in the data dictionary
messy = messy.astype(object)
for c in ["glucose", "totChol", "BMI", "cigsPerDay"]:
    idx = rng.choice(len(messy), 25, replace=False)
    messy.loc[idx, c] = np.nan
messy.loc[rng.choice(len(messy), 8, replace=False), "glucose"] = "NA"
messy.loc[rng.choice(len(messy), 5, replace=False), "BMI"] = "?"
messy.loc[rng.choice(len(messy), 4, replace=False), "age"] = 999          # typo
messy.loc[rng.choice(len(messy), 3, replace=False), "sysBP"] = -1         # bad entry
messy.loc[rng.choice(len(messy), 6, replace=False), "male"] = "M"
messy.loc[rng.choice(len(messy), 4, replace=False), "TenYearCVD"] = np.nan
messy = pd.concat([messy, messy.iloc[:5]])                                # duplicate rows
messy.to_csv("sample_data/4_messy_upload.csv", index=False)
print("done")
