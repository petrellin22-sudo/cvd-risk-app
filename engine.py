"""
engine.py - the backend pipeline for the CVD Risk Assessment Platform.

Steps:
  1. clean_data()      -> ingestion & cleaning (missing values, extra columns, bad values)
  2. Baseline model    -> logistic regression (statsmodels) trained on the original Heart Disease file
  3. drift_check()     -> PSI + KS test on every feature vs. the baseline training data
  4. performance_check -> AUC / calibration / likelihood-ratio test of the old weights on the new data
  5. legit_verdict()   -> logic gate: Stable vs. Data Drift vs. Model Decay vs. Both
"""
import io
import numpy as np
import pandas as pd
import warnings
import statsmodels.api as sm
from pandas.api.types import is_numeric_dtype
from scipy import stats
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, brier_score_loss

TARGET = "TenYearCHD"

# Predictors used by the model. currentSmoker and diaBP were dropped because they
# overlap with cigsPerDay and sysBP (VIF check) and were not significant.
FEATURES = ["male", "age", "education", "cigsPerDay", "BPMeds", "prevalentStroke",
            "prevalentHyp", "diabetes", "totChol", "sysBP", "glucose", "BMI", "heartRate"]

# every column the file is allowed to have (others get dropped as extraneous)
KNOWN_COLS = FEATURES + ["currentSmoker", "diaBP"]
BINARY = {"male", "BPMeds", "prevalentStroke", "prevalentHyp", "diabetes", "currentSmoker"}

# realistic value ranges - anything outside is treated as a data entry error
VALID_RANGE = {
    "age": (18, 110), "education": (1, 4), "cigsPerDay": (0, 100), "totChol": (80, 700),
    "sysBP": (70, 300), "diaBP": (40, 160), "BMI": (12, 70), "heartRate": (30, 220),
    "glucose": (30, 500),
}

# other names people use for the same columns (case-insensitive)
ALIASES = {
    "tenyearcvd": TARGET, "tenyearchd": TARGET, "cvd": TARGET, "chd": TARGET, "outcome": TARGET,
    "sex": "male", "gender": "male", "cholesterol": "totChol", "totalcholesterol": "totChol",
    "systolicbp": "sysBP", "diastolicbp": "diaBP", "heartrate": "heartRate", "hr": "heartRate",
    "smoker": "currentSmoker", "cigarettesperday": "cigsPerDay", "bp_meds": "BPMeds",
}

LABELS = {
    "male": "Male sex", "age": "Age", "education": "Education level", "cigsPerDay": "Cigarettes per day",
    "BPMeds": "On BP medication", "prevalentStroke": "Prior stroke", "prevalentHyp": "Hypertension",
    "diabetes": "Diabetes", "totChol": "Total cholesterol", "sysBP": "Systolic BP",
    "glucose": "Blood glucose", "BMI": "BMI", "heartRate": "Heart rate",
}

INTERVENTIONS = {
    "age": "Age can't be changed, so start CVD screening earlier and repeat it yearly for patients 55+.",
    "male": "Prioritize male patients for routine lipid and BP screening at checkups.",
    "cigsPerDay": "Smoking cessation program (counseling + nicotine replacement); track cigarettes/day every visit.",
    "sysBP": "Blood pressure control: home BP monitoring, reduce sodium, start or adjust BP medication (target under 130 systolic).",
    "prevalentHyp": "Enroll hypertensive patients in a BP management program with follow-ups every 3 months.",
    "glucose": "Screen with HbA1c; refer high-glucose patients to diet coaching and diabetes prevention.",
    "diabetes": "Tight glycemic control and annual cardiac screening for diabetic patients.",
    "totChol": "Lipid panel follow-up; diet changes and statin therapy where cholesterol stays high.",
    "prevalentStroke": "Flag prior-stroke patients for cardiology referral and antiplatelet review.",
    "BPMeds": "Review medication adherence; patients already on BP meds need closer monitoring.",
    "BMI": "Weight management and exercise plan (150 min/week moderate activity).",
    "heartRate": "Follow up on resting heart rate; encourage aerobic fitness.",
    "education": "Use plain-language education materials for patients with lower health literacy.",
}

# ---- thresholds used by the logic gate (kept in one place so the report can print them)
PSI_MODERATE = 0.10
PSI_MAJOR = 0.25
AUC_DROP = 0.05
CALIB_GAP = 0.05
LR_ALPHA = 0.001


# ------------------------------------------------------------------ 1. cleaning
def read_any(file_bytes: bytes, name: str) -> pd.DataFrame:
    """Read a CSV (or Excel, just in case) without crashing on odd encodings/separators."""
    if name.lower().endswith((".xlsx", ".xls")):
        xl = pd.ExcelFile(io.BytesIO(file_bytes))
        # pick the sheet that has the most known columns (skips a data dictionary tab)
        best = max(xl.sheet_names, key=lambda s: len(set(pd.read_excel(xl, s, nrows=1).columns) & set(KNOWN_COLS)))
        return pd.read_excel(xl, best)
    for enc in ("utf-8", "latin-1"):
        try:
            return pd.read_csv(io.BytesIO(file_bytes), sep=None, engine="python", encoding=enc)
        except UnicodeDecodeError:
            continue
    raise ValueError("Could not read the file as CSV.")


def clean_data(raw: pd.DataFrame, medians: pd.Series, modes: pd.Series):
    """Returns (clean_df, log_lines, summary_dict). Never raises on messy data."""
    log = []
    df = raw.copy()
    n0 = len(df)
    log.append(f"Loaded {n0} rows x {df.shape[1]} columns.")

    # match column names (case/space-insensitive + aliases)
    rename = {}
    lookup = {c.lower(): c for c in KNOWN_COLS + [TARGET]}
    for c in df.columns:
        key = str(c).strip().lower().replace(" ", "").replace("_", "")
        if key in lookup and lookup[key] != c:
            rename[c] = lookup[key]
        elif key not in lookup and key in ALIASES:
            rename[c] = ALIASES[key]
    if rename:
        df = df.rename(columns=rename)
        log.append("Renamed columns: " + ", ".join(f"'{a}' -> '{b}'" for a, b in rename.items()))
    df = df.loc[:, ~df.columns.duplicated()]

    extra = [c for c in df.columns if c not in KNOWN_COLS + [TARGET]]
    if extra:
        df = df.drop(columns=extra)
        log.append(f"Dropped {len(extra)} extraneous column(s): {', '.join(map(str, extra))}")

    missing_cols = [c for c in FEATURES if c not in df.columns]
    if missing_cols:
        log.append(f"WARNING: missing model column(s) {', '.join(missing_cols)} - filled with baseline median.")
        for c in missing_cols:
            df[c] = np.nan

    # text -> numbers (e.g. "Yes"/"No", "M"/"F", "NA", "?")
    text_map = {"yes": 1, "y": 1, "true": 1, "m": 1, "male": 1,
                "no": 0, "n": 0, "false": 0, "f": 0, "female": 0}
    for c in [x for x in KNOWN_COLS + [TARGET] if x in df.columns]:
        if not is_numeric_dtype(df[c]):  # pandas 3 uses "str" dtype, not object
            s = df[c].astype(str).str.strip().str.lower()
            mapped = s.map(text_map)
            num = pd.to_numeric(s, errors="coerce")
            new = num.fillna(mapped)
            bad = int(df[c].notna().sum() - new.notna().sum())
            n_txt = int((num.isna() & mapped.notna()).sum())
            if n_txt:
                log.append(f"'{c}': converted {n_txt} text label(s) (e.g. 'M', 'Yes') to 0/1.")
            if bad:
                log.append(f"'{c}': {bad} non-numeric value(s) (e.g. 'NA', '?') set to missing.")
            df[c] = new

    # out-of-range values -> missing
    for c, (lo, hi) in VALID_RANGE.items():
        if c in df.columns:
            bad = ((df[c] < lo) | (df[c] > hi)).sum()
            if bad:
                df.loc[(df[c] < lo) | (df[c] > hi), c] = np.nan
                log.append(f"'{c}': {int(bad)} out-of-range value(s) (valid {lo}-{hi}) set to missing.")
    for c in BINARY:
        if c in df.columns:
            bad = (~df[c].isin([0, 1]) & df[c].notna()).sum()
            if bad:
                df.loc[~df[c].isin([0, 1]) & df[c].notna(), c] = np.nan
                log.append(f"'{c}': {int(bad)} value(s) not 0/1 set to missing.")

    # duplicates
    dups = int(df.duplicated().sum())
    if dups:
        df = df.drop_duplicates()
        log.append(f"Removed {dups} duplicate row(s).")

    # target
    has_target = TARGET in df.columns and df[TARGET].notna().any()
    if has_target:
        bad_t = (~df[TARGET].isin([0, 1])).sum()
        if bad_t:
            df = df[df[TARGET].isin([0, 1])]
            log.append(f"Removed {int(bad_t)} row(s) with missing/invalid {TARGET} (outcome is never imputed).")
        df[TARGET] = df[TARGET].astype(int)
    else:
        log.append(f"No '{TARGET}' outcome column found - scoring only (model decay can't be tested).")

    # imputation (baseline medians for numbers, mode for 0/1 columns)
    miss_counts = {}
    for c in KNOWN_COLS:
        if c not in df.columns:
            continue
        n_miss = int(df[c].isna().sum())
        if n_miss:
            fill = modes[c] if c in BINARY else medians[c]
            df[c] = df[c].fillna(fill)
            miss_counts[c] = n_miss
            how = "mode" if c in BINARY else "baseline median"
            log.append(f"Imputed {n_miss} missing '{c}' with {how} ({fill:g}).")
    if not miss_counts:
        log.append("No missing values in predictor columns.")

    log.append(f"Final clean dataset: {len(df)} rows ({n0 - len(df)} removed).")
    summary = {"rows_in": n0, "rows_out": len(df), "extra_cols": extra,
               "imputed": miss_counts, "has_target": has_target}
    return df.reset_index(drop=True), log, summary


# ------------------------------------------------------------------ 2. baseline model
class Baseline:
    """Trains the reference logistic regression on the original Heart Disease data."""

    def __init__(self, csv_path: str):
        d = pd.read_csv(csv_path)
        self.train, self.holdout = train_test_split(d, test_size=0.3, stratify=d[TARGET], random_state=42)
        self.medians = self.train[KNOWN_COLS].median()
        self.modes = self.train[KNOWN_COLS].mode().iloc[0]
        tr = self.train.copy()
        for c in KNOWN_COLS:
            tr[c] = tr[c].fillna(self.modes[c] if c in BINARY else self.medians[c])
        self.train_clean = tr
        self.model = sm.Logit(tr[TARGET], sm.add_constant(tr[FEATURES])).fit(disp=0)
        ho, _, _ = clean_data(self.holdout, self.medians, self.modes)
        self.holdout_clean = ho
        p = self.predict(ho)
        self.auc = roc_auc_score(ho[TARGET], p)
        self.brier = brier_score_loss(ho[TARGET], p)
        self.event_rate = tr[TARGET].mean()
        self.sd = tr[FEATURES].std()

    def predict(self, df):
        return self.model.predict(sm.add_constant(df[FEATURES], has_constant="add"))

    def coef_table(self, model=None):
        m = model or self.model
        t = pd.DataFrame({"coef": m.params, "p": m.pvalues, "OR": np.exp(m.params)})
        return t.drop(index="const")


# ------------------------------------------------------------------ 3. drift
def psi(base: pd.Series, new: pd.Series, binary=False, bins=10):
    """Population Stability Index."""
    eps = 1e-4
    if binary or base.nunique() <= 5:
        cats = sorted(set(base.unique()) | set(new.unique()))
        b = base.value_counts(normalize=True).reindex(cats, fill_value=0).values
        n = new.value_counts(normalize=True).reindex(cats, fill_value=0).values
    else:
        edges = np.unique(np.quantile(base, np.linspace(0, 1, bins + 1)))
        edges[0], edges[-1] = -np.inf, np.inf
        b = np.histogram(base, edges)[0] / len(base)
        n = np.histogram(new, edges)[0] / len(new)
    b, n = np.clip(b, eps, None), np.clip(n, eps, None)
    return float(np.sum((n - b) * np.log(n / b)))


def drift_check(base_df: pd.DataFrame, new_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for c in FEATURES:
        is_bin = c in BINARY
        p = psi(base_df[c], new_df[c], binary=is_bin)
        if is_bin or base_df[c].nunique() <= 5:
            ks_p = np.nan
        else:
            ks_p = stats.ks_2samp(base_df[c], new_df[c]).pvalue
        level = "Major" if p >= PSI_MAJOR else "Moderate" if p >= PSI_MODERATE else "Stable"
        rows.append({"feature": c, "label": LABELS[c], "baseline_mean": base_df[c].mean(),
                     "new_mean": new_df[c].mean(), "psi": p, "ks_p": ks_p, "level": level})
    return pd.DataFrame(rows).sort_values("psi", ascending=False).reset_index(drop=True)


# ------------------------------------------------------------------ 4. performance / weights
def performance_check(bl: Baseline, new_df: pd.DataFrame):
    y = new_df[TARGET].values
    if len(np.unique(y)) < 2 or len(new_df) < 50:
        return {"testable": False, "reason": "Need at least 50 rows with both outcomes (0 and 1)."}
    p_old = bl.predict(new_df).values
    auc_new = roc_auc_score(y, p_old)
    X = sm.add_constant(new_df[FEATURES], has_constant="add")

    # log-likelihood of the OLD weights on the NEW data
    eps = 1e-12
    ll_old = float(np.sum(y * np.log(p_old + eps) + (1 - y) * np.log(1 - p_old + eps)))
    # refit on the new data
    try:
        refit = sm.Logit(y, X).fit(disp=0, maxiter=200)
        ll_new = float(refit.llf)
    except Exception:
        refit = sm.Logit(y, X).fit_regularized(disp=0, alpha=0.01)
        ll_new = float(refit.llf) if hasattr(refit, "llf") else ll_old
    lr_stat = max(0.0, 2 * (ll_new - ll_old))
    df_lr = X.shape[1]
    lr_p = float(stats.chi2.sf(lr_stat, df_lr))

    # same test but only letting the intercept move: does a simple recalibration fix it?
    try:
        off = np.log(p_old / (1 - p_old))
        recal = sm.GLM(y, np.ones((len(y), 1)), family=sm.families.Binomial(), offset=off).fit()
        ll_recal = float(recal.llf)
    except Exception:
        ll_recal = ll_old
    slope_stat = max(0.0, 2 * (ll_new - ll_recal))
    slope_p = float(stats.chi2.sf(slope_stat, df_lr - 1))

    return {
        "testable": True, "auc_baseline": bl.auc, "auc_new": auc_new, "auc_drop": bl.auc - auc_new,
        "brier_new": brier_score_loss(y, p_old), "brier_baseline": bl.brier,
        "pred_rate": float(p_old.mean()), "obs_rate": float(y.mean()),
        "calib_gap": float(y.mean() - p_old.mean()),
        "lr_stat": lr_stat, "lr_df": df_lr, "lr_p": lr_p,
        "weights_p": slope_p, "refit": refit,
        "auc_refit": roc_auc_score(y, refit.predict(X)) if hasattr(refit, "predict") else np.nan,
    }


# ------------------------------------------------------------------ 5. logic gate
def legit_verdict(drift: pd.DataFrame, perf: dict, risk_change: float = 0.0):
    n_major = int((drift.level == "Major").sum())
    n_mod = int((drift.level == "Moderate").sum())
    data_drift = n_major >= 1 or n_mod >= 3
    reasons = []
    if data_drift:
        top = drift[drift.level != "Stable"].head(3)
        reasons.append("Input distributions shifted: " + ", ".join(
            f"{r.label} (PSI {r.psi:.2f})" for r in top.itertuples()) + ".")
    else:
        reasons.append(f"No feature passed PSI {PSI_MAJOR} and fewer than 3 passed {PSI_MODERATE}, so the patient mix matches the baseline.")

    model_decay = None
    if perf.get("testable"):
        perf_drop = perf["auc_drop"] >= AUC_DROP or abs(perf["calib_gap"]) >= CALIB_GAP
        weights_bad = perf["lr_p"] < LR_ALPHA
        model_decay = bool(perf_drop and weights_bad)
        reasons.append(
            f"AUC {perf['auc_baseline']:.3f} -> {perf['auc_new']:.3f} (drop {perf['auc_drop']:+.3f}); "
            f"predicted risk {perf['pred_rate']:.1%} vs observed {perf['obs_rate']:.1%}.")
        reasons.append(
            f"Likelihood-ratio test of old weights vs refit on new data: chi2={perf['lr_stat']:.1f}, "
            f"df={perf['lr_df']}, p={perf['lr_p']:.2g} -> " +
            ("old weights do NOT fit the new population." if weights_bad else "old weights still fit."))
        if perf_drop and not weights_bad:
            reasons.append("Performance moved but the old weights still fit, so the change comes from the different patient mix, not a broken model.")
        if weights_bad and not perf_drop:
            reasons.append("Weights differ statistically but AUC and calibration held within tolerance, so it's not counted as decay (big samples make small differences significant).")

    if model_decay and data_drift:
        verdict, code = "DATA DRIFT + MODEL DECAY", "both"
        action = "Population changed AND the risk relationships changed. Retrain the model on the new data and re-validate before using scores."
    elif model_decay:
        verdict, code = "MODEL DECAY", "decay"
        action = "Same kind of patients, but the old weights no longer predict outcomes. Retrain/recalibrate the model; don't trust current scores."
    elif data_drift:
        verdict, code = "DATA DRIFT", "drift"
        action = ("The new file has a different patient population. " +
                  (f"The model's weights still hold, so the {'higher' if risk_change > 0 else 'lower'} risk is a LEGIT change in the population, not an error. Keep the model, but monitor."
                   if perf.get("testable") else
                   "No outcome column, so model fit can't be confirmed - check the data source before acting on scores."))
    else:
        verdict, code = "STABLE - LEGIT", "stable"
        action = "No meaningful drift and the model still performs. Results can be trusted."
    return {"verdict": verdict, "code": code, "action": action, "reasons": reasons,
            "data_drift": data_drift, "model_decay": model_decay, "n_major": n_major, "n_moderate": n_mod}


# ------------------------------------------------------------------ clinical summary
def top_risk_factors(bl: Baseline, new_df: pd.DataFrame, perf: dict, verdict: dict, k=3):
    """Rank significant predictors by standardized effect (coef x SD in the scored data).
    Using the SD keeps rare flags like prior stroke (<1% of patients) from topping the list."""
    use_refit = verdict["code"] in ("decay", "both") and perf.get("testable")
    m = perf["refit"] if use_refit else bl.model
    params = pd.Series(np.asarray(m.params), index=["const"] + FEATURES)
    pvals = pd.Series(np.asarray(m.pvalues), index=["const"] + FEATURES)
    rows = []
    for c in FEATURES:
        unit = 1 if c in BINARY else bl.sd[c]
        rows.append({"feature": c, "label": LABELS[c], "or_scaled": float(np.exp(params[c] * unit)),
                     "impact": float(params[c] * new_df[c].std()),
                     "p": float(pvals[c]), "unit": "yes vs no" if c in BINARY else f"per +{unit:.1f}",
                     "new_mean": new_df[c].mean(), "base_mean": bl.train_clean[c].mean(),
                     "intervention": INTERVENTIONS[c]})
    t = pd.DataFrame(rows)
    t = t[(t.p < 0.05) & (t.or_scaled > 1)].sort_values("impact", ascending=False)
    return t.head(k), ("refit on new data" if use_refit else "baseline model")


def run_pipeline(bl: Baseline, file_bytes: bytes, name: str):
    warnings.filterwarnings("ignore")
    raw = read_any(file_bytes, name)
    clean, log, summ = clean_data(raw, bl.medians, bl.modes)
    if len(clean) == 0:
        raise ValueError("No usable rows after cleaning.")
    drift = drift_check(bl.train_clean, clean)
    perf = performance_check(bl, clean) if summ["has_target"] else {"testable": False, "reason": "No outcome column."}
    clean = clean.assign(risk_score=bl.predict(clean).values)
    verdict = legit_verdict(drift, perf, clean.risk_score.mean() - bl.event_rate)
    top, source = top_risk_factors(bl, clean, perf, verdict)
    return {"file": name, "clean": clean, "log": log, "summary": summ, "drift": drift,
            "perf": perf, "verdict": verdict, "top": top, "top_source": source}
