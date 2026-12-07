"""Pure data and model logic (no Streamlit), so it can be unit tested."""
from __future__ import annotations

import io
import re
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score, average_precision_score, brier_score_loss, f1_score,
    precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

MAX_FILE_BYTES = 20 * 1024 * 1024
MAX_ROWS = 100_000
MAX_CATEGORIES = 30
N_SPLITS = 5
RANDOM_STATE = 42
LEVELS = ("Low", "Medium", "High")

COLUMN_ALIASES = {
    "department": ("department", "dept"),
    "status": ("status", "attrition"),
    "hire": ("hire_date", "hiredate", "date_of_joining"),
    # "end_date" is excluded: it often means a contract end, not a resignation.
    "termination": ("termination_date", "exit_date", "resignation_date"),
    "name": ("full_name", "name", "employee_name"),
    "gender": ("gender", "sex"),
    "role": ("role_title", "jobrole"),
}
# Age, gender and marital status are deliberately NOT model features (fairness).
NUMERIC_FEATURES = (
    "salary", "monthlyincome", "monthly_income", "jobsatisfaction",
    "job_satisfaction", "performancerating", "performance_rating",
    "totalworkingyears", "distancefromhome",
)
CATEGORICAL_FEATURES = ("role_title", "jobrole", "overtime", "businesstravel",
                        "educationfield")
RESIGNED_VALUES = frozenset({"resigned", "terminated", "left", "inactive", "yes", "1", "true"})
ACTIVE_VALUES = frozenset({"active", "current", "employed", "stayed", "no", "0", "false"})


class DataError(ValueError):
    """A problem with the input file; the message is safe to show to the user."""


@dataclass(frozen=True)
class Dataset:
    frame: pd.DataFrame
    columns: dict          # logical name -> real column name (or None)
    numeric: list
    categorical: list
    warnings: list

    @property
    def features(self) -> list:
        return self.numeric + self.categorical


@dataclass(frozen=True)
class ModelResult:
    model: Pipeline
    scores: np.ndarray     # out-of-fold probability (0-100) for every row
    importance: pd.DataFrame


# ---------- loading and cleaning ----------
def read_csv_bytes(data: bytes) -> pd.DataFrame:
    if len(data) > MAX_FILE_BYTES:
        raise DataError(f"File is larger than {MAX_FILE_BYTES // 1024 ** 2} MB.")
    for encoding in ("utf-8-sig", "cp1256"):  # cp1256: Arabic Windows exports
        try:
            frame = pd.read_csv(io.BytesIO(data), encoding=encoding, nrows=MAX_ROWS + 1)
            break
        except UnicodeDecodeError:
            continue
        except (pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
            raise DataError("The file is empty or is not a valid CSV.") from exc
    else:
        raise DataError("Unsupported text encoding. Save the file as UTF-8.")
    if frame.empty:
        raise DataError("The file has no data rows.")
    if len(frame) > MAX_ROWS:
        raise DataError(f"File has more than {MAX_ROWS:,} rows.")
    return frame


def clean_text(series: pd.Series) -> pd.Series:
    """Strip strings, keep missing values missing, and merge case variants."""
    text = series.astype("string").str.strip().replace("", pd.NA)
    canonical = {}
    for value in text.dropna():
        canonical.setdefault(value.casefold(), value)
    return pd.Series(
        [np.nan if pd.isna(v) else canonical[v.casefold()] for v in text],
        index=series.index, dtype=object,
    )


def parse_dates(series: pd.Series) -> pd.Series:
    """ISO dates are read as year-month-day; other formats are read day-first."""
    text = series.astype("string").str.strip()
    is_iso = text.str.match(r"\d{4}-", na=False).astype(bool)
    result = pd.Series(pd.NaT, index=series.index, dtype="datetime64[ns]")
    for mask, options in ((is_iso, {"format": "ISO8601"}),
                          (~is_iso & text.notna(), {"format": "mixed", "dayfirst": True})):
        if mask.any():
            parsed = pd.to_datetime(text[mask], errors="coerce", utc=True, **options)
            result.loc[mask] = parsed.dt.tz_localize(None).astype("datetime64[ns]")
    return result


def parse_status(series: pd.Series) -> pd.Series:
    """Return 1 = resigned, 0 = active, NaN = missing. Unknown values are rejected."""
    text = (series.astype("string").str.strip().str.casefold()
            .str.replace(r"\.0$", "", regex=True).replace("", pd.NA))
    unknown = sorted(set(text.dropna()) - RESIGNED_VALUES - ACTIVE_VALUES)
    if unknown:
        raise DataError("Unrecognised status values: " + ", ".join(unknown[:5]))
    result = pd.Series(np.nan, index=series.index)
    result[text.isin(list(RESIGNED_VALUES)).fillna(False).astype(bool)] = 1
    result[text.isin(list(ACTIVE_VALUES)).fillna(False).astype(bool)] = 0
    return result


def prepare(raw: pd.DataFrame, today: pd.Timestamp | None = None) -> Dataset:
    df = raw.copy()
    df.columns = [str(c).strip() for c in df.columns]
    lookup = {c.casefold(): c for c in df.columns}
    if len(lookup) != df.shape[1]:
        raise DataError("Column names must be unique (ignoring case and spaces).")
    cols = {key: next((lookup[a] for a in aliases if a in lookup), None)
            for key, aliases in COLUMN_ALIASES.items()}
    warnings = []

    if cols["status"] is None:
        raise DataError("A 'status' or 'Attrition' column is required.")
    status = parse_status(df[cols["status"]])
    if status.isna().any():
        warnings.append(f"{int(status.isna().sum())} rows without a status were skipped.")
    df = df[status.notna()].reset_index(drop=True)
    df["Attrition_Num"] = status.dropna().astype(int).to_numpy()
    df["Status"] = np.where(df["Attrition_Num"] == 1, "Resigned", "Active")

    if cols["department"] is None:
        cols["department"] = "Department"
        df["Department"] = np.nan
    df[cols["department"]] = clean_text(df[cols["department"]]).fillna("Unknown")
    df["Gender"] = (clean_text(df[cols["gender"]]).fillna("Unknown")
                    if cols["gender"] else "Unknown")
    for key in ("name", "role"):
        if cols[key]:
            df[cols[key]] = clean_text(df[cols[key]]).fillna("Unknown")

    # Tenure is for display only. As a feature it would leak the outcome, because
    # leavers are measured to their exit date and everyone else to today.
    df["YearsAtCompany"] = np.nan
    if cols["hire"]:
        today = today or pd.Timestamp.today().normalize()
        hire = parse_dates(df[cols["hire"]])
        end = pd.Series(today, index=df.index, dtype="datetime64[ns]")
        leavers = df["Attrition_Num"] == 1
        end.loc[leavers] = (parse_dates(df.loc[leavers, cols["termination"]])
                            if cols["termination"] else pd.NaT)
        years = (end - hire).dt.days / 365.25
        invalid = int((years < 0).sum())
        if invalid:
            warnings.append(f"{invalid} rows have an end date before the hire date.")
        df["YearsAtCompany"] = years.where(years >= 0).round(1)

    numeric = []
    for key in NUMERIC_FEATURES:
        if key in lookup:
            col = lookup[key]
            text = df[col].astype("string").str.replace(",", "", regex=False)
            values = pd.to_numeric(text, errors="coerce").astype("float64")
            values = values.replace([np.inf, -np.inf], np.nan)
            present = df[col].notna().sum()
            if values.nunique() > 1 and values.notna().sum() >= 0.9 * present:
                df[col] = values
                numeric.append(col)

    categorical = [cols["department"]]
    for key in CATEGORICAL_FEATURES:
        if key in lookup and lookup[key] not in categorical:
            col = lookup[key]
            values = clean_text(df[col])
            if 1 < values.nunique() <= MAX_CATEGORIES:
                df[col] = values
                categorical.append(col)

    counts = df["Attrition_Num"].value_counts()
    if len(counts) < 2 or counts.min() < N_SPLITS:
        raise DataError(f"At least {N_SPLITS} resigned and {N_SPLITS} active employees are required.")
    return Dataset(df, cols, numeric, categorical, warnings)


# ---------- model ----------
def build_pipeline(numeric: list, categorical: list) -> Pipeline:
    categorical_steps = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("encode", OneHotEncoder(handle_unknown="ignore")),
    ])
    preprocess = ColumnTransformer([
        ("num", SimpleImputer(strategy="median", keep_empty_features=True), numeric),
        ("cat", categorical_steps, categorical),
    ])
    forest = RandomForestClassifier(n_estimators=300, min_samples_leaf=3,
                                    random_state=RANDOM_STATE, n_jobs=-1)
    return Pipeline([("preprocess", preprocess), ("forest", forest)])


def train(data: Dataset) -> ModelResult:
    """Score every employee with a model that never saw that employee."""
    X, y = data.frame[data.features], data.frame["Attrition_Num"]
    scores = np.zeros(len(y))
    importances = []
    folds = StratifiedKFold(N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    for train_idx, test_idx in folds.split(X, y):
        model = build_pipeline(data.numeric, data.categorical)
        model.fit(X.iloc[train_idx], y.iloc[train_idx])
        X_test, y_test = X.iloc[test_idx], y.iloc[test_idx]
        scores[test_idx] = model.predict_proba(X_test)[:, 1] * 100
        importances.append(permutation_importance(
            model, X_test, y_test, scoring="roc_auc", n_repeats=5,
            random_state=RANDOM_STATE).importances_mean)
    final = build_pipeline(data.numeric, data.categorical).fit(X, y)
    importance = pd.DataFrame(
        {"Feature": data.features, "Importance": np.mean(importances, axis=0)}
    ).sort_values("Importance")
    return ModelResult(final, scores, importance)


def evaluate(y: pd.Series, scores: np.ndarray, threshold: float) -> dict:
    proba, pred = scores / 100, scores >= threshold
    return {
        "Accuracy": accuracy_score(y, pred),
        "Precision": precision_score(y, pred, zero_division=0),
        "Recall": recall_score(y, pred, zero_division=0),
        "F1": f1_score(y, pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y, proba),
        "PR-AUC": average_precision_score(y, proba),
        "Brier": brier_score_loss(y, proba),
    }


# ---------- onboarding helpers ----------
def demo_csv_bytes(rows: int = 600) -> bytes:
    """Synthetic data for trying the app. Its patterns are planted, not real."""
    rng = np.random.default_rng(RANDOM_STATE)
    roles = {"Housekeeping": ("Housekeeping Staff", 5000), "F&B": ("F&B Staff", 5500),
             "Revenue": ("Front Office Staff", 6500), "Facility": ("Maintenance Staff", 6000),
             "Finance": ("Finance Staff", 8000), "HR": ("HR Staff", 7500)}
    department = rng.choice(list(roles), rows)
    base = np.array([roles[d][1] for d in department])
    income = (base * rng.normal(1, 0.18, rows)).clip(3000).round()
    satisfaction = rng.integers(1, 5, rows)
    overtime = rng.random(rows) < 0.3
    distance = rng.integers(1, 41, rows)
    logit = (1.4 * overtime - 0.8 * (satisfaction - 2.5)
             - 4.0 * (income / base - 1) + 0.04 * (distance - 20) - 2.2)
    left = rng.random(rows) < 1 / (1 + np.exp(-logit))
    hired = pd.Timestamp("2019-01-01") + pd.to_timedelta(rng.integers(0, 2400, rows), "D")
    ended = hired + pd.to_timedelta(rng.integers(60, 400, rows), "D")
    frame = pd.DataFrame({
        "full_name": [f"Demo Employee {i:03d}" for i in range(1, rows + 1)],
        "gender": rng.choice(["Female", "Male"], rows),
        "department": department,
        "role_title": [roles[d][0] for d in department],
        "monthly_income": income.astype(int),
        "job_satisfaction": satisfaction,
        "overtime": np.where(overtime, "Yes", "No"),
        "distancefromhome": distance,
        "hire_date": hired.strftime("%Y-%m-%d"),
        "termination_date": np.where(left, ended.strftime("%Y-%m-%d"), ""),
        "status": np.where(left, "resigned", "active"),
    })
    return frame.to_csv(index=False).encode("utf-8-sig")


def template_csv_bytes() -> bytes:
    """Column names with two example rows (real files need more rows)."""
    return (
        "full_name,gender,department,role_title,monthly_income,job_satisfaction,"
        "overtime,distancefromhome,hire_date,termination_date,status\n"
        "Employee 1,Female,F&B,F&B Staff,6000,2,Yes,12,2023-01-15,2025-06-01,resigned\n"
        "Employee 2,Male,HR,HR Staff,8000,4,No,5,2022-03-10,,active\n"
    ).encode("utf-8-sig")


def model_reliability(auc: float) -> tuple:
    """Rule-of-thumb reading of ROC-AUC: (level, message)."""
    if auc < 0.6:
        return "weak", "Predictions are close to guessing. Do not act on individual scores."
    if auc < 0.75:
        return "moderate", "Treat scores as hints and verify them with other information."
    if auc < 0.95:
        return "good", "The model separates leavers reasonably well on this data."
    return "suspicious", "Unusually high. Check for data leakage before trusting it."


# ---------- business logic and output safety ----------
def risk_levels(scores, medium: float, high: float) -> np.ndarray:
    scores = np.asarray(scores)
    return np.select([scores >= high, scores >= medium], ["High", "Medium"], "Low")


def retention_economics(scores, replacement_cost: float, effectiveness_pct: float,
                        cost_per_employee: float) -> dict:
    scores = np.asarray(scores, dtype=float)
    savings = scores.sum() / 100 * effectiveness_pct / 100 * replacement_cost
    cost = len(scores) * cost_per_employee
    net = savings - cost
    return {"cost": cost, "savings": savings, "net": net,
            "roi": net / cost * 100 if cost > 0 else None}


def escape_markdown(text: object) -> str:
    return re.sub(r"([\\`*_{}\[\]()<>#+\-.!|~:$])", r"\\\1", str(text))


def to_safe_csv(table: pd.DataFrame) -> bytes:
    """Neutralise spreadsheet formula injection before export."""
    def safe(value):
        if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
            return "'" + value
        if isinstance(value, str) and value.startswith(("\t", "\r")):
            return "'" + value
        return value

    out = table.copy()
    for col in out.columns:
        if not pd.api.types.is_numeric_dtype(out[col]):
            out[col] = out[col].astype(object).map(safe)
    out.columns = [safe(str(c)) for c in out.columns]
    return out.to_csv(index=False).encode("utf-8-sig")
