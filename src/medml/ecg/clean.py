"""Stage 2 - validate and clean PTB-XL.

Inputs: the raw files from ``download``. Outputs, in ``data/ecg/interim``:

* ``signals_<fs>hz.npy`` - every waveform decoded once to float32 millivolts,
  shape ``(n_records, 12, n_samples)``, rows aligned with the table below;
* ``records.parquet`` - one row per record: identifiers, demographics, split, labels for
  every task, signal-quality measurements and the resulting inclusion flags;

and ``reports/ecg/data_quality.json``, the cleaning funnel (what was removed and why).

Checks, in order:

1. **Schema and integrity** - required columns, unique ``ecg_id``, and no patient appearing
   in more than one stratification fold (which would leak between train and test).
2. **Demographics** - ages above 89 are stored as 300 for anonymisation; mapped to 90.
   Heights and weights outside physiological ranges are set to missing.
3. **Labels** - ``scp_codes`` parsed and mapped to each benchmark task. Records without
   any label for a task cannot be used for that task.
4. **Waveforms** - 12 leads in the standard order, expected length, no NaN/inf, no flat
   (disconnected) lead, no amplitude beyond ``max_abs_mv``.

Recordings failing the waveform checks are excluded from training only. Validation and
test folds are left untouched so that scores stay comparable with published results.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import wfdb
from rich.progress import track

from medml.core.logging import get_logger
from medml.core.paths import ProjectPaths
from medml.ecg.config import ECGConfig
from medml.ecg.labels import load_statements, parse_scp_codes, task_labels

log = get_logger(__name__)

PATHS = ProjectPaths("ecg")
LEADS = ("I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6")
TASKS = ("superdiagnostic", "subdiagnostic", "diagnostic", "form", "rhythm")
NOISE_COLUMNS = ("baseline_drift", "static_noise", "burst_noise", "electrodes_problems")
REQUIRED_COLUMNS = {
    "ecg_id",
    "patient_id",
    "age",
    "sex",
    "height",
    "weight",
    "scp_codes",
    "strat_fold",
    "filename_lr",
    "filename_hr",
    "validated_by_human",
    *NOISE_COLUMNS,
    "pacemaker",
}


def signals_path(fs: int) -> Any:
    return PATHS.interim / f"signals_{fs}hz.npy"


def records_path() -> Any:
    return PATHS.interim / "records.parquet"


def _split_of(fold: int, cfg: ECGConfig) -> str:
    if fold in cfg.data.test_folds:
        return "test"
    if fold in cfg.data.val_folds:
        return "val"
    if fold in cfg.data.train_folds:
        return "train"
    return "unused"


def read_wfdb(path: Path | str) -> tuple[np.ndarray, int, tuple[str, ...]]:
    """One WFDB record as ``(samples, leads)`` float64 millivolts, sampling rate, lead names."""
    record = wfdb.read_record(path, layout="uniform")
    names = tuple(str(s.name).upper() for s in record.metadata.signals)
    return np.asarray(record.signals.values, dtype=np.float64), int(record.metadata.fs), names


def validate_schema(df: pd.DataFrame) -> None:
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"ptbxl_database.csv is missing columns: {sorted(missing)}")
    if not df.ecg_id.is_unique:
        raise ValueError("ecg_id is not unique")
    folds_per_patient = df.groupby("patient_id").strat_fold.nunique()
    leaking = folds_per_patient[folds_per_patient > 1]
    if not leaking.empty:
        raise ValueError(f"{len(leaking)} patients appear in more than one fold")


def clean_demographics(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["age_anonymised"] = df.age >= 300
    df.loc[df.age_anonymised, "age"] = 90.0
    df.loc[~df.height.between(100, 230), "height"] = np.nan
    df.loc[~df.weight.between(20, 250), "weight"] = np.nan
    df["sex"] = df.sex.map({0: "male", 1: "female"})
    return df


def signal_qc(x: np.ndarray, flat_std: float, max_abs: float) -> dict[str, Any]:
    """Quality measurements for one ``(12, n)`` waveform in mV."""
    finite = np.isfinite(x)
    std = np.where(finite, x, 0.0).std(axis=1)
    flat = [LEADS[i] for i in np.flatnonzero(std < flat_std)]
    return {
        "n_nonfinite": int((~finite).sum()),
        "flat_leads": ",".join(flat),
        "max_abs_mv": float(np.abs(np.where(finite, x, 0.0)).max()),
        "qc_pass": bool(finite.all() and not flat and np.abs(x[finite]).max() <= max_abs),
    }


def clean(cfg: ECGConfig) -> pd.DataFrame:
    PATHS.ensure()
    raw = PATHS.raw
    fs = cfg.data.sampling_rate
    funnel: dict[str, Any] = {}

    df = pd.read_csv(raw / "ptbxl_database.csv")
    validate_schema(df)
    funnel["records_in_metadata"] = len(df)
    funnel["patients"] = int(df.patient_id.nunique())
    funnel["ages_anonymised_300_to_90"] = int((df.age >= 300).sum())
    df = clean_demographics(df)

    statements = load_statements(raw / "scp_statements.csv")
    codes = df.scp_codes.map(parse_scp_codes)
    for task in TASKS:
        df[f"labels_{task}"] = codes.map(
            lambda c, t=task: task_labels(c, statements, t, cfg.data.min_likelihood)
        )
        funnel[f"records_without_{task}_label"] = int((df[f"labels_{task}"].str.len() == 0).sum())
    unknown = {c for d in codes for c in d} - set(statements.index)
    funnel["unknown_scp_codes"] = sorted(unknown)

    df["split"] = df.strat_fold.map(lambda f: _split_of(int(f), cfg))
    for col in NOISE_COLUMNS:
        df[f"flag_{col}"] = df[col].notna()
    df["flag_pacemaker"] = df.pacemaker.notna()

    column = "filename_lr" if fs == 100 else "filename_hr"
    n_samples = 10 * fs
    signals = np.lib.format.open_memmap(
        signals_path(fs), mode="w+", dtype=np.float32, shape=(len(df), 12, n_samples)
    )
    qc_rows = []
    missing_files = 0
    for i, rel in enumerate(track(df[column], description="decoding + QC")):
        try:
            x, rec_fs, names = read_wfdb(raw / rel)
        except FileNotFoundError:
            missing_files += 1
            signals[i] = np.nan
            qc_rows.append(
                {"n_nonfinite": -1, "flat_leads": "", "max_abs_mv": np.nan, "qc_pass": False}
            )
            continue
        if names != LEADS or x.shape != (n_samples, 12) or rec_fs != fs:
            raise ValueError(f"{rel}: unexpected layout {names} {x.shape} fs={rec_fs}")
        sig = x.T.astype(np.float32)
        signals[i] = sig
        qc_rows.append(signal_qc(sig, cfg.data.flatline_std_mv, cfg.data.max_abs_mv))
    signals.flush()
    qc = pd.DataFrame(qc_rows, index=df.index)
    df = pd.concat([df, qc], axis=1)
    df["row"] = np.arange(len(df))

    funnel["missing_waveform_files"] = missing_files
    funnel["records_with_nonfinite_values"] = int((df.n_nonfinite != 0).sum())
    funnel["records_with_flat_lead"] = int((df.flat_leads != "").sum())
    funnel["records_over_amplitude_limit"] = int((df.max_abs_mv > cfg.data.max_abs_mv).sum())
    funnel["records_failing_qc"] = int((~df.qc_pass).sum())
    funnel["records_failing_qc_by_split"] = (
        df[~df.qc_pass].split.value_counts().sort_index().to_dict()
    )
    funnel["metadata_noise_flags"] = {c: int(df[f"flag_{c}"].sum()) for c in NOISE_COLUMNS}
    funnel["records_by_split"] = df.split.value_counts().sort_index().to_dict()

    keep = [
        "row",
        "ecg_id",
        "patient_id",
        "age",
        "age_anonymised",
        "sex",
        "height",
        "weight",
        "strat_fold",
        "split",
        "validated_by_human",
        "n_nonfinite",
        "flat_leads",
        "max_abs_mv",
        "qc_pass",
        *[f"labels_{t}" for t in TASKS],
        *[f"flag_{c}" for c in NOISE_COLUMNS],
        "flag_pacemaker",
    ]
    table = df[keep].reset_index(drop=True)
    table.to_parquet(records_path(), index=False)
    (PATHS.reports / "data_quality.json").write_text(json.dumps(funnel, indent=2, default=str))
    log.info(
        "cleaned %d records: %d fail waveform QC (%s)",
        len(table),
        funnel["records_failing_qc"],
        funnel["records_failing_qc_by_split"],
    )
    return table
