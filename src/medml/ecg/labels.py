"""PTB-XL label handling.

Each record carries a dict of SCP-ECG statements with a likelihood, e.g.
``{'IMI': 35.0, 'NORM': 0.0, 'SR': 0.0}``. ``scp_statements.csv`` says which statements
are diagnostic / form / rhythm and maps diagnostic ones to 23 sub-classes and 5
super-classes. The benchmark tasks are defined by these mappings.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pandas as pd

from medml.ecg.config import Task

SUPERCLASSES = ("NORM", "MI", "STTC", "CD", "HYP")
SUPERCLASS_NAMES = {
    "NORM": "Normal ECG",
    "MI": "Myocardial infarction",
    "STTC": "ST/T change",
    "CD": "Conduction disturbance",
    "HYP": "Hypertrophy",
}


def parse_scp_codes(raw: str) -> dict[str, float]:
    """Parse the ``scp_codes`` column (a Python dict literal) safely."""
    value = ast.literal_eval(raw)
    if not isinstance(value, dict):
        raise ValueError(f"scp_codes is not a dict: {raw!r}")
    return {str(k): float(v) for k, v in value.items()}


def load_statements(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, index_col=0)
    for col in ("diagnostic", "form", "rhythm"):
        df[col] = df[col].fillna(0).astype(bool)
    return df


def task_labels(
    codes: dict[str, float], statements: pd.DataFrame, task: Task, min_likelihood: float = 0.0
) -> list[str]:
    """Labels of one record for ``task``, sorted and de-duplicated."""
    out: set[str] = set()
    for code, likelihood in codes.items():
        if likelihood < min_likelihood or code not in statements.index:
            continue
        row = statements.loc[code]
        if task == "superdiagnostic" and row.diagnostic:
            out.add(str(row.diagnostic_class))
        elif task == "subdiagnostic" and row.diagnostic:
            out.add(str(row.diagnostic_subclass))
        elif (
            (task == "diagnostic" and row.diagnostic)
            or (task == "form" and row.form)
            or (task == "rhythm" and row.rhythm)
        ):
            out.add(code)
    return sorted(out)
