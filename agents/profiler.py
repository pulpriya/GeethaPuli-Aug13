import json
from pathlib import Path
from typing import List

import pandas as pd

from core.config import PROFILES_DIR
from core.audit import AuditLogger


def _detect_mixed_dates(series: pd.Series) -> bool:
    s = series.dropna().astype(str)
    if s.empty:
        return False
    mmdd = s.str.match(r"^\d{1,2}/\d{1,2}/\d{4}$")
    ymd = s.str.match(r"^\d{4}-\d{2}-\d{2}$")
    return (mmdd.mean() > 0.1) and (ymd.mean() > 0.1)


def profile(file_paths: List[str], run_id: str) -> str:
    PROFILES_DIR.mkdir(parents=True, exist_ok=True)
    audit = AuditLogger(run_id)
    profile = {"run_id": run_id, "tables": {}, "candidate_join_keys": {}}

    join_counts = {}

    for fp in file_paths:
        p = Path(fp)
        name = p.stem
        try:
            df = pd.read_csv(fp, low_memory=False)
        except Exception:
            df = pd.DataFrame()
        t = {"row_count": int(len(df)), "columns": {}}
        for col in df.columns:
            series = df[col]
            colinfo = {"dtype": str(series.dtype),
                       "null_count": int(series.isna().sum()),
                       "null_pct": float(series.isna().mean()),
                       "unique_count": int(series.nunique(dropna=True)),
                       "sample_values": [],
                       "quality_flags": []}
            nonnull = series.dropna().astype(str)
            colinfo["sample_values"] = nonnull.unique().tolist()[:5]
            if pd.api.types.is_numeric_dtype(series):
                try:
                    colinfo.update({
                        "min": float(series.min()),
                        "max": float(series.max()),
                        "mean": float(series.mean()),
                    })
                except Exception:
                    pass
            else:
                if _detect_mixed_dates(series):
                    colinfo["quality_flags"].append("mixed_date_formats")
                if nonnull.str.len().mean() if len(nonnull) else 0 < 6:
                    colinfo["quality_flags"].append("possible_abbreviations")

            t["columns"][col] = colinfo

            if col.endswith("_id"):
                join_counts.setdefault(col, set()).add(name)

        profile["tables"][name] = t

    # candidate join keys
    for col, tables in join_counts.items():
        if len(tables) >= 2:
            profile["candidate_join_keys"][col] = sorted(list(tables))

    out_path = PROFILES_DIR / f"profile_combined_{run_id}.json"
    out_path.write_text(json.dumps(profile, default=str, indent=2), encoding="utf-8")
    audit.log("profiler", "completed", profile_path=str(out_path))
    return str(out_path)
