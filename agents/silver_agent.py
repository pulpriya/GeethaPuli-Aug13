from pathlib import Path
from typing import List

import pandas as pd

from core.config import SILVER_DIR
from core.audit import AuditLogger


def _apply_logic(df: pd.DataFrame, col: str, logic: str):
    lc = logic.lower()
    if "date" in lc:
        df[col] = pd.to_datetime(df[col], errors="coerce").dt.strftime("%Y-%m-%d")
    elif "lower" in lc:
        df[col] = df[col].astype(str).str.lower()
    elif "upper" in lc:
        df[col] = df[col].astype(str).str.upper()
    elif "title" in lc:
        df[col] = df[col].astype(str).str.title()
    elif "strip" in lc or "trim" in lc:
        df[col] = df[col].astype(str).str.strip()
    elif "dedup" in lc:
        df.drop_duplicates(inplace=True)
    elif "fill null" in lc or "fill" in lc:
        try:
            if pd.api.types.is_numeric_dtype(df[col]):
                df[col].fillna(df[col].mean(), inplace=True)
            else:
                df[col].fillna("", inplace=True)
        except Exception:
            pass


def run(bronze_paths: List[str], sttm_path: str, run_id: str) -> List[str]:
    SILVER_DIR.mkdir(parents=True, exist_ok=True)
    audit = AuditLogger(run_id)
    out_paths = []
    sttm = pd.read_csv(sttm_path)

    for p in bronze_paths:
        pth = Path(p)
        base = pth.stem.replace(f"_bronze_{run_id}", "")
        try:
            df = pd.read_parquet(p)
        except Exception:
            continue

        # match rows for this table
        rules = sttm[(sttm["source_table"] == base) | (sttm["source_table"].str.contains(base.replace("_bronze", "_silver"), na=False))]
        for _, r in rules.iterrows():
            tgt_col = r["target_column"]
            src_col = r["source_column"]
            logic = str(r.get("transformation_logic", "")).lower()
            if src_col in df.columns:
                _apply_logic(df, src_col, logic)
                if src_col != tgt_col:
                    df.rename(columns={src_col: tgt_col}, inplace=True)

        # surrogate key as first column
        pk_name = f"pk_{base}_silver_id"
        df.insert(0, pk_name, range(1, len(df) + 1))

        # keep only target columns listed in rules
        target_cols = [c for c in rules["target_column"].tolist() if c and c != "*"]
        cols_to_keep = [pk_name] + [c for c in target_cols if c in df.columns]
        if not cols_to_keep:
            cols_to_keep = df.columns.tolist()

        df = df[cols_to_keep]
        out_path = SILVER_DIR / f"{base}_silver_{run_id}.parquet"
        df.to_parquet(out_path, index=False)
        audit.log("silver_agent", "wrote_parquet", input_path=str(p), output_path=str(out_path))
        out_paths.append(str(out_path))

    return out_paths
