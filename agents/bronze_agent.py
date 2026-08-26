from datetime import datetime, timezone
from pathlib import Path
import re
from typing import List

import pandas as pd

from core.config import BRONZE_DIR
from core.audit import AuditLogger


def _clean_table_name(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9]+", "_", str(name).strip())
    cleaned = cleaned.strip("_")
    return cleaned or "table"


def _cast_column(df: pd.DataFrame, src: str, tgt: str, logic: str):
    if src not in df.columns:
        return
    if logic == "datetime":
        df[src] = pd.to_datetime(df[src], errors="coerce")
        df.rename(columns={src: tgt}, inplace=True)
    elif logic == "float":
        df[src] = pd.to_numeric(df[src], errors="coerce")
        df.rename(columns={src: tgt}, inplace=True)
    elif logic == "int":
        df[src] = pd.to_numeric(df[src], errors="coerce").astype("Int64")
        df.rename(columns={src: tgt}, inplace=True)
    elif logic in {"str", "passthrough", "string"}:
        df[src] = df[src].astype(str)
        df.rename(columns={src: tgt}, inplace=True)


def run(input_files: List[str], sttm_path: str, run_id: str) -> List[str]:
    BRONZE_DIR.mkdir(parents=True, exist_ok=True)
    audit = AuditLogger(run_id)
    out_paths = []
    sttm = pd.read_csv(sttm_path)
    if "source_table" in sttm.columns:
        sttm["source_table_norm"] = sttm["source_table"].map(_clean_table_name)

    for fp in input_files:
        p = Path(fp)
        table = _clean_table_name(p.stem)
        if not p.exists():
            continue
        df = pd.read_csv(fp)
        rules = sttm[sttm["source_table_norm"] == table].copy() if "source_table_norm" in sttm.columns else sttm
        for _, r in rules.iterrows():
            ttype = r["transformation_type"]
            if ttype == "type_cast":
                _cast_column(df, r["source_column"], r["target_column"], r["transformation_logic"])
            elif ttype == "passthrough":
                if r["source_column"] in df.columns:
                    df.rename(columns={r["source_column"]: r["target_column"]}, inplace=True)

        df["_load_timestamp"] = datetime.now(timezone.utc).isoformat()
        df["_source_file"] = str(p)

        out_name = f"{table}_bronze_{run_id}.parquet"
        out_path = BRONZE_DIR / out_name
        df.to_parquet(out_path, index=False)
        audit.log("bronze_agent", "wrote_parquet", input_shape=len(df), output_path=str(out_path))
        out_paths.append(str(out_path))

    return out_paths
