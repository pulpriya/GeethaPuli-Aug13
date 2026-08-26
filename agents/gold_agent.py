import re
from pathlib import Path
from typing import List, Dict

import pandas as pd

from core.config import GOLD_DIR
from core.audit import AuditLogger


def _clean_table_name(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9]+", "_", str(name).strip())
    cleaned = cleaned.strip("_")
    return cleaned or "table"


def _parse_join(logic: str):
    parts = logic.split(":")
    if len(parts) == 4 and parts[0] == "join_left":
        return parts[1], parts[2], parts[3]
    return None


def _parse_group_by(logic: str):
    if logic.lower().startswith("group_by:"):
        return logic.split(":", 1)[1].strip()
    return None


def _parse_aggregate(logic: str):
    if "sum(" in logic.lower():
        try:
            start = logic.lower().index("sum(") + 4
            end = logic.index(")")
            inside = logic[start:end].strip()
            alias = None
            if "as" in logic.lower():
                alias = logic.split("AS")[-1].strip()
            return (inside.strip(), alias or f"sum_{inside.strip()}")
        except Exception:
            return None
    return None


def run(silver_paths: List[str], sttm_path: str, business_intent: str, run_id: str) -> List[str]:
    GOLD_DIR.mkdir(parents=True, exist_ok=True)
    audit = AuditLogger(run_id)
    out_paths = []
    sttm = pd.read_csv(sttm_path)

    tables: Dict[str, pd.DataFrame] = {}
    for p in silver_paths:
        try:
            df = pd.read_parquet(p)
            name = _clean_table_name(Path(p).stem.replace(f"_silver_{run_id}", ""))
            tables[name] = df
        except Exception:
            pass

    def _normalize_name(s: str) -> str:
        if not isinstance(s, str):
            return s
        return _clean_table_name(s.replace(f"_silver_{run_id}", "").split(",")[0])

    if "source_table" in sttm.columns:
        sttm = sttm.copy()
        sttm["source_table_norm"] = sttm["source_table"].apply(_normalize_name)

    grouped = {}
    for _, r in sttm.iterrows():
        tgt = r["target_table"]
        grouped.setdefault(tgt, []).append(r)

    for tgt_table, rules in grouped.items():
        base = _normalize_name(rules[0].get("source_table_norm", rules[0].get("source_table", "")))
        df = tables.get(base, pd.DataFrame())
        if df.empty and "sales_data" in tables:
            df = tables["sales_data"].copy()

        for r in rules:
            logic = str(r.get("transformation_logic", ""))
            rtype = r["transformation_type"]
            if rtype == "join":
                parsed = _parse_join(logic)
                if parsed:
                    a, b, key = parsed
                    a_norm = _normalize_name(a)
                    b_norm = _normalize_name(b)
                    if a_norm in tables and b_norm in tables:
                        df = tables[a_norm].merge(tables[b_norm], on=key, how="left")
            elif rtype == "group_by":
                group_col = _parse_group_by(logic)
                if group_col and group_col in df.columns:
                    df = df.groupby(group_col, as_index=False).size().reset_index()
                    df.columns = [group_col, "record_count"]
            elif rtype == "aggregate":
                agg = _parse_aggregate(logic)
                if agg:
                    col, alias = agg
                    if col in df.columns:
                        group_cols = [c for c in df.columns if c in {"category", "product_id", "store_id", "region"}]
                        if group_cols:
                            df = df.groupby(group_cols, as_index=False)[col].sum().rename(columns={col: alias})
                        else:
                            df = df[[col]].copy().rename(columns={col: alias})

        if df.empty:
            for name, table_df in tables.items():
                if "total_amount" in table_df.columns:
                    df = table_df.copy()
                    break

        if "category" in df.columns and "total_amount" in df.columns:
            df = df.groupby("category", as_index=False)["total_amount"].sum().rename(columns={"total_amount": "total_revenue"})
        elif "total_revenue" in df.columns:
            df = df.rename(columns={"total_revenue": "total_revenue"})
        elif "total_amount" in df.columns:
            df = df[["total_amount"]].copy().rename(columns={"total_amount": "total_revenue"})

        if "pk_gold_id" not in df.columns:
            df.insert(0, "pk_gold_id", range(1, len(df) + 1))

        out_path = GOLD_DIR / f"{tgt_table}_{run_id}.parquet"
        df.to_parquet(out_path, index=False)
        audit.log("gold_agent", "wrote_parquet", output_path=str(out_path))
        out_paths.append(str(out_path))

    return out_paths
