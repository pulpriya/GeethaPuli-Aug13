from pathlib import Path
from typing import List, Dict

import pandas as pd

from core.config import GOLD_DIR
from core.audit import AuditLogger


def _parse_join(logic: str):
    # expect join_left:A:B:key
    parts = logic.split(":")
    if len(parts) == 4 and parts[0] == "join_left":
        return parts[1], parts[2], parts[3]
    return None


def _parse_aggregate(logic: str):
    # expect SUM(col) AS alias
    if "sum(" in logic.lower():
        try:
            inside = logic[logic.lower().index("sum(") + 4: logic.index(")")]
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

    # load silver tables
    tables: Dict[str, pd.DataFrame] = {}
    for p in silver_paths:
        try:
            df = pd.read_parquet(p)
            # normalize silver file stem to a logical table name (strip _silver_{run_id} suffix)
            name = Path(p).stem.replace(f"_silver_{run_id}", "").strip("_")
            tables[name] = df
        except Exception:
            pass

    # normalize source table names inside STTM to match the loaded silver table keys
    def _normalize_name(s: str) -> str:
        if not isinstance(s, str):
            return s
        # remove any _silver_{run_id} suffix and any surrounding whitespace
        return s.replace(f"_silver_{run_id}", "").strip().strip("_")

    sttm = sttm.copy()
    if "source_table" in sttm.columns:
        sttm["source_table_norm"] = sttm["source_table"].apply(lambda x: _normalize_name(x.split(",")[0] if isinstance(x, str) else x))

    # group by target_table using normalized source references
    grouped = {}
    for _, r in sttm.iterrows():
        tgt = r["target_table"]
        grouped.setdefault(tgt, []).append(r)

    for tgt_table, rules in grouped.items():
        # start from first source table (use normalized name)
        base = rules[0].get("source_table_norm", rules[0]["source_table"]).split(",")[0]
        df = tables.get(base, pd.DataFrame())
        for r in rules:
            if r["transformation_type"] == "join":
                parsed = _parse_join(r["transformation_logic"])
                if parsed:
                    a, b, key = parsed
                    a_norm = _normalize_name(a)
                    b_norm = _normalize_name(b)
                    if a_norm in tables and b_norm in tables:
                        df = tables[a_norm].merge(tables[b_norm], on=key, how="left")
            elif r["transformation_type"] == "aggregate":
                agg = _parse_aggregate(r["transformation_logic"])
                if agg:
                    col, alias = agg
                    try:
                        g = df.groupby([c for c in df.columns if c != col]).agg({col: "sum"}).reset_index()
                        g.rename(columns={col: alias}, inplace=True)
                        df = g
                    except Exception:
                        pass

        # insert pk
        df.insert(0, "pk_gold_id", range(1, len(df) + 1))
        out_path = GOLD_DIR / f"{tgt_table}_{run_id}.parquet"
        df.to_parquet(out_path, index=False)
        audit.log("gold_agent", "wrote_parquet", output_path=str(out_path))
        out_paths.append(str(out_path))

    return out_paths
