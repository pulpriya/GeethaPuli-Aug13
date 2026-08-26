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
    match = re.match(
        r"\s*(sum|avg|mean|count|max|min)\s*\(\s*([^)]+)\s*\)"
        r"(?:\s+as\s+([A-Za-z0-9_]+))?\s*$",
        logic,
        flags=re.IGNORECASE,
    )
    if match:
        operation, column, alias = match.groups()
        operation = "mean" if operation.lower() == "avg" else operation.lower()
        return column.strip(), operation, alias or f"{operation}_{column.strip()}"
    return None


def run(silver_paths: List[str], sttm_path: str, business_intent: str, run_id: str) -> List[str]:
    GOLD_DIR.mkdir(parents=True, exist_ok=True)
    audit = AuditLogger(run_id)
    out_paths = []
    sttm = pd.read_csv(sttm_path)

    tables: Dict[str, pd.DataFrame] = {}
    for p in silver_paths:
        df = pd.read_parquet(p)
        stem = Path(p).stem
        name = _clean_table_name(stem.replace(f"_silver_{run_id}", ""))
        tables[name] = df
        tables[_clean_table_name(stem.replace(f"_{run_id}", ""))] = df
        base_name = re.sub(r"_[0-9]+$", "", name)
        tables[base_name] = df
        tables[f"{base_name}_silver"] = df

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
        join_rules = [r for r in rules if str(r.get("transformation_type", "")).lower() == "join"]
        source_rules = [r for r in rules if str(r.get("source_column", "")) != "*"]
        base_name = _normalize_name(join_rules[0].get("source_table", "") if join_rules else source_rules[0].get("source_table", ""))
        if base_name not in tables:
            raise ValueError(f"Gold STTM source table not found: {base_name}")
        df = tables[base_name].copy()

        for r in rules:
            logic = str(r.get("transformation_logic", ""))
            rtype = str(r.get("transformation_type", "")).lower()
            if rtype == "join":
                parsed = _parse_join(logic)
                if not parsed:
                    raise ValueError(f"Invalid Gold join rule: {logic}")
                left, right, key = parsed
                left_table = tables.get(_normalize_name(left))
                right_table = tables.get(_normalize_name(right))
                if left_table is None or right_table is None:
                    raise ValueError(f"Gold STTM join table not found: {left}:{right}")
                df = left_table.merge(right_table, on=key, how="left", suffixes=("", "_right"))

        group_cols = []
        for r in rules:
            if str(r.get("transformation_type", "")).lower() == "group_by":
                group_col = str(r.get("target_column", "")).strip() or _parse_group_by(str(r.get("transformation_logic", "")))
                if group_col:
                    group_cols.append(group_col)

        aggregate_specs = []
        for r in rules:
            if str(r.get("transformation_type", "")).lower() == "aggregate":
                aggregate_logic = str(r.get("transformation_logic", ""))
                agg = _parse_aggregate(aggregate_logic)
                if not agg:
                    raise ValueError(f"Invalid Gold aggregate rule: {logic}")
                aggregate_specs.append(agg)

        if aggregate_specs:
            aggregations = {column: operation for column, operation, _ in aggregate_specs}
            aliases = {column: alias for column, _, alias in aggregate_specs}
            missing = [column for column in aggregations if column not in df.columns]
            if missing:
                raise ValueError(f"Gold STTM aggregate columns not found: {missing}")
            if group_cols:
                missing_groups = [column for column in group_cols if column not in df.columns]
                if missing_groups:
                    raise ValueError(f"Gold STTM group columns not found: {missing_groups}")
                df = df.groupby(group_cols, as_index=False).agg(aggregations).rename(columns=aliases)
            else:
                df = df.agg(aggregations).to_frame().T.rename(columns=aliases)

        rename_map = {}
        for r in rules:
            source = str(r.get("source_column", "")).strip()
            target = str(r.get("target_column", "")).strip()
            if source and target and source != "*" and source != target and source in df.columns:
                rename_map[source] = target
        if rename_map:
            df = df.rename(columns=rename_map)

        approved_columns = [str(r.get("target_column", "")).strip() for r in rules]
        approved_columns = [column for column in dict.fromkeys(approved_columns) if column and column != "*"]
        if approved_columns:
            df = df[[column for column in approved_columns if column in df.columns]]

        if "pk_gold_id" not in df.columns:
            df.insert(0, "pk_gold_id", range(1, len(df) + 1))

        out_path = GOLD_DIR / f"{tgt_table}_{run_id}.parquet"
        df.to_parquet(out_path, index=False)
        audit.log("gold_agent", "wrote_parquet", output_path=str(out_path))
        out_paths.append(str(out_path))

    return out_paths
