import csv
import json
import re
from pathlib import Path
from typing import List

from core.config import STTM_DIR
from core.audit import AuditLogger


REQUIRED_COLS = [
    "source_schema",
    "source_table",
    "source_column",
    "target_schema",
    "target_table",
    "target_column",
    "transformation_type",
    "transformation_logic",
]


def _clean_table_name(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9]+", "_", str(name).strip())
    cleaned = cleaned.strip("_")
    return cleaned or "table"


def _ensure_sttm_dir():
    STTM_DIR.mkdir(parents=True, exist_ok=True)


def _write_sttm(rows: List[dict], out_path: Path) -> str:
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=REQUIRED_COLS)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)
    return str(out_path)


def generate_bronze_sttm(profile_path: str, business_intent: str, run_id: str) -> str:
    _ensure_sttm_dir()
    audit = AuditLogger(run_id)
    p = Path(profile_path)
    data = json.loads(p.read_text(encoding="utf-8"))
    rows = []
    for table, tinfo in data.get("tables", {}).items():
        table_name = _clean_table_name(table)
        for col, cinfo in tinfo.get("columns", {}).items():
            dtype = str(cinfo.get("dtype", "object")).lower()
            logic = "str"
            ttype = "type_cast"
            if "mixed_date" in str(cinfo.get("quality_flags", [])).lower() or "date" in col.lower():
                logic = "datetime"
            elif "int" in dtype:
                logic = "int"
            elif "float" in dtype or "double" in dtype or "number" in dtype:
                logic = "float"
            rows.append({
                "source_schema": "landing",
                "source_table": table_name,
                "source_column": col,
                "target_schema": "bronze",
                "target_table": f"{table_name}_bronze",
                "target_column": col,
                "transformation_type": ttype,
                "transformation_logic": logic,
            })
        rows.append({
            "source_schema": "landing",
            "source_table": table_name,
            "source_column": "*",
            "target_schema": "bronze",
            "target_table": f"{table_name}_bronze",
            "target_column": "_load_timestamp",
            "transformation_type": "metadata_inject",
            "transformation_logic": "_load_timestamp",
        })
        rows.append({
            "source_schema": "landing",
            "source_table": table_name,
            "source_column": "*",
            "target_schema": "bronze",
            "target_table": f"{table_name}_bronze",
            "target_column": "_source_file",
            "transformation_type": "metadata_inject",
            "transformation_logic": "_source_file",
        })

    out = Path(STTM_DIR) / f"sttm_bronze_{run_id}.csv"
    path = _write_sttm(rows, out)
    audit.log("sttm_generator", "generated_bronze", sttm_path=path)
    return path


def generate_silver_sttm(bronze_paths: List[str], bronze_sttm_path: str, business_intent: str, run_id: str) -> str:
    _ensure_sttm_dir()
    audit = AuditLogger(run_id)
    rows = []
    with open(bronze_sttm_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            table_name = _clean_table_name(r.get("source_table", ""))
            target_table = _clean_table_name(r.get("target_table", "")).replace("_bronze", "_silver")
            logic = str(r.get("transformation_logic", "")).lower()
            if r.get("transformation_type") == "type_cast" and logic == "datetime":
                ttype = "date"
                tlogic = "date_standardise"
            elif "category" in r.get("source_column", "").lower() or "segment" in r.get("source_column", "").lower():
                ttype = "normalize_text"
                tlogic = "lowercase_trim"
            elif "null" in logic or "int" in logic or "float" in logic:
                ttype = "cleanse"
                tlogic = "fill_nulls"
            else:
                ttype = "passthrough"
                tlogic = "passthrough"
            rows.append({
                **r,
                "source_table": table_name,
                "target_schema": "silver",
                "target_table": target_table,
                "transformation_type": ttype,
                "transformation_logic": tlogic,
            })

    out = Path(STTM_DIR) / f"sttm_silver_{run_id}.csv"
    path = _write_sttm(rows, out)
    audit.log("sttm_generator", "generated_silver", sttm_path=path)
    return path


def generate_gold_sttm(silver_paths: List[str], silver_sttm_path: str, business_intent: str, run_id: str) -> str:
    _ensure_sttm_dir()
    audit = AuditLogger(run_id)
    rows = []
    business_text = (business_intent or "").lower()
    target_table = "analytics_gold"
    source_tables = []
    for p in silver_paths:
        try:
            import pandas as pd
            df = pd.read_parquet(p)
            if "total_amount" in df.columns or "quantity" in df.columns or "category" in df.columns:
                source_tables.append(_clean_table_name(Path(p).stem.replace(f"_silver_{run_id}", "")))
        except Exception:
            pass

    source_tables = sorted(set(source_tables))

    if "category" in business_text or "revenue" in business_text or "sales" in business_text:
        rows.append({
            "source_schema": "silver",
            "source_table": "sales_data_silver",
            "source_column": "product_id",
            "target_schema": "gold",
            "target_table": target_table,
            "target_column": "product_id",
            "transformation_type": "join",
            "transformation_logic": "join_left:sales_data:products:product_id",
        })
        rows.append({
            "source_schema": "silver",
            "source_table": "sales_data_silver",
            "source_column": "category",
            "target_schema": "gold",
            "target_table": target_table,
            "target_column": "category",
            "transformation_type": "group_by",
            "transformation_logic": "group_by:category",
        })
        rows.append({
            "source_schema": "silver",
            "source_table": "sales_data_silver",
            "source_column": "total_amount",
            "target_schema": "gold",
            "target_table": target_table,
            "target_column": "total_revenue",
            "transformation_type": "aggregate",
            "transformation_logic": "SUM(total_amount) AS total_revenue",
        })
    elif "store" in business_text or "region" in business_text:
        rows.append({
            "source_schema": "silver",
            "source_table": "sales_data_silver",
            "source_column": "store_id",
            "target_schema": "gold",
            "target_table": target_table,
            "target_column": "store_id",
            "transformation_type": "join",
            "transformation_logic": "join_left:sales_data:stores:store_id",
        })
    else:
        rows.append({
            "source_schema": "silver",
            "source_table": "sales_data_silver",
            "source_column": "*",
            "target_schema": "gold",
            "target_table": target_table,
            "target_column": "*",
            "transformation_type": "passthrough",
            "transformation_logic": "passthrough",
        })

    out = Path(STTM_DIR) / f"sttm_gold_{run_id}.csv"
    path = _write_sttm(rows, out)
    audit.log("sttm_generator", "generated_gold", sttm_path=path)
    return path
