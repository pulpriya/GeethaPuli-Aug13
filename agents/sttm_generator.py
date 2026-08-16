import csv
import json
from pathlib import Path
from typing import List

from core.config import STTM_DIR, BRONZE_DIR, SILVER_DIR, GOLD_DIR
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
        for col, cinfo in tinfo.get("columns", {}).items():
            dtype = cinfo.get("dtype", "object")
            logic = "str"
            ttype = "type_cast"
            if "mixed_date_formats" in cinfo.get("quality_flags", []):
                logic = "datetime"
            elif "int" in dtype:
                logic = "int"
            elif "float" in dtype or "double" in dtype:
                logic = "float"
            rows.append({
                "source_schema": "landing",
                "source_table": table,
                "source_column": col,
                "target_schema": "bronze",
                "target_table": f"{table}_bronze",
                "target_column": col,
                "transformation_type": ttype,
                "transformation_logic": logic,
            })
        # metadata inject rows
        rows.append({
            "source_schema": "landing",
            "source_table": table,
            "source_column": "*",
            "target_schema": "bronze",
            "target_table": f"{table}_bronze",
            "target_column": "_load_timestamp",
            "transformation_type": "metadata_inject",
            "transformation_logic": "_load_timestamp",
        })
        rows.append({
            "source_schema": "landing",
            "source_table": table,
            "source_column": "*",
            "target_schema": "bronze",
            "target_table": f"{table}_bronze",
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
    # naive: for every bronze rule of type_cast datetime -> date normalize, else passthrough
    rows = []
    with open(bronze_sttm_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            if r.get("transformation_type") == "type_cast" and r.get("transformation_logic") == "datetime":
                rows.append({**r, "target_schema": "silver", "target_table": r["target_table"].replace("_bronze", "_silver"), "transformation_type": "date", "transformation_logic": "date"})
            else:
                rows.append({**r, "target_schema": "silver", "target_table": r["target_table"].replace("_bronze", "_silver"), "transformation_type": "passthrough", "transformation_logic": "passthrough"})

    out = Path(STTM_DIR) / f"sttm_silver_{run_id}.csv"
    path = _write_sttm(rows, out)
    audit.log("sttm_generator", "generated_silver", sttm_path=path)
    return path


def generate_gold_sttm(silver_paths: List[str], silver_sttm_path: str, business_intent: str, run_id: str) -> str:
    _ensure_sttm_dir()
    audit = AuditLogger(run_id)
    # naive: if a column total_amount exists, aggregate SUM(total_amount) by product category
    # otherwise produce a passthrough
    rows = []
    # try to inspect silver files for a column named total_amount or product_id
    product_tables = set()
    for p in silver_paths:
        try:
            import pandas as pd
            df = pd.read_parquet(p)
            if "total_amount" in df.columns:
                product_tables.add(Path(p).stem)
        except Exception:
            pass

    # simplistic single gold table
    target_table = "analytics_gold"
    if product_tables:
        rows.append({
            "source_schema": "silver",
            "source_table": ",".join(product_tables),
            "source_column": "total_amount",
            "target_schema": "gold",
            "target_table": target_table,
            "target_column": "total_revenue",
            "transformation_type": "aggregate",
            "transformation_logic": "SUM(total_amount) AS total_revenue",
        })
    else:
        rows.append({
            "source_schema": "silver",
            "source_table": "*",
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
