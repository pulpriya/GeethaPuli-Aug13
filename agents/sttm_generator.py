import csv
import io
import json
import os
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
            row = {k: (r.get(k, "") if r.get(k, "") is not None else "") for k in REQUIRED_COLS}
            writer.writerow(row)
    return str(out_path)


def _extract_csv_block(raw_text: str) -> str:
    if not raw_text:
        raise ValueError("Empty LLM response")
    fenced = re.findall(r"```(?:csv)?\s*(.*?)```", raw_text, flags=re.I | re.S)
    if fenced:
        return fenced[0].strip()
    text = raw_text.strip()
    if text.startswith("source_schema,") or ",source_table," in text:
        return text
    raise ValueError("No CSV block found in LLM response")


def _parse_llm_csv(csv_text: str) -> List[dict]:
    reader = csv.DictReader(io.StringIO(csv_text))
    if reader.fieldnames is None:
        raise ValueError("No columns recognized in LLM CSV")
    normalized = []
    for row in reader:
        record = {col: (row.get(col, "") or "") for col in REQUIRED_COLS}
        normalized.append({k: str(v).strip() for k, v in record.items()})
    if not normalized:
        raise ValueError("No rows in LLM CSV")
    return normalized


def _call_llm(prompt: str, system_prompt: str) -> str:
    provider = (os.getenv("LLM_PROVIDER") or "groq").strip().lower()
    if provider == "groq":
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise ValueError("GROQ_API_KEY is not set")
        try:
            from groq import Groq
        except Exception as exc:
            raise RuntimeError("groq package is not installed") from exc
        client = Groq(api_key=api_key)
        model = os.getenv("GROQ_MODEL", "groq/compound-mini")
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ],
            temperature=0.1,
            max_tokens=2000,
        )
        content = getattr(resp.choices[0].message, "content", "")
        if not content:
            raise ValueError("Groq returned empty content")
        return str(content)

    if provider == "github":
        token = os.getenv("GITHUB_TOKEN")
        if not token:
            raise ValueError("GITHUB_TOKEN is not set")
        import requests
        payload = {
            "model": os.getenv("GITHUB_MODEL", "openai/gpt-4.1-mini"),
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.1,
            "max_tokens": 2000,
        }
        resp = requests.post(
            os.getenv("GITHUB_BASE_URL", "https://models.github.ai/inference"),
            headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
            json=payload,
            timeout=60,
        )
        resp.raise_for_status()
        data = resp.json()
        content = (data.get("choices") or [{}])[0].get("message", {}).get("content", "")
        if not content:
            raise ValueError("GitHub model returned empty content")
        return str(content)

    raise ValueError(f"Unsupported LLM provider: {provider}")


def _llm_fallback_bronze(profile_data: dict):
    rows = []
    for table, tinfo in profile_data.get("tables", {}).items():
        table_name = _clean_table_name(table)
        for col, cinfo in tinfo.get("columns", {}).items():
            dtype = str(cinfo.get("dtype", "object")).lower()
            logic = "str"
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
                "transformation_type": "type_cast",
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
    return rows


def _llm_fallback_silver(bronze_sttm_path: str):
    rows = []
    with open(bronze_sttm_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            table_name = _clean_table_name(r.get("source_table", ""))
            target_table = _clean_table_name(r.get("target_table", "")).replace("_bronze", "_silver")
            logic = str(r.get("transformation_logic", "")).lower()
            if r.get("transformation_type") == "type_cast" and logic == "datetime":
                ttype, tlogic = "date", "date_standardise"
            elif "category" in r.get("source_column", "").lower() or "segment" in r.get("source_column", "").lower():
                ttype, tlogic = "normalize_text", "lowercase_trim"
            elif "null" in logic or "int" in logic or "float" in logic:
                ttype, tlogic = "cleanse", "fill_nulls"
            else:
                ttype, tlogic = "passthrough", "passthrough"
            rows.append({
                **r,
                "source_table": table_name,
                "target_schema": "silver",
                "target_table": target_table,
                "transformation_type": ttype,
                "transformation_logic": tlogic,
            })
    return rows


def _llm_fallback_gold(business_intent: str):
    business_text = (business_intent or "").lower()
    rows = []
    if "category" in business_text or "revenue" in business_text or "sales" in business_text:
        rows = [
            {
                "source_schema": "silver",
                "source_table": "sales_data_silver",
                "source_column": "product_id",
                "target_schema": "gold",
                "target_table": "analytics_gold",
                "target_column": "product_id",
                "transformation_type": "join",
                "transformation_logic": "join_left:sales_data:products:product_id",
            },
            {
                "source_schema": "silver",
                "source_table": "sales_data_silver",
                "source_column": "category",
                "target_schema": "gold",
                "target_table": "analytics_gold",
                "target_column": "category",
                "transformation_type": "group_by",
                "transformation_logic": "group_by:category",
            },
            {
                "source_schema": "silver",
                "source_table": "sales_data_silver",
                "source_column": "total_amount",
                "target_schema": "gold",
                "target_table": "analytics_gold",
                "target_column": "total_revenue",
                "transformation_type": "aggregate",
                "transformation_logic": "SUM(total_amount) AS total_revenue",
            },
        ]
    return rows


def generate_bronze_sttm(profile_path: str, business_intent: str, run_id: str) -> str:
    _ensure_sttm_dir()
    audit = AuditLogger(run_id)
    p = Path(profile_path)
    data = json.loads(p.read_text(encoding="utf-8"))
    rows = _llm_fallback_bronze(data)
    llm_success = False
    fallback_reason = None

    try:
        prompt = (
            "You are generating a Bronze STTM CSV.\n"
            "Return only a CSV with these exact columns and headers: "
            + ",".join(REQUIRED_COLS) + "\n"
            "Business intent: " + (business_intent or "") + "\n"
            "Profile JSON:\n" + json.dumps(data, default=str)[:15000] + "\n"
            "Rules: 1) map every column from each source table to the bronze target table; 2) include two metadata_inject rows per table; 3) use transformation_type = type_cast or metadata_inject; 4) transformation_logic values must be one of: datetime, int, float, str, _load_timestamp, _source_file."
        )
        response = _call_llm(prompt, "You create deterministic source-to-target mapping CSVs for a data engineering pipeline.")
        csv_text = _extract_csv_block(response)
        llm_rows = _parse_llm_csv(csv_text)
        if llm_rows and all(k in llm_rows[0] for k in REQUIRED_COLS):
            rows = llm_rows
            llm_success = True
    except Exception as exc:
        fallback_reason = type(exc).__name__

    out = Path(STTM_DIR) / f"sttm_bronze_{run_id}.csv"
    path = _write_sttm(rows, out)
    audit.log("sttm_generator", "generated_bronze", sttm_path=path,
              llm_success=llm_success, fallback_used=not llm_success,
              fallback_reason=fallback_reason)
    return path


def generate_silver_sttm(bronze_paths: List[str], bronze_sttm_path: str, business_intent: str, run_id: str) -> str:
    _ensure_sttm_dir()
    audit = AuditLogger(run_id)
    rows = _llm_fallback_silver(bronze_sttm_path)
    llm_success = False
    fallback_reason = None

    try:
        with open(bronze_sttm_path, "r", encoding="utf-8") as f:
            bronze_csv = f.read()
        prompt = (
            "You are generating a Silver STTM CSV.\n"
            "Return only a CSV with these exact columns and headers: " + ",".join(REQUIRED_COLS) + "\n"
            "Business intent: " + (business_intent or "") + "\n"
            "Bronze STTM CSV:\n" + bronze_csv[:15000] + "\n"
            "Rules: 1) convert date fields to normalized YYYY-MM-DD; 2) standardize text values like category and customer segment; 3) handle nulls; 4) keep the same row structure but target_schema='silver' and target_table names ending in _silver; 5) do not invent columns outside the bronze schema."
        )
        response = _call_llm(prompt, "You produce deterministic silver-layer transformation mappings.")
        csv_text = _extract_csv_block(response)
        llm_rows = _parse_llm_csv(csv_text)
        if llm_rows and all(k in llm_rows[0] for k in REQUIRED_COLS):
            rows = llm_rows
            llm_success = True
    except Exception as exc:
        fallback_reason = type(exc).__name__

    out = Path(STTM_DIR) / f"sttm_silver_{run_id}.csv"
    path = _write_sttm(rows, out)
    audit.log("sttm_generator", "generated_silver", sttm_path=path,
              llm_success=llm_success, fallback_used=not llm_success,
              fallback_reason=fallback_reason)
    return path


def generate_gold_sttm(silver_paths: List[str], silver_sttm_path: str, business_intent: str, run_id: str) -> str:
    _ensure_sttm_dir()
    audit = AuditLogger(run_id)
    rows = _llm_fallback_gold(business_intent)
    llm_success = False
    fallback_reason = None

    try:
        silver_summary = []
        for p in silver_paths:
            try:
                import pandas as pd
                df = pd.read_parquet(p)
                silver_summary.append({"table": Path(p).stem, "columns": list(df.columns), "rows": int(len(df))})
            except Exception:
                pass
        prompt = (
            "You are generating a Gold STTM CSV for an analytics layer.\n"
            "Return only a CSV with these exact columns and headers: " + ",".join(REQUIRED_COLS) + "\n"
            "Business intent: " + (business_intent or "") + "\n"
            "Silver tables summary:\n" + json.dumps(silver_summary, default=str)[:15000] + "\n"
            "Rules: 1) use target_schema='gold'; 2) build join/group_by/aggregate rules only if they match the business intent; 3) for category revenue questions use group_by:category and SUM(total_amount) AS total_revenue; 4) return a single row per rule."
        )
        response = _call_llm(prompt, "You create deterministic gold-layer analytics mapping CSVs.")
        csv_text = _extract_csv_block(response)
        llm_rows = _parse_llm_csv(csv_text)
        if llm_rows and all(k in llm_rows[0] for k in REQUIRED_COLS):
            rows = llm_rows
            llm_success = True
    except Exception as exc:
        fallback_reason = type(exc).__name__

    out = Path(STTM_DIR) / f"sttm_gold_{run_id}.csv"
    path = _write_sttm(rows, out)
    audit.log("sttm_generator", "generated_gold", sttm_path=path,
              llm_success=llm_success, fallback_used=not llm_success,
              fallback_reason=fallback_reason)
    return path
