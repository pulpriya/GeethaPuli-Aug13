import json
from datetime import datetime, timezone
from pathlib import Path
from typing import List

import pandas as pd
import plotly.express as px

from core.config import REPORTS_DIR
from core.audit import AuditLogger
from core.llm import generate_business_summary


def generate_report(gold_paths: List[str], business_intent: str, run_id: str) -> str:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    audit = AuditLogger(run_id)
    tables = {}
    for p in gold_paths:
        try:
            df = pd.read_parquet(p)
            tables[Path(p).stem] = df
        except Exception:
            pass

    if not tables:
        summary = {"note": "no gold tables available"}
        out_json = REPORTS_DIR / f"report_{run_id}.json"
        out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        out_html = REPORTS_DIR / f"report_{run_id}.html"
        out_html.write_text("<html><body><p>No data</p></body></html>", encoding="utf-8")
        audit.log("reporter", "generated_empty_report", report=str(out_html))
        return str(out_html)

    name, df = next(iter(tables.items()))
    numeric = df.select_dtypes(include="number")
    chart_html = ""
    if not numeric.empty:
        measurement_col = numeric.columns[0]
        x_axis = df.columns[1] if len(df.columns) > 1 else df.index
        fig = px.bar(df, x=x_axis, y=measurement_col, title=f"{measurement_col} by {name}")
        chart_html = fig.to_html(full_html=False, include_plotlyjs='cdn')

    table_html = df.to_html(index=False)
    narrative = generate_business_summary(
        business_intent=business_intent,
        table_names=list(tables.keys()),
        row_count=int(len(df)) if hasattr(df, "__len__") else None,
        extra_context=f"Generated {datetime.now(timezone.utc).isoformat()}"
    )

    html = f"""
<html>
<head><meta charset='utf-8'><title>Report {run_id}</title></head>
<body>
<h1>Report — {run_id}</h1>
<h2>Question</h2>
<p>{business_intent}</p>
<h2>Executive Answer</h2>
<p>{narrative}</p>
<h2>Charts</h2>
{chart_html}
<h2>Data</h2>
{table_html}
<footer>run_id: {run_id}</footer>
</body></html>
"""

    out_html = REPORTS_DIR / f"report_{run_id}.html"
    out_json = REPORTS_DIR / f"report_{run_id}.json"
    out_html.write_text(html, encoding="utf-8")
    out_json.write_text(json.dumps({"run_id": run_id, "tables": list(tables.keys())}, indent=2), encoding="utf-8")
    audit.log("reporter", "generated_report", report=str(out_html))
    return str(out_html)
