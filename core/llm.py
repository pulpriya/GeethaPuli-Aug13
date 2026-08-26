import os
from typing import Iterable, Optional

try:
    from groq import Groq
except Exception:  # pragma: no cover
    Groq = None

from core.config import LLM_PROVIDER, GROQ_API_KEY, GROQ_MODEL, GITHUB_TOKEN, GITHUB_MODEL


def _fallback_summary(
    business_intent: str,
    table_names: Iterable[str],
    row_count: Optional[int] = None,
    extra_context: Optional[str] = None,
) -> str:
    tables = ", ".join(table_names) if table_names else "unknown"
    rows = row_count if row_count is not None else "unknown"
    return (
        f"The dataset is being used to answer: {business_intent}. "
        f"The relevant tables are {tables}, with approximately {rows} rows in the primary aggregated result. "
        f"This summary was generated locally because no live LLM credentials were configured."
    )


def generate_business_summary(
    business_intent: str,
    table_names: Iterable[str],
    row_count: Optional[int] = None,
    extra_context: Optional[str] = None,
) -> str:
    provider = (os.getenv("LLM_PROVIDER") or LLM_PROVIDER or "groq").strip().lower()
    table_list = list(table_names) if table_names else []

    if provider == "groq":
        api_key = os.getenv("GROQ_API_KEY") or GROQ_API_KEY
        model = os.getenv("GROQ_MODEL") or GROQ_MODEL
        if not api_key or Groq is None:
            return _fallback_summary(business_intent, table_list, row_count, extra_context)

        client = Groq(api_key=api_key)
        system_prompt = (
            "You are a senior analytics assistant. Summarize the business intent and data shape "
            "in a concise, executive-friendly paragraph."
        )
        user_prompt = (
            f"Business intent: {business_intent}\n"
            f"Tables: {', '.join(table_list) if table_list else 'not specified'}\n"
            f"Rows: {row_count if row_count is not None else 'not specified'}\n"
            f"Context: {extra_context if extra_context else 'n/a'}"
        )
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.2,
                max_tokens=250,
            )
        except Exception:
            return _fallback_summary(business_intent, table_list, row_count, extra_context)

        content = getattr(response.choices[0].message, "content", "")
        if not content:
            return _fallback_summary(business_intent, table_list, row_count, extra_context)
        return str(content).strip()

    if provider == "github":
        token = os.getenv("GITHUB_TOKEN") or GITHUB_TOKEN
        if not token:
            return _fallback_summary(business_intent, table_list, row_count, extra_context)

        import requests

        payload = {
            "messages": [
                {
                    "role": "system",
                    "content": "You are a data analyst answering business questions in plain English.",
                },
                {
                    "role": "user",
                    "content": (
                        f"Business intent: {business_intent}\n"
                        f"Tables: {', '.join(table_list) if table_list else 'not specified'}\n"
                        f"Rows: {row_count if row_count is not None else 'not specified'}"
                    ),
                },
            ],
            "model": os.getenv("GITHUB_MODEL") or GITHUB_MODEL,
            "temperature": 0.2,
        }
        try:
            resp = requests.post(
                os.getenv("GITHUB_BASE_URL", "https://models.github.ai/inference"),
                headers={
                    "Authorization": f"Bearer {token}",
                    "Content-Type": "application/json",
                },
                json=payload,
                timeout=60,
            )
            resp.raise_for_status()
            data = resp.json()
        except Exception:
            return _fallback_summary(business_intent, table_list, row_count, extra_context)

        choices = data.get("choices") or []
        if not choices:
            return _fallback_summary(business_intent, table_list, row_count, extra_context)
        content = choices[0].get("message", {}).get("content", "")
        if not content:
            return _fallback_summary(business_intent, table_list, row_count, extra_context)
        return str(content).strip()

    return _fallback_summary(business_intent, table_list, row_count, extra_context)
