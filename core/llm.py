import os
from typing import Iterable, Optional

try:
    from groq import Groq
except Exception:  # pragma: no cover
    Groq = None

from core.config import LLM_PROVIDER, GROQ_API_KEY, GROQ_MODEL, GITHUB_TOKEN, GITHUB_MODEL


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
        if not api_key:
            raise ValueError("GROQ_API_KEY is not set")
        if Groq is None:
            raise RuntimeError("groq package is not installed")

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
        except Exception as exc:
            raise RuntimeError(f"Groq request failed for model {model}: {exc}") from exc

        content = getattr(response.choices[0].message, "content", "")
        if not content:
            raise RuntimeError(f"Groq returned empty content for model {model}")
        return str(content).strip()

    if provider == "github":
        token = os.getenv("GITHUB_TOKEN") or GITHUB_TOKEN
        if not token:
            raise ValueError("GITHUB_TOKEN is not set")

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
        except Exception as exc:
            raise RuntimeError(f"GitHub model request failed: {exc}") from exc

        choices = data.get("choices") or []
        if not choices:
            raise RuntimeError("GitHub model returned no choices")
        content = choices[0].get("message", {}).get("content", "")
        if not content:
            raise RuntimeError("GitHub model returned empty content")
        return str(content).strip()

    raise ValueError(f"Unsupported LLM provider: {provider}")
