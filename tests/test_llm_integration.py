import os
import sys
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core import llm


class TestLLMIntegration(unittest.TestCase):
    def test_generate_business_summary_uses_groq_when_configured(self):
        captured = {}

        class FakeGroq:
            def __init__(self, api_key):
                self.api_key = api_key

            class chat:
                class completions:
                    @staticmethod
                    def create(**kwargs):
                        captured["messages"] = kwargs["messages"]
                        return types.SimpleNamespace(
                            choices=[
                                types.SimpleNamespace(
                                    message=types.SimpleNamespace(content="Groq summary generated")
                                )
                            ]
                        )

        original = llm.Groq
        llm.Groq = FakeGroq
        original_key = os.environ.get("GROQ_API_KEY")
        original_model = os.environ.get("GROQ_MODEL")
        os.environ["GROQ_API_KEY"] = "test-key"
        os.environ["GROQ_MODEL"] = "groq/compound-mini"
        os.environ["LLM_PROVIDER"] = "groq"

        try:
            result = llm.generate_business_summary(
                business_intent="Revenue growth",
                table_names=["sales"],
                row_count=120,
            )
            self.assertIn("Groq summary generated", result)
            self.assertIn("Business intent: Revenue growth", captured["messages"][1]["content"])
        finally:
            llm.Groq = original
            if original_key is None:
                os.environ.pop("GROQ_API_KEY", None)
            else:
                os.environ["GROQ_API_KEY"] = original_key
            if original_model is None:
                os.environ.pop("GROQ_MODEL", None)
            else:
                os.environ["GROQ_MODEL"] = original_model
            os.environ.pop("LLM_PROVIDER", None)

    def test_generate_business_summary_falls_back_when_provider_fails(self):
        class FakeGroq:
            def __init__(self, api_key):
                self.api_key = api_key

            class chat:
                class completions:
                    @staticmethod
                    def create(**kwargs):
                        raise RuntimeError("Groq down")

        original = llm.Groq
        llm.Groq = FakeGroq
        original_key = os.environ.get("GROQ_API_KEY")
        os.environ["GROQ_API_KEY"] = "test-key"
        os.environ["GROQ_MODEL"] = "groq/compound-mini"
        os.environ["LLM_PROVIDER"] = "groq"

        try:
            result = llm.generate_business_summary(
                business_intent="Revenue growth",
                table_names=["sales"],
            )
            self.assertIn("generated locally", result)
        finally:
            llm.Groq = original
            if original_key is None:
                os.environ.pop("GROQ_API_KEY", None)
            else:
                os.environ["GROQ_API_KEY"] = original_key
            os.environ.pop("LLM_PROVIDER", None)


if __name__ == "__main__":
    unittest.main()
