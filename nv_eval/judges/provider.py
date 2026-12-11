"""LLM judge provider initialization.

Module docstring line above from Lalit Gupta's 13 Nov scaffold. SK-04 fills it in: the judge is built from
settings["judge"] here, and only here, so no metric or test ever picks a model (architecture decision 4).
"""

import os

from deepeval.models import DeepEvalBaseLLM, OllamaModel

KNOWN_PROVIDERS = ("ollama",)


def get_judge(settings: dict) -> DeepEvalBaseLLM:
    judge = settings["judge"]

    # OllamaModel has no retry option. DeepEval reads this variable from the process environment on every attempt,
    # so it applies to the whole process. It counts TOTAL attempts (2 = 1 try + 1 retry); only timeouts are retried.
    os.environ["DEEPEVAL_RETRY_MAX_ATTEMPTS"] = str(judge.get("max_attempts", 2))
    per_attempt_timeout = judge.get("deepeval_per_attempt_timeout_seconds")
    if per_attempt_timeout is not None:
        if not isinstance(per_attempt_timeout, (int, float)) or isinstance(per_attempt_timeout, bool):
            raise ValueError("judge.deepeval_per_attempt_timeout_seconds must be a positive number")
        if per_attempt_timeout <= 0:
            raise ValueError("judge.deepeval_per_attempt_timeout_seconds must be a positive number")
        os.environ["DEEPEVAL_PER_ATTEMPT_TIMEOUT_SECONDS_OVERRIDE"] = str(per_attempt_timeout)

    provider = judge.get("provider")
    if provider == "ollama":
        # Building OllamaModel does not contact the server, so this runs offline.
        return OllamaModel(
            model=judge["model"],
            base_url=judge["base_url"],
            temperature=judge.get("temperature", 0),
            timeout=judge.get("timeout_seconds", 120),  # seconds per request, forwarded to the Ollama client
        )

    # azure_openai goes here once the judge decision picks it (deepeval.models.AzureOpenAIModel, key from .env).
    # Not built for v0.1.0.

    raise ValueError(f"Unknown judge provider {provider!r} in settings['judge']; known: {', '.join(KNOWN_PROVIDERS)}")


def describe_judge(settings: dict) -> str:
    """'<provider>:<model>', e.g. 'ollama:qwen2.5:7b'. SK-08 writes this into every report."""
    judge = settings["judge"]
    return f"{judge['provider']}:{judge['model']}"
