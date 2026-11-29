"""SK-04: ask the configured judge one short question; print the model and the seconds taken.

Run from the repo root with Ollama running:  python scripts/judge_smoke.py
"""

import time

from nv_eval.config import load_settings
from nv_eval.judges.provider import describe_judge, get_judge


def main() -> None:
    settings = load_settings()
    judge = get_judge(settings)
    start = time.perf_counter()
    text, _ = judge.generate("Reply with the word OK.")  # OllamaModel.generate() returns (output, cost) in 4.1.5
    seconds = time.perf_counter() - start
    print(f"judge:   {describe_judge(settings)}")
    print(f"model:   {judge.get_model_name()}")
    print(f"seconds: {seconds:.1f}")
    print(f"reply:   {text.strip()!r}")


if __name__ == "__main__":
    main()
