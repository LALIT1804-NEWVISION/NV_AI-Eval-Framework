"""Fixed-answer adapter: no app, no model, no network.

CI, the gate's self-test (SK-07) and the known-bad "banana" run (SK-09) use it.
Its arguments come from config, under adapter.stub.
"""

from nv_eval.adapters.base import AppResponse, BaseAdapter


class StubAdapter(BaseAdapter):
    """Returns the same answer, and the same retrieval context, for every input."""

    name = "stub"

    def __init__(self, answer: str = "This is a fixed stub answer.", retrieval_context: list[str] | None = None):
        self.answer = answer
        self.retrieval_context = retrieval_context

    def ask(self, input: str, *, test_case_id: str | None = None) -> AppResponse:
        return AppResponse(
            actual_output=self.answer,
            retrieval_context=self.retrieval_context,
            latency_ms=0.0,
            question=input,
        )
