"""SK-03: the RAG demo adapter returns the chunks it really retrieved. Offline: a fake answering model, no Ollama."""

from nv_eval.adapters.rag_demo import RagDemoAdapter
from nv_eval.config import ROOT

DOCUMENT = "apps/rag_demo/documents/ecommerce.txt"


class FakeLLM:
    """Same shape as OllamaModel.generate(): returns (text, cost). No network."""

    def generate(self, prompt):
        return ("some answer", 0.0)


def test_retrieval_context_is_real_document_text():
    adapter = RagDemoAdapter(document_path=DOCUMENT, model="unused", base_url="unused", llm=FakeLLM())
    response = adapter.ask("What colors are available for the iPhone 16?")

    assert response.actual_output == "some answer"
    assert response.retrieval_context, "the retriever found nothing for a question the document answers"
    document = (ROOT / DOCUMENT).read_text(encoding="utf-8")
    for chunk in response.retrieval_context:
        assert chunk in document, f"retrieved text is not in {DOCUMENT}: {chunk!r}"
