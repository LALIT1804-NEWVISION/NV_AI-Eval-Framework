"""Adapter entry point for the RAG demo application.

SK-03: puts the team's RAG demo (apps/rag_demo, built by Anjali, Ankit and Lalit) behind the adapter contract.
Its arguments come from config, under adapter.rag_demo; the YAML keys must match __init__'s arguments.
"""

import time

from deepeval.models import OllamaModel

from nv_eval.adapters.base import AppResponse, BaseAdapter
from nv_eval.config import ROOT


class _NoVectorSearch:
    """Stands in for VectorRetriever when use_vector_db is false: finds nothing and needs no chromadb."""

    def search(self, query: str) -> list[str]:
        return []


class RagDemoAdapter(BaseAdapter):
    """Asks the RAG demo and returns its answer together with the chunks it really retrieved."""

    name = "rag_demo"

    def __init__(
        self,
        document_path: str,
        model: str,
        base_url: str,
        chunk_size: int = 1,
        use_vector_db: bool = False,
        vector_db_path: str = ".cache/rag_demo_db",
        llm=None,
    ):
        # Imported here, not at the top: nv_eval never needs apps/ unless this adapter is chosen.
        from apps.rag_demo.chunker import create_chunks
        from apps.rag_demo.document_loader import load_document
        from apps.rag_demo.rag_pipeline import RAGPipeline
        from apps.rag_demo.retriever import DocumentRetriever

        chunks = create_chunks(load_document(ROOT / document_path), chunk_size=chunk_size)
        document_retriever = DocumentRetriever(chunks)

        if use_vector_db:  # chromadb is only needed here (pip install -e ".[vector]")
            from apps.rag_demo.retriever import VectorRetriever
            from apps.rag_demo.vector_store import VectorStore

            store = VectorStore(ROOT / vector_db_path)
            store.add_documents(chunks)
            vector_retriever = VectorRetriever(store, threshold=0.60)
        else:
            vector_retriever = _NoVectorSearch()

        if llm is None:
            llm = OllamaModel(model=model, base_url=base_url, temperature=0)  # the app's own model, not the judge

        self.pipeline = RAGPipeline(document_retriever, vector_retriever, llm)

    def ask(self, input: str) -> AppResponse:
        start = time.perf_counter()
        result = self.pipeline.run(input)  # {"source", "answer", "retrieval_context"}
        return AppResponse(
            actual_output=result["answer"],
            retrieval_context=list(result["retrieval_context"]) or None,  # [] (LLM fallback) -> None: no context
            latency_ms=(time.perf_counter() - start) * 1000,
            raw=result,
        )
