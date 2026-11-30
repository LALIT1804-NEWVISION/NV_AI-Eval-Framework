"""Adapter registry: config picks which app the tests talk to (architecture decision 3)."""

from nv_eval.adapters.base import BaseAdapter
from nv_eval.adapters.rag_demo import RagDemoAdapter
from nv_eval.adapters.stub import StubAdapter

ADAPTERS: dict[str, type[BaseAdapter]] = {
    "stub": StubAdapter,
    "rag_demo": RagDemoAdapter,
    # "chatbot": ChatbotAdapter,  # SK-13: added when the chatbot's API details arrive
}


def get_adapter(settings: dict) -> BaseAdapter:
    """Build the adapter named in settings["adapter"]["name"].

    Its keyword arguments are settings["adapter"][<name>], so YAML keys must match the constructor's arguments.
    """
    name = settings["adapter"]["name"]
    if name not in ADAPTERS:
        known = ", ".join(sorted(ADAPTERS))
        raise ValueError(f"Unknown adapter {name!r}. Known adapters: {known}")
    return ADAPTERS[name](**(settings["adapter"].get(name) or {}))
