"""
RAG package (lightweight __init__).
Avoid heavy imports at package import time to reduce side effects and latency.
Import modules directly where needed, e.g.:
- from kumbukumbu_rag.rag.pipeline import RAGPipeline
"""


def __getattr__(name):
    """Import a submodule on first access.

    ``unittest.mock.patch`` on a dotted path looks up
    ``kumbukumbu_rag.rag.<submodule>`` without importing it first, and a
    package does not import its submodules by itself.
    """
    import importlib

    try:
        return importlib.import_module(f"{__name__}.{name}")
    except ImportError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None
