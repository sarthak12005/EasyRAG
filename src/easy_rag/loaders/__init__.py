"""Document loaders and default loader registry."""

from easy_rag.loaders.base import BaseLoader, LoaderRegistry, normalize_text
from easy_rag.loaders.csv import CSVLoader
from easy_rag.loaders.docx import DocxLoader
from easy_rag.loaders.html import HTMLLoader
from easy_rag.loaders.json import JSONLoader
from easy_rag.loaders.markdown import MarkdownLoader
from easy_rag.loaders.pdf import PDFLoader
from easy_rag.loaders.txt import TextLoader


def create_default_registry() -> LoaderRegistry:
    """Create a LoaderRegistry pre-populated with all built-in format loaders."""
    registry = LoaderRegistry()
    for loader in (
        PDFLoader(),
        DocxLoader(),
        TextLoader(),
        MarkdownLoader(),
        HTMLLoader(),
        CSVLoader(),
        JSONLoader(),
    ):
        registry.register(loader)
    return registry


__all__ = [
    "BaseLoader",
    "CSVLoader",
    "DocxLoader",
    "HTMLLoader",
    "JSONLoader",
    "LoaderRegistry",
    "MarkdownLoader",
    "PDFLoader",
    "TextLoader",
    "create_default_registry",
    "normalize_text",
]
