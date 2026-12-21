"""Document loaders and default loader registry."""

from easy_rag.loaders.base import BaseLoader, LoaderRegistry, normalize_text
from easy_rag.loaders.csv import CSVLoader
from easy_rag.loaders.docling import DoclingLoader
from easy_rag.loaders.docx import DocxLoader
from easy_rag.loaders.html import HTMLLoader
from easy_rag.loaders.image import ImageOCRLoader
from easy_rag.loaders.json import JSONLoader
from easy_rag.loaders.markdown import MarkdownLoader
from easy_rag.loaders.pdf import PDFLoader
from easy_rag.loaders.pptx import PPTXLoader
from easy_rag.loaders.txt import TextLoader
from easy_rag.loaders.xlsx import XLSXLoader


def create_default_registry(*, ocr_enabled: bool = False) -> LoaderRegistry:
    """Create a LoaderRegistry pre-populated with built-in format loaders.

    When ``ocr_enabled=True``, scanned PDF pages fall back to OCR and standalone
    image formats (``.png``, ``.jpg``, ``.jpeg``, ``.tiff``, ``.tif``) are registered.
    """
    registry = LoaderRegistry()
    loaders: list[BaseLoader] = [
        PDFLoader(ocr_enabled=ocr_enabled),
        DocxLoader(),
        TextLoader(),
        MarkdownLoader(),
        HTMLLoader(),
        CSVLoader(),
        JSONLoader(),
        XLSXLoader(),
        PPTXLoader(),
    ]
    if ocr_enabled:
        loaders.append(ImageOCRLoader())
    for loader in loaders:
        registry.register(loader)
    return registry


__all__ = [
    "BaseLoader",
    "CSVLoader",
    "DoclingLoader",
    "DocxLoader",
    "HTMLLoader",
    "ImageOCRLoader",
    "JSONLoader",
    "LoaderRegistry",
    "MarkdownLoader",
    "PDFLoader",
    "PPTXLoader",
    "TextLoader",
    "XLSXLoader",
    "create_default_registry",
    "normalize_text",
]
