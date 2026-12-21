"""Unit tests for Phase 3 document loaders (XLSX, PPTX, Image OCR, PDF OCR/streaming, Docling)."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pymupdf
import pytest

from easy_rag.exceptions import ConfigurationError
from easy_rag.loaders import (
    DoclingLoader,
    ImageOCRLoader,
    PDFLoader,
    PPTXLoader,
    XLSXLoader,
    create_default_registry,
)


def test_xlsx_loader_with_mocked_openpyxl(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    xlsx_path = tmp_path / "financials.xlsx"
    xlsx_path.write_bytes(b"fake-xlsx")

    class FakeSheet:
        def iter_rows(self, values_only: bool = True):
            yield ("Quarter", "Revenue")
            yield ("Q1", 1000)
            yield (None, None)
            yield ("Q2", 1500)

    class FakeWorkbook:
        sheetnames = ["Summary", "Empty"]

        def __getitem__(self, name: str):
            if name == "Summary":
                return FakeSheet()
            return SimpleNamespace(iter_rows=lambda values_only=True: iter([]))

        def close(self) -> None:
            pass

    fake_openpyxl = SimpleNamespace(load_workbook=lambda *a, **kw: FakeWorkbook())
    monkeypatch.setitem(sys.modules, "openpyxl", fake_openpyxl)

    loader = XLSXLoader()
    docs = loader.load(xlsx_path)
    assert len(docs) == 1
    assert docs[0].metadata["sheet_name"] == "Summary"
    assert docs[0].metadata["sheet_index"] == 1
    assert docs[0].metadata["row_count"] == 3
    assert "Quarter: Q1, Revenue: 1000" in docs[0].text
    assert "Quarter: Q2, Revenue: 1500" in docs[0].text


def test_pptx_loader_with_mocked_python_pptx(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pptx_path = tmp_path / "deck.pptx"
    pptx_path.write_bytes(b"fake-pptx")

    slide1 = SimpleNamespace(
        shapes=[SimpleNamespace(has_text_frame=True, text_frame=SimpleNamespace(text="Slide 1 Title"), has_table=False)],
        has_notes_slide=True,
        notes_slide=SimpleNamespace(notes_text_frame=SimpleNamespace(text="Mention Q4 goals")),
    )
    fake_pptx = SimpleNamespace(Presentation=lambda *a, **kw: SimpleNamespace(slides=[slide1]))
    monkeypatch.setitem(sys.modules, "pptx", fake_pptx)

    loader = PPTXLoader()
    docs = loader.load(pptx_path)
    assert len(docs) == 1
    assert docs[0].metadata["slide"] == 1
    assert docs[0].metadata["total_slides"] == 1
    assert "Slide 1 Title" in docs[0].text
    assert "Speaker Notes: Mention Q4 goals" in docs[0].text


def test_image_ocr_loader_with_mocked_deps(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    img_path = tmp_path / "scan.png"
    img_path.write_bytes(b"fake-png")

    class FakeImgCtx:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

    fake_pil = SimpleNamespace(Image=SimpleNamespace(open=lambda *a, **kw: FakeImgCtx()))
    fake_tesseract = SimpleNamespace(image_to_string=lambda img: "Scanned invoice total: $500")
    monkeypatch.setitem(sys.modules, "PIL", fake_pil)
    monkeypatch.setitem(sys.modules, "pytesseract", fake_tesseract)

    loader = ImageOCRLoader()
    docs = loader.load(img_path)
    assert len(docs) == 1
    assert docs[0].metadata["ocr_applied"] is True
    assert "Scanned invoice total: $500" in docs[0].text


def test_pdf_loader_streaming_and_ocr_fallback(tmp_path: Path) -> None:
    pdf_path = tmp_path / "mixed.pdf"
    pdf = pymupdf.open()
    p1 = pdf.new_page()
    p1.insert_text((72, 72), "Digital page one text.")
    pdf.new_page()  # blank/scanned page two
    pdf.save(str(pdf_path))
    pdf.close()

    loader = PDFLoader(ocr_enabled=True)
    with patch.object(loader, "_ocr_page", return_value="OCR recovered page two"):
        docs = list(loader.iter_load(pdf_path))

    assert len(docs) == 2
    assert docs[0].metadata["page"] == 1
    assert "ocr_applied" not in docs[0].metadata
    assert docs[1].metadata["page"] == 2
    assert docs[1].metadata["ocr_applied"] is True
    assert "OCR recovered page two" in docs[1].text


def test_docling_loader_with_mocked_converter(tmp_path: Path) -> None:
    pdf_path = tmp_path / "report.pdf"
    pdf_path.write_bytes(b"%PDF-1.4 fake")

    converter = MagicMock()
    converter.convert.return_value = SimpleNamespace(
        document=SimpleNamespace(export_to_markdown=lambda: "| Item | Price |\n|---|---|\n| Pro | $49 |")
    )
    loader = DoclingLoader(converter=converter)
    docs = loader.load(pdf_path)
    assert len(docs) == 1
    assert docs[0].metadata["parser"] == "docling"
    assert "| Pro | $49 |" in docs[0].text


def test_registry_registers_ocr_extensions_only_when_enabled() -> None:
    default_reg = create_default_registry(ocr_enabled=False)
    assert ".xlsx" in default_reg.supported_extensions
    assert ".pptx" in default_reg.supported_extensions
    assert ".png" not in default_reg.supported_extensions

    ocr_reg = create_default_registry(ocr_enabled=True)
    assert ".png" in ocr_reg.supported_extensions
    assert ".tiff" in ocr_reg.supported_extensions


def test_docling_loader_missing_dependency_raises_config_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pdf_path = tmp_path / "doc.pdf"
    pdf_path.write_bytes(b"%PDF-1.4 fake")
    monkeypatch.setitem(sys.modules, "docling", None)
    monkeypatch.setitem(sys.modules, "docling.document_converter", None)

    loader = DoclingLoader()
    with pytest.raises(ConfigurationError):
        loader.load(pdf_path)
