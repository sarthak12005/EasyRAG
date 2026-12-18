"""Unit tests for document loaders."""

from __future__ import annotations

from pathlib import Path

import pytest

from easy_rag.exceptions import DocumentLoadError, UnsupportedFileFormatError
from easy_rag.loaders import create_default_registry


def test_load_all_supported_formats(sample_docs_dir: Path) -> None:
    registry = create_default_registry()

    txt_docs = registry.load_file(sample_docs_dir / "faq.txt")
    assert len(txt_docs) == 1
    assert "reset my password" in txt_docs[0].text
    assert txt_docs[0].metadata["file_type"] == "txt"

    md_docs = registry.load_file(sample_docs_dir / "architecture.md")
    assert len(md_docs) == 1
    assert "System Architecture" in md_docs[0].text
    assert md_docs[0].metadata["file_type"] == "markdown"

    pdf_docs = registry.load_file(sample_docs_dir / "company_policy.pdf")
    assert len(pdf_docs) == 2
    assert pdf_docs[0].metadata["page"] == 1
    assert pdf_docs[1].metadata["page"] == 2
    assert "20 days of paid annual leave" in pdf_docs[1].text

    docx_docs = registry.load_file(sample_docs_dir / "employee_handbook.docx")
    assert len(docx_docs) == 1
    assert "Expense reimbursement" in docx_docs[0].text
    assert "Health Insurance | Full medical and dental coverage." in docx_docs[0].text

    html_docs = registry.load_file(sample_docs_dir / "guide.html")
    assert len(html_docs) == 1
    assert "alert(1)" not in html_docs[0].text
    assert "Complete security training" in html_docs[0].text
    assert html_docs[0].metadata["title"] == "Onboarding Guide"

    csv_docs = registry.load_file(sample_docs_dir / "offices.csv")
    assert len(csv_docs) == 1
    assert "Bangalore" in csv_docs[0].text

    json_docs = registry.load_file(sample_docs_dir / "settings.json")
    assert len(json_docs) == 1
    assert "support.email: help@example.com" in json_docs[0].text


def test_unsupported_format_raises(tmp_path: Path) -> None:
    bad_file = tmp_path / "archive.xyz"
    bad_file.write_text("binary-ish", encoding="utf-8")
    registry = create_default_registry()

    with pytest.raises(UnsupportedFileFormatError):
        registry.load_file(bad_file)


def test_corrupted_pdf_raises_document_load_error(tmp_path: Path) -> None:
    corrupt_pdf = tmp_path / "broken.pdf"
    corrupt_pdf.write_bytes(b"not a real pdf file at all")
    registry = create_default_registry()

    with pytest.raises(DocumentLoadError):
        registry.load_file(corrupt_pdf)


def test_corrupted_json_raises_document_load_error(tmp_path: Path) -> None:
    corrupt_json = tmp_path / "broken.json"
    corrupt_json.write_text("{invalid json", encoding="utf-8")
    registry = create_default_registry()

    with pytest.raises(DocumentLoadError):
        registry.load_file(corrupt_json)


def test_missing_file_raises_document_load_error(tmp_path: Path) -> None:
    registry = create_default_registry()
    with pytest.raises(DocumentLoadError):
        registry.load_file(tmp_path / "does_not_exist.txt")
