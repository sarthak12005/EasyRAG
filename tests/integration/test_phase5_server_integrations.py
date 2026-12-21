"""Tests for Phase 5 CLI, Playground UI, LangChain retriever, Flask adapter, and webhooks."""

from __future__ import annotations

import sys

import pytest

from easy_rag import KnowledgeBase
from easy_rag.cli import build_parser
from easy_rag.exceptions import ConfigurationError
from easy_rag.integrations import (
    EasyRAGRetriever,
    WebhookDispatcher,
    create_flask_blueprint,
    sign_payload,
)
from easy_rag.server import create_app
from easy_rag.server.playground import PLAYGROUND_HTML


def test_cli_parser_serve_defaults_and_flags() -> None:
    parser = build_parser()
    args_default = parser.parse_args(["serve"])
    assert args_default.command == "serve"
    assert args_default.host == "127.0.0.1"
    assert args_default.port == 8000
    assert args_default.no_playground is False

    args_custom = parser.parse_args(["serve", "--host", "0.0.0.0", "--port", "9090", "--no-playground"])
    assert args_custom.host == "0.0.0.0"
    assert args_custom.port == 9090
    assert args_custom.no_playground is True


def test_webhook_hmac_signing_and_validation() -> None:
    with pytest.raises(ConfigurationError):
        WebhookDispatcher(url="ftp://bad.example.com", secret="sec")
    with pytest.raises(ConfigurationError):
        WebhookDispatcher(url="https://example.com/hook", secret="")

    dispatcher = WebhookDispatcher(url="https://example.com/hook", secret="top-secret")
    body = b'{"event":"ingest.completed"}'
    headers = dispatcher.build_headers(body, "ingest.completed")
    assert headers["X-EasyRAG-Event"] == "ingest.completed"
    assert headers["X-EasyRAG-Signature-256"] == sign_payload(body, "top-secret")
    assert headers["X-EasyRAG-Signature-256"].startswith("sha256=")


def test_langchain_retriever_returns_documents(test_embedder) -> None:
    kb = KnowledgeBase(embedder=test_embedder)
    kb.add_texts(
        ["EasyRAG integrates cleanly with LangChain retrievers."],
        metadatas=[{"source": "docs"}],
        document_ids=["lc-1"],
    )
    retriever = EasyRAGRetriever(kb, top_k=2, mode="hybrid")
    docs = retriever.get_relevant_documents("LangChain retrievers")
    assert len(docs) == 1
    first = docs[0]
    content = first["page_content"] if isinstance(first, dict) else first.page_content
    meta = first["metadata"] if isinstance(first, dict) else first.metadata
    assert "LangChain" in content
    assert meta["document_id"] == "lc-1"
    assert "score" in meta


def test_playground_html_contains_expected_endpoints() -> None:
    assert "/v1/health" in PLAYGROUND_HTML
    assert "/v1/documents" in PLAYGROUND_HTML
    assert "/v1/search" in PLAYGROUND_HTML
    assert "EasyRAG Playground" in PLAYGROUND_HTML


def test_optional_server_and_flask_raise_clear_config_error(
    monkeypatch: pytest.MonkeyPatch,
    test_embedder,
) -> None:
    monkeypatch.setitem(sys.modules, "fastapi", None)
    monkeypatch.setitem(sys.modules, "flask", None)

    kb = KnowledgeBase(embedder=test_embedder)
    with pytest.raises(ConfigurationError):
        create_app()
    with pytest.raises(ConfigurationError):
        create_flask_blueprint(kb)
