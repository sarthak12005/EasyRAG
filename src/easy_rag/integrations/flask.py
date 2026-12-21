"""Flask Blueprint integration for EasyRAG."""

from __future__ import annotations

from typing import Any

from easy_rag.exceptions import ConfigurationError
from easy_rag.knowledge_base import KnowledgeBase


def create_flask_blueprint(kb: KnowledgeBase, url_prefix: str = "/rag") -> Any:
    """Create a Flask Blueprint exposing search, stats, and delete endpoints.

    Requires ``flask`` (install with ``pip install 'easy-knowledge-rag[flask]'``).
    """
    try:
        from flask import Blueprint, jsonify, request
    except ImportError as exc:
        raise ConfigurationError(
            "Flask integration requires 'flask'. "
            "Install it with: pip install 'easy-knowledge-rag[flask]'"
        ) from exc

    bp = Blueprint("easy_rag", __name__, url_prefix=url_prefix)

    @bp.route("/search", methods=["POST"])
    def search_endpoint() -> Any:
        payload = request.get_json(silent=True) or {}
        query = str(payload.get("query", "")).strip()
        if not query:
            return jsonify({"error": "query is required"}), 400
        top_k = int(payload.get("top_k", 5))
        mode = payload.get("mode", "dense")
        rerank = bool(payload.get("rerank", False))
        filters = payload.get("filters")
        hits = kb.search(query=query, top_k=top_k, filters=filters, mode=mode, rerank=rerank)
        return jsonify({"results": [h.model_dump(mode="json") for h in hits]})

    @bp.route("/documents/<document_id>", methods=["DELETE"])
    def delete_endpoint(document_id: str) -> Any:
        deleted = kb.delete(document_id)
        if deleted == 0:
            return jsonify({"error": "Document not found"}), 404
        return jsonify({"deleted_chunks": deleted})

    @bp.route("/stats", methods=["GET"])
    def stats_endpoint() -> Any:
        return jsonify(kb.stats())

    return bp
