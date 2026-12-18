"""Logging configuration for EasyRAG."""

from __future__ import annotations

import logging


def get_logger(name: str = "easy_rag") -> logging.Logger:
    """Return a configured logger for EasyRAG.

    Does not attach handlers by default beyond NullHandler, following Python
    library best practices so host applications control log formatting and sinks.
    """
    logger = logging.getLogger(name)
    if not logger.handlers:
        logger.addHandler(logging.NullHandler())
    return logger


def configure_logging(level: int | str = logging.INFO) -> logging.Logger:
    """Convenience helper for applications to enable EasyRAG console logging."""
    logger = logging.getLogger("easy_rag")
    logger.setLevel(level)
    has_stream = any(isinstance(h, logging.StreamHandler) for h in logger.handlers)
    if not has_stream:
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")
        )
        logger.addHandler(handler)
    return logger
