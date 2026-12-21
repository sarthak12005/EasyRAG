"""Command-line interface for EasyRAG (``easy-rag serve``)."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from easy_rag.exceptions import ConfigurationError


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for EasyRAG."""
    parser = argparse.ArgumentParser(
        prog="easy-rag",
        description="EasyRAG command-line interface.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    serve = subparsers.add_parser("serve", help="Start the EasyRAG REST API & Playground server.")
    serve.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1)")
    serve.add_argument("--port", type=int, default=8000, help="Port number (default: 8000)")
    serve.add_argument(
        "--no-playground",
        action="store_true",
        help="Disable the /playground web UI endpoint.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for the ``easy-rag`` console script."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "serve":
        try:
            import uvicorn
        except ImportError as exc:
            raise ConfigurationError(
                "easy-rag serve requires 'uvicorn' and 'fastapi'. "
                "Install with: pip install 'easy-knowledge-rag[fastapi]'"
            ) from exc

        from easy_rag.server.app import create_app

        app = create_app(enable_playground=not args.no_playground)
        uvicorn.run(app, host=args.host, port=args.port)
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
