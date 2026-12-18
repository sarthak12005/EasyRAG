# Security Policy

## Reporting a Vulnerability

If you discover a security vulnerability in EasyRAG, please report it responsibly by opening a private security advisory on GitHub or contacting the maintainers directly rather than posting a public issue.

## Security Design Principles

- **No unsafe deserialization**: Portable `.knowledge` files use SQLite + JSON + packed float32 arrays, never `pickle`.
- **Credential protection**: All API keys use `pydantic.SecretStr` and are excluded from `repr()`, logs, exceptions, and saved `.knowledge` files.
- **Path & size validation**: File loaders validate file existence, regular-file status, and maximum file size (`100 MB` default), and provide `validate_safe_path()` against directory traversal.
- **Explicit external data transfer**: Local mode never sends document content to external APIs unless a cloud embedding provider or remote vector store is explicitly configured.
