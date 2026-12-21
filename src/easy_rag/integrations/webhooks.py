"""HMAC-SHA256 signed webhook dispatcher for background ingestion notifications."""

from __future__ import annotations

import hashlib
import hmac
import json
from typing import Any

from easy_rag.exceptions import ConfigurationError


def sign_payload(body: bytes, secret: str) -> str:
    """Compute an HMAC-SHA256 webhook signature header value."""
    digest = hmac.new(secret.encode("utf-8"), body, hashlib.sha256).hexdigest()
    return f"sha256={digest}"


class WebhookDispatcher:
    """Sends HMAC-signed JSON webhook events for EasyRAG jobs."""

    def __init__(self, url: str, secret: str, *, timeout: float = 10.0) -> None:
        if not url or not url.startswith(("https://", "http://")):
            raise ConfigurationError("Webhook URL must start with http:// or https://.")
        if not secret:
            raise ConfigurationError("Webhook signing secret cannot be empty.")
        self.url = url
        self._secret = secret
        self.timeout = timeout

    def build_headers(self, body: bytes, event_type: str) -> dict[str, str]:
        """Build signed HTTP headers for a webhook delivery."""
        return {
            "Content-Type": "application/json",
            "X-EasyRAG-Event": event_type,
            "X-EasyRAG-Signature-256": sign_payload(body, self._secret),
        }

    def send(self, event_type: str, payload: dict[str, Any]) -> int:
        """Synchronously send a signed webhook event. Returns HTTP status code."""
        try:
            import httpx
        except ImportError as exc:
            raise ConfigurationError(
                "WebhookDispatcher requires 'httpx'. Install it with: pip install httpx"
            ) from exc

        body = json.dumps({"event": event_type, "data": payload}).encode("utf-8")
        headers = self.build_headers(body, event_type)
        with httpx.Client(timeout=self.timeout) as client:
            response = client.post(self.url, content=body, headers=headers)
            return int(response.status_code)

    async def asend(self, event_type: str, payload: dict[str, Any]) -> int:
        """Asynchronously send a signed webhook event. Returns HTTP status code."""
        try:
            import httpx
        except ImportError as exc:
            raise ConfigurationError(
                "WebhookDispatcher requires 'httpx'. Install it with: pip install httpx"
            ) from exc

        body = json.dumps({"event": event_type, "data": payload}).encode("utf-8")
        headers = self.build_headers(body, event_type)
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            response = await client.post(self.url, content=body, headers=headers)
            return int(response.status_code)
