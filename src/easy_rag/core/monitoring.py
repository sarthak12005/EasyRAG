"""Lightweight telemetry and observability for EasyRAG.

Telemetry events intentionally exclude raw document text, query payloads, and
secrets so sinks can safely ship operational metrics to local files or
EasyRAG Cloud dashboards.
"""

from __future__ import annotations

import json
import threading
from abc import ABC, abstractmethod
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

TelemetryEventType = Literal[
    "ingest",
    "embed",
    "search",
    "delete",
    "error",
]


class TelemetryEvent(BaseModel):
    """Structured operational event emitted by RAGMonitor."""

    event_type: TelemetryEventType
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    duration_ms: float | None = None
    count: int = 1
    status: Literal["ok", "error"] = "ok"
    error_type: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class BaseTelemetrySink(ABC):
    """Abstract destination for TelemetryEvent objects."""

    @abstractmethod
    def emit(self, event: TelemetryEvent) -> None:
        """Persist or forward a single telemetry event."""


class InMemorySink(BaseTelemetrySink):
    """Thread-safe in-memory telemetry sink for tests and diagnostics."""

    def __init__(self, max_events: int = 10_000) -> None:
        self._max_events = max_events
        self._lock = threading.Lock()
        self.events: list[TelemetryEvent] = []

    def emit(self, event: TelemetryEvent) -> None:
        with self._lock:
            self.events.append(event)
            if len(self.events) > self._max_events:
                self.events.pop(0)

    def clear(self) -> None:
        with self._lock:
            self.events.clear()


class JSONLSink(BaseTelemetrySink):
    """Appends telemetry events as JSON Lines to a local file."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def emit(self, event: TelemetryEvent) -> None:
        line = json.dumps(event.model_dump(mode="json"))
        with self._lock, self.path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")


class CallbackSink(BaseTelemetrySink):
    """Forwards telemetry events to a user-provided callable (e.g. cloud exporter)."""

    def __init__(self, callback: Callable[[TelemetryEvent], None]) -> None:
        self._callback = callback

    def emit(self, event: TelemetryEvent) -> None:
        self._callback(event)


class RAGMonitor:
    """Tracks operational counters and latencies across ingestion and retrieval."""

    def __init__(self, sink: BaseTelemetrySink | None = None) -> None:
        self.sink: BaseTelemetrySink = sink or InMemorySink()
        self._lock = threading.Lock()
        self._counters: dict[str, int] = {
            "documents_indexed": 0,
            "ingestion_failures": 0,
            "search_requests": 0,
            "embed_calls": 0,
            "errors": 0,
        }
        self._search_latencies_ms: list[float] = []
        self._embed_latencies_ms: list[float] = []

    def record(self, event: TelemetryEvent) -> None:
        """Update aggregate metrics and forward event to the configured sink."""
        with self._lock:
            if event.event_type == "ingest":
                if event.status == "ok":
                    self._counters["documents_indexed"] += event.count
                else:
                    self._counters["ingestion_failures"] += event.count
            elif event.event_type == "search":
                self._counters["search_requests"] += event.count
                if event.duration_ms is not None:
                    self._search_latencies_ms.append(event.duration_ms)
            elif event.event_type == "embed":
                self._counters["embed_calls"] += event.count
                if event.duration_ms is not None:
                    self._embed_latencies_ms.append(event.duration_ms)
            elif event.event_type == "error" or event.status == "error":
                self._counters["errors"] += event.count
        self.sink.emit(event)

    def summary(self) -> dict[str, Any]:
        """Return aggregate counts and latency percentiles."""
        with self._lock:
            search_lats = sorted(self._search_latencies_ms)
            embed_lats = sorted(self._embed_latencies_ms)
            return {
                **self._counters,
                "search_latency_p50_ms": _percentile(search_lats, 50),
                "search_latency_p95_ms": _percentile(search_lats, 95),
                "embed_latency_p50_ms": _percentile(embed_lats, 50),
                "embed_latency_p95_ms": _percentile(embed_lats, 95),
            }


def _percentile(sorted_values: list[float], pct: float) -> float | None:
    if not sorted_values:
        return None
    idx = int(round((pct / 100.0) * (len(sorted_values) - 1)))
    idx = max(0, min(len(sorted_values) - 1, idx))
    return round(sorted_values[idx], 3)
