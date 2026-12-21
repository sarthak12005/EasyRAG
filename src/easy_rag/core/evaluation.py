"""Offline RAG retrieval evaluation framework (RAGEvaluator)."""

from __future__ import annotations

import csv
import json
import math
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from easy_rag.exceptions import ConfigurationError
from easy_rag.models.search_result import SearchResult

SearchMode = Literal["dense", "keyword", "hybrid"]


class EvalSample(BaseModel):
    """A single evaluation query with ground-truth relevance criteria."""

    query: str
    relevant_document_ids: list[str] = Field(default_factory=list)
    relevant_substrings: list[str] = Field(default_factory=list)
    filters: dict[str, Any] | None = None


class QueryEvalResult(BaseModel):
    """Per-query evaluation metrics."""

    query: str
    latency_ms: float
    recall_at_k: dict[int, float]
    precision_at_k: dict[int, float]
    mrr: float
    ndcg_at_k: dict[int, float]
    retrieved_count: int


class EvaluationReport(BaseModel):
    """Aggregated evaluation report across an evaluation dataset."""

    sample_count: int
    k_values: list[int]
    mode: SearchMode
    rerank: bool
    recall_at_k: dict[int, float]
    precision_at_k: dict[int, float]
    mrr: float
    ndcg_at_k: dict[int, float]
    latency_p50_ms: float
    latency_p95_ms: float
    per_query: list[QueryEvalResult] = Field(default_factory=list)

    def summary(self) -> str:
        """Return a human-readable summary table of evaluation metrics."""
        lines = [
            f"Evaluation Summary ({self.sample_count} queries | mode={self.mode} | rerank={self.rerank})",
            f"  MRR:           {self.mrr:.4f}",
            f"  Latency p50:   {self.latency_p50_ms:.2f} ms",
            f"  Latency p95:   {self.latency_p95_ms:.2f} ms",
        ]
        for k in self.k_values:
            lines.append(
                f"  @{k:<3} Recall={self.recall_at_k[k]:.4f}  "
                f"Precision={self.precision_at_k[k]:.4f}  "
                f"NDCG={self.ndcg_at_k[k]:.4f}"
            )
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        """Serialize report to a JSON-safe dictionary for dashboards and CI checks."""
        return self.model_dump(mode="json")


def _is_relevant(result: SearchResult, sample: EvalSample) -> bool:
    if sample.relevant_document_ids and (
        result.document_id in sample.relevant_document_ids
        or result.metadata.get("filename") in sample.relevant_document_ids
        or Path(str(result.metadata.get("filename", ""))).stem in sample.relevant_document_ids
    ):
        return True
    if sample.relevant_substrings:
        lower_text = result.text.lower()
        return any(sub.lower() in lower_text for sub in sample.relevant_substrings)
    return False


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = int(round((pct / 100.0) * (len(sorted_vals) - 1)))
    idx = max(0, min(len(sorted_vals) - 1, idx))
    return round(sorted_vals[idx], 3)


def _load_dataset(dataset: str | Path | Sequence[EvalSample]) -> list[EvalSample]:
    if not isinstance(dataset, (str, Path)):
        return list(dataset)

    path = Path(dataset)
    if not path.exists():
        raise ConfigurationError(f"Evaluation dataset not found: '{path}'.")

    suffix = path.suffix.lower()
    if suffix == ".json":
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, list):
            raise ConfigurationError("JSON evaluation dataset must be a list of objects.")
        return [EvalSample.model_validate(item) for item in raw]

    if suffix == ".csv":
        samples: list[EvalSample] = []
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                rel_ids = [
                    x.strip()
                    for x in (row.get("relevant_document_ids") or "").split(";")
                    if x.strip()
                ]
                rel_subs = [
                    x.strip()
                    for x in (row.get("relevant_substrings") or "").split(";")
                    if x.strip()
                ]
                samples.append(
                    EvalSample(
                        query=row["query"],
                        relevant_document_ids=rel_ids,
                        relevant_substrings=rel_subs,
                    )
                )
        return samples

    raise ConfigurationError(
        f"Unsupported evaluation dataset format '{suffix}'. Use .json or .csv."
    )


class RAGEvaluator:
    """Computes retrieval quality metrics (Recall@K, Precision@K, MRR, NDCG@K)."""

    def __init__(self, knowledge_base: Any) -> None:
        self.kb = knowledge_base

    def evaluate(
        self,
        dataset: str | Path | Sequence[EvalSample],
        *,
        k_values: Sequence[int] = (1, 3, 5),
        mode: SearchMode = "dense",
        rerank: bool = False,
    ) -> EvaluationReport:
        """Run retrieval evaluation against a JSON/CSV dataset or list of EvalSample."""
        samples = _load_dataset(dataset)
        if not samples:
            raise ConfigurationError("Evaluation dataset cannot be empty.")
        ks = sorted({k for k in k_values if k > 0})
        if not ks:
            raise ConfigurationError("k_values must contain at least one positive integer.")
        max_k = max(ks)

        per_query: list[QueryEvalResult] = []
        latencies: list[float] = []

        for sample in samples:
            t0 = time.perf_counter()
            hits = self.kb.search(
                query=sample.query,
                top_k=max_k,
                filters=sample.filters,
                mode=mode,
                rerank=rerank,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            latencies.append(elapsed_ms)

            relevance = [1 if _is_relevant(h, sample) else 0 for h in hits]
            total_expected = max(
                1,
                len(sample.relevant_document_ids) or len(sample.relevant_substrings),
            )

            mrr = 0.0
            for rank, rel in enumerate(relevance, start=1):
                if rel:
                    mrr = 1.0 / rank
                    break

            rec_k: dict[int, float] = {}
            prec_k: dict[int, float] = {}
            ndcg_k: dict[int, float] = {}
            for k in ks:
                top_rel = relevance[:k]
                hits_in_k = sum(top_rel)
                rec_k[k] = min(1.0, hits_in_k / total_expected)
                prec_k[k] = hits_in_k / k

                dcg = sum(r / math.log2(i + 2) for i, r in enumerate(top_rel))
                ideal = sorted([1] * min(total_expected, k) + [0] * k, reverse=True)[:k]
                idcg = sum(r / math.log2(i + 2) for i, r in enumerate(ideal))
                ndcg_k[k] = (dcg / idcg) if idcg > 0 else 0.0

            per_query.append(
                QueryEvalResult(
                    query=sample.query,
                    latency_ms=round(elapsed_ms, 3),
                    recall_at_k=rec_k,
                    precision_at_k=prec_k,
                    mrr=round(mrr, 4),
                    ndcg_at_k=ndcg_k,
                    retrieved_count=len(hits),
                )
            )

        n = len(per_query)
        sorted_lats = sorted(latencies)
        return EvaluationReport(
            sample_count=n,
            k_values=ks,
            mode=mode,
            rerank=rerank,
            recall_at_k={k: round(sum(q.recall_at_k[k] for q in per_query) / n, 4) for k in ks},
            precision_at_k={
                k: round(sum(q.precision_at_k[k] for q in per_query) / n, 4) for k in ks
            },
            mrr=round(sum(q.mrr for q in per_query) / n, 4),
            ndcg_at_k={k: round(sum(q.ndcg_at_k[k] for q in per_query) / n, 4) for k in ks},
            latency_p50_ms=_percentile(sorted_lats, 50),
            latency_p95_ms=_percentile(sorted_lats, 95),
            per_query=per_query,
        )

    def compare(
        self,
        other: RAGEvaluator,
        dataset: str | Path | Sequence[EvalSample],
        *,
        k_values: Sequence[int] = (1, 3, 5),
        mode: SearchMode = "dense",
        other_mode: SearchMode | None = None,
    ) -> dict[str, Any]:
        """Compare this KnowledgeBase against another on the same evaluation dataset."""
        base_report = self.evaluate(dataset, k_values=k_values, mode=mode)
        other_report = other.evaluate(
            dataset,
            k_values=k_values,
            mode=other_mode or mode,
        )
        return {
            "baseline": base_report.to_dict(),
            "candidate": other_report.to_dict(),
            "deltas": {
                "mrr": round(other_report.mrr - base_report.mrr, 4),
                "recall_at_k": {
                    k: round(other_report.recall_at_k[k] - base_report.recall_at_k[k], 4)
                    for k in base_report.k_values
                },
                "ndcg_at_k": {
                    k: round(other_report.ndcg_at_k[k] - base_report.ndcg_at_k[k], 4)
                    for k in base_report.k_values
                },
            },
        }
