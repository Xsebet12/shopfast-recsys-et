"""Telemetría operativa y logging estructurado en JSON sin PII."""

import json
import logging
import math
import time
from collections import deque
from threading import Lock

logger = logging.getLogger("shopfast.telemetry")


class TelemetryTracker:
    """Registra latencias, códigos de estado, uso de caché y logs estructurados."""

    def __init__(self, max_samples: int = 1000, max_logs: int = 25):
        self._started_at = time.monotonic()
        self._lock = Lock()
        self._latencies_ms: deque[float] = deque(maxlen=max_samples)
        self._recent_logs: deque[dict] = deque(maxlen=max_logs)
        self.total_requests = 0
        self.status_2xx = 0
        self.status_4xx = 0
        self.status_5xx = 0
        self.rate_limited_429 = 0
        self.interactions_by_type = {"clic": 0, "compra": 0, "rating": 0}

    def record_request(self, entry: dict) -> None:
        status_code = int(entry["status"])
        latency_ms = float(entry["latency_ms"])
        with self._lock:
            self.total_requests += 1
            if 200 <= status_code < 300:
                self.status_2xx += 1
            elif 400 <= status_code < 500:
                self.status_4xx += 1
            elif status_code >= 500:
                self.status_5xx += 1
            if status_code == 429:
                self.rate_limited_429 += 1

            self._latencies_ms.append(latency_ms)
            self._recent_logs.appendleft(entry)

        logger.info(json.dumps(entry, ensure_ascii=False))

    def record_interaction(self, interaction_type: str) -> None:
        with self._lock:
            if interaction_type in self.interactions_by_type:
                self.interactions_by_type[interaction_type] += 1

    @staticmethod
    def _percentile(sorted_values: list[float], pct: int) -> float:
        if not sorted_values:
            return 0.0
        idx = min(
            len(sorted_values) - 1,
            max(0, math.ceil((pct / 100.0) * len(sorted_values)) - 1),
        )
        return round(sorted_values[idx], 2)

    def summary(
        self, cache_hits: int, cache_misses: int, fallback_activations: int
    ) -> dict:
        with self._lock:
            sorted_lat = sorted(self._latencies_ms)
            total_cache = cache_hits + cache_misses
            hit_rate = (
                round((cache_hits / total_cache) * 100.0, 2) if total_cache else 0.0
            )
            error_5xx_rate = (
                round((self.status_5xx / self.total_requests) * 100.0, 2)
                if self.total_requests
                else 0.0
            )
            return {
                "uptime_seconds": int(time.monotonic() - self._started_at),
                "requests": {
                    "total": self.total_requests,
                    "status_2xx": self.status_2xx,
                    "status_4xx": self.status_4xx,
                    "status_5xx": self.status_5xx,
                    "error_5xx_rate_percent": error_5xx_rate,
                    "rate_limited_429": self.rate_limited_429,
                },
                "latency_ms": {
                    "p50": self._percentile(sorted_lat, 50),
                    "p95": self._percentile(sorted_lat, 95),
                    "p99": self._percentile(sorted_lat, 99),
                },
                "cache": {
                    "hits": cache_hits,
                    "misses": cache_misses,
                    "hit_rate_percent": hit_rate,
                    "fallback_activations": fallback_activations,
                },
                "interactions": {
                    "total": sum(self.interactions_by_type.values()),
                    "by_type": dict(self.interactions_by_type),
                },
                "recent_logs": list(self._recent_logs),
            }
