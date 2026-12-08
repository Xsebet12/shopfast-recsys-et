"""Suite ejecutable de los 10 casos (TC-01 a TC-10) contra FastAPI."""

import os
import time
from datetime import datetime, timezone

from fastapi.testclient import TestClient

from src.api.event_queue import EventPublisher


def run_all_ten_tests(app, recommender_service) -> dict:
    """Ejecuta TC-01 a TC-10 usando TestClient con estado aislado."""
    from src.api import main

    suite_start = time.perf_counter()
    results = []

    prev_key = os.environ.get("API_KEY")
    prev_limit = os.environ.get("RATE_LIMIT_REQUESTS")
    prev_recommender = main._recommender
    prev_publisher = main._event_publisher

    test_key = "shopfast-test-key"
    os.environ["API_KEY"] = test_key
    os.environ["RATE_LIMIT_REQUESTS"] = "100"
    main._recommender = recommender_service
    main._event_publisher = EventPublisher(mode_override="memory")
    main._request_times.clear()

    client = TestClient(app)

    def exec_case(tc_id: str, name: str, tc_type: str, tc_input: str, expected: str, fn):
        t0 = time.perf_counter()
        try:
            actual, passed = fn()
        except Exception as exc:
            actual, passed = f"Error: {exc}", False
        results.append(
            {
                "id": tc_id,
                "name": name,
                "type": tc_type,
                "input": tc_input,
                "expected": expected,
                "actual": actual,
                "duration_ms": round((time.perf_counter() - t0) * 1000, 2),
                "passed": bool(passed),
            }
        )

    try:
        exec_case(
            "TC-01",
            "Salud API (/health)",
            "Integración",
            "GET /health sin API Key",
            "HTTP 200, status: ok",
            lambda: (
                lambda r: (
                    f"HTTP {r.status_code}, status: {r.json().get('status')}",
                    r.status_code == 200 and r.json().get("status") == "ok",
                )
            )(client.get("/health")),
        )

        exec_case(
            "TC-02",
            "Sin autenticación",
            "Seguridad",
            "GET /recommendations/U-001 sin x-api-key",
            "HTTP 401",
            lambda: (
                lambda r: (f"HTTP {r.status_code}", r.status_code == 401)
            )(client.get("/recommendations/U-001")),
        )

        exec_case(
            "TC-03",
            "API Key inválida",
            "Seguridad",
            "Header x-api-key erróneo",
            "HTTP 401",
            lambda: (
                lambda r: (f"HTTP {r.status_code}", r.status_code == 401)
            )(
                client.get(
                    "/recommendations/U-001", headers={"x-api-key": "clave-invalida"}
                )
            ),
        )

        def check_tc04():
            r = client.get("/recommendations/U-300", headers={"x-api-key": test_key})
            items = r.json().get("recommendations", []) if r.status_code == 200 else []
            scores = [i["predicted_score"] for i in items]
            sorted_ok = scores == sorted(scores, reverse=True)
            fields_ok = (
                len(items) == 10 and "reason" in items[0] and "price" in items[0]
            )
            return (
                f"HTTP {r.status_code}, {len(items)} ítems, ordenado: {sorted_ok}",
                r.status_code == 200 and fields_ok and sorted_ok,
            )

        exec_case(
            "TC-04",
            "Top-10 usuario válido",
            "Integración",
            "GET /recommendations/U-300",
            "HTTP 200, 10 ítems + reason ordenados",
            check_tc04,
        )

        def check_tc05():
            r = client.get("/recommendations/U-99999", headers={"x-api-key": test_key})
            items = r.json().get("recommendations", []) if r.status_code == 200 else []
            fallback_ok = len(items) == 10 and all(
                "más vendidos" in i.get("reason", "") for i in items
            )
            return (
                f"HTTP {r.status_code}, {len(items)} ítems Top Sellers",
                r.status_code == 200 and fallback_ok,
            )

        exec_case(
            "TC-05",
            "Fallback Cold Start",
            "Funcional",
            "GET /recommendations/U-99999",
            "HTTP 200, Top Sellers fallback",
            check_tc05,
        )

        def check_tc06():
            r = client.get(
                "/recommendations/U-001?limit=5", headers={"x-api-key": test_key}
            )
            count = len(r.json().get("recommendations", [])) if r.status_code == 200 else 0
            return f"HTTP {r.status_code}, {count} ítems", r.status_code == 200 and count == 5

        exec_case(
            "TC-06",
            "Límite personalizado (?limit=5)",
            "Unitaria",
            "GET /recommendations/U-001?limit=5",
            "Exactamente 5 ítems",
            check_tc06,
        )

        def check_tc07():
            r = client.post(
                "/track-interaction",
                headers={"x-api-key": test_key},
                json={
                    "user_id": "U-001",
                    "product_id": "P-051",
                    "interaction_type": "compra",
                    "rating": 5,
                },
            )
            status_val = r.json().get("status") if r.status_code == 202 else None
            return (
                f"HTTP {r.status_code}, status: {status_val}",
                r.status_code == 202 and status_val == "accepted",
            )

        exec_case(
            "TC-07",
            "Ingesta interacción",
            "Integración",
            "POST /track-interaction válido",
            "HTTP 202 Accepted",
            check_tc07,
        )

        exec_case(
            "TC-08",
            "Payload inválido",
            "Unitaria",
            "POST /track-interaction sin product_id",
            "HTTP 422",
            lambda: (
                lambda r: (f"HTTP {r.status_code}", r.status_code == 422)
            )(
                client.post(
                    "/track-interaction",
                    headers={"x-api-key": test_key},
                    json={"user_id": "U-001", "interaction_type": "clic"},
                )
            ),
        )

        def check_tc09():
            main._request_times.clear()
            last_status = 200
            rejected_at = 0
            for idx in range(1, 106):
                r = client.get(
                    "/recommendations/U-001?limit=1",
                    headers={
                        "x-api-key": test_key,
                        "x-forwarded-for": "198.51.100.99",
                    },
                )
                last_status = r.status_code
                if r.status_code == 429:
                    rejected_at = idx
                    break
            return (
                f"HTTP {last_status} (bloqueado en petición #{rejected_at})",
                last_status == 429 and rejected_at == 101,
            )

        exec_case(
            "TC-09",
            "Rate Limiting (100 req/min)",
            "Seguridad",
            "Exceder cuota 100 req/min (solicitud 101)",
            "HTTP 429 Too Many Requests",
            check_tc09,
        )

        def check_tc10():
            first, _ = recommender_service.recommend_with_meta("U-001", 10)
            second, cached_hit = recommender_service.recommend_with_meta("U-001", 10)
            _, related, _ = recommender_service.recommend_related(
                "U-001", first[0]["product_id"], 5
            )
            scores_ok = all(1.0 <= item["predicted_score"] <= 5.0 for item in second)
            related_ok = len(related) == 5 and all(
                r["product_id"] != first[0]["product_id"] for r in related
            )
            return (
                f"Scores [1..5]: {scores_ok}, cacheHit: {cached_hit}, relacionados: {len(related)}",
                scores_ok and cached_hit and related_ok,
            )

        exec_case(
            "TC-10",
            "Inferencia SVD y Complementarios",
            "Unitaria",
            "Score en [1.0, 5.0], caché TTL y Top-5 relacionados",
            "Score válido [1..5], cacheHit=True y 5 ítems relacionados",
            check_tc10,
        )
    finally:
        if prev_key is None:
            os.environ.pop("API_KEY", None)
        else:
            os.environ["API_KEY"] = prev_key
        if prev_limit is None:
            os.environ.pop("RATE_LIMIT_REQUESTS", None)
        else:
            os.environ["RATE_LIMIT_REQUESTS"] = prev_limit
        main._recommender = prev_recommender
        main._event_publisher = prev_publisher
        main._request_times.clear()

    passed_count = sum(1 for item in results if item["passed"])
    return {
        "executed_at": datetime.now(timezone.utc).isoformat(),
        "total": len(results),
        "passed": passed_count,
        "failed": len(results) - passed_count,
        "duration_ms": round((time.perf_counter() - suite_start) * 1000, 2),
        "results": results,
    }
