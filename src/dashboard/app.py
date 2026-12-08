"""Dashboard Streamlit de ShopFast: recomendaciones, complementarios, métricas y suite TC-01..TC-10."""

import os
import time

import pandas as pd
import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000").rstrip("/")
API_KEY = os.getenv("API_KEY", "dev-shopfast-key")
REQUEST_HEADERS = {"x-api-key": API_KEY}
KNOWN_USERS = [f"U-{index:03d}" for index in range(1, 301)] + ["U-999"]


def format_clp(price: float | int) -> str:
    return f"${int(round(price)):,}".replace(",", ".") + " CLP"


def call_api(method: str, path: str, **kwargs) -> requests.Response:
    """Ejecuta una llamada a FastAPI con un reintento automático ante error transitorio."""
    url = f"{API_URL}{path}"
    kwargs.setdefault("timeout", 10)
    kwargs.setdefault("headers", REQUEST_HEADERS)

    last_exc = None
    for attempt in range(2):
        try:
            response = requests.request(method, url, **kwargs)
            if response.status_code >= 500 and attempt == 0:
                time.sleep(0.25)
                continue
            return response
        except requests.RequestException as exc:
            last_exc = exc
            if attempt == 0:
                time.sleep(0.25)
                continue
    raise last_exc if last_exc is not None else RuntimeError("Fallo de conexión con la API.")


def fetch_recommendations(user_id: str, limit: int = 10) -> list[dict]:
    response = call_api("GET", f"/recommendations/{user_id}", params={"limit": limit})
    if response.status_code != 200:
        detail = response.json().get("detail", response.text) if response.text else response.reason
        raise RuntimeError(f"HTTP {response.status_code}: {detail}")
    return response.json().get("recommendations", [])


def fetch_related_products(user_id: str, product_id: str, limit: int = 5) -> tuple[dict | None, list[dict]]:
    response = call_api(
        "GET",
        f"/recommendations/{user_id}/related/{product_id}",
        params={"limit": limit},
    )
    if response.status_code != 200:
        detail = response.json().get("detail", response.text) if response.text else response.reason
        raise RuntimeError(f"HTTP {response.status_code}: {detail}")
    data = response.json()
    return data.get("anchor_product"), data.get("recommendations", [])


def send_interaction(
    user_id: str,
    product_id: str,
    interaction_type: str,
    rating: float | None = None,
) -> dict:
    payload = {
        "user_id": user_id,
        "product_id": product_id,
        "interaction_type": interaction_type,
        "rating": rating if interaction_type == "rating" else None,
    }
    response = call_api("POST", "/track-interaction", json=payload)
    if response.status_code not in (200, 202):
        detail = response.json().get("detail", response.text) if response.text else response.reason
        raise RuntimeError(f"HTTP {response.status_code}: {detail}")
    return response.json()


def open_product_detail(user_id: str, item: dict) -> None:
    """Registra clic y consulta productos complementarios ('También te puede interesar')."""
    try:
        send_interaction(user_id, item["product_id"], "clic")
    except Exception:
        pass
    anchor, related = fetch_related_products(user_id, item["product_id"], limit=5)
    st.session_state["selected_product"] = anchor or item
    st.session_state["related_items"] = related


def init_state() -> None:
    defaults = {
        "active_user": "U-001",
        "recommendations": None,
        "selected_product": None,
        "related_items": [],
        "metrics_data": None,
        "test_report": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def render_recommendations_tab() -> None:
    col_user, col_limit, col_btn = st.columns([3, 1.2, 2])
    with col_user:
        selected_user = st.selectbox(
            "Usuario a consultar",
            options=KNOWN_USERS,
            index=KNOWN_USERS.index(st.session_state["active_user"])
            if st.session_state["active_user"] in KNOWN_USERS
            else 0,
            help="U-999 permite comprobar el respaldo de los más vendidos para usuarios nuevos.",
        )
    with col_limit:
        top_limit = st.number_input("Cantidad (?limit)", min_value=1, max_value=20, value=10, step=1)
    with col_btn:
        st.write("")
        st.write("")
        query_clicked = st.button("Consultar recomendaciones", type="primary", use_container_width=True)

    if query_clicked:
        st.session_state["active_user"] = selected_user
        st.session_state["selected_product"] = None
        st.session_state["related_items"] = []
        try:
            with st.spinner("Consultando recomendaciones..."):
                st.session_state["recommendations"] = fetch_recommendations(
                    selected_user, limit=int(top_limit)
                )
        except Exception as exc:
            st.error(f"No se pudieron obtener recomendaciones: {exc}")

    items = st.session_state.get("recommendations") or []
    active_user = st.session_state.get("active_user", selected_user)

    if not items:
        st.info("Selecciona un usuario y presiona 'Consultar recomendaciones' para ver el Top personalizado.")
        return

    st.subheader(f"Recomendado para ti ({active_user})")
    for rank, item in enumerate(items, start=1):
        with st.container(border=True):
            c_info, c_score, c_action = st.columns([5, 1.5, 1.8])
            with c_info:
                st.markdown(f"**{rank}. {item['name']}** · `{item['category']}`")
                st.caption(
                    f"`{item['product_id']}` · **{format_clp(item.get('price', 0))}** — {item['reason']}"
                )
            with c_score:
                st.metric("Afinidad", f"{item['predicted_score']:.2f} / 5")
            with c_action:
                st.write("")
                if st.button(
                    "Ver producto",
                    key=f"view_rec_{rank}_{item['product_id']}",
                    use_container_width=True,
                ):
                    try:
                        open_product_detail(active_user, item)
                        st.rerun()
                    except Exception as exc:
                        st.error(f"No se pudo abrir la ficha del producto: {exc}")

    selected_product = st.session_state.get("selected_product")
    related_items = st.session_state.get("related_items") or []
    if selected_product:
        st.divider()
        st.subheader(
            f"Ficha de producto: {selected_product['name']} ({selected_product['product_id']})"
        )
        st.caption(
            f"Categoría: {selected_product['category']} · Precio: {format_clp(selected_product.get('price', 0))}"
        )
        st.markdown("#### También te puede interesar")
        for idx, rel in enumerate(related_items, start=1):
            with st.container(border=True):
                rc_info, rc_score, rc_btn = st.columns([5, 1.5, 1.8])
                with rc_info:
                    st.markdown(f"**{idx}. {rel['name']}** · `{rel['category']}`")
                    st.caption(
                        f"`{rel['product_id']}` · **{format_clp(rel.get('price', 0))}** — {rel['reason']}"
                    )
                with rc_score:
                    st.metric("Afinidad", f"{rel['predicted_score']:.2f} / 5")
                with rc_btn:
                    st.write("")
                    if st.button(
                        "Ver producto",
                        key=f"view_rel_{idx}_{rel['product_id']}",
                        use_container_width=True,
                    ):
                        try:
                            open_product_detail(active_user, rel)
                            st.rerun()
                        except Exception as exc:
                            st.error(f"No se pudo cargar producto relacionado: {exc}")

    st.divider()
    st.subheader("Simular interacción")
    product_options = {
        f"{item['product_id']} — {item['name']}": item["product_id"] for item in items
    }
    if selected_product and selected_product["product_id"] not in {
        item["product_id"] for item in items
    }:
        product_options[
            f"{selected_product['product_id']} — {selected_product['name']}"
        ] = selected_product["product_id"]

    with st.form("interaction_form", clear_on_submit=False):
        f_col1, f_col2, f_col3 = st.columns([3, 2, 2])
        with f_col1:
            selected_label = st.selectbox("Producto", options=list(product_options.keys()))
        with f_col2:
            interaction_type = st.selectbox("Tipo de interacción", options=["clic", "compra", "rating"])
        with f_col3:
            rating_value = st.slider(
                "Valoración (usada en 'rating')",
                min_value=1.0,
                max_value=5.0,
                value=5.0,
                step=0.5,
            )
        submitted = st.form_submit_button("Enviar interacción", type="primary")
        if submitted:
            product_id = product_options[selected_label]
            try:
                result = send_interaction(
                    active_user,
                    product_id,
                    interaction_type,
                    rating=float(rating_value),
                )
                st.success(f"{result.get('message', 'Interacción registrada.')} ({product_id} · {interaction_type})")
            except Exception as exc:
                st.error(f"Error al registrar interacción: {exc}")


def render_monitoring_tab() -> None:
    c_title, c_btn = st.columns([4, 1.5])
    with c_title:
        st.subheader("Monitoreo operativo y métricas del modelo")
        st.caption("Telemetría en vivo desde GET /metrics (latencias p50/p95/p99, Cache-Aside TTL y SVD).")
    with c_btn:
        if st.button("Actualizar métricas", type="primary", use_container_width=True):
            try:
                resp = call_api("GET", "/metrics")
                if resp.status_code != 200:
                    raise RuntimeError(f"HTTP {resp.status_code}: {resp.text}")
                st.session_state["metrics_data"] = resp.json()
            except Exception as exc:
                st.error(f"No se pudieron obtener métricas: {exc}")

    if st.session_state.get("metrics_data") is None:
        try:
            resp = call_api("GET", "/metrics")
            if resp.status_code == 200:
                st.session_state["metrics_data"] = resp.json()
        except Exception:
            pass

    data = st.session_state.get("metrics_data")
    if not data:
        st.info("Presiona 'Actualizar métricas' para consultar el endpoint /metrics.")
        return

    tel = data.get("telemetry", {})
    req = tel.get("requests", {})
    lat = tel.get("latency_ms", {})
    cache = tel.get("cache", {})
    model = data.get("model", {})

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Solicitudes totales", req.get("total", 0))
    m2.metric("Respuestas 2xx", req.get("status_2xx", 0))
    m3.metric("Bloqueos 429", req.get("rate_limited_429", 0))
    m4.metric("Tasa error 5xx", f"{req.get('error_5xx_rate_percent', 0)}%")

    l1, l2, l3, l4 = st.columns(4)
    l1.metric("Latencia p50", f"{lat.get('p50', 0)} ms")
    l2.metric("Latencia p95", f"{lat.get('p95', 0)} ms")
    l3.metric("Latencia p99", f"{lat.get('p99', 0)} ms")
    l4.metric("Cache Hit Rate", f"{cache.get('hit_rate_percent', 0)}%")

    s1, s2, s3, s4 = st.columns(4)
    s1.metric("SVD RMSE", model.get("rmse", 0))
    s2.metric("Precision@10", model.get("precision_at_10", 0))
    s3.metric("Recall@10", model.get("recall_at_10", 0))
    s4.metric("F1-Score@10", model.get("f1_score_at_10", 0))

    st.caption(
        f"Uptime: {tel.get('uptime_seconds', 0)}s · Cache Hits/Misses: {cache.get('hits', 0)}/{cache.get('misses', 0)} · Fallbacks: {cache.get('fallback_activations', 0)}"
    )

    recent_logs = tel.get("recent_logs", [])
    st.markdown("#### Logs estructurados JSON recientes (sin PII)")
    if recent_logs:
        df_logs = pd.DataFrame(recent_logs)
        st.dataframe(df_logs, use_container_width=True, hide_index=True)
    else:
        st.info("Aún no se registran solicitudes recientes.")


def render_tests_tab() -> None:
    c_title, c_btn = st.columns([4, 1.8])
    with c_title:
        st.subheader("Suite de Validación Integral (TC-01 a TC-10)")
        st.caption(
            "Ejecuta los 10 pasos del plan de pruebas directamente contra FastAPI (POST /internal/run-tests)."
        )
    with c_btn:
        if st.button("Ejecutar 10 pruebas", type="primary", use_container_width=True):
            try:
                with st.spinner("Ejecutando TC-01 a TC-10 en FastAPI..."):
                    resp = call_api("POST", "/internal/run-tests", timeout=30)
                if resp.status_code != 200:
                    raise RuntimeError(f"HTTP {resp.status_code}: {resp.text}")
                st.session_state["test_report"] = resp.json()
            except Exception as exc:
                st.error(f"Error al ejecutar la suite de pruebas: {exc}")

    report = st.session_state.get("test_report")
    if not report:
        st.info("Presiona 'Ejecutar 10 pruebas' para validar seguridad, fallback, ingesta, rate limiting e inferencia SVD.")
        return

    r1, r2, r3, r4 = st.columns(4)
    r1.metric("Aprobadas", f"{report['passed']} / {report['total']}")
    r2.metric("Fallidas", report["failed"])
    r3.metric("Duración total", f"{report['duration_ms']} ms")
    r4.metric("Estado global", "PASS" if report["failed"] == 0 else "FAIL")

    rows = [
        {
            "ID": item["id"],
            "Caso de prueba": item["name"],
            "Tipo": item["type"],
            "Entrada": item["input"],
            "Esperado": item["expected"],
            "Resultado obtenido": item["actual"],
            "Tiempo (ms)": item["duration_ms"],
            "Estado": "PASS" if item["passed"] else "FAIL",
        }
        for item in report.get("results", [])
    ]
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


def main() -> None:
    st.set_page_config(page_title="ShopFast Recomendaciones", layout="wide")
    init_state()

    st.title("ShopFast — Motor de Recomendaciones e-Commerce")
    st.caption(
        "Recomendaciones personalizadas con SVD, productos complementarios, telemetría operativa y validación TC-01..TC-10."
    )

    tab_rec, tab_mon, tab_tests = st.tabs(
        ["Recomendaciones", "Monitoreo y Métricas", "Pruebas (TC-01 a TC-10)"]
    )
    with tab_rec:
        render_recommendations_tab()
    with tab_mon:
        render_monitoring_tab()
    with tab_tests:
        render_tests_tab()


if __name__ == "__main__":
    main()
