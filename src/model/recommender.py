"""Carga del artefacto SVD, caché TTL, productos relacionados e inferencia local o SageMaker."""

import json
import logging
import os
import pickle
import time
from pathlib import Path
from threading import Lock

from src.model.generate_dataset import build_catalog

logger = logging.getLogger(__name__)
ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_PATH = ROOT_DIR / "models" / "model.pkl"


class RecommenderService:
    """Entrega recomendaciones personalizadas, complementarias y fallback a populares."""

    def __init__(self, model_path: Path | None = None):
        self.model_path = Path(model_path or os.getenv("MODEL_PATH", DEFAULT_MODEL_PATH))
        self.model = None
        self.trainset = None
        self.catalog = {
            product["product_id"]: {
                "product_id": product["product_id"],
                "name": product["product_name"],
                "category": product["category"],
                "price": float(product["price"]),
            }
            for product in build_catalog()
        }
        self.top_sellers = [product_id for product_id in self.catalog]
        if self.model_path.is_file():
            try:
                with self.model_path.open("rb") as file:
                    artifact = pickle.load(file)
                self.model = artifact["model"]
                self.trainset = artifact["trainset"]
                self.catalog.update(artifact["catalog"])
                self.top_sellers = artifact.get("top_sellers", self.top_sellers)
                self.metrics = artifact.get("metrics", {})
            except (OSError, EOFError, pickle.UnpicklingError, KeyError, TypeError):
                logger.exception(
                    "No se pudo cargar el artefacto %s; se usarán los más vendidos.",
                    self.model_path,
                )
                self.metrics = {}
        else:
            self.metrics = {}

        configured_sellers = os.getenv("TOP_SELLERS_FALLBACK")
        if configured_sellers:
            self.top_sellers = [
                product_id.strip()
                for product_id in configured_sellers.split(",")
                if product_id.strip() in self.catalog
            ] or self.top_sellers

        self.cache_ttl_seconds = max(
            1, int(os.getenv("CACHE_TTL_SECONDS", "600"))
        )
        self._cache: dict[str, tuple[float, list[dict]]] = {}
        self._cache_lock = Lock()
        self.cache_hits = 0
        self.cache_misses = 0
        self.fallback_activations = 0

    def get_model_metrics(self) -> dict:
        return {
            "rmse": round(float(self.metrics.get("RMSE", 0.0)), 4),
            "precision_at_10": round(float(self.metrics.get("Precision@10", 0.0)), 4),
            "recall_at_10": round(float(self.metrics.get("Recall@10", 0.0)), 4),
            "f1_score_at_10": round(float(self.metrics.get("F1-Score", 0.0)), 4),
            "catalog_size": len(self.catalog),
            "model_loaded": self.model is not None,
        }

    def _fallback(self, limit: int, exclude_product_id: str | None = None) -> list[dict]:
        self.fallback_activations += 1
        recommendations = []
        for product_id in self.top_sellers:
            if exclude_product_id and product_id == exclude_product_id:
                continue
            product = self.catalog.get(product_id)
            if product is None:
                continue
            recommendations.append(
                {
                    "product_id": product_id,
                    "name": product["name"],
                    "category": product["category"],
                    "price": float(product["price"]),
                    "predicted_score": 4.5,
                    "reason": "Producto popular entre los más vendidos de ShopFast.",
                }
            )
            if len(recommendations) == limit:
                break
        return recommendations

    def _is_known_user(self, user_id: str) -> bool:
        if self.trainset is None:
            return False
        try:
            self.trainset.to_inner_uid(user_id)
            return True
        except ValueError:
            return False

    def _local_recommendations(self, user_id: str, limit: int) -> list[dict]:
        if self.model is None or self.trainset is None or not self._is_known_user(user_id):
            return self._fallback(limit)

        inner_user = self.trainset.to_inner_uid(user_id)
        seen = {
            self.trainset.to_raw_iid(inner_id)
            for inner_id, _ in self.trainset.ur[inner_user]
        }
        category_scores = {}
        category_counts = {}
        for inner_item, rating in self.trainset.ur[inner_user]:
            product_id = self.trainset.to_raw_iid(inner_item)
            category = self.catalog.get(product_id, {}).get("category")
            if category:
                category_scores[category] = category_scores.get(category, 0.0) + rating
                category_counts[category] = category_counts.get(category, 0) + 1
        category_affinity = {
            category: score / category_counts[category]
            for category, score in category_scores.items()
        }

        predictions = []
        for product_id, product in self.catalog.items():
            if product_id in seen:
                continue
            score = float(self.model.predict(user_id, product_id).est)
            affinity = category_affinity.get(product["category"])
            reason = (
                f"Afinidad con {product['category']}: rating medio "
                f"{affinity:.1f}/5 en tus interacciones."
                if affinity is not None
                else f"Recomendado por patrones de usuarios con gustos similares en {product['category']}."
            )
            predictions.append(
                {
                    "product_id": product_id,
                    "name": product["name"],
                    "category": product["category"],
                    "price": float(product["price"]),
                    "predicted_score": round(score, 3),
                    "reason": reason,
                }
            )
        return sorted(
            predictions, key=lambda item: item["predicted_score"], reverse=True
        )[:limit]

    def _sagemaker_recommendations(self, user_id: str, limit: int) -> list[dict]:
        import boto3
        from botocore.config import Config

        endpoint = os.environ["SAGEMAKER_ENDPOINT"]
        client = boto3.client(
            "sagemaker-runtime",
            region_name=os.getenv("AWS_REGION"),
            config=Config(
                connect_timeout=3,
                read_timeout=5,
                retries={"max_attempts": 1},
            ),
        )
        response = client.invoke_endpoint(
            EndpointName=endpoint,
            ContentType="application/json",
            Accept="application/json",
            Body=json.dumps({"user_id": user_id, "limit": limit}),
        )
        payload = json.loads(response["Body"].read().decode("utf-8"))
        predictions = (
            payload.get("predictions", payload) if isinstance(payload, dict) else payload
        )
        if not isinstance(predictions, list):
            raise ValueError(
                "La respuesta SageMaker debe contener una lista de predicciones."
            )
        results = []
        for item in predictions[:limit]:
            product_id = item["product_id"]
            product = self.catalog.get(product_id)
            if product is None:
                continue
            results.append(
                {
                    "product_id": product_id,
                    "name": item.get("name", product["name"]),
                    "category": item.get("category", product["category"]),
                    "price": float(item.get("price", product["price"])),
                    "predicted_score": float(
                        item.get("predicted_score", item.get("score"))
                    ),
                    "reason": item.get(
                        "reason",
                        "Predicción generada por el endpoint de SageMaker.",
                    ),
                }
            )
        return sorted(
            results, key=lambda item: item["predicted_score"], reverse=True
        )[:limit]

    def recommend_with_meta(self, user_id: str, limit: int = 10) -> tuple[list[dict], bool]:
        """Retorna recomendaciones y un booleano indicando si hubo acierto de caché."""
        safe_limit = max(1, min(50, limit))
        cache_key = f"rec:{user_id}:{safe_limit}"
        now = time.monotonic()

        with self._cache_lock:
            cached = self._cache.get(cache_key)
            if cached and cached[0] > now:
                self.cache_hits += 1
                return cached[1], True
            self.cache_misses += 1

        if self.trainset is not None and not self._is_known_user(user_id):
            items = self._fallback(safe_limit)
        else:
            items = None
            endpoint = os.getenv("SAGEMAKER_ENDPOINT")
            if endpoint:
                try:
                    sage_items = self._sagemaker_recommendations(user_id, safe_limit)
                    if sage_items:
                        items = sage_items
                    else:
                        logger.warning(
                            "SageMaker no devolvió productos para %s.", user_id
                        )
                except Exception:
                    logger.exception(
                        "Falló la inferencia de SageMaker; se usará la alternativa local."
                    )
            if items is None:
                if self.model is not None:
                    items = self._local_recommendations(user_id, safe_limit)
                else:
                    items = self._fallback(safe_limit)

        with self._cache_lock:
            self._cache[cache_key] = (now + self.cache_ttl_seconds, items)
        return items, False

    def recommend(self, user_id: str, limit: int = 10) -> list[dict]:
        """Prioriza SageMaker si está configurado; conserva inferencia y fallback local."""
        items, _ = self.recommend_with_meta(user_id, limit)
        return items

    def recommend_related(
        self, user_id: str, product_id: str, limit: int = 5
    ) -> tuple[dict | None, list[dict], bool]:
        """Genera productos complementarios ('También te puede interesar')."""
        safe_limit = max(1, min(20, limit))
        anchor = self.catalog.get(product_id)
        cache_key = f"rel:{user_id}:{product_id}:{safe_limit}"
        now = time.monotonic()

        with self._cache_lock:
            cached = self._cache.get(cache_key)
            if cached and cached[0] > now:
                self.cache_hits += 1
                return anchor, cached[1], True
            self.cache_misses += 1

        if anchor is None:
            items = self._fallback(safe_limit, exclude_product_id=product_id)
            with self._cache_lock:
                self._cache[cache_key] = (now + self.cache_ttl_seconds, items)
            return None, items, False

        known_user = self.model is not None and self._is_known_user(user_id)
        candidates = []
        for pid, product in self.catalog.items():
            if pid == product_id:
                continue
            base_score = (
                float(self.model.predict(user_id, pid).est) if known_user else 4.2
            )
            same_category = product["category"] == anchor["category"]
            price_diff_ratio = abs(product["price"] - anchor["price"]) / max(
                float(anchor["price"]), 1.0
            )
            similarity_boost = 0.65 if same_category else 0.0
            price_boost = max(0.0, 0.25 * (1.0 - min(price_diff_ratio, 1.0)))
            rank_score = base_score + similarity_boost + price_boost
            reason = (
                f"Complementario en {product['category']} similar a {anchor['name']}."
                if same_category
                else f"Sugerido junto a {anchor['name']} por afinidad de compra."
            )
            candidates.append(
                (
                    rank_score,
                    {
                        "product_id": pid,
                        "name": product["name"],
                        "category": product["category"],
                        "price": float(product["price"]),
                        "predicted_score": round(min(5.0, base_score), 3),
                        "reason": reason,
                    },
                )
            )

        candidates.sort(key=lambda pair: pair[0], reverse=True)
        items = [pair[1] for pair in candidates[:safe_limit]]
        with self._cache_lock:
            self._cache[cache_key] = (now + self.cache_ttl_seconds, items)
        return anchor, items, False
