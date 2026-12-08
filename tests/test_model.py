"""Pruebas unitarias para el generador sintético, entrenamiento SVD, caché y complementarios."""

from src.model.generate_dataset import build_catalog, generate_dataset
from src.model.recommender import RecommenderService
from src.model.train import train_model


def test_catalog_contains_80_products_with_prices():
    catalog = build_catalog()
    assert len(catalog) == 80
    assert all(item["price"] > 0 for item in catalog)


def test_generate_dataset_is_deterministic(tmp_path):
    first_path = tmp_path / "first.csv"
    second_path = tmp_path / "second.csv"
    first = generate_dataset(output_path=first_path, seed=42)
    second = generate_dataset(output_path=second_path, seed=42)
    assert first.equals(second)
    assert len(first) == 9000
    assert first["user_id"].nunique() == 300
    assert first["product_id"].nunique() == 80


def test_train_and_recommend_with_cache_and_related(tmp_path):
    dataset_path = tmp_path / "interactions.csv"
    model_path = tmp_path / "model.pkl"
    generate_dataset(output_path=dataset_path, seed=42)
    metrics = train_model(dataset_path=dataset_path, model_path=model_path)

    assert metrics["RMSE"] < 1.2
    service = RecommenderService(model_path=model_path)

    recs_first, hit_first = service.recommend_with_meta("U-001", limit=10)
    recs_second, hit_second = service.recommend_with_meta("U-001", limit=10)

    assert len(recs_first) == 10
    assert not hit_first
    assert hit_second
    assert all(1.0 <= item["predicted_score"] <= 5.0 for item in recs_second)

    anchor, related, _ = service.recommend_related(
        "U-001", recs_first[0]["product_id"], limit=5
    )
    assert anchor is not None
    assert len(related) == 5
    assert all(item["product_id"] != recs_first[0]["product_id"] for item in related)


def test_recommender_falls_back_when_model_artifact_is_missing(tmp_path):
    service = RecommenderService(model_path=tmp_path / "missing.pkl")
    items = service.recommend("U-001", limit=5)
    assert len(items) == 5
    assert all("más vendidos" in item["reason"] for item in items)
