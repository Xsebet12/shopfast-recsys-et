"""Entrena y evalúa SVD; genera datos automáticamente cuando hacen falta."""

import pickle
from pathlib import Path

import pandas as pd
from surprise import Dataset, Reader, SVD, accuracy
from surprise.model_selection import train_test_split

from src.model.generate_dataset import DATA_PATH, generate_dataset

ROOT_DIR = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT_DIR / "models" / "model.pkl"
RATING_THRESHOLD = 4.0
TOP_N = 10


def _top_k_metrics(model, trainset, testset, top_n: int = TOP_N) -> dict:
    """Calcula métricas top-k sobre ítems relevantes del conjunto de prueba."""
    relevant_by_user = {}
    for user_id, product_id, true_rating in testset:
        if true_rating >= RATING_THRESHOLD:
            relevant_by_user.setdefault(user_id, set()).add(product_id)

    precisions, recalls = [], []
    candidate_items = [
        trainset.to_raw_iid(inner_item) for inner_item in trainset.all_items()
    ]
    for user_id, relevant in relevant_by_user.items():
        try:
            inner_user = trainset.to_inner_uid(user_id)
        except ValueError:
            continue
        seen = {
            trainset.to_raw_iid(inner_item)
            for inner_item, _ in trainset.ur[inner_user]
        }
        unseen_items = [item_id for item_id in candidate_items if item_id not in seen]
        predictions = [
            (item_id, model.predict(user_id, item_id).est)
            for item_id in unseen_items
        ]
        recommended = {
            product_id
            for product_id, _ in sorted(
                predictions, key=lambda pair: pair[1], reverse=True
            )[:top_n]
        }
        hits = len(recommended & relevant)
        precisions.append(hits / top_n)
        recalls.append(hits / len(relevant) if relevant else 0.0)

    precision = sum(precisions) / len(precisions) if precisions else 0.0
    recall = sum(recalls) / len(recalls) if recalls else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )
    return {
        f"Precision@{top_n}": precision,
        f"Recall@{top_n}": recall,
        "F1-Score": f1,
    }


def train_model(
    dataset_path: Path = DATA_PATH, model_path: Path = MODEL_PATH
) -> dict:
    """Evalúa un SVD y ajusta el artefacto final con todas las interacciones."""
    if not dataset_path.exists():
        generate_dataset(dataset_path)

    frame = pd.read_csv(dataset_path)
    required = {
        "user_id",
        "product_id",
        "product_name",
        "category",
        "price",
        "rating",
    }
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Faltan columnas requeridas en el dataset: {sorted(missing)}")
    if len(frame) < 10:
        raise ValueError("Se requieren al menos 10 interacciones para entrenar.")

    reader = Reader(rating_scale=(1, 5))
    data = Dataset.load_from_df(
        frame[["user_id", "product_id", "rating"]], reader
    )
    trainset, testset = train_test_split(
        data, test_size=0.2, random_state=42, shuffle=True
    )
    evaluation_model = SVD(n_factors=40, n_epochs=25, random_state=42)
    evaluation_model.fit(trainset)
    rmse = accuracy.rmse(evaluation_model.test(testset), verbose=False)
    metrics = {"RMSE": float(rmse), **_top_k_metrics(evaluation_model, trainset, testset)}

    full_trainset = data.build_full_trainset()
    final_model = SVD(n_factors=40, n_epochs=25, random_state=42)
    final_model.fit(full_trainset)

    product_rows = frame.drop_duplicates("product_id")
    catalog = {
        row.product_id: {
            "product_id": row.product_id,
            "name": row.product_name,
            "category": row.category,
            "price": float(row.price),
        }
        for row in product_rows.itertuples(index=False)
    }
    purchase_counts = (
        frame.loc[frame["interaction_type"].eq("compra")]
        .groupby("product_id")
        .size()
        .to_dict()
        if "interaction_type" in frame
        else {}
    )
    top_sellers = sorted(
        catalog,
        key=lambda product_id: (
            purchase_counts.get(product_id, 0),
            catalog[product_id]["product_id"],
        ),
        reverse=True,
    )
    artifact = {
        "model": final_model,
        "trainset": full_trainset,
        "catalog": catalog,
        "top_sellers": top_sellers,
        "metrics": metrics,
    }
    model_path.parent.mkdir(parents=True, exist_ok=True)
    with model_path.open("wb") as file:
        pickle.dump(artifact, file, protocol=pickle.HIGHEST_PROTOCOL)

    print(f"Modelo guardado en: {model_path}")
    for name, value in metrics.items():
        print(f"{name}: {value:.4f}")
    return metrics


if __name__ == "__main__":
    train_model()
