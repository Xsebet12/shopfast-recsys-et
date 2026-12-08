"""Generación reproducible de interacciones sintéticas para ShopFast."""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT_DIR / "data" / "shopfast_interactions.csv"
CATEGORIES = [
    "Laptops",
    "Monitores",
    "Audio",
    "Periféricos",
    "Almacenamiento",
    "Componentes",
]
PRODUCT_PREFIXES = {
    "Laptops": ["NovaBook", "ProBook", "AirLite"],
    "Monitores": ["ViewMax", "PixelPro", "UltraView"],
    "Audio": ["SonicPods", "WaveHead", "BassStudio"],
    "Periféricos": ["KeyForce", "ClickPro", "ErgoSet"],
    "Almacenamiento": ["FastDrive", "DataVault", "FlashPro"],
    "Componentes": ["GeForce RTX", "CoreBoost", "PowerGrid"],
}
PRICE_RANGES = {
    "Laptops": (450_000, 2_400_000),
    "Monitores": (100_000, 900_000),
    "Audio": (18_000, 350_000),
    "Periféricos": (12_000, 220_000),
    "Almacenamiento": (15_000, 500_000),
    "Componentes": (35_000, 1_800_000),
}


def build_catalog() -> list[dict]:
    """Construye el catálogo fijo de 80 productos tecnológicos."""
    catalog = []
    category_counts = [14, 14, 13, 13, 13, 13]
    product_number = 1
    for category, count in zip(CATEGORIES, category_counts):
        low, high = PRICE_RANGES[category]
        prefixes = PRODUCT_PREFIXES[category]
        for index in range(count):
            name = f"{prefixes[index % len(prefixes)]} {index + 1:02d}"
            catalog.append(
                {
                    "product_id": f"P-{product_number:03d}",
                    "product_name": name,
                    "category": category,
                    "price": int(np.linspace(low, high, count)[index]),
                }
            )
            product_number += 1
    return catalog


def generate_dataset(
    output_path: Path = DATA_PATH,
    seed: int = 42,
    user_count: int = 300,
    interactions_per_user: int = 30,
) -> pd.DataFrame:
    """Genera interacciones con afinidades de categoría consistentes por usuario."""
    rng = np.random.default_rng(seed)
    catalog = build_catalog()
    products = pd.DataFrame(catalog)
    category_index = {name: index for index, name in enumerate(CATEGORIES)}
    category_ids = products["category"].map(category_index).to_numpy()
    rows = []

    for user_number in range(1, user_count + 1):
        user_id = f"U-{user_number:03d}"
        preferred = rng.choice(len(CATEGORIES), size=2, replace=False)
        affinity = np.full(len(CATEGORIES), -0.65)
        affinity[preferred] = rng.uniform(0.65, 1.15, size=2)
        weights = np.exp(affinity[category_ids])
        weights /= weights.sum()
        chosen = rng.choice(
            len(catalog),
            size=min(interactions_per_user, len(catalog)),
            replace=False,
            p=weights,
        )

        for product_index in chosen:
            product = catalog[int(product_index)]
            category_affinity = affinity[category_index[product["category"]]]
            interaction_type = rng.choice(
                ["clic", "compra", "rating"],
                p=[0.48, 0.34, 0.18],
            )
            event_adjustment = {"clic": -0.1, "compra": 0.35, "rating": 0.0}[
                interaction_type
            ]
            score = (
                3.25
                + category_affinity
                + event_adjustment
                + rng.normal(0, 0.62)
            )
            rating = float(np.clip(np.round(score), 1, 5))
            rows.append(
                {
                    "user_id": user_id,
                    "product_id": product["product_id"],
                    "product_name": product["product_name"],
                    "category": product["category"],
                    "price": product["price"],
                    "interaction_type": interaction_type,
                    "rating": rating,
                }
            )

    frame = pd.DataFrame(rows)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output_path, index=False)
    print(f"Dataset guardado en: {output_path}")
    print(f"Interacciones: {len(frame):,}")
    print(f"Usuarios únicos: {frame['user_id'].nunique():,}")
    print(f"Productos únicos: {frame['product_id'].nunique():,}")
    print("Distribución de ratings:")
    print(frame["rating"].value_counts().sort_index().to_string())
    return frame


if __name__ == "__main__":
    generate_dataset()
