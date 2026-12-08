"""Pruebas de carga con Locust para el endpoint de recomendaciones e ingesta."""

import os
import random

from locust import HttpUser, between, task

API_KEY = os.getenv("API_KEY", "dev-shopfast-key")
USERS = [f"U-{index:03d}" for index in range(1, 301)]
PRODUCTS = [f"P-{index:03d}" for index in range(1, 81)]


class ShopFastUser(HttpUser):
    wait_time = between(0.2, 1.0)

    @task(4)
    def get_recommendations(self):
        user_id = random.choice(USERS)
        self.client.get(
            f"/recommendations/{user_id}",
            headers={"x-api-key": API_KEY},
            name="/recommendations/[user_id]",
        )

    @task(2)
    def get_related_products(self):
        user_id = random.choice(USERS)
        product_id = random.choice(PRODUCTS)
        self.client.get(
            f"/recommendations/{user_id}/related/{product_id}?limit=5",
            headers={"x-api-key": API_KEY},
            name="/recommendations/[user_id]/related/[product_id]",
        )

    @task(1)
    def post_interaction(self):
        interaction_type = random.choice(["clic", "compra", "rating"])
        payload = {
            "user_id": random.choice(USERS),
            "product_id": random.choice(PRODUCTS),
            "interaction_type": interaction_type,
        }
        if interaction_type == "rating":
            payload["rating"] = random.choice([3, 4, 5])
        self.client.post(
            "/track-interaction",
            headers={"x-api-key": API_KEY},
            json=payload,
            name="/track-interaction",
        )
