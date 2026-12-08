"""Publicación de interacciones con fallback persistente para desarrollo local."""

import json
import logging
import os
import threading
from collections import deque
from pathlib import Path

logger = logging.getLogger(__name__)
ROOT_DIR = Path(__file__).resolve().parents[2]


class EventPublisher:
    """Publica eventos en el proveedor configurado o los conserva localmente."""

    def __init__(self, mode_override: str | None = None):
        self.mode = (mode_override or os.getenv("EVENT_QUEUE", "file")).lower()
        self.file_path = Path(
            os.getenv("EVENT_FILE", str(ROOT_DIR / "data" / "events.jsonl"))
        )
        self.events = deque(maxlen=10_000)
        self._lock = threading.Lock()

    def _save_file(self, event: dict) -> None:
        self.file_path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock, self.file_path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(event, ensure_ascii=False) + "\n")

    def _publish_sqs(self, event: dict) -> None:
        import boto3

        queue_url = os.getenv("AWS_SQS_QUEUE_URL")
        if not queue_url:
            raise ValueError("AWS_SQS_QUEUE_URL es obligatorio para EVENT_QUEUE=sqs.")
        boto3.client("sqs", region_name=os.getenv("AWS_REGION")).send_message(
            QueueUrl=queue_url,
            MessageBody=json.dumps(event, ensure_ascii=False),
        )

    def _publish_rabbitmq(self, event: dict) -> None:
        import pika

        url = os.getenv("RABBITMQ_URL")
        if not url:
            raise ValueError("RABBITMQ_URL es obligatorio para EVENT_QUEUE=rabbitmq.")
        parameters = pika.URLParameters(url)
        parameters.socket_timeout = 2
        connection = pika.BlockingConnection(parameters)
        try:
            channel = connection.channel()
            channel.queue_declare(queue="shopfast-interactions", durable=True)
            channel.basic_publish(
                exchange="",
                routing_key="shopfast-interactions",
                body=json.dumps(event, ensure_ascii=False),
                properties=pika.BasicProperties(delivery_mode=2),
            )
        finally:
            connection.close()

    def publish(self, event: dict) -> None:
        if self.mode == "memory":
            with self._lock:
                self.events.append(event)
            return
        if self.mode == "file":
            self._save_file(event)
            return
        publishers = {"sqs": self._publish_sqs, "rabbitmq": self._publish_rabbitmq}
        publisher = publishers.get(self.mode)
        if publisher is None:
            raise ValueError("EVENT_QUEUE debe ser memory, file, sqs o rabbitmq.")
        try:
            publisher(event)
        except Exception:
            logger.exception(
                "No fue posible publicar en %s; el evento se guardará localmente.",
                self.mode,
            )
            self._save_file(event)
