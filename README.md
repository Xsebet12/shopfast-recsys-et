# ShopFast: Sistema de Recomendación de Productos para E-Commerce (ET)

Proyecto consolidado para la **Evaluación Final Transversal (EFT)** de ITY1102. Entrena un recomendador **SVD** (`scikit-surprise`) con interacciones usuario-producto, expone una API REST en **FastAPI** (con Swagger `/docs`, autenticación `x-api-key`, rate limiting, caché TTL y observabilidad JSON/métricas) y presenta recomendaciones en tiempo real, productos complementarios, monitoreo y suite de pruebas desde **Streamlit**.

Video de demostración: [ShopFast RecSys — Despliegue en AWS EC2, API FastAPI, Dashboard Streamlit y Pruebas (EFT ITY1102)](https://www.youtube.com/watch?v=HBns1I6CKsY)

## Requisitos

- Python 3.11
- Compilador C/C++ (`build-essential` en Ubuntu/Docker; Visual Studio Build Tools C++ en Windows para `scikit-surprise`)
- Docker y Docker Compose (opcional para ejecución contenerizada + Nginx TLS)

## Instalación y entrenamiento local

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
python -m src.model.train
```

## Ejecutar API FastAPI y Dashboard Streamlit

Terminal 1 (API FastAPI):

```bash
export API_KEY="dev-shopfast-key"
uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload
```

Terminal 2 (Dashboard Streamlit):

```bash
export API_URL="http://127.0.0.1:8000"
export API_KEY="dev-shopfast-key"
streamlit run src/dashboard/app.py --server.address 0.0.0.0 --server.port 8501
```

- **Swagger UI (OpenAPI):** `http://localhost:8000/docs`
- **Dashboard Streamlit:** `http://localhost:8501`

## Pruebas automatizadas y de carga

```bash
PYTHONPATH=. pytest -v
```

Prueba de carga con Locust:

```bash
API_KEY="dev-shopfast-key" locust -f tests/locustfile.py --host http://127.0.0.1:8000 --headless -u 20 -r 5 -t 30s
```

## Despliegue en AWS EC2 con Docker Compose y HTTPS (Nginx TLS)

1. Generar o copiar certificados TLS en `deploy/certs/fullchain.pem` y `deploy/certs/privkey.pem` (ejemplo autofirmado para pruebas en EC2):
   ```bash
   mkdir -p deploy/certs
   openssl req -x509 -nodes -days 365 -newkey rsa:2048 \
     -keyout deploy/certs/privkey.pem \
     -out deploy/certs/fullchain.pem \
     -subj "/CN=shopfast-ec2"
   ```
2. Entrenar modelo y levantar servicios con perfil TLS:
   ```bash
   python3 -m src.model.train
   docker compose --profile tls up -d --build
   ```
