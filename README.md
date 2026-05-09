# Clasificador NLP con frontend + métricas

Este proyecto levanta un frontend web para clasificar textos con modelos LSTM, GRU y Transformer. Incluye un backend con FastAPI, métricas Prometheus y un dashboard Grafana provisionado.

## ✅ Requisitos

- Docker + Docker Compose
- El dataset `news_dataset.csv` ubicado en la raíz del proyecto (o ajusta `DATASET_PATH`).

## ▶️ Arranque rápido con Docker

```bash
docker compose up --build
```

Servicios disponibles:

- Frontend + API: `http://localhost:8000`
- Prometheus: `http://localhost:9090`
- Grafana: `http://localhost:3000` (usuario `admin`, contraseña `admin`)

## 🏷️ Nombres de clases

Puedes definir los nombres de clase con la variable `CLASS_LABELS` (JSON con claves numéricas como string):

```bash
CLASS_LABELS='{"1":"World","2":"Sports","3":"Business","4":"Sci/Tech"}'
```

## 🧠 API disponible

- `GET /models` devuelve los modelos disponibles.
- `POST /predict` con JSON `{ "text": "...", "model": "LSTM" }`.
- `GET /metrics` para Prometheus.

## 🧩 Estructura

- `app/` backend FastAPI y preprocesamiento.
- `static/` frontend (HTML/CSS/JS).
- `grafana/` dashboard provisionado.

## 🔧 Configuración local (opcional)

Si prefieres ejecutar sin Docker, instala dependencias y levanta el servidor:

```bash
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Asegúrate de tener `news_dataset.csv` en la raíz del repo.
