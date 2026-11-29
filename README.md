# capstoneproject
Capstone Project se erige como final de trayecto colaborativo en el marco del bootcamp AI Engineering de The Bridge, con microcredenciales de UAM para los tres integrantes del equipo: Miguel, David y Héctor. En él se hace entrega de todo lo aprendido durante el itinerario formativo, así como algunas pinceladas de profesionalidad aplicada.

Las tres líneas de desarrollo del Project Break 3 son:
* API y agente en producción: exponer el agente del PB2 mediante FastAPI, con /ask, /approve, Swagger y contrato Pydantic.
* Persistencia y robustez: guardar el historial de conversaciones en PostgreSQL con SQLModel, y añadir API key, rate limit, timeout, CORS y logs.
* Despliegue y producto: empaquetar API, agente y RAG en Docker, desplegar en Render con Postgres, y conectar un front Streamlit a la URL pública.

Posible estructura de carpetas:

```text
projectcapstone/
├── docs/
│   └── contrato_api.md
├── README.md
├── requirements.txt
├── Dockerfile
├── .dockerignore
├── .env                    # Variables de entorno (no commitear)
├── .env.example            # Plantilla completa
├── .gitignore
├── config.py
├── app.py
├── schemas.py
├── security.py
├── docker-compose.yml      # App + PostgreSQL (pgvector)
├── src/
│   ├── db.py
│   ├── models.py
│   ├── agent.py
│   ├── graph.py
│   └── tools/
├── rag/
├── data/
├── front/
│   └── streamlit_app.py
└── entregables/
    └── informe_decisiones.md
```

## Despliegue: desde 0 a la URL

### 1. Clonar y preparar el entorno

```bash
git clone https://github.com/hglebredo/capstoneproject.git
cd capstoneproject
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

> Para indexar en local hacen falta también Tesseract (OCR, con el idioma spa) y Poppler (PDF). En la imagen Docker ya vienen instalados.

### 2. Variables de entorno

```bash
cp .env.example .env
``` 

> .env está en .gitignore y en .dockerignore: nunca se sube ni entra en la imagen.

Mínimo imprescindible:

| Variable | Para qué | Ejemplo local |
| --- | --- | --- |
| GOOGLE_API_KEY (o GEMINI_API_KEY) | Embeddings de la consulta y generación con Gemini | tu clave |
| API_KEY | Protege /ask, /approve y /threads/{id}/messages     | una cadena larga aleatoria |
| DATABASE_URL | Historial en PostgreSQL. Sin ella la API no arranca | postgresql://postgres:123456@127.0.0.1:5432/postgres |
| CORS_ORIGINS | Orígenes permitidos para el front | http://127.0.0.1:8501,http://localhost:8501 |
| ASK_TIMEOUT_SECONDS | Tiempo máximo de un turno (→ 504) | 300 |
| RATE_LIMIT_PER_MINUTE | Peticiones por minuto y cliente (→ 429) | 30 |

> El resto de .env.example configura el RAG (proveedor, modelos, chunking, OCR) y el agente. El modelo de embeddings y su dimensión (gemini-embedding-2, EMBED_DIM=1024) tienen que ser los mismos al indexar y al consultar.

### 3. PostgreSQL en local

Sin Docker Compose, basta un contenedor de Postgres que coincida con la DATABASE_URL del .env:

```bash  
docker run -d --name pb3-pg \
  -e POSTGRES_PASSWORD=123456 \
  -p 5432:5432 \
  postgres:16
```  

Las tablas del historial las crea la propia API al arrancar (SQLModel.metadata.create_all).

### 4a. API en local

```bash  
# Construir el índice del RAG (una vez, o al cambiar el corpus)
python -m rag.pipeline data/corpus --recreate-index

# Arrancar la API
uvicorn app:app --reload --port 8000
```  

Swagger: http://127.0.0.1:8000/docs.

### 4b. API en Docker (imagen única)

Una sola imagen lleva la API, el agente, el corpus y el índice del RAG. No hay base vectorial en la nube ni servicio RAG aparte: el índice ChromaDB vive dentro del contenedor.

El índice se construye en el docker build, no al arrancar. La clave de Gemini solo hace falta para indexar y llega como build secret: se monta durante ese paso y no queda en la imagen, ni en su historial, ni en los logs.

```bash  
# Build: la clave se pasa como secreto, no como ARG
export GOOGLE_API_KEY=tu-clave
docker build --secret id=gemini_api_key,env=GOOGLE_API_KEY -t pb3-api .

# Run: las variables de ejecución llegan desde .env
# Si Postgres corre en tu PC, en .env usa host.docker.internal en lugar de 127.0.0.1
docker run --rm --env-file .env -p 8000:8000 pb3-api
```  

Detalles del Dockerfile:

- Base python:3.12-slim con tesseract-ocr, poppler-utils, libgl1 y libglib2.0-0.
- Las capas rag/ + data/ se copian antes que el resto del código: cambiar app.py o el agente no invalida la caché del índice ni vuelve a gastar llamadas de embeddings en cada deploy.
- El proceso escucha en 0.0.0.0 y en ${PORT:-8000}: Render inyecta PORT; en local se usa 8000.
- .dockerignore deja fuera .env, .venv/, .git/, output/ (el índice local), front/ y las bases de datos locales.


### 4c. Todo junto con Docker Compose (Postgres + API)

```bash  
# 1. Crea tu .env a partir de la plantilla (nunca se sube al repo)
#    y rellena al menos GEMINI_API_KEY (o GOOGLE_API_KEY) y API_KEY:
cp .env.example .env

# 2. Levanta todo en un comando (Postgres + App):
docker compose up --build -d

# 3. Verifica que la app arrancó correctamente:
curl http://localhost:8000/health

# 4. Abre Swagger UI interactiva:
#    http://localhost:8000/docs
```

> **Ojo con Compose:** el build de Compose también necesita el secreto `gemini_api_key` (el Dockerfile lo exige), y el volumen `./output:/app/output` tapa el índice construido dentro de la imagen con la carpeta `output/` local. Si el RAG no encuentra documentos en Compose, comprueba esos dos puntos.
> **Nota:** el proveedor es `google` (Gemini) y el historial se guarda en el PostgreSQL del contenedor `pg`. Sin `DATABASE_URL` la API no arranca: no hay respaldo en SQLite ni en ficheros locales.

### 5. Despliegue en Render

El servicio usa dos recursos de Render en la misma región:

1. PostgreSQL gestionado (historial de conversaciones).
2. Web Service con runtime Docker, construido desde el Dockerfile de la raíz del repo.

**Configuración del Web Service**

| Ajuste | Valor |
| --- | --- |
| Runtime | Docker (Dockerfile en la raíz) |
| Rama | main (auto-deploy activado: cada push o merge a main redespliega) |
| Health check path | /health (recomendado) |
| Puerto | Lo inyecta Render en PORT; el CMD lo respeta |

**Variables en el panel** (Environment). Los valores nunca se escriben en el repo:

| Variable | Origen |
| --- | --- |
| DATABASE_URL | Internal Database URL del Postgres de Render |
| GOOGLE_API_KEY | Clave de Gemini (consultas y generación en ejecución) |
| API_KEY | Clave de demo de la API |
| CORS_ORIGINS | Origen del front de la demo |
| ASK_TIMEOUT_SECONDS | 300: margen para un turno real del multiagente        |
| RATE_LIMIT_PER_MINUTE | 30 |

**Secret File** `gemini_api_key`: contiene la clave de Gemini y Render lo expone como _build secret_ al `docker build`, que lo usa solo para construir el índice del RAG.

**Comprobaciones tras el deploy**

```bash  
curl https://capstoneproject-cqhc.onrender.com/health
# {"status":"ok","storage":"postgres","db_ok":true}
```

- `/docs` abre Swagger con todas las rutas.
- Prueba de vida: un turno con `POST /ask`, un redeploy manual y `GET /threads/{thread_id}/messages` devuelve el mismo historial (está en Postgres, no en el contenedor).

**Límite conocido:** el plan gratuito tiene 512 MB de RAM. Para no superarlo, sentence-transformers se importa solo si se usa un proveedor local; con Gemini no se carga.

---

## Archivos de configuración

Hay tres `config.py` y cada uno tiene un ámbito distinto:

| Archivo | Ámbito | 
| --- | --- | 
| config.py (raíz) | API: API_KEY, DATABASE_URL, CORS, timeout, rate limit y visión. Lo importan app.py, security.py y src/db.py | 
| rag/config.py | RAG: proveedores, modelos, chunking, OCR, ChromaDB | 
| agentes/config.py | Agente del PB2: proveedor de generación, pasos y timeout | 

Los tres leen sus valores de las variables de entorno (el .env en local, el panel en Render).

---

## Contrato de la API

Contrato completo (schemas, códigos de error, interfaz con Postgres): [`docs/contrato_api.md`](docs/contrato_api.md).

### Rutas

| Método | Ruta | ¿`api_key`? | Qué hace |
|--------|------|-------------|----------|
| GET | `/health` | No | Pulso del servicio y estado de Postgres |
| GET | `/docs` | No | Swagger con todas las rutas y schemas |
| POST | `/ask` | **Sí** | Un turno del agente del PB2 |
| POST | `/approve` | **Sí** | HITL: aprobar o rechazar el plan pendiente |
| GET | `/threads/{thread_id}/messages` | **Sí** | Historial del hilo, leído de Postgres |

- La clave va en la **cabecera `X-API-Key`** (así la envía el front) o en la **query** `?api_key=...` (para probar en Swagger). En `/docs`, el botón **Authorize** permite usar cualquiera de las dos.
- Sin clave o con una clave incorrecta → **401**. Body inválido → **422**.
- El historial se guarda **solo en PostgreSQL**. SQLite solo aparece en los tests unitarios, que inyectan un engine en memoria (`_set_engine_for_tests`).

### Probar la API en Swagger

1. Abre `/docs` (local: <http://127.0.0.1:8000/docs>).
2. En `POST /ask`: **Try it out** → rellena `api_key` → body:
   ```json
   {
     "pregunta": "¿En el alquiler de unidades deportivas, con cuantas horas de antelación han de efectuarse las cancelaciones?",
     "thread_id": "demo-1",
     "auto_aprobar": true
   }
   ```
   → `200` con `done: true` (el plan se aprueba solo).
3. HITL manual: repite con otro `thread_id` y `"auto_aprobar": false` → `pendiente_hitl: true` y el `plan`.
   Después, `POST /approve` con `{"thread_id": "...", "aprobado": true}` (o `false` para rechazar).
4. `GET /threads/demo-1/messages` → la pregunta y la respuesta guardadas en Postgres.

### Front Streamlit (cliente de la API)

El front vive en `front/` y **solo habla HTTP** con la API: no importa el agente.

```bash
cd front
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env               # API_KEY (la del servidor) y API_BASE_URL
streamlit run streamlit_app.py
```

- `API_BASE_URL=http://127.0.0.1:8000` para la API local, o la URL de Render para la demo.
- Muestra el estado de `/health`, el chat, el plan con **Aprobar / Rechazar**, el historial y el `thread_id` («Nueva conversación» = otro `thread_id`).
