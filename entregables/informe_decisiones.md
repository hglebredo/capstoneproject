# Informe de decisiones - Project Break 3 (MLOps)

**Equipo:** Miguel López · David Cruz · Héctor González  
**Dominio:** asistente de Deporte Municipal de Madrid (mismo que PB1 y PB2)  
**URL del servicio:** [https://capstoneproject-cqhc.onrender.com/](https://capstoneproject-cqhc.onrender.com/)

> Hilo del proyecto: **PB1** (RAG modular) → **PB2** (ese RAG como tool de un agente multiagente LangGraph) → **PB3** (ese agente publicado como servicio: API + PostgreSQL + Docker + Render).

---

## 1. Dibujo del sistema desplegado

```text
                    ┌──────────────────────────────┐
                    │  Front Streamlit (local)     │
                    │  front/streamlit_app.py      │
                    │  solo HTTP (requests)        │
                    └──────────────┬───────────────┘
                                   │ HTTPS  ·  API_BASE_URL = URL de Render
                                   │ cabecera X-API-Key  (rutas protegidas)
                                   ▼
┌──────────────────────── Render · Web Service (1 contenedor Docker) ────────────────────────┐
│                                                                                              │
│  FastAPI (app.py)  ──►  AgentService del PB2  ──►  tools: RAG (Chroma, índice en la imagen)  │
│  /health /docs           grafo LangGraph              · API externa datos.madrid.es          │
│  /ask /approve           + MemorySaver (RAM)                                                 │
│  /threads/{id}/messages  límites en Python                                                   │
│                                                                                              │
└──────────────┬──────────────────────────────────────────────────┬────────────────────────────┘
               │ DATABASE_URL                                     │ GEMINI_API_KEY
               ▼                                                  ▼
┌──────────────────────────────┐                   ┌──────────────────────────────────┐
│ PostgreSQL managed (Render)  │                   │ Google Gemini                    │
│ Conversation · Message       │                   │ LLM del agente y embeddings      │
│ historial de producto        │                   │ de las consultas del RAG         │
└──────────────────────────────┘                   └──────────────────────────────────┘
```

**Qué hace cada pieza**

| Pieza | Dónde corre | Responsabilidad |
|---|---|---|
| Front Streamlit | Portátil del equipo | Interfaz: chat, plan con Aprobar/Rechazar, historial, estado del servicio. No importa el agente |
| FastAPI (`app.py`) | Web Service de Render | Traduce HTTP ↔ `AgentService`. Seguridad, timeout y logs. No reescribe el grafo |
| `AgentService` (PB2) | Mismo contenedor | Grafo multiagente con HITL. Una sola instancia por proceso |
| RAG + índice Chroma | Mismo contenedor (dentro de la imagen) | Tool documental del agente |
| PostgreSQL | Render (managed) | Historial de turnos cerrados. Sobrevive a reinicios y redeploys |
| Gemini | Servicio externo | LLM del agente y embeddings de las consultas |

**Flujo de un turno con HITL**

1. El front envía `POST /ask` con `auto_aprobar=false`.
2. La API llama a `procesar_turno()`; el grafo se para antes de `aplicar` y devuelve el plan (`pendiente_hitl=true`).
3. El usuario pulsa **Aprobar** o **Rechazar** → `POST /approve` → `resolver_plan()`.
4. La API guarda la pregunta y la respuesta en Postgres.
5. El front vuelve a pintar la conversación con `GET /threads/{id}/messages`.

---

## 2. Contrato: qué es público y qué lleva `api_key`

Contrato completo en [`docs/contrato_api.md`](../docs/contrato_api.md) (v3). Se escribió **antes** del código (SDD) y se actualizó cuando la implementación tomó decisiones nuevas; el historial de versiones está en su §12.

| Método | Ruta | Acceso | Por qué |
|---|---|---|---|
| GET | `/` | Público | Redirige a `/docs` |
| GET | `/health` | Público | Render y el profesorado comprueban si el servicio está vivo sin credenciales. Siempre 200 (`status` ok/degraded) |
| GET | `/docs` | Público | Swagger: documentación viva del contrato |
| POST | `/ask` | **`api_key`** | Gasta LLM: sin clave, cualquiera podría consumir la cuota de Gemini |
| POST | `/approve` | **`api_key`** | Cambia el estado de una conversación |
| GET | `/threads/{thread_id}/messages` | **`api_key`** | Expone el historial de los usuarios |

**Cómo se protege**

- El front envía la clave en la **cabecera `X-API-Key`**: no viaja en la URL ni queda en los logs.
- La API acepta también la **query** (`?api_key=...`), como pide el enunciado, para poder probarla en Swagger. Un filtro la oculta en el access log de uvicorn (`api_key=***`).
- Respuestas de la capa de seguridad: **401** (clave ausente o incorrecta), **503** (el servidor no tiene `API_KEY` configurada), **429** (rate limit).
- La clave del servicio y la de Gemini viven solo en el `.env` local y en el panel de Render; nunca en el repositorio ni en nuestros logs.

**Contrato de datos (resumen)**

| Schema | Campos |
|---|---|
| `AskIn` | `pregunta`, `thread_id`, `auto_aprobar` (por defecto `true`) |
| `AskOut` | `respuesta`, `thread_id`, `done`, `pendiente_hitl`, `plan`, `error` |
| `ApproveIn` | `thread_id`, `aprobado` |
| `MessageOut` | `role`, `content`, `created_at` |
| `HealthOut` | `status`, `storage`, `db_ok` |

---

## 3. Datos: qué hay en Postgres y qué se pierde al reiniciar

### 3.1. Persistencia de conversaciones en PostgreSQL

El proyecto utiliza PostgreSQL como sistema de persistencia para almacenar el historial de conversaciones generado a través de la API.

La implementación se desarrolló principalmente en los archivos `src/db.py` y `src/models.py`, utilizando SQLModel y SQLAlchemy para definir los modelos y gestionar las operaciones con la base de datos.

El objetivo es separar el almacenamiento persistente del estado temporal que mantiene el agente durante la ejecución.

### 3.2. Estructura de los datos

La base de datos utiliza dos entidades principales:

**Conversation**

Representa una conversación o hilo del agente.

Sus campos principales son:

- `id`: identificador interno y clave primaria.
- `thread_id`: identificador del hilo, único e indexado.
- `created_at`: fecha de creación en UTC.
- `messages`: relación con los mensajes de la conversación.

**Message**

Representa cada mensaje perteneciente a una conversación.

Sus campos principales son:

- `id`: identificador interno y clave primaria.
- `conversation_id`: clave foránea que referencia a la conversación.
- `role`: rol del mensaje, por ejemplo `user` o `assistant`.
- `content`: contenido del mensaje.
- `created_at`: fecha de creación en UTC.

La relación entre ambas entidades es de uno a muchos: una conversación puede contener varios mensajes.

Esta estructura permite mantener el historial organizado, recuperar los mensajes de un hilo y separar conversaciones diferentes.

### 3.3. Operaciones de persistencia

La lógica de acceso a PostgreSQL se centraliza en `src/db.py`.

Se implementaron las siguientes operaciones:

**`ensure_schema()`**

Inicializa el esquema y crea las tablas necesarias mediante SQLModel. Se ejecuta durante el arranque de FastAPI.

**`save_turn()`**

Almacena un turno completo de conversación. Recibe el identificador del hilo, la pregunta del usuario y la respuesta del asistente.

Su funcionamiento es:

1. Busca la conversación correspondiente al `thread_id`.
2. Si no existe, crea una nueva.
3. Inserta el mensaje del usuario.
4. Inserta el mensaje del asistente.
5. Confirma ambas inserciones mediante una transacción.

Si se produce un error, se ejecuta rollback para evitar dejar una operación parcialmente confirmada.

**`list_messages()`**

Recupera los mensajes asociados a un `thread_id`, devolviendo su rol, contenido y fecha de creación.

Los mensajes se devuelven ordenados por identificador. Si el hilo no existe, devuelve una lista vacía.

**`db_ok()`**

Comprueba la disponibilidad de PostgreSQL mediante una consulta `SELECT 1`. Devuelve `True` si la comprobación se realiza correctamente y `False` si se produce un error.

### 3.4. Configuración y conexión

La conexión se configura mediante la variable de entorno `DATABASE_URL`.

La implementación contempla:

- Normalización de las URL de PostgreSQL para utilizar el controlador psycopg 3.
- Creación del engine bajo demanda.
- Protección frente a inicializaciones concurrentes mediante un bloqueo.
- Comprobación de conexiones del pool mediante `pool_pre_ping`.
- Tiempo máximo de conexión y espera del pool.
- Gestión de sesiones mediante un context manager con commit y rollback.

También se implementó `_set_engine_for_tests()` para permitir inyectar un engine alternativo durante las pruebas, facilitando la validación de las operaciones de persistencia.

### 3.5. Qué información permanece guardada al reiniciar

PostgreSQL almacena el historial de conversaciones y mensajes que la aplicación ha guardado mediante `save_turn()`.

Por tanto, después de reiniciar el proceso de FastAPI, se puede volver a consultar el historial mediante:

`GET /threads/{id}/messages`

Durante las pruebas se comprobó que los mensajes seguían disponibles después de detener y volver a iniciar Uvicorn.

Esto demuestra que el historial almacenado en PostgreSQL no depende exclusivamente de la memoria del proceso de la API.

### 3.6. Qué información se pierde al reiniciar

No todo el estado del agente se almacena en PostgreSQL.

El estado de una aprobación pendiente del flujo Human-in-the-Loop (HITL) se mantiene en memoria durante la ejecución de la aplicación.

En consecuencia, si se reinicia el proceso de FastAPI o se produce un redeploy, una aprobación que todavía estaba pendiente puede perderse.

La diferencia es la siguiente:

| Información | Dónde se mantiene | ¿Sobrevive al reinicio de la API? |
|---|---|---|
| Conversaciones guardadas | PostgreSQL | Sí |
| Mensajes del usuario | PostgreSQL | Sí |
| Respuestas del asistente guardadas | PostgreSQL | Sí |
| Estado de una aprobación HITL pendiente | Memoria del proceso | No |
| Historial recuperable mediante `thread_id` | PostgreSQL | Sí |

Por tanto, PostgreSQL proporciona persistencia para el historial, pero no supone que todo el estado interno del agente sea persistente.

Esta limitación es especialmente relevante en entornos como Render, donde un reinicio o redeploy puede provocar la pérdida del estado temporal que todavía no se haya guardado.

### 3.7. Validación de la persistencia

La implementación se validó mediante pruebas automatizadas y comprobaciones manuales.

**Pruebas automatizadas de base de datos**

Archivo: `tests/test_db.py`

Resultado:

`11 passed, 17 warnings`

Se comprobaron la creación de tablas, el guardado de mensajes, la reutilización de conversaciones, la recuperación del historial, el aislamiento entre hilos, las fechas explícitas, la comprobación de disponibilidad y la normalización de URL.

**Pruebas de integración con PostgreSQL real**

Archivo: `tests/test_persistencia.py`

Resultados obtenidos:

- `test_persistencia_real_guarda_y_recupera`: PASSED.
- `test_persistencia_real_sobrevive_a_nueva_sesion`: PASSED.
- `test_persistencia_real_db_ok`: PASSED.
- `test_persistencia_real_hilo_inexistente`: PASSED.

Resultado:

`4 passed, 17 warnings in 0.57s`

**Comprobaciones manuales**

También se realizaron las siguientes validaciones:

- Conexión directa con PostgreSQL mediante psycopg, obteniendo `CONEXION OK`.
- Arranque de FastAPI con inicialización del esquema.
- Comprobación de `/health`, obteniendo `db_ok: true`.
- Ejecución de `/ask` real (RAG y API externa con Gemini) y recuperación de los mensajes con `/threads/{id}/messages`. La prueba contra la URL desplegada está en el §4.
- Recuperación de los mensajes mediante `/threads/{id}/messages`.
- Comprobación de que un hilo inexistente devuelve `[]`.
- Validación del flujo HITL y almacenamiento del turno después de su aprobación.
- Reinicio de Uvicorn y recuperación posterior del historial.
- Comprobación de que una aprobación pendiente antes del reinicio devuelve `HITL_NOT_PENDING` después de reiniciar.

Las pruebas de `/ask` se realizaron en modo demo, por lo que validan la integración de la API y la persistencia, no el funcionamiento de un flujo RAG real.

### 3.8. Conclusión del apartado

La solución implementada permite almacenar y recuperar de forma persistente las conversaciones del agente mediante PostgreSQL. La separación entre el historial persistente y el estado temporal del agente permite identificar claramente qué información sobrevive a un reinicio y qué información debe gestionarse de otra forma si se desea conservarla.

La principal limitación identificada es que el estado de una aprobación HITL pendiente se mantiene en memoria y no se recupera automáticamente después de reiniciar la aplicación.

## 4. Prueba de vida

**URL del servicio enviada al profesorado:** [https://capstoneproject-cqhc.onrender.com](https://capstoneproject-cqhc.onrender.com/)
(`/docs` y `/health` abren sin clave; la API key de demo se envió por el canal de entrega y no figura en este documento ni en el repositorio.)

**Objetivo:** comprobar que un turno cerrado, guardado en PostgreSQL, sobrevive a un redeploy del Web Service. Todo se hizo contra la URL pública (horarios de Madrid):
- **15:21** turno cerrado 
- **15:40** redeploy 
- **15:50** recuperación del historial.

**Antes del redeploy**, `GET /health` devolvía `status: ok`, `storage: postgres`, `db_ok: true`. Hicimos `POST /ask` con `auto_aprobar=true` y la pregunta "¿En el alquiler de unidades deportivas, con cuántas horas de antelación han de efectuarse las cancelaciones?" (200, `done: true`): el agente usó el RAG (`reglamento_instalaciones.pdf`, `DecretoAnulacionReservasConCoste.pdf`) y la API del
catálogo de centros deportivos de data.madrid.es. El hilo fue `entrega-1`; la respuesta quedó en `mensajes_antes.json`, y `GET /threads/entrega-1/messages` ya devolvía los 2 mensajes (`user` + `assistant`) en orden.

A las **15:40** hicimos el redeploy desde el panel de Render (Manual Deploy → Deploy latest commit): en los logs la instancia `[4kk5q]` se apagó a las 15:40:52 y el servicio volvió a estar live a las 15:40:53, sirviendo la `[2gbbd]`. Tras él, `GET /health` seguía en `status: ok`, `db_ok: true`.

A las **15:50**, `GET /threads/entrega-1/messages` devolvió 200 en 18 ms con los **mismos 2 mensajes, el mismo contenido y los mismos `created_at`** (14:21:09 UTC); quedó guardado como `mensajes_despues.json`. **Resultado:** el turno cerrado sigue siendo recuperable después del redeploy, porque el historial vive en PostgreSQL y no en la memoria del proceso.

**Lo que no sobrevive:** un HITL a medias. Hicimos `POST /ask` con `auto_aprobar=false` antes del redeploy y, después de él, `POST /approve`: la API respondió `400 HITL_NOT_PENDING`, porque el checkpoint del grafo vive en `MemorySaver`, en la RAM del proceso.

**Aislamiento entre hilos:** un `GET` con otro `thread_id` devuelve solo los mensajes de ese hilo.

---

## 5. Conclusiones de arquitectura y coste

**Piezas.** El sistema desplegado tiene tres piezas: el front Streamlit (en local, solo cliente HTTP), un único Web Service en Render con la API FastAPI, el agente del PB2 y el RAG, y un PostgreSQL managed en Render. La API va en un solo contenedor porque el agente y el RAG se ejecutan en el mismo proceso que `/ask`. Separarlos añadiría latencia de red y otro servicio que desplegar y pagar, sin que ese volumen de uso lo justifique. El único servicio externo es el LLM (Gemini).

**Límite real.** En el plan Free (0,1 CPU, 512 MB), Render apaga el servicio tras un periodo de inactividad. El 29/11 la instancia `[4cdtg]` se apagó a las 16:50:11; el siguiente `POST /ask` la despertó (arranque a las 16:54:00, agente listo a las 16:54:08, unos 8 s) y el turno tardó 24,6 s (`duration_ms=24607`: 4,8 s de recuperación y 6,2 s de generación en el RAG). La demo empieza con un `/ask` real, así que el primer turno tras un periodo de inactividad es el más lento: 43 seg. en total medidos desde el cliente (un turno ya en caliente tarda unos 25 s, `duration_ms=24607`). El front espera hasta 330 s (`llamar_api`, `timeout=330`), algo más que `ASK_TIMEOUT_SECONDS=300`, para que el usuario vea el 504 de la API y no un abandono del cliente.

**Escalado.** El primer paso es pasar el Web Service de Free a Starter (7 USD/mes), que elimina el cold start de la demo; si la RAM del RAG se queda corta, Standard (1 CPU, 2 GB; 25 USD/mes). No montamos varias réplicas ni colas: el plan Free no admite escalado y el checkpoint del grafo (`MemorySaver`) es por proceso, así que con varias réplicas un HITL a medias podría caer en una instancia que no lo conoce. Tampoco usamos Redis, Kubernetes ni un servicio RAG aparte: están fuera de alcance y no resuelven un problema que tengamos hoy.

**Factura de infraestructura (orden de magnitud).**
| Concepto | Hoy (Free) | Plan de pago recomendado | Coste/mes |
|---|---|---|---|
| Web Service | Free (0,1 CPU, 512 MB) | Starter (0,5 CPU, 512 MB) | 7 USD |
| PostgreSQL | Free (256 MB; caduca a los 30 días) | Basic-256mb | 6 USD |
| **Total** | | | **~13 USD** |

En la entrega usamos Free. El Postgres Free caduca a los 30 días, así que para un
servicio estable hay que pasar a un plan de pago.


**Coste de tokens.** Con el panel de uso de Google AI Studio (proyecto `hglebredo-online`, UTC+1), el viernes 27/11/2026 (jornada de pruebas y despliegue) se registró lo siguiente:

**Factura de tokens de un `/ask`.** Medido en el panel de uso de Google AI Studio con un turno real (`thread_id=tokens-1`, 29/11, 16:54), `gemini-3.6-flash` consumió 834 tokens de entrada y 595 de salida en una llamada. Con la tarifa publicada para la región Mundial hasta el 31/12/2026 (0,75 USD por millón de tokens de entrada y 3,75 USD de salida), un turno cuesta unos 0,003 USD. Desde el 1/1/2027 las tarifas se duplican (1,50 y 7,50 USD por millón), así que un turno pasa a unos 0,006 USD. Mil turnos al mes costarían entre 3 y 6 USD, frente a ~13 USD/mes de infraestructura (Web Service Starter y Postgres de pago): con poco tráfico domina el coste fijo, aunque el de tokens se duplica en 2027.


## 6. Conclusiones de CI/CD

No montamos un pipeline de CI/CD, lo que hay es un flujo Git con pull requests, una imagen Docker y el auto-deploy de Render. Respondemos las cuatro preguntas que plantea el enunciado sobre **nuestro** repo y nuestra URL.

### 6.1. Cómo desplegamos ahora

1. **Git.** Cada miembro trabaja en rama desde `develop` y propone una PR; se mergea revisada (p. ej. PR #12 PostgreSQL/persistencia/seguridad, PR #13 proxy headers y logs, PR #15 enmascaramiento de clave en el access log). Cuando `develop` está cerrado, se mergea a `main`.
2. **Imagen.** Un único `Dockerfile` (`python:3.12-slim`) empaqueta la API, el agente del PB2 y el corpus, y **construye el índice del RAG durante el `docker build`** (capa propia, ver §8·D7). Render construye esa imagen en cada push a `main` y redespliega (auto-deploy).
3. **Render.** El Web Service ejecuta la imagen (Render inyecta `PORT`) junto al PostgreSQL managed. En la prueba del §4 hicimos un redeploy manual desde el panel (mismo mecanismo, a mano): la instancia `[4kk5q]` se apagó, quedó sirviendo la `[2gbbd]`, y el historial sobrevivió.

### 6.2. Qué comprobaríamos antes de cada deploy

Dos comprobaciones que **no llaman al LLM** (no gastan cuota de Gemini):

1. **Las suites de prueba sin LLM** - `tests/test_security.py`, `tests/test_db.py` y `tests/test_persistencia.py` (24 passed). Validan seguridad (401/503, enmascaramiento de la clave, rate limit) y persistencia (esquema, guardado, recuperación, aislamiento de hilos). `test_persistencia.py` se ejecuta contra un Postgres real local (contenedor Docker); ninguna de las tres suites necesita Gemini.
2. **Un `docker build`** que termine y arranque: el contenedor resultante debe responder `GET /health` con `db_ok: true` apuntando `DATABASE_URL` a un Postgres. Como el índice del RAG se construye en el build, "la imagen compila" cubre ya "el índice construye".

Hoy eso es **manual** (un `pytest` y un `docker build` antes del push): no tenemos workflow de GitHub Actions. Lo que añadiríamos sería un workflow que ejecutara exactamente esas dos comprobaciones en cada PR y bloqueara el merge si fallan; queda como **extra**, no como requisito.

### 6.3. Dónde están los secretos y por qué no van al repo ni a los logs

| Secreto / variable | En local | En producción |
|---|---|---|
| `DATABASE_URL` | `.env` | Panel de Render (Web Service) |
| `API_KEY` | `.env` (también en el `.env` del front) | Panel de Render |
| `GEMINI_API_KEY` | `.env` | Panel de Render, y como **build secret** en la construcción de la imagen (Secret File `gemini_api_key`) |
| `CORS_ORIGINS`, `ASK_TIMEOUT_SECONDS`, `RATE_LIMIT_PER_MINUTE` | `.env` | Panel de Render |

- **Por qué no van al repo:** el repositorio solo contiene `.env.example` (sin valores) y el `.gitignore` excluye `.env`, `.venv/` y dumps de Postgres. Las claves reales viven únicamente en el archivo local y en el panel de Render.
- **Por qué no van a los logs:** la norma de logs es "método, ruta, `thread_id`, `duration_ms`, status; sin secretos" (§8·D3). Ya nos costó una vez en la práctica: la query `?api_key=` aparecía en el access log de uvicorn (Fallo 1, §7). Lo tapó un filtro del logger `uvicorn.access` que sustituye el valor por `api_key=***` (PR #15). En el build, la clave de Gemini entra como build secret de Render, de modo que no queda en las capas de la imagen, en su historial ni en los logs del build (§8·D7).

### 6.4. Qué es un rollback en nuestro caso

Volver al deploy anterior: en el panel de Render (servicio → deploys → *Rollback*) se selecciona la imagen previa y Render la vuelve a poner en servicio. Dos matices que marcan nuestra arquitectura:

- **Los datos no se tocan:** el historial vive en el PostgreSQL managed, no en el contenedor, así que un rollback no pierde conversaciones (§3).
- **Se pierde lo mismo que en un reinicio:** los HITL a medias (`MemorySaver` en RAM), la misma limitación del Fallo 2, §7; da igual si la causa es un redeploy o un rollback.
- **Criterio para usarlo:** solo lo usaríamos si la imagen nueva no arranca (`/health` sin `db_ok`) o si un `/ask` real regresa a un comportamiento roto; al no perderse datos, el riesgo de rollback es bajo.

### 6.5. Qué separa desarrollo de producción

El mismo código (`app.py`, el agente, el RAG, el `Dockerfile`); lo que cambia es el entorno:

| | Desarrollo (máquina local) | Producción (Render) |
|---|---|---|
| URL | `http://127.0.0.1:8000` | `https://capstoneproject-cqhc.onrender.com` |
| Postgres | contenedor local (o la URL de Render mientras desarrollamos) | PostgreSQL managed |
| Variables | `.env` local (gitignoreado) | panel de Render; Render además inyecta `PORT` y envía tras su proxy (headers de reenvío) |
| Front | `API_BASE_URL` en su `.env` apuntando a local o a la URL pública | la URL pública de Render |

Esa es la única frontera real entre ambos entornos: las variables. La misma imagen arranca en los dos, y el front pasa de "demo local" a "demo de producción" cambiando `API_BASE_URL`, sin tocar una línea de código.

---

## 7. Tres fallos conocidos y qué haríamos después

### Fallo 1. La `api_key` aparecía en el access log de uvicorn

- **Qué pasaba:** el enunciado pide la clave por query (`?api_key=...`) para poder probar en Swagger, y uvicorn escribe la URL completa en su access log. La clave quedaba visible en los logs. Lo detectamos en la revisión de la PR #13.
- **Qué hicimos:** la API acepta ahora la cabecera `X-API-Key`, que es la que usa el front, y mantiene la query solo para Swagger. Un filtro del logger `uvicorn.access` sustituye el valor por `api_key=***`. Comprobamos en el log real que la clave ya no aparece (PR #15).
- **Qué queda:** los logs del proxy de Render pueden seguir viendo la URL si alguien usa la query. Nuestro filtro solo controla los logs del proceso.
- **Qué haríamos después:** aceptar únicamente la cabecera en producción y dejar la query solo para pruebas en local, o rotar la clave de demo después de la presentación.

### Fallo 2. Un reinicio o un redeploy pierde un HITL a medias

- **Qué pasa:** el checkpoint del grafo vive en `MemorySaver`, es decir, en la RAM del proceso, igual que la pregunta pendiente de cada hilo. Si el servicio se reinicia, se redespliega o se duerme (free tier) entre `/ask` y `/approve`, el plan pendiente desaparece y `/approve` responde `400 HITL_NOT_PENDING`.
- **Qué comprobamos:** lo reprodujimos en local reiniciando uvicorn entre `/ask` y `/approve`. El historial ya guardado en PostgreSQL no se pierde.
- **Por qué lo aceptamos:** el enunciado deja fuera llevar el checkpoint de LangGraph a Postgres, y el historial de turnos cerrados es lo que debe persistir.
- **Qué haríamos después:** usar un checkpointer en PostgreSQL para que un HITL pendiente sobreviva al reinicio. Mientras tanto, el front debería avisar de que el plan caducó y pedir repetir la pregunta.

### Fallo 3. Un 504 puede dejar un turno sin guardar en el historial

- **Qué pasa:** el timeout (`ASK_TIMEOUT_SECONDS`) corta la espera de la respuesta HTTP, pero Python no puede matar el hilo del agente. Ese hilo sigue trabajando en segundo plano y gastando cuota de Gemini. El guardado en PostgreSQL se hace en la ruta, después de que el agente responda, así que ese turno no queda garantizado en el historial. Además, otra petición al mismo `thread_id` espera a que termine.
- **Qué comprobamos:** se ve en el código de `app.py` (`_con_timeout` y `_guardar_si_cerrado`) y está documentado en el contrato (v3.2).
- **Qué hace hoy el front:** no reintenta automáticamente (`llamar_api` hace una sola petición), así que un 504 no duplica el gasto de tokens. Si el usuario vuelve a enviar la pregunta a mano, sí se lanzaría un segundo turno.
- **Qué haríamos después:** guardar el turno dentro del propio hilo del agente, para que se persista aunque la petición ya haya devuelto 504. También mantener el timeout del front algo por encima del de la API, para que el usuario vea el 504 y no un abandono del cliente.

---

## 8. Decisiones técnicas

### D1. FastAPI como framework de la API
- **Decisión:** FastAPI + uvicorn para exponer el agente del PB2.
- **Por qué:** genera Swagger (`/docs`) solo a partir del contrato, valida con Pydantic (422 automático) y es el framework visto en los workouts.
- **Alternativas descartadas:** Flask (sin validación ni Swagger automáticos) y Django (demasiado pesado para una API pequeña).

### D2. PostgreSQL con SQLModel para el historial
- **Decisión:** historial en PostgreSQL con SQLModel (`src/models.py`, `src/db.py`). **Sin respaldo en SQLite:** sin `DATABASE_URL` la API no arranca.
- **Tablas:** `Conversation` (`id`, `thread_id` único) y `Message` (`conversation_id` → FK, `role`, `content`, `created_at`).
- **Por qué:** el historial tiene que sobrevivir a reinicios y redeploys; el disco de Render no es persistente.
- El RAG sigue usando Chroma (dentro de la imagen) para los embeddings: Postgres es solo para el historial.

### D3. Seguridad: API key, rate limit y timeout
| Capa | Dónde | Código |
|---|---|---|
| API key en cabecera `X-API-Key` o en query `?api_key=` (oculta en el access log) | `security.py` → `require_api_key` | 401 (ausente o incorrecta), 503 (servidor sin `API_KEY`) |
| Rate limit, ventana de 60 s; cliente = hash de la clave válida o, si no, IP (aceptado por el equipo) | `security.py` → `RateLimitMiddleware` | 429 con `Retry-After` |
| Timeout por turno | `app.py` (hilo con `ASK_TIMEOUT_SECONDS`) | 504 |

- CORS configurable con `CORS_ORIGINS`. Logs con método, ruta, `thread_id`, `duration_ms` y status, sin secretos.

### D4. Proveedor único: Google Gemini
- **Decisión:** solo Gemini, para generación, etiquetado y embeddings (`gemini-3.6-flash` y `gemini-embedding-2`).
- **Por qué:** Ollama no cabe en el free tier de Render y la demo va contra la URL pública.
- **Clave:** `GEMINI_API_KEY` en el panel; `config.py` la copia a `GOOGLE_API_KEY`, que es el nombre que lee el código del PB2.

### D5. HITL con `auto_aprobar` como interruptor
- `true` → la API aprueba sola el plan (cómodo en Swagger). `false` → devuelve `pendiente_hitl=true` y el `plan`; el front decide con `/approve`.
- **Regla de guardado:** el turno se guarda cuando ya no espera decisión humana y hay respuesta (aprobado, rechazado o sin plan). Limitación: si la petición acaba en 504, no está garantizado que el turno se guarde (ver §7).

### D6. La API adapta; el agente decide
- `app.py` no reescribe el grafo: llama al `AgentService` del PB2 (`procesar_turno`, `resolver_plan`, `consultar_estado`). El RAG y la API del Ayuntamiento siguen siendo **tools** del agente.
- Una sola instancia del agente por proceso (`lifespan`): si se creara por petición, `/approve` no encontraría el plan.

### D7. Docker y Render
- **Imagen única** (`python:3.12-slim`) con la API, el agente, el corpus y el **índice del RAG construido en el `docker build`**.
- La clave de Gemini llega al build como **build secret** (Secret File `gemini_api_key` en Render): no queda en la imagen, ni en su historial, ni en los logs.
- `CMD` con `${PORT:-8000}` (Render inyecta `PORT`) y `--proxy-headers --forwarded-allow-ips='*'` para obtener la IP real del usuario tras el proxy de Render. **Hecho** (PR #13).
- El índice se construye en una capa propia, antes de copiar el resto del código: cambiar `app.py` no obliga a re-indexar.

### D8. Contrato HTTP con Pydantic (`schemas.py`)

- `AskIn`, `AskOut`, `ApproveIn`, `MessageOut` y `HealthOut`, definidos **antes** del código en `docs/contrato_api.md` y actualizados con la implementación (v3.1).

