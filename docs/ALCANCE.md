# Alcance y matriz de capacidades — Central de Estudios (tutor local)

Este documento define qué se entrega e instala directamente desde este repositorio, qué depende de módulos externos del autor y cómo se comprueba cada capacidad.

## 1. Perfiles de uso

| Perfil | Qué incluye | Qué requiere | Estado en este repositorio |
|---|---|---|---|
| **Tutor local (base instalable)** | Indexado incremental, chat RAG con streaming, tutor con agente (8 herramientas), servidor MCP, adaptador Open WebUI, demo sintética, evaluación reproducible y suite de pruebas. | Python 3.12 (Linux/WSL), Ollama (`bge-m3` + `qwen3.5:9b`). | **Completo e instalable desde este repo.** |
| **Tutor con nube opcional** | Lo anterior + opción explícita de elegir `gpt-4.1-mini` (Azure OpenAI) en el chat RAG y generación de repaso. Local sigue siendo el valor predeterminado. | Archivo `.env` con credenciales de Azure (ver `.env.example`). | **Completo e instalable (opt-in explícito).** |
| **Central integrada (entorno del autor)** | Portal web estático de la Central, generador de infografías (`CENTRAL_ESTUDIO`), generador de pódcast a dos voces (`LocalPodcast`) y pipeline completo de vídeo/transcripción. | Repositorios externos configurados en `config.yaml` (`trabajos.infografia`, `trabajos.podcast`). | **Integrado por contrato** (`rag/trabajos.py`); los generadores viven fuera de este repo. |

## 2. Matriz de capacidades

| Capacidad | Código en este repo | Interfaz | Datos necesarios | Dependencia externa | Perfil | Prueba / verificación |
|---|---|---|---|---|---|---|
| Indexado incremental + detección de borrados y compatibilidad | `rag/indexar.py`, `rag/extract.py`, `rag/chunk.py`, `rag/store.py` | CLI (`python -m rag.indexar`) | Carpeta de apuntes (`PDF`, `DOCX`, `PPTX`, `TXT`, `MD`, `HTML`) | Ollama (`bge-m3`); opcional OCR (`tesseract` + `poppler`) | Base | `tests/test_app_y_rag.py`, `tests/test_p0_resiliencia.py` |
| Chat RAG con citas y streaming NDJSON | `rag/app.py`, `rag/templates/chat.html.j2` | Web Flask (`/`), `POST /api/chat`, `POST /api/chat_stream` | Índice vectorial | Ollama (`qwen3.5:9b` u otro permitido) | Base | `tests/test_app_y_rag.py`, `tests/test_p0_resiliencia.py` |
| Tutor con agente (*tool calling* y presupuesto global) | `rag/agente.py`, `rag/app.py`, `rag/recomendaciones.py` | Web («Modo tutor»), CLI (`tutor-preguntar`), `POST /api/agente`, `GET /api/recomendaciones` | Índice vectorial + opcional `progreso.json` / `repaso.json` | Ollama (`qwen3.5:9b`) | Base | `tests/test_agente.py`, `tests/test_p0_resiliencia.py`, `tests/test_hito3_y_respaldo.py` |
| Recuperación comparable (vectorial, BM25 léxica, híbrida RRF y diversidad) | `rag/recuperacion.py`, `rag/evaluar_tfm.py` | Config (`rag.modo_busqueda`) y CLI (`--modo-busqueda`) | Índice vectorial | Ollama (excepto modo léxico puro) | Base | `tests/test_hito3_y_respaldo.py` |
| Copia y restauración verificable de progreso (SHA-256, sin secretos) | `rag/respaldo.py` | CLI (`tutor-respaldo exportar\|restaurar`) | `rutas.salida` + `config.yaml` | Ninguna | Base | `tests/test_hito3_y_respaldo.py` |
| Generación y corrección interactiva de tests conectados a `mis_fallos` | `rag/agente.py`, `rag/tests_tutor.py`, `visor/repaso.py`, `visor/examen.py` | Modo tutor (`POST /api/test/corregir`), MCP, Open WebUI | Índice vectorial + `rutas.salida` | Ollama | Base | `tests/test_agente.py`, `tests/test_hito2_recorrido.py` |
| Fuentes verificables con extracto y apertura de documento | `rag/store.py`, `rag/app.py`, `rag/templates/chat.html.j2` | Web (`GET /api/fuente/<id>`, `GET /api/documento/<id>`) | Índice vectorial + biblioteca configurada | Ninguna | Base | `tests/test_hito2_recorrido.py` |
| Memoria conversacional y filtros coherentes (chat y tutor) | `rag/agente.py`, `rag/app.py`, `rag/templates/chat.html.j2` | Web (`/api/chat_stream`, `/api/agente`) | Índice vectorial | Ollama | Base | `tests/test_hito2_recorrido.py` |
| Consulta de fallos (Leitner) y progreso por asignatura | `rag/agente.py`, `visor/examen.py`, `visor/datos.py`, `visor/filtros.py` | Modo tutor, MCP, Open WebUI | `rutas.salida` (`meta.json`, `repaso.json`, `progreso.json`) | Ninguna | Base | `tests/test_agente.py`, `tests/test_examen.py`, `tests/test_datos.py` |
| Servidor MCP (9 herramientas sobre stdio, logs a stderr) | `rag/mcp_server.py`, `rag/herramientas.py` | CLI stdio (`tutor-mcp`) | Índice vectorial | Cliente MCP + Ollama | Base | `tests/test_mcp_server.py`, `tests/test_hito2_recorrido.py` |
| Adaptador Open WebUI | `integraciones/openwebui/tool_apuntes.py` | Open WebUI → `POST /api/herramienta` | Backend `rag.app` en marcha | Open WebUI + Ollama | Base | `tests/test_app_y_rag.py` (`/api/herramienta`) |
| Diagnóstico, salud y preparación | `rag/diagnose.py`, `rag/app.py` | CLI (`python -m rag.diagnose [--json]`), `GET /api/health`, `GET /api/ready` | `config.yaml` + índice | Ollama (detectado en vivo) | Base | `tests/test_p0_resiliencia.py` |
| Corpus sintético aislado con clases, repaso y progreso inicial | `rag/demo_tfm.py`, `rag/evaluar_tfm.py`, `rag/evaluar_agente.py`, `rag/analisis_tfm.py` | CLI (`tutor-demo`) | Ninguno (6 PDF + banco 40 casos + `salida_demo/`) | Ollama para ejecutar evaluación real | Base | `tests/test_rag_tfm.py`, `tests/test_hito2_recorrido.py`, CI |
| Lanzamiento y seguimiento de trabajos largos | `rag/trabajos.py`, `rag/agente.py` | Modo tutor, MCP, Open WebUI | `trabajos.*` en `config.yaml` | `flock` (Linux/WSL) + generadores externos | Integrado (contrato en Base) | `tests/test_agente.py` |
| Portal completo de Central de Estudios | *(repo externo `central-estudios`)* | Web estática | Catálogo y progreso del estudiante | Repo externo | Entorno del autor | Capturas informativas en README |
| Generación de infografías y pódcast a dos voces | *(repos externos: Central + `LocalPodcast`)* | Lanzados vía `rag/trabajos.py` | Apuntes / catálogo | `LocalPodcast` (Chatterbox) + scripts de Central | Entorno del autor | Contrato probado; ejecución real externa |
| Transcripción y procesado de vídeos de clase | *(repo externo `video-pipeline`)* | CLI / watcher / visor | Vídeos de clase | `faster-whisper`, FFmpeg, Ollama | Entorno del autor | Capturas informativas en README |

## 3. Correspondencia de las capturas del README

| Sección del README | Pertenece a | Reproducible desde este repo |
|---|---|---|
| **El tutor (este repositorio)** (`tutor_pregunta`, `tutor_test`, `tutor_progreso`) | **Entrega instalable** | Sí (con corpus sintético de demo o apuntes propios) |
| **La Central de Estudios** (`portada`, `que_estudio_ahora`, `asignatura`, `estadisticas`) | **Entorno personal / repo externo** | No incluido en este repo; se muestra como contexto |
| **Pódcast e infografías** (`podcasts*`, `infografias*`) | **Módulos externos opcionales** | Contrato de lanzamiento incluido (`rag/trabajos.py`); generadores externos |
| **Exámenes y repaso** (`simulador`, `examen_repaso`) | **Lógica de repaso incluida (`visor/examen.py`); UI del visor externa** | Lógica y consulta desde el tutor sí; interfaz completa del visor externa |
| **Clases grabadas** (`clases`, `calendario`, `resumen_*`, `estado_procesado`) | **Entorno personal (`video-pipeline`)** | No incluido en este repo; se muestra como contexto |

## 4. Qué está medido frente a objetivos pendientes

- **Medido y verificado en CI (sin Ollama):** suite de pruebas unitarias, contratos de API, persistencia atómica del índice, seguridad y generación del corpus sintético.
- **Medido con Ollama local (datos publicados en README):** corpus sintético (40 + 18 casos), banco real (18 + 18 casos) y comparativa de MedGemma 2 E4B / EmbeddingGemma for Biomedicine (20/12/2026). Limitaciones: bancos pequeños y revisión hecha por asistente de IA pendiente de confirmación humana.
- **Objetivos posteriores (Hitos 3–5 del plan):** banco ampliado con revisión humana y métricas publicadas, mejora comparada de recuperación (híbrida/reranking), recomendaciones explicables de estudio y publicación opcional de la interfaz completa de la Central.
