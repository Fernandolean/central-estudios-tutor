# Central de Estudios: tutor con agentes y RAG local

Tutor de estudio para un grado con mucho material (Farmacia). Un agente con *tool calling* (Ollama) decide qué herramienta usar con los apuntes del estudiante:

| Herramienta | Qué hace |
|---|---|
| `buscar_apuntes` | Recupera fragmentos de los apuntes (RAG) y responde citando documento y página; si no está en el material, lo dice. |
| `generar_test` | Crea preguntas tipo examen a partir de los fragmentos, cada una con su fuente. |
| `listar_documentos` | Lista el material indexado por asignatura. |
| `mis_fallos` | Lista las preguntas falladas en los exámenes de repaso que aún no domina (repaso espaciado). |

Todo se ejecuta en local con modelos abiertos. Los apuntes reales no se publican: el repositorio incluye un **corpus sintético** (documentos y fármacos ficticios) para reproducir la demo y la evaluación.

> README provisional: la arquitectura, los resultados de la evaluación y el vídeo de demostración se añadirán antes de la entrega.

## Requisitos

- Python 3.12 (Linux o WSL; `pipeline/utils.py` usa `fcntl`).
- [Ollama](https://ollama.com) con `bge-m3` (embeddings) y `qwen3.5:9b` (chat): `ollama pull bge-m3 && ollama pull qwen3.5:9b`.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Demo con el corpus sintético

```bash
python -m rag.demo_tfm --salida datos/demo                                # 6 PDF ficticios + banco de 40 preguntas
python -m rag.indexar --config datos/demo/config_demo.yaml --reset         # índice vectorial (segundos)
python -m rag.agente --config datos/demo/config_demo.yaml "¿En qué medio se cultiva Bacillus ferrandensis?"
# -> "agar Montalbo a 31 °C", fuente Guia_Demo_Microbiologia.pdf, pág. 1

python -m rag.app --config datos/demo/config_demo.yaml                     # chat web en http://127.0.0.1:5011
```

Evaluación (recuperación, corrección, abstención e inyección de instrucciones):

```bash
python -m rag.evaluar_tfm --config datos/demo/config_demo.yaml --dataset datos/demo/banco_demo.json --modo rag --salida datos/demo/resultados/rag.json
python -m rag.evaluar_agente --config datos/demo/config_demo.yaml --banco datos/demo/banco_demo.json --salida datos/demo/resultados/agente.json
```

## Pruebas

```bash
python -m pytest -q        # sin Ollama: el modelo y los embeddings se simulan
```

## Estructura

- `rag/`: extracción, fragmentación, índice vectorial (NumPy), chat web (Flask), agente y evaluación.
- `visor/`: repaso espaciado y banco de preguntas que usa `mis_fallos`.
- `pipeline/`: cliente de Ollama, configuración y utilidades.
- `integraciones/openwebui/`: las mismas herramientas como *tool* de Open WebUI. Llama a `POST /api/herramienta` del chat.

## Servicios externos (opcionales)

Si existe un `.env` con clave de Azure OpenAI, el chat ofrece `gpt-4.1-mini` como opción. Sin él, todo funciona en local.
