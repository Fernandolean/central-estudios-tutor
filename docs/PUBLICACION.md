# Publicación limpia, inventario de dependencias y licencias (MEJ-39)

## 1. Licencia del código y separación frente a modelos externos

- **Código fuente de este repositorio:** licencia [MIT](../LICENSE) (`© 2026 Fernando Leandro Baladrón`).
- **Modelos de IA (no distribuidos en este repositorio):** se descargan por separado mediante Ollama o Hugging Face y conservan sus propias licencias:
  - `qwen3.5:9b` / `qwen3.6:35b-a3b` (Alibaba Qwen): Apache-2.0 / licencia del modelo según ficha oficial.
  - `bge-m3` (BAAI): MIT.
  - `MedGemma 2` y `EmbeddingGemma for Biomedicine` (evaluados, no distribuidos): **Google HAI-DEF Terms of Use** (no son MIT ni para uso clínico directo).
  - `Chatterbox Multilingual` (Resemble AI, proyecto externo `LocalPodcast`): revisar licencia propia antes de uso comercial.
- **Datos de demostración (`rag/demo_tfm.py`):** 100 % sintéticos y ficticios, creados por el autor específicamente para pruebas reproducibles sin publicar apuntes ni derechos de terceros.

## 2. Inventario de dependencias Python (`pyproject.toml`)

| Grupo | Paquetes | Uso |
|---|---|---|
| Base (tutor) | `flask`, `requests`, `numpy`, `PyYAML`, `pypdf`, `python-docx`, `python-pptx`, `mcp` | Web/API, RAG vectorial + BM25, extracción documental, agente y servidor MCP. |
| `[analisis]` | `pandas`, `matplotlib` | Tablas y gráficos reproducibles de evaluación (`rag/analisis_tfm.py`, `docs/graficos.py`). |
| `[ocr]` *(opcional)* | `pdf2image`, `pytesseract` | Respaldo OCR en páginas PDF escaneadas (requiere `tesseract-ocr-spa` y `poppler-utils`). |
| `[dev]` | `pytest` | Suite automática sin Ollama. |

## 3. Lista de verificación previa a cada release

- [ ] **Sin secretos ni datos privados:** `.env`, `datos/`, `logs/` y `_sincronizar.py` excluidos en `.gitignore`; sin claves ni apuntes reales en el árbol versionado.
- [ ] **Finales de línea coherentes:** todos los archivos de texto en `LF` según `.gitattributes`.
- [ ] **Instalación limpia verificada:** `pip install -e ".[dev,analisis]"` + `python -m pytest -v` en verde.
- [ ] **Demo aislada verificada:** `tutor-demo --salida /tmp/demo` genera corpus, banco, `salida_demo/progreso.json` y `config_demo.yaml` sin referencias a rutas reales.
- [ ] **Respaldo y restauración verificados:** `tutor-respaldo exportar` y `tutor-respaldo restaurar` validan SHA-256 sin incluir secretos.
- [ ] **Capturas y enlaces del README:** todas las imágenes y enlaces locales comprobados y clasificados en [ALCANCE.md](ALCANCE.md).
