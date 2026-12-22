"""Extracción de texto plano de los formatos de apuntes que hay en FARMACIA3
(pdf, docx, pptx, txt/md/html). Independiente de CENTRAL_ESTUDIO/scripts/actualizar_indice.py
a propósito -- ese script no está pensado para importarse como librería.

extraer_paginas() es la función principal: devuelve una lista de
(numero_de_pagina_o_None, texto) para poder citar "pág. N" / "diapositiva N"
en el chat. Para formatos sin concepto de página (docx, txt, html) el número
siempre es None y se devuelve un único elemento con todo el texto.
"""
import re
from pathlib import Path

from pipeline.utils import get_logger

log = get_logger("rag.extract")

try:
    from pypdf import PdfReader
except ImportError:
    PdfReader = None

try:
    import docx as docx_lib
except ImportError:
    docx_lib = None

try:
    from pptx import Presentation
except ImportError:
    Presentation = None

try:
    from pdf2image import convert_from_path
    import pytesseract
except ImportError:
    convert_from_path = None
    pytesseract = None

# Por debajo de esto, una página de PDF se considera "sin texto" (probablemente
# escaneada) y se intenta OCR si hay herramientas disponibles.
UMBRAL_PAGINA_VACIA = 30

_AVISO_OCR_YA_DADO = False


def _ocr_pagina_pdf(path: Path, num_pagina_1indexed: int) -> str:
    """OCR de una sola página de un PDF (renderiza a imagen y lee con
    Tesseract en español). Si faltan poppler/tesseract, avisa UNA vez por
    ejecución y sigue sin OCR en vez de romper el indexado entero."""
    global _AVISO_OCR_YA_DADO
    if convert_from_path is None or pytesseract is None:
        return ""
    try:
        imagenes = convert_from_path(
            str(path), dpi=200, first_page=num_pagina_1indexed, last_page=num_pagina_1indexed,
        )
        if not imagenes:
            return ""
        return pytesseract.image_to_string(imagenes[0], lang="spa") or ""
    except Exception as e:
        if not _AVISO_OCR_YA_DADO:
            log.warning(
                "OCR no disponible (¿falta 'sudo apt install tesseract-ocr tesseract-ocr-spa poppler-utils'?): %s", e
            )
            _AVISO_OCR_YA_DADO = True
        return ""


def extraer_pdf_paginas(path: Path, max_paginas: int = 200) -> list[tuple[int, str]]:
    if PdfReader is None:
        return []
    try:
        reader = PdfReader(str(path))
    except Exception as e:
        log.warning("No se pudo abrir PDF %s: %s", path.name, e)
        return []
    total_paginas = len(reader.pages)
    if max_paginas and total_paginas > max_paginas:
        log.warning(
            "PDF %s tiene %d páginas; se truncará a las primeras %d (ajusta rag.max_paginas_pdf si hace falta).",
            path.name, total_paginas, max_paginas,
        )
    paginas = []
    for i, pagina in enumerate(reader.pages):
        if max_paginas and i >= max_paginas:
            break
        try:
            texto = pagina.extract_text() or ""
        except Exception:
            texto = ""
        if len(texto.strip()) < UMBRAL_PAGINA_VACIA:
            texto_ocr = _ocr_pagina_pdf(path, i + 1)
            if len(texto_ocr.strip()) > len(texto.strip()):
                texto = texto_ocr
        if texto.strip():
            paginas.append((i + 1, texto))
    return paginas


def extraer_pdf(path: Path, max_paginas: int = 200) -> str:
    """Compatibilidad: todo el texto del PDF en una sola cadena, sin
    números de página (usado donde no hace falta esa granularidad)."""
    return "\n".join(t for _, t in extraer_pdf_paginas(path, max_paginas))


def extraer_pptx_diapositivas(path: Path) -> list[tuple[int, str]]:
    if Presentation is None:
        return []
    try:
        prs = Presentation(str(path))
    except Exception:
        return []
    diapositivas = []
    for i, slide in enumerate(prs.slides):
        trozos = []
        for shape in slide.shapes:
            if shape.has_text_frame:
                texto_shape = "\n".join(p.text for p in shape.text_frame.paragraphs)
                if texto_shape.strip():
                    trozos.append(texto_shape)
            elif shape.has_table:
                for fila in shape.table.rows:
                    trozos.append(" | ".join(c.text for c in fila.cells))
        # Notas del orador: suelen tener contexto útil que no está en la
        # diapositiva visible (ej. explicación del profesor).
        if slide.has_notes_slide and slide.notes_slide.notes_text_frame:
            notas = slide.notes_slide.notes_text_frame.text
            if notas.strip():
                trozos.append("[Notas] " + notas)
        texto = "\n".join(trozos)
        if texto.strip():
            diapositivas.append((i + 1, texto))
    return diapositivas


def extraer_docx(path: Path) -> str:
    """Extrae párrafos y tablas de un documento DOCX (MEJ-13)."""
    if docx_lib is None:
        return ""
    try:
        d = docx_lib.Document(str(path))
    except Exception as e:
        log.warning("No se pudo abrir DOCX %s: %s", path.name, e)
        return ""
    bloques = [p.text for p in d.paragraphs if p.text and p.text.strip()]
    for tabla in d.tables:
        for fila in tabla.rows:
            celdas = [c.text.strip().replace("\n", " ") for c in fila.cells]
            if any(celdas):
                bloques.append(" | ".join(celdas))
    return "\n".join(bloques)


def _quitar_html(html: str) -> str:
    html = re.sub(r"<script[^>]*>.*?</script>", " ", html, flags=re.S | re.I)
    html = re.sub(r"<style[^>]*>.*?</style>", " ", html, flags=re.S | re.I)
    html = re.sub(r"<[^>]+>", " ", html)
    return re.sub(r"\s+", " ", html)


def extraer_texto_plano(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        try:
            return path.read_text(encoding="latin-1")
        except Exception:
            return ""
    except Exception:
        return ""


def extraer_paginas(path: Path, max_paginas_pdf: int = 200) -> list[tuple[int | None, str]]:
    """Devuelve [(numero_pagina_o_None, texto), ...] según el formato:
    - .pdf: una entrada por página (con OCR de respaldo en páginas vacías).
    - .pptx: una entrada por diapositiva.
    - .docx/.html/.txt/.md: una única entrada con número None (no hay
      concepto de "página" fiable en esos formatos)."""
    ext = path.suffix.lower()
    if ext == ".pdf":
        return extraer_pdf_paginas(path, max_paginas=max_paginas_pdf)
    if ext == ".pptx":
        return extraer_pptx_diapositivas(path)
    if ext == ".docx":
        texto = extraer_docx(path)
        return [(None, texto)] if texto.strip() else []
    if ext == ".html":
        texto = _quitar_html(extraer_texto_plano(path))
        return [(None, texto)] if texto.strip() else []
    if ext in (".txt", ".md"):
        texto = extraer_texto_plano(path)
        return [(None, texto)] if texto.strip() else []
    return []


def extraer(path: Path) -> str:
    """Compatibilidad: todo el texto de un archivo en una sola cadena, sin
    números de página. Preferir extraer_paginas() para indexado nuevo."""
    return "\n".join(t for _, t in extraer_paginas(path))
