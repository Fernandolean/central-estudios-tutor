"""Acceso a los datos que ha ido dejando el pipeline en la carpeta de salida.
Sin dependencias de Flask — así se puede probar sin levantar el servidor."""
import calendar
import json
import logging
import threading
from datetime import date
from pathlib import Path

from pipeline.utils import escribir_json
from pipeline.validacion import normalizar_apuntes

log = logging.getLogger("visor.datos")


def _leer_json(ruta: Path) -> dict | None:
    """None si no existe, está dañado o no es un objeto JSON: una sola clase
    con un archivo roto no debe tumbar la portada del visor para todas."""
    try:
        with open(ruta, "r", encoding="utf-8") as f:
            datos = json.load(f)
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as e:
        log.warning("No se puede leer %s (%s): se ignora.", ruta, e)
        return None
    return datos if isinstance(datos, dict) else None


# Catálogo propio del usuario (descripción, asignatura, orden, importancia,
# fecha de subida) -- vive en un fichero APARTE de meta.json a propósito:
# meta.json lo regenera el pipeline cada vez que se reprocesa la clase, así
# que cualquier dato editado a mano ahí se perdería. extra.json nunca lo
# toca el pipeline, solo esta capa.
EXTRA_DEFECTO = {
    "titulo": "",
    "descripcion": "",
    "asignatura": "",
    "categoria": "",      # teoria | practicas | seminario (ver CATEGORIAS en app.py)
    "parcial": "",        # "1" | "2" | "" -- a qué parcial entra la clase
    "orden": None,
    "importancia": "media",
    "fecha_subida": "",
    "miniatura": "",      # captura elegida como portada ("" = la primera)
    "sadeca": False,      # vídeo de la academia SADECA, no de una clase de la facultad
    "visto": False,       # el usuario ya vio la clase (botón ✓ del listado y de la clase)
    "visto_en": "",       # fecha AAAA-MM-DD en que la marcó como vista
}


def _meta_valido(carpeta: Path) -> dict | None:
    """meta.json con lo mínimo que usa el visor (base_name), o None."""
    meta = _leer_json(carpeta / "meta.json")
    if not meta or not isinstance(meta.get("base_name"), str):
        return None
    meta.setdefault("titulo", meta["base_name"])
    return meta


def _leer_extra(carpeta: Path) -> dict:
    datos = _leer_json(carpeta / "extra.json") or {}
    # Clase sin catalogar: la asignatura que dedujo el pipeline de la subcarpeta
    # de entrada (meta.json), la misma con la que la enrutó a FARMACIA3. Solo si
    # el catálogo no dice nada: un "" puesto a mano en el visor manda.
    if "asignatura" not in datos:
        datos["asignatura"] = str((_leer_json(carpeta / "meta.json") or {}).get("asignatura") or "")
    return {**EXTRA_DEFECTO, **datos}


def guardar_extra(carpeta: Path, datos: dict) -> None:
    actual = _leer_extra(carpeta)
    actual.update({k: v for k, v in datos.items() if k in EXTRA_DEFECTO})
    escribir_json(carpeta / "extra.json", actual)


def _keywords(carpeta: Path, base_name: str, tope: int = 8) -> list[str]:
    """Palabras clave de la clase: no se generan aparte, se reaprovechan los
    "terminos_clave" que el LLM ya saca por tema al generar apuntes.json (ver
    pipeline/llm_highlights.py) -- uno o dos términos técnicos por tema,
    pensados originalmente para la tabla de definiciones de cada tema, pero
    igual de válidos como resumen visual de "de qué va esta clase" en una
    tarjeta. Se deduplican (sin distinguir mayúsculas) conservando el orden
    de aparición, y se recorta a `tope` para que quepan en una tarjeta."""
    apuntes = _leer_json(carpeta / f"{base_name}.apuntes.json") or {}
    vistos = set()
    keywords = []
    # Tolerante a tipos inesperados (null, strings sueltos) en apuntes viejos
    for tema in apuntes.get("temas") or []:
        if not isinstance(tema, dict):
            continue
        for termino in tema.get("terminos_clave") or []:
            if not isinstance(termino, dict):
                continue
            texto = str(termino.get("termino") or "").strip()
            clave = texto.lower()
            if not texto or clave in vistos:
                continue
            vistos.add(clave)
            keywords.append(texto)
            if len(keywords) >= tope:
                return keywords
    return keywords


def _primera_captura(carpeta_clase: Path, base_name: str, elegida: str = "") -> str | None:
    """La captura de portada: la elegida en el visor si sigue existiendo (una
    regeneración --desde llm rehace las capturas y puede borrarla), si no la
    primera."""
    carpeta_capturas = carpeta_clase / f"{base_name}_capturas"
    if not carpeta_capturas.is_dir():
        return None
    imagenes = sorted(p.name for p in carpeta_capturas.glob("*.jpg"))
    if elegida in imagenes:
        return elegida
    return imagenes[0] if imagenes else None


# --- Anotaciones del usuario: notas con minuto y subrayados --------------------
# En anotaciones.json, aparte de todo lo que genera el pipeline (que nunca lo
# toca, como extra.json). Un candado de hilo porque Flask atiende peticiones en
# paralelo y cada cambio es leer-modificar-escribir.
_ANOTACIONES_LOCK = threading.Lock()


def leer_anotaciones(carpeta: Path) -> dict:
    datos = _leer_json(carpeta / "anotaciones.json") or {}
    return {clave: [x for x in (datos.get(clave) or []) if isinstance(x, dict)]
            for clave in ("notas", "subrayados")}


def modificar_anotaciones(carpeta: Path, cambio):
    """Aplica cambio(anotaciones) -> resultado de forma atómica y lo guarda."""
    with _ANOTACIONES_LOCK:
        anotaciones = leer_anotaciones(carpeta)
        resultado = cambio(anotaciones)
        escribir_json(carpeta / "anotaciones.json", anotaciones)
        return resultado


def _leer_transcripcion(carpeta: Path, base_name: str) -> list[dict]:
    """Segmentos de Whisper para mostrar (y subrayar) en la ficha de la clase."""
    try:
        with open(carpeta / f"{base_name}.transcript.json", encoding="utf-8") as f:
            segmentos = json.load(f)
    except (OSError, ValueError):
        return []
    resultado = []
    for i, s in enumerate(segmentos if isinstance(segmentos, list) else []):
        if not isinstance(s, dict):
            continue
        inicio = float(s.get("start") or 0)
        h, resto = divmod(int(inicio), 3600)
        m, seg = divmod(resto, 60)
        resultado.append({"id": int(s.get("id", i)), "start": inicio, "text": str(s.get("text") or ""),
                          "ts": f"{h}:{m:02d}:{seg:02d}" if h else f"{m:02d}:{seg:02d}"})
    return resultado


def _capturas_por_timestamp(capturas: list[str]) -> dict[str, str]:
    """Empareja cada captura con su highlight por timestamp (no por posición),
    para que un highlight sin captura (screenshots.py lo salta si ffmpeg falla)
    no desalinee las siguientes. Los ficheros los nombra screenshots.py como
    "{i:02d}_{HH-MM-SS}_{slug}.jpg"."""
    resultado = {}
    for nombre in capturas:
        partes = nombre.split("_", 2)
        if len(partes) < 2:
            continue
        ts = partes[1].replace("-", ":")
        resultado[ts] = nombre
    return resultado


def listar_clases(salida_dir: Path) -> list[dict]:
    """Una entrada por cada subcarpeta de salida/ que tenga meta.json."""
    salida_dir = Path(salida_dir)
    if not salida_dir.is_dir():
        return []

    clases = []
    for carpeta in sorted(salida_dir.iterdir()):
        if not carpeta.is_dir():
            continue
        meta = _meta_valido(carpeta)
        if not meta:
            continue
        meta["slug"] = carpeta.name
        meta["extra"] = _leer_extra(carpeta)
        meta["miniatura"] = _primera_captura(carpeta, meta["base_name"], meta["extra"]["miniatura"])
        meta["keywords"] = _keywords(carpeta, meta["base_name"])
        anotaciones = leer_anotaciones(carpeta)
        meta["n_notas"] = len(anotaciones["notas"])
        meta["n_subrayados"] = len(anotaciones["subrayados"])
        meta["titulo_original"] = meta["titulo"]
        if meta["extra"]["titulo"]:
            meta["titulo"] = meta["extra"]["titulo"]
        clases.append(meta)

    # Orden por defecto: más reciente primero. Si el usuario ha puesto un
    # "orden" manual en alguna clase, esas se anteponen (ascendente) y el
    # resto mantiene el orden por fecha -- sort() es estable, así que
    # encadenar los dos sort() no descoloca las que no tienen orden.
    clases.sort(key=lambda c: (c.get("fecha", ""), c["slug"]), reverse=True)
    clases.sort(key=lambda c: (c["extra"]["orden"] is None, c["extra"]["orden"] or 0))
    return clases


def _fecha(texto) -> date | None:
    try:
        return date.fromisoformat(str(texto or "")[:10])
    except ValueError:
        return None


def fecha_clase(clase: dict) -> tuple[date | None, bool]:
    """(fecha, estimada). Manda la fecha de subida puesta a mano en el visor
    (la grabación puede hacerse otro día); si falta, la de grabación o la de
    proceso, marcadas como estimadas."""
    subida = _fecha(clase["extra"].get("fecha_subida"))
    if subida:
        return subida, False
    return _fecha(clase.get("fecha_grabacion")) or _fecha(clase.get("fecha")), True


def calendario_mes(clases: list[dict], anio: int, mes: int, horario: dict[int, list[str]],
                   hoy: date, inicio_curso: date) -> list[list[dict]]:
    """Semanas (lunes a domingo) del mes con las clases de la facultad de cada
    día (los vídeos de SADECA no salen). Los días lectivos ya pasados, desde
    inicio_curso, llevan en "sin_video" las asignaturas del horario que no
    tienen vídeo ese día."""
    por_dia: dict[date, list[dict]] = {}
    for c in clases:
        dia, estimada = fecha_clase(c)
        if dia and not c["extra"]["sadeca"]:
            por_dia.setdefault(dia, []).append({**c, "fecha_estimada": estimada})

    semanas = []
    for semana in calendar.Calendar(firstweekday=0).monthdatescalendar(anio, mes):
        dias = []
        for dia in semana:
            del_dia = sorted(por_dia.get(dia, []), key=lambda c: (c["extra"]["asignatura"], c["slug"]))
            con_video = {c["extra"]["asignatura"] for c in del_dia}
            lectivo = dia.month == mes and inicio_curso <= dia <= hoy
            dias.append({
                "fecha": dia, "en_mes": dia.month == mes, "es_hoy": dia == hoy, "clases": del_dia,
                "sin_video": [a for a in horario.get(dia.weekday(), []) if a not in con_video] if lectivo else [],
            })
        semanas.append(dias)
    return semanas


def cargar_clase(salida_dir: Path, slug: str) -> dict | None:
    """Todo lo necesario para pintar la página de detalle de una clase, o None si
    no existe / le falta el meta.json."""
    carpeta = Path(salida_dir) / slug
    meta = _meta_valido(carpeta)
    if not meta:
        return None

    extra = _leer_extra(carpeta)
    meta["titulo_original"] = meta["titulo"]
    if extra["titulo"]:
        meta["titulo"] = extra["titulo"]

    base_name = meta["base_name"]
    # Normalizado: apuntes viejos o raros con los mismos tipos que el esquema 2
    apuntes = normalizar_apuntes(_leer_json(carpeta / f"{base_name}.apuntes.json") or {})
    meta["keywords"] = _keywords(carpeta, base_name)

    audio_candidatos = sorted(carpeta.glob(f"{base_name}.resumen.*"))
    audio_nombre = audio_candidatos[0].name if audio_candidatos else None

    capturas_dir = carpeta / f"{base_name}_capturas"
    capturas = sorted(p.name for p in capturas_dir.glob("*.jpg")) if capturas_dir.is_dir() else []

    minutaje_path = carpeta / f"{base_name}.minutaje.txt"
    minutaje_lineas = []
    if minutaje_path.exists():
        for linea in minutaje_path.read_text(encoding="utf-8").splitlines():
            if not linea.strip():
                continue
            ts, _, titulo = linea.partition(" ")
            minutaje_lineas.append({"timestamp": ts, "titulo": titulo})

    return {
        "meta": meta,
        "slug": slug,
        "extra": extra,
        "apuntes": apuntes,
        "resumen_ejecutivo": apuntes.get("resumen_ejecutivo") or meta.get("resumen_ejecutivo", ""),
        "temas": apuntes.get("temas", []),
        "highlights": apuntes.get("highlights", []),
        "capitulos_web": minutaje_lineas,  # timestamp ya en formato corto (para mostrar)
        "capitulos_seg": apuntes.get("capitulos", []),  # timestamp HH:MM:SS (para el <video>)
        "capturas": capturas,
        "capturas_por_timestamp": _capturas_por_timestamp(capturas),
        "portada": _primera_captura(carpeta, base_name, extra["miniatura"]),
        "transcripcion": _leer_transcripcion(carpeta, base_name),
        "anotaciones": leer_anotaciones(carpeta),
        # Preguntas y tarjetas generadas con Azure (visor/repaso.py)
        "repaso": _leer_json(carpeta / "repaso.json"),
        "tiene_pdf": (carpeta / f"{base_name}.pdf").exists(),
        "tiene_audio": audio_nombre is not None,
        "audio_nombre": audio_nombre,
        "tiene_transcript": (carpeta / f"{base_name}.transcript.txt").exists(),
        # bool(): Path("").exists() es True (el directorio actual)
        "tiene_video": bool(meta.get("archivo_video_web")) and Path(meta["archivo_video_web"]).is_file(),
        # Resumen técnico HTML (pipeline/resumen_html.py); su nombre depende
        # del título, así que se busca por patrón.
        "resumen_html": next((p.name for p in sorted(carpeta.glob("Resumen_*.html"))), None),
        # Infografía de estudio (pipeline/infografia.py)
        "tiene_infografia": (carpeta / f"{carpeta.name}.infografia.html").is_file(),
        "tiene_infografia_png": (carpeta / f"{carpeta.name}.infografia.png").is_file(),
    }
