"""Control de calidad de lo que devuelve el LLM antes de usarlo para PDF/HTML.

El LLM a veces inventa o redondea timestamps aunque el prompt lo prohíba. Aquí
cada timestamp se contrasta contra las "anclas" reales que tiene el pipeline:
el inicio de cada segmento de Whisper y cada evento visual. Si cae cerca de un
ancla (tolerancia configurable) se ajusta a ella; si no, se descarta -- un
timestamp que no se puede volver a encontrar en la fuente no sirve para
"regresar al minuto exacto del vídeo" (docs/GENERADOR_RESUMEN_TECNICO_VIDEO.md,
puntos 7 y 30).

Además deduce de forma determinista el FIN de cada sección (inicio de la
siguiente, o final del vídeo) en vez de pedírselo al LLM, y deja un informe
<base>.qa.json con lo que se corrigió, para que nada se arregle en silencio.
"""
import bisect
import json
import re
import unicodedata
from pathlib import Path

from .utils import escribir_json, get_logger, hhmmss_a_seg, seg_a_hhmmss

log = get_logger("validacion")

# Categorías conceptuales de la guía (punto 5.2) que el HTML trata como
# procedimiento ("pasos"); el resto se trata como "teoria".
TIPOS_PASOS = {"pasos", "procedimiento", "configuracion", "demostracion",
               "checklist", "troubleshooting", "calculo", "practica", "protocolo"}

_TS_RE = re.compile(r"^\d{1,2}(:\d{1,2}){1,2}(\.\d+)?$")

# Listas de un tema cuyos elementos llevan su propio "timestamp".
_LISTAS_CON_TS = ("pasos", "formulas", "notas_video", "advertencias_video")


def _anclas(segmentos: list[dict], eventos_visuales: list[dict]) -> list[float]:
    anclas = {round(s["start"], 2) for s in segmentos}
    for ev in eventos_visuales or []:
        try:
            anclas.add(hhmmss_a_seg(ev["timestamp"]))
        except (KeyError, ValueError):
            continue
    return sorted(anclas)


class _Normalizador:
    def __init__(self, anclas: list[float], duracion_seg: float, tolerancia_seg: float):
        self.anclas = anclas
        self.duracion = duracion_seg
        self.tolerancia = tolerancia_seg
        self.ajustados = 0
        self.descartados = []

    def __call__(self, ts, contexto: str) -> str:
        """'HH:MM:SS' anclado a la fuente, o '' si no se puede verificar."""
        if ts is None or ts == "":
            return ""
        # Solo "MM:SS" o "HH:MM:SS": float() aceptaría "NaN" o "1_0".
        if not _TS_RE.match(str(ts).strip()):
            self.descartados.append({"timestamp": ts, "donde": contexto, "motivo": "formato inválido"})
            return ""
        try:
            seg = hhmmss_a_seg(str(ts))
        except ValueError:
            self.descartados.append({"timestamp": ts, "donde": contexto, "motivo": "formato inválido"})
            return ""
        if seg < 0 or (self.duracion and seg > self.duracion + 1):
            self.descartados.append({"timestamp": ts, "donde": contexto, "motivo": "fuera de la duración del vídeo"})
            return ""
        if not self.anclas:
            return seg_a_hhmmss(seg)
        i = bisect.bisect_left(self.anclas, seg)
        vecinos = [self.anclas[j] for j in (i - 1, i) if 0 <= j < len(self.anclas)]
        mas_cercano = min(vecinos, key=lambda a: abs(a - seg))
        if abs(mas_cercano - seg) > self.tolerancia:
            self.descartados.append({"timestamp": ts, "donde": contexto,
                                     "motivo": f"sin segmento de transcripción ni evento visual a ±{self.tolerancia:.0f}s"})
            return ""
        nuevo = seg_a_hhmmss(mas_cercano)
        if nuevo != str(ts):
            self.ajustados += 1
        return nuevo


def _palabras(texto: str) -> set[str]:
    """Palabras con contenido (≥5 letras, sin acentos) para comparar textos."""
    texto = unicodedata.normalize("NFKD", (texto or "").lower()).encode("ascii", "ignore").decode("ascii")
    return {p for p in re.findall(r"[a-z0-9]+", texto) if len(p) >= 5}


def _texto_tramo(segmentos: list[dict], ini: float, fin: float, margen: float = 60) -> set[str]:
    return _palabras(" ".join(s["text"] for s in segmentos
                              if s["end"] >= ini - margen and s["start"] <= fin + margen))


def _verificar_definiciones(temas: list[dict], segmentos: list[dict], duracion_seg: float,
                            umbral: float = 0.5) -> list[dict]:
    """Una definición marcada origen "video" debería poder leerse (casi) en la
    transcripción de su tramo. Si menos de la mitad de sus palabras aparecen
    ahí, se rebaja a "desconocido" (se muestra como "No verificado"). Es una
    comprobación léxica: no detecta un error que use las mismas palabras de
    la clase, pero sí definiciones que el modelo se inventó y atribuyó al vídeo
    (caso real: "sulfonamida = grupo SO3H" en una clase donde SO3H solo salía
    al hablar del ácido sulfónico, ocho minutos antes)."""
    degradadas = []
    for tema in temas:
        ini = hhmmss_a_seg(tema["timestamp_inicio"]) if tema.get("timestamp_inicio") else 0
        fin = hhmmss_a_seg(tema["timestamp_fin"]) if tema.get("timestamp_fin") else duracion_seg
        fuente = _texto_tramo(segmentos, ini, fin)
        for t in tema.get("terminos_clave") or []:
            if t.get("origen") != "video" or not t.get("definicion"):
                continue
            palabras = _palabras(t["definicion"])
            if not palabras:
                continue
            cobertura = len(palabras & fuente) / len(palabras)
            if cobertura < umbral:
                t["origen"] = "desconocido"
                degradadas.append({"termino": t.get("termino", ""), "cobertura": round(cobertura, 2),
                                   "seccion": tema.get("titulo", "")})
    return degradadas


def _normalizar_tipo(tipo) -> str:
    return "pasos" if str(tipo or "").strip().lower() in TIPOS_PASOS else "teoria"


# --- Normalización de tipos ---------------------------------------------------
# El JSON del LLM sigue el esquema del prompt casi siempre, pero no siempre:
# null donde va una lista, un string donde va un objeto, una lista donde va
# texto... Sin esto, validar_apuntes() reventaba DESPUÉS de Whisper y la visión
# (el vídeo entero acababa en _errores) o, peor, iteraba un string carácter a
# carácter ("pasos": "Usar..." -> 31 pasos de una letra).

def _texto(v) -> str:
    if v is None:
        return ""
    if isinstance(v, list):
        return "\n".join(_texto(x) for x in v if x is not None)
    return str(v)


def _lista(v) -> list:
    """None -> [], un valor suelto -> [valor], una lista -> la lista."""
    if v is None or v == "":
        return []
    return v if isinstance(v, list) else [v]


def _lista_de_dicts(v, campo: str) -> list[dict]:
    """Elementos sueltos (texto) -> {campo: texto}; los que no son texto ni
    objeto (números, listas anidadas) se descartan."""
    resultado = []
    for it in _lista(v):
        if isinstance(it, dict):
            resultado.append(it)
        elif isinstance(it, (str, int, float)) and str(it).strip():
            resultado.append({campo: str(it)})
    return resultado


def normalizar_apuntes(apuntes: dict) -> dict:
    """Fuerza en sitio los tipos del esquema 2 de apuntes.json. Idempotente:
    también se aplica al cargar apuntes viejos en resumen_html.py."""
    for clave in ("titulo", "subtitulo", "resumen_ejecutivo"):
        apuntes[clave] = _texto(apuntes.get(clave))
    temas = []
    for tema in _lista_de_dicts(apuntes.get("temas"), "titulo"):
        for clave in ("titulo", "contenido", "por_que_importa", "relevancia_examen", "tipo"):
            tema[clave] = _texto(tema.get(clave))
        for clave in ("elementos", "flujo", "sugerencias_ia"):
            tema[clave] = [_texto(x) for x in _lista(tema.get(clave)) if _texto(x).strip()]
        for clave in _LISTAS_CON_TS:
            campo = "accion" if clave == "pasos" else "contenido" if clave == "formulas" else "texto"
            tema[clave] = _lista_de_dicts(tema.get(clave), campo)
            for it in tema[clave]:
                for k in ("accion", "contenido", "texto", "titulo"):
                    if k in it:
                        it[k] = _texto(it[k])
        terminos = _lista_de_dicts(tema.get("terminos_clave"), "termino")
        for t in terminos:
            t["termino"] = _texto(t.get("termino"))
            t["definicion"] = _texto(t.get("definicion"))
        tema["terminos_clave"] = [t for t in terminos if t["termino"].strip()]
        tema["tablas"] = [
            {"titulo": _texto(t.get("titulo")),
             "columnas": [_texto(c) for c in _lista(t.get("columnas"))],
             "filas": [[_texto(c) for c in _lista(f)] for f in _lista(t.get("filas"))]}
            for t in _lista_de_dicts(tema.get("tablas"), "titulo")
        ]
        temas.append(tema)
    apuntes["temas"] = temas
    for clave, campo in (("highlights", "titulo"), ("capitulos", "titulo"), ("conflictos", "texto")):
        apuntes[clave] = _lista_de_dicts(apuntes.get(clave), campo)
        for it in apuntes[clave]:
            for k in ("titulo", "nota", "texto", "fuente"):
                if k in it:
                    it[k] = _texto(it[k])
    apuntes["checklist"] = [_texto(x) for x in _lista(apuntes.get("checklist")) if _texto(x).strip()]
    return apuntes


def validar_apuntes(apuntes: dict, segmentos: list[dict], eventos_visuales: list[dict] | None,
                    duracion_seg: float, tolerancia_seg: float = 5.0) -> dict:
    """Corrige `apuntes` en sitio y devuelve el informe de QA."""
    normalizar_apuntes(apuntes)
    norm = _Normalizador(_anclas(segmentos, eventos_visuales), duracion_seg, tolerancia_seg)

    temas = apuntes["temas"]
    for i, tema in enumerate(temas, 1):
        donde = f"tema {i} ({tema['titulo'][:40]})"
        tema["tipo"] = _normalizar_tipo(tema.get("tipo"))
        tema["timestamp_inicio"] = norm(tema.get("timestamp_inicio"), donde)
        for clave in _LISTAS_CON_TS:
            for it in tema[clave]:
                it["timestamp"] = norm(it.get("timestamp"), f"{donde} / {clave}")
        for t in tema["terminos_clave"]:
            if t.get("origen") not in ("video", "ia"):
                t["origen"] = "desconocido"

    # Orden cronológico + fin de cada tramo. Solo se reordena si TODAS las
    # secciones tienen inicio verificado: si falta alguno, cualquier orden
    # que se le diera sería una suposición.
    con_ts = [t for t in temas if t["timestamp_inicio"]]
    if temas and len(con_ts) == len(temas):
        temas.sort(key=lambda t: hhmmss_a_seg(t["timestamp_inicio"]))
    for idx, tema in enumerate(temas):
        tema["timestamp_fin"] = ""
        if not tema["timestamp_inicio"]:
            continue
        siguiente = next((t for t in temas[idx + 1:] if t["timestamp_inicio"]), None)
        if siguiente:
            tema["timestamp_fin"] = siguiente["timestamp_inicio"]
        elif duracion_seg:
            tema["timestamp_fin"] = seg_a_hhmmss(duracion_seg)

    highlights_antes = len(apuntes.get("highlights", []))
    validos = []
    for i, h in enumerate(apuntes.get("highlights", []), 1):
        h["timestamp"] = norm(h.get("timestamp"), f"highlight {i} ({h.get('titulo', '')[:40]})")
        h.setdefault("titulo", "")
        h.setdefault("nota", "")
        if h["timestamp"]:
            validos.append(h)
    apuntes["highlights"] = validos

    capitulos = []
    for i, c in enumerate(apuntes.get("capitulos", []), 1):
        # El primer capítulo se fuerza a 00:00:00 en minutaje.py; aquí solo
        # se descarta si su timestamp no tiene respaldo.
        ts = "00:00:00" if i == 1 else norm(c.get("timestamp"), f"capítulo {i}")
        if ts:
            capitulos.append({**c, "timestamp": ts})
    apuntes["capitulos"] = capitulos

    for c in apuntes["conflictos"]:
        c["timestamp"] = norm(c.get("timestamp"), "conflicto")

    degradadas = _verificar_definiciones(temas, segmentos, duracion_seg)
    if degradadas:
        log.warning("QA: %d definiciones marcadas 'video' sin respaldo en la transcripción -> No verificado",
                    len(degradadas))

    terminos = [t for tema in temas for t in tema.get("terminos_clave") or []]
    qa = {
        "tolerancia_seg": tolerancia_seg,
        "timestamps_ajustados": norm.ajustados,
        "timestamps_descartados": norm.descartados,
        "secciones": len(temas),
        "secciones_sin_timestamp": sum(1 for t in temas if not t["timestamp_inicio"]),
        "secciones_pasos": sum(1 for t in temas if t["tipo"] == "pasos"),
        "highlights_descartados": highlights_antes - len(validos),
        "definiciones_no_verificadas": degradadas,
        "terminos_origen": {o: sum(1 for t in terminos if t.get("origen") == o)
                             for o in ("video", "ia", "desconocido")},
        "sugerencias_ia": sum(len(t["sugerencias_ia"]) for t in temas),
        "checklist": len(apuntes.get("checklist") or []),
        # Tramos que el modelo no pudo procesar (llm_highlights.py): esos
        # minutos NO están en los apuntes.
        "bloques_fallidos": apuntes.get("bloques_fallidos") or [],
    }
    if norm.descartados:
        log.warning("QA: %d timestamps sin respaldo en la fuente descartados (ver qa.json)",
                    len(norm.descartados))
    log.info("QA: %d secciones (%d de pasos), %d timestamps ajustados, %d highlights descartados",
             qa["secciones"], qa["secciones_pasos"], qa["timestamps_ajustados"], qa["highlights_descartados"])
    return qa


def guardar_qa(qa: dict, out_dir: str, base_name: str, vision_stats: dict | None = None) -> str:
    if vision_stats is not None:
        qa["vision"] = vision_stats
    out_path = Path(out_dir) / f"{base_name}.qa.json"
    escribir_json(out_path, qa)
    return str(out_path)
