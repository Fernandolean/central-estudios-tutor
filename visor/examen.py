"""Examen simulado y repaso de fallos con las preguntas de repaso.json.

Repaso espaciado tipo Leitner: una pregunta fallada entra en la caja 1 y vuelve
al día siguiente; cada acierto la sube de caja y la aleja (3, 7, 14 días) hasta
darla por dominada; un fallo la devuelve a la caja 1. El progreso vive en
salida/progreso.json (uno para todas las clases; la copia diaria lo incluye).
Sin Flask: se prueba con tests/test_examen.py."""
import hashlib
import json
import logging
import math
import random
import threading
from datetime import date, timedelta
from pathlib import Path

from pipeline.utils import escribir_json

from .filtros import coincide

DIAS_POR_CAJA = {1: 1, 2: 3, 3: 7, 4: 14}  # caja -> días hasta volver a preguntarla
CAJA_DOMINADA = 5
N_EXAMEN = 20
_PROGRESO_LOCK = threading.Lock()
log = logging.getLogger(__name__)


def pregunta_id(slug: str, texto: str) -> str:
    """Estable mientras no cambie la pregunta; al regenerar el repaso de una
    clase, las preguntas nuevas empiezan de cero y las viejas se ignoran."""
    return f"{slug}:{hashlib.sha1(texto.encode('utf-8')).hexdigest()[:10]}"


def _pregunta_valida(p) -> bool:
    if not isinstance(p, dict) or not isinstance(p.get("pregunta"), str) or not p["pregunta"].strip():
        return False
    opciones = p.get("opciones")
    correcta = p.get("correcta")
    return (isinstance(opciones, list) and 2 <= len(opciones) <= 8
            and all(isinstance(o, str) and o.strip() for o in opciones)
            and type(correcta) is int and 0 <= correcta < len(opciones))


def _segundos_validos(valor) -> float | None:
    if isinstance(valor, bool):
        return None
    try:
        segundos = float(valor)
    except (TypeError, ValueError, OverflowError):
        return None
    return segundos if math.isfinite(segundos) and segundos >= 0 else None


def banco(salida_dir: Path, clases: list[dict]) -> list[dict]:
    """Todas las preguntas de todas las clases, con la clase de la que vienen."""
    preguntas = []
    for c in clases:
        try:
            repaso = json.loads((Path(salida_dir) / c["slug"] / "repaso.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(repaso, dict) or not isinstance(repaso.get("preguntas"), list):
            log.warning("Repaso inválido en %s: se omite del banco", c["slug"])
            continue
        for p in repaso["preguntas"]:
            if not _pregunta_valida(p):
                log.warning("Pregunta inválida en %s: se omite del banco", c["slug"])
                continue
            preguntas.append({**p, "id": pregunta_id(c["slug"], p["pregunta"]), "slug": c["slug"],
                              "clase": c["titulo"], "asignatura": c["extra"]["asignatura"],
                              "sadeca": c["extra"]["sadeca"], "categoria": c["extra"].get("categoria", ""),
                              "segundos": _segundos_validos(p.get("segundos"))})
    return preguntas


def filtrar(preguntas: list[dict], asignatura: str, categoria: str = "") -> list[dict]:
    """Aplica los mismos criterios que la lista de clases y el buscador."""
    return [p for p in preguntas if coincide(p, asignatura, categoria)]


def leer_progreso(salida_dir: Path) -> dict:
    try:
        datos = json.loads((Path(salida_dir) / "progreso.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        datos = {}
    return {"preguntas": datos.get("preguntas") or {}, "examenes": datos.get("examenes") or []}


def pendientes(preguntas: list[dict], progreso: dict, hoy: date) -> list[dict]:
    """Preguntas falladas alguna vez que toca repasar hoy (o antes)."""
    estado = progreso["preguntas"]
    return [p for p in preguntas
            if estado.get(p["id"], {}).get("proxima") and estado[p["id"]]["proxima"] <= hoy.isoformat()]


def elegir(preguntas: list[dict], n: int, rng: random.Random | None = None) -> list[dict]:
    return (rng or random).sample(preguntas, min(n, len(preguntas)))


def _actualizar(entrada: dict, acierto: bool, hoy: date) -> dict:
    entrada = {"caja": 0, "proxima": None, "aciertos": 0, "fallos": 0, **entrada}
    if acierto:
        entrada["aciertos"] += 1
        if entrada["caja"]:  # solo se programan las que ya se fallaron alguna vez
            entrada["caja"] += 1
    else:
        entrada["fallos"] += 1
        entrada["caja"] = 1
    caja = entrada["caja"]
    entrada["proxima"] = (hoy + timedelta(days=DIAS_POR_CAJA[caja])).isoformat() if 0 < caja < CAJA_DOMINADA else None
    entrada["ultima"] = hoy.isoformat()
    return entrada


def corregir(preguntas_por_id: dict, respuestas: dict[str, int | None]) -> list[dict]:
    """[{**pregunta, "elegida": i|None, "acierto": bool}] en el orden recibido.
    Las respuestas en blanco cuentan como fallo: así vuelven a salir."""
    return [{**preguntas_por_id[pid], "elegida": r, "acierto": r == preguntas_por_id[pid]["correcta"]}
            for pid, r in respuestas.items() if pid in preguntas_por_id]


def registrar(salida_dir: Path, resultado: list[dict], hoy: date, modo: str, asignatura: str,
              token: str = "") -> dict:
    """Guarda el resultado en progreso.json y devuelve el resumen del examen.
    token: identificador del examen; si ya se registró (recargar la página de
    resultados reenvía el formulario), no se vuelve a contar."""
    resumen = {"fecha": hoy.isoformat(), "modo": modo, "asignatura": asignatura, "n": len(resultado),
               "aciertos": sum(r["acierto"] for r in resultado), "token": token}
    with _PROGRESO_LOCK:
        progreso = leer_progreso(salida_dir)
        if token and any(e.get("token") == token for e in progreso["examenes"]):
            return resumen
        for r in resultado:
            progreso["preguntas"][r["id"]] = _actualizar(progreso["preguntas"].get(r["id"], {}), r["acierto"], hoy)
        progreso["examenes"].append(resumen)
        escribir_json(Path(salida_dir) / "progreso.json", progreso)
    return resumen
