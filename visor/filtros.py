"""Criterios compartidos por clases, búsqueda, exámenes y repasos."""
import re
import unicodedata
from datetime import date

from .datos import fecha_clase


def coincide(datos: dict, asignatura: str = "", categoria: str = "", visto: str = "") -> bool:
    """visto: "" (todas), "si" (vistas) o "no" (sin ver)."""
    if visto and bool(datos.get("visto")) != (visto == "si"):
        return False
    asig = datos.get("asignatura") or ""
    sadeca = bool(datos.get("sadeca"))
    if asignatura == "_sadeca":
        pertenece = sadeca
    elif asignatura == "_sin_asignar":
        pertenece = not asig and not sadeca
    elif asignatura:
        # SADECA es su propio apartado: nunca cuenta dentro de una asignatura.
        pertenece = asig == asignatura and not sadeca
    else:
        pertenece = True
    tipo = datos.get("categoria") or ""
    return pertenece and (not categoria or (not tipo if categoria == "_sin_categoria" else tipo == categoria))


# Apartados dentro de cada asignatura del listado: las prácticas van juntas
# aunque tengan parcial; lo demás según el parcial elegido en la clase.
SECCIONES = [("1", "Parcial 1"), ("2", "Parcial 2"), ("practicas", "Prácticas"), ("", "Sin parcial")]


def seccion(datos: dict) -> str:
    if datos.get("categoria") == "practicas":
        return "practicas"
    parcial = datos.get("parcial") or ""
    return parcial if parcial in ("1", "2") else ""


def por_secciones(clases: list[dict]) -> list[tuple[str, str, list[dict]]]:
    """[(id, etiqueta, clases)] sin los apartados vacíos."""
    grupos = [(sid, label, [c for c in clases if seccion(c["extra"]) == sid]) for sid, label in SECCIONES]
    return [g for g in grupos if g[2]]


def es_examen(titulo: str) -> bool:
    """Clase dedicada a resolver exámenes: lleva «Ex», «Examen» o «Exámenes» en
    el título. Una «sesión» normal que solo lo menciona («sesion 7 antes examen») no."""
    t = unicodedata.normalize("NFC", titulo or "").lower()
    return bool(re.search(r"\bex([aá]men(es)?)?\b", t)) and not re.search(r"\bsesi[oó]n\b", t)


def siguiente_clase(clases: list[dict], slug: str) -> dict | None:
    """La que va después de slug en su asignatura (o en SADECA), por apartados
    como en el listado. Las clases sin número van detrás de las numeradas, de
    más antigua a más reciente (el listado las muestra al revés)."""
    actual = next((c for c in clases if c["slug"] == slug), None)
    if not actual:
        return None
    grupo = "_sadeca" if actual["extra"].get("sadeca") else actual["extra"].get("asignatura") or "_sin_asignar"
    numeradas, sueltas = [], []
    for c in filtrar_clases(clases, grupo):
        (sueltas if c["extra"].get("orden") is None else numeradas).append(c)
    sueltas.sort(key=lambda c: (fecha_clase(c)[0] or date.max, c["slug"]))
    secuencia = [c for _, _, cs in por_secciones(numeradas + sueltas) for c in cs]
    pos = next(i for i, c in enumerate(secuencia) if c["slug"] == slug)
    return secuencia[pos + 1] if pos + 1 < len(secuencia) else None


def filtrar_clases(clases: list[dict], asignatura: str = "", categoria: str = "", visto: str = "") -> list[dict]:
    return [c for c in clases if coincide(c["extra"], asignatura, categoria, visto)]
