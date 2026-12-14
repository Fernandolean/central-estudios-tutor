"""Criterios compartidos por clases, búsqueda, exámenes y repasos."""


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


def filtrar_clases(clases: list[dict], asignatura: str = "", categoria: str = "", visto: str = "") -> list[dict]:
    return [c for c in clases if coincide(c["extra"], asignatura, categoria, visto)]
