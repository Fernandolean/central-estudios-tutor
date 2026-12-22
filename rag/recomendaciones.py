"""Recomendaciones explicables de repaso («¿qué estudio ahora?», MEJ-21).

Combina señales deterministas del progreso real (visor/examen.py y visor/datos.py):
1. Preguntas falladas vencidas hoy (repaso espaciado Leitner), priorizando las
   asignaturas con fecha de examen más próxima cuando está configurada.
2. Preguntas sin practicar en asignaturas con clases ya vistas (distingue
   «material visto» de «conocimiento comprobado»).
3. Clases pendientes de ver.

Cada recomendación incluye un motivo explícito, una duración estimada en minutos
y una acción concreta que la interfaz o el tutor pueden lanzar.
"""
from datetime import date
from pathlib import Path
import unicodedata

from visor import examen
from visor.datos import listar_clases

MIN_POR_FALLO = 1.5
MIN_POR_TEST_NUEVO = 1.5
MIN_POR_CLASE = 25
MAX_TEST_BLOQUE = 10


def _sin_tildes(texto: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", (texto or "").lower()) if not unicodedata.combining(c))


def _dias_hasta_examen(asig: str, fechas: dict[str, str] | None, hoy: date) -> int | None:
    if not fechas:
        return None
    objetivo = _sin_tildes(asig)
    for k, v in fechas.items():
        if _sin_tildes(k) == objetivo or _sin_tildes(k) in objetivo or objetivo in _sin_tildes(k):
            try:
                dias = (date.fromisoformat(str(v)[:10]) - hoy).days
                return dias if dias >= 0 else None
            except ValueError:
                return None
    return None


def recomendar_estudio(
    salida: Path,
    tiempo_min: int = 30,
    asignatura: str | None = None,
    hoy: date | None = None,
    fechas_examen: dict[str, str] | None = None,
) -> dict:
    """Genera un plan de estudio explicable ajustado a `tiempo_min` minutos."""
    hoy = hoy or date.today()
    tiempo_min = max(5, min(int(tiempo_min), 240))
    salida = Path(salida)

    clases_todas = listar_clases(salida)
    filtro_norm = _sin_tildes(asignatura) if asignatura else ""
    clases = [
        c for c in clases_todas
        if not filtro_norm or filtro_norm in _sin_tildes(c["extra"].get("asignatura", ""))
    ]
    preguntas = examen.banco(salida, clases)
    progreso = examen.leer_progreso(salida)
    estado = progreso["preguntas"]

    if not clases and not preguntas:
        return {
            "fecha": hoy.isoformat(),
            "tiempo_disponible_min": tiempo_min,
            "tiempo_planificado_min": min(10, tiempo_min),
            "actividades": [{
                "prioridad": 1,
                "tipo": "primer_test",
                "asignatura": asignatura or "General",
                "titulo": "Hacer un primer test diagnóstico",
                "motivo": "Todavía no hay historial de estudio ni clases registradas; un test breve permite detectar tus primeros fallos.",
                "duracion_min": min(10, tiempo_min),
                "accion_sugerida": "generar_test",
                "detalle": {"n": 5},
            }],
            "resumen": "Sin historial previo: empieza con un test breve de 5 preguntas para calibrar qué repasar.",
        }

    asignaturas = sorted({c["extra"].get("asignatura") or "Sin asignatura" for c in clases})
    candidatas: list[dict] = []

    for asig in asignaturas:
        de_asig = [c for c in clases if (c["extra"].get("asignatura") or "Sin asignatura") == asig]
        pregs_asig = [p for p in preguntas if (p.get("asignatura") or "Sin asignatura") == asig]
        dias_ex = _dias_hasta_examen(asig, fechas_examen, hoy)
        nota_ex = f" (examen en {dias_ex} días)" if dias_ex is not None else ""
        urgencia_ex = dias_ex if dias_ex is not None else 9999

        # 1) Fallos vencidos hoy (máxima prioridad: consolidar memoria espaciada)
        vencidas = examen.pendientes(pregs_asig, progreso, hoy)
        if vencidas:
            n_rep = min(len(vencidas), max(1, int(tiempo_min // MIN_POR_FALLO)))
            dur = max(5, int(round(n_rep * MIN_POR_FALLO)))
            candidatas.append({
                "orden": (1, urgencia_ex, -len(vencidas), asig),
                "prioridad": 1,
                "tipo": "repasar_fallos",
                "asignatura": asig,
                "titulo": f"Repasar {len(vencidas)} fallo(s) vencido(s) de {asig}",
                "motivo": f"Hay {len(vencidas)} pregunta(s) falladas que tocan hoy según el repaso espaciado Leitner{nota_ex}.",
                "duracion_min": dur,
                "accion_sugerida": "mis_fallos",
                "detalle": {"pendientes_hoy": len(vencidas), "dias_examen": dias_ex},
            })

        # 2) Preguntas sin practicar (distingue material visto de conocimiento comprobado)
        sin_practicar = [p for p in pregs_asig if not estado.get(p["id"])]
        vistas = sum(1 for c in de_asig if c["extra"].get("visto"))
        if sin_practicar:
            bloque = min(len(sin_practicar), MAX_TEST_BLOQUE)
            dur = max(5, int(round(bloque * MIN_POR_TEST_NUEVO)))
            if vistas > 0:
                motivo = (
                    f"Has visto {vistas}/{len(de_asig)} clase(s), pero quedan {len(sin_practicar)} pregunta(s) "
                    f"sin comprobar con práctica{nota_ex}."
                )
            else:
                motivo = f"Hay {len(sin_practicar)} pregunta(s) de repaso aún sin practicar{nota_ex}."
            candidatas.append({
                "orden": (2, urgencia_ex, -vistas, -len(sin_practicar), asig),
                "prioridad": 2,
                "tipo": "practicar_nuevas",
                "asignatura": asig,
                "titulo": f"Practicar {bloque} pregunta(s) nueva(s) de {asig}",
                "motivo": motivo,
                "duracion_min": dur,
                "accion_sugerida": "generar_test",
                "detalle": {"sin_practicar": len(sin_practicar), "clases_vistas": vistas, "dias_examen": dias_ex},
            })

        # 3) Clases pendientes de ver
        sin_ver = [c for c in de_asig if not c["extra"].get("visto")]
        if sin_ver:
            primera = sin_ver[0]
            candidatas.append({
                "orden": (3, urgencia_ex, -len(sin_ver), asig),
                "prioridad": 3,
                "tipo": "ver_clase",
                "asignatura": asig,
                "titulo": f"Estudiar clase pendiente: {primera['titulo']}",
                "motivo": f"Quedan {len(sin_ver)}/{len(de_asig)} clase(s) sin marcar como vistas en {asig}{nota_ex}.",
                "duracion_min": min(MIN_POR_CLASE, tiempo_min),
                "accion_sugerida": "buscar_apuntes",
                "detalle": {"slug": primera["slug"], "pendientes_ver": len(sin_ver), "dias_examen": dias_ex},
            })

    candidatas.sort(key=lambda c: c["orden"])
    seleccionadas: list[dict] = []
    acumulado = 0
    for c in candidatas:
        item = {k: v for k, v in c.items() if k != "orden"}
        if not seleccionadas or acumulado + item["duracion_min"] <= tiempo_min:
            seleccionadas.append(item)
            acumulado += item["duracion_min"]
        if acumulado >= tiempo_min:
            break

    if not seleccionadas:
        seleccionadas.append({
            "prioridad": 3,
            "tipo": "repaso_libre",
            "asignatura": asignatura or (asignaturas[0] if asignaturas else "General"),
            "titulo": "Repaso libre de consolidación",
            "motivo": "No tienes fallos vencidos ni clases pendientes: estás al día.",
            "duracion_min": min(15, tiempo_min),
            "accion_sugerida": "generar_test",
            "detalle": {"n": 5},
        })
        acumulado = seleccionadas[0]["duracion_min"]

    return {
        "fecha": hoy.isoformat(),
        "tiempo_disponible_min": tiempo_min,
        "tiempo_planificado_min": acumulado,
        "actividades": seleccionadas,
        "resumen": "; ".join(f"{a['titulo']} (~{a['duracion_min']} min)" for a in seleccionadas),
    }


def formatear_recomendaciones(plan: dict) -> str:
    lineas = [
        f"Plan sugerido para ~{plan['tiempo_disponible_min']} min "
        f"(estimado: {plan['tiempo_planificado_min']} min):"
    ]
    for i, a in enumerate(plan["actividades"], 1):
        lineas.append(f"{i}. {a['titulo']} (~{a['duracion_min']} min) — {a['motivo']}")
    return "\n".join(lineas)
