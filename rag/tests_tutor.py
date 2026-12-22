"""Persistencia y corrección de tests generados por el tutor (MEJ-20).

Reutiliza directamente el banco y el repaso espaciado Leitner de visor/examen.py:
cada test generado por el tutor guarda sus preguntas en una carpeta de banco
dentro de rutas.salida y registra el intento en progreso.json con token=test_id
para evitar duplicados. Así, cualquier fallo en el tutor aparece de inmediato en
`mis_fallos` y `consultar_progreso`.
"""
from datetime import date, datetime
import json
from pathlib import Path
import threading
import uuid

from pipeline.utils import escribir_json, slug
from visor import examen

_TESTS_LOCK = threading.Lock()


def _slug_banco(asignatura: str) -> str:
    return f"_tutor_{slug(asignatura or 'general', max_len=40)}"


def guardar_test_tutor(salida: Path, tema: str, asignatura: str, preguntas: list[dict]) -> dict:
    """Persiste un test generado por el tutor y añade sus preguntas al banco de repaso."""
    salida = Path(salida)
    banco_slug = _slug_banco(asignatura)
    carpeta_banco = salida / banco_slug
    carpeta_tests = salida / "_tutor_tests"
    test_id = f"tutor_{datetime.now():%Y%m%d_%H%M%S}_{uuid.uuid4().hex[:6]}"

    preguntas_con_id = []
    for p in preguntas:
        pid = examen.pregunta_id(banco_slug, p["pregunta"])
        preguntas_con_id.append({
            "id": pid,
            "pregunta": p["pregunta"],
            "opciones": list(p["opciones"]),
            "correcta": p["correcta"],
            "explicacion": p.get("explicacion", ""),
            "fuente": p.get("fuente", ""),
            "fuente_verificada": bool(p.get("fuente_verificada", True)),
            "slug": banco_slug,
            "clase": f"Tutor · {tema[:60]}",
            "asignatura": asignatura,
            "sadeca": False,
            "categoria": "tutor",
            "segundos": None,
        })

    with _TESTS_LOCK:
        carpeta_banco.mkdir(parents=True, exist_ok=True)
        carpeta_tests.mkdir(parents=True, exist_ok=True)

        meta_path = carpeta_banco / "meta.json"
        if not meta_path.exists():
            escribir_json(meta_path, {
                "base_name": banco_slug,
                "titulo": f"Tests del tutor ({asignatura or 'General'})",
                "asignatura": asignatura,
                "fecha": date.today().isoformat(),
            })
        extra_path = carpeta_banco / "extra.json"
        if not extra_path.exists():
            escribir_json(extra_path, {
                "titulo": f"Tests del tutor ({asignatura or 'General'})",
                "asignatura": asignatura,
                "sadeca": False,
                "visto": True,
            })

        repaso_path = carpeta_banco / "repaso.json"
        existentes: list[dict] = []
        if repaso_path.exists():
            try:
                datos_prev = json.loads(repaso_path.read_text(encoding="utf-8"))
                if isinstance(datos_prev, dict) and isinstance(datos_prev.get("preguntas"), list):
                    existentes = datos_prev["preguntas"]
            except (OSError, ValueError):
                existentes = []

        ids_existentes = {examen.pregunta_id(banco_slug, p.get("pregunta", "")) for p in existentes if isinstance(p, dict)}
        for p in preguntas_con_id:
            if p["id"] not in ids_existentes:
                existentes.append({
                    "pregunta": p["pregunta"],
                    "opciones": p["opciones"],
                    "correcta": p["correcta"],
                    "explicacion": p["explicacion"],
                    "fuente": p["fuente"],
                })
                ids_existentes.add(p["id"])
        escribir_json(repaso_path, {"preguntas": existentes})

        registro_test = {
            "test_id": test_id,
            "slug": banco_slug,
            "tema": tema,
            "asignatura": asignatura,
            "creado": datetime.now().isoformat(timespec="seconds"),
            "preguntas": preguntas_con_id,
        }
        escribir_json(carpeta_tests / f"{test_id}.json", registro_test)

    return registro_test


def _cargar_test(salida: Path, test_id: str) -> dict | None:
    if not test_id or "/" in test_id or "\\" in test_id or ".." in test_id:
        return None
    ruta = Path(salida) / "_tutor_tests" / f"{test_id}.json"
    if not ruta.is_file():
        return None
    try:
        datos = json.loads(ruta.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return datos if isinstance(datos, dict) and isinstance(datos.get("preguntas"), list) else None


def corregir_test_tutor(
    salida: Path,
    test_id: str,
    respuestas: dict[str, int | None],
    hoy: date | None = None,
) -> dict:
    """Corrige un test usando la clave guardada en el backend y registra el progreso Leitner."""
    salida = Path(salida)
    reg = _cargar_test(salida, test_id)
    if not reg:
        raise FileNotFoundError(f"No existe el test '{test_id}'.")

    preguntas = reg["preguntas"]
    por_id = {p["id"]: p for p in preguntas}
    respuestas_por_id: dict[str, int | None] = {}
    for idx, p in enumerate(preguntas):
        if p["id"] in respuestas:
            val = respuestas[p["id"]]
        elif str(idx) in respuestas:
            val = respuestas[str(idx)]
        else:
            val = None
        if val is not None and (type(val) is not int or not 0 <= val < len(p["opciones"])):
            raise ValueError(f"Respuesta inválida para la pregunta {idx + 1}.")
        respuestas_por_id[p["id"]] = val

    progreso_antes = examen.leer_progreso(salida)
    ya_registrado = any(e.get("token") == test_id for e in progreso_antes["examenes"])

    resultado = examen.corregir(por_id, respuestas_por_id)
    resumen = examen.registrar(
        salida,
        resultado,
        hoy or date.today(),
        "tutor",
        reg.get("asignatura", ""),
        token=test_id,
    )
    fallos = sum(1 for r in resultado if not r["acierto"])
    return {
        "test_id": test_id,
        "tema": reg.get("tema", ""),
        "asignatura": reg.get("asignatura", ""),
        "ya_registrado": ya_registrado,
        "aciertos": resumen["aciertos"],
        "total": resumen["n"],
        "fallos": fallos,
        "detalle": [
            {
                "id": r["id"],
                "pregunta": r["pregunta"],
                "elegida": r["elegida"],
                "correcta": r["correcta"],
                "acierto": r["acierto"],
                "explicacion": r.get("explicacion", ""),
                "fuente": r.get("fuente", ""),
            }
            for r in resultado
        ],
    }
