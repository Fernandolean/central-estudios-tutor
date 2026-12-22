"""Registro común de herramientas del tutor (MEJ-19).

Fuente única de nombres, descripciones, esquemas JSON y validación de
argumentos compartida por el bucle del agente (rag/agente.py), la API HTTP
(/api/herramienta), el servidor MCP (rag/mcp_server.py) y Open WebUI.
"""
import json

N_TEST_DEFECTO = 5
N_TEST_MAX = 10

NOMBRES_HERRAMIENTAS: tuple[str, ...] = (
    "buscar_apuntes",
    "generar_test",
    "listar_documentos",
    "mis_fallos",
    "consultar_progreso",
    "que_estudio_ahora",
    "generar_infografia",
    "generar_podcast",
    "estado_trabajos",
)


def especificaciones(asignaturas: list[str] | None = None) -> list[dict]:
    """Definición declarativa de las herramientas del tutor."""
    prop_asig: dict = {"type": "string", "description": "Asignatura (opcional). Omítela para consultar todas."}
    if asignaturas:
        prop_asig["enum"] = list(asignaturas)
    return [
        {
            "name": "buscar_apuntes",
            "description": (
                "Busca en los apuntes del estudiante los fragmentos más relevantes para una "
                "consulta. Devuelve el texto de cada fragmento con su documento y página."
            ),
            "parameters": {
                "type": "object",
                "required": ["consulta"],
                "properties": {
                    "consulta": {"type": "string", "description": "Qué buscar, en lenguaje natural."},
                },
            },
        },
        {
            "name": "generar_test",
            "description": (
                "Genera un test de opción múltiple sobre un tema a partir de los apuntes y "
                "se lo muestra al estudiante para que pueda responderlo."
            ),
            "parameters": {
                "type": "object",
                "required": ["tema"],
                "properties": {
                    "tema": {"type": "string", "description": "Tema del test."},
                    "n": {"type": "integer", "description": f"Número de preguntas (1-{N_TEST_MAX})."},
                },
            },
        },
        {
            "name": "listar_documentos",
            "description": (
                "Lista los documentos indexados (apuntes, guías, transcripciones) de una "
                "asignatura o de todas, con cuántos fragmentos tiene cada uno."
            ),
            "parameters": {"type": "object", "properties": {"asignatura": prop_asig}},
        },
        {
            "name": "mis_fallos",
            "description": (
                "Preguntas que el estudiante ha fallado en sus exámenes o tests del tutor y "
                "siguen en repaso, con la respuesta correcta y cuántas tocan hoy."
            ),
            "parameters": {"type": "object", "properties": {"asignatura": prop_asig}},
        },
        {
            "name": "consultar_progreso",
            "description": (
                "Cómo lleva el estudio: clases vistas, preguntas de repaso dominadas, en repaso "
                "y sin practicar, y resultados de los últimos exámenes, por asignatura."
            ),
            "parameters": {"type": "object", "properties": {"asignatura": prop_asig}},
        },
        {
            "name": "que_estudio_ahora",
            "description": (
                "Propone un plan explicable de qué estudiar ahora (priorizando fallos vencidos "
                "hoy, preguntas sin practicar y clases pendientes) ajustado al tiempo disponible."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "tiempo_min": {"type": "integer", "description": "Minutos disponibles para estudiar (p. ej. 30)."},
                    "asignatura": prop_asig,
                },
            },
        },
        {
            "name": "generar_infografia",
            "description": (
                "Genera una infografía (ficha visual) de un tema a partir de los apuntes, "
                "con sus fuentes y una revisión automática. Se genera en segundo plano y tarda minutos."
            ),
            "parameters": {
                "type": "object",
                "required": ["asignatura", "tema"],
                "properties": {
                    "asignatura": {"type": "string", "description": "Asignatura, p. ej. «Farmacología»."},
                    "tema": {"type": "string", "description": "Tema del temario, p. ej. «Tema 3» o su título."},
                },
            },
        },
        {
            "name": "generar_podcast",
            "description": (
                "Genera un pódcast de repaso a dos voces (profesor y alumno) sobre un tema. "
                "Se genera en segundo plano y tarda minutos."
            ),
            "parameters": {
                "type": "object",
                "required": ["asignatura", "tema"],
                "properties": {
                    "asignatura": {"type": "string", "description": "Asignatura, p. ej. «Farmacología»."},
                    "tema": {"type": "string", "description": "Tema del temario, p. ej. «Tema 3» o su título."},
                },
            },
        },
        {
            "name": "estado_trabajos",
            "description": "Estado de las infografías y pódcast pedidos: en marcha, terminados, cancelados o con error.",
            "parameters": {"type": "object", "properties": {}},
        },
    ]


def herramientas_ollama(asignaturas: list[str] | None = None) -> list[dict]:
    """Formato de herramientas esperado por /api/chat de Ollama."""
    return [{"type": "function", "function": spec} for spec in especificaciones(asignaturas)]


def normalizar_argumentos(argumentos) -> dict:
    """Acepta dict o texto JSON (algunos modelos serializan arguments como string)."""
    if isinstance(argumentos, str):
        try:
            argumentos = json.loads(argumentos or "{}")
        except json.JSONDecodeError:
            return {}
    return argumentos if isinstance(argumentos, dict) else {}
