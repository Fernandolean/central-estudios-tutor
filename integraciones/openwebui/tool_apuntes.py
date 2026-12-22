"""
title: Apuntes de Farmacia
description: Busca en los apuntes de FARMACIA3, fallos y progreso, simulacros tipo test, e infografías y pódcast en segundo plano. Llama al servicio RAG local (video-rag, puerto 5001).
version: 1.2
"""

# Herramienta de Open WebUI (FerChatIA). La lógica vive en
# C:/video-pipeline/rag/agente.py (clase Tutor) y se expone en
# POST /api/herramienta: aquí solo se traduce. setup_workspace.py la registra
# y se la asigna a «Fer · Farmacia».
import asyncio
import json
import urllib.error
import urllib.request

RAG_URL = "http://127.0.0.1:5001/api/herramienta"
TIMEOUT_S = 330  # el simulacro llama al modelo (el tutor espera hasta 300 s)
LETRAS = "ABCDEFGH"


def _llamar(nombre: str, argumentos: dict) -> dict:
    cuerpo = json.dumps({"nombre": nombre, "argumentos": argumentos}).encode()
    req = urllib.request.Request(RAG_URL, data=cuerpo, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT_S) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        try:
            detalle = json.loads(e.read()).get("error", str(e))
        except ValueError:
            detalle = str(e)
        return {"resultado": f"Error del servicio de apuntes: {detalle}"}
    except (urllib.error.URLError, TimeoutError) as e:
        return {"resultado": f"El servicio de apuntes (video-rag) no responde: {e}. Díselo al estudiante."}


async def _herramienta(nombre: str, argumentos: dict) -> dict:
    return await asyncio.to_thread(_llamar, nombre, argumentos)


def _test_markdown(preguntas: list[dict]) -> str:
    bloques, soluciones = [], []
    for i, p in enumerate(preguntas, 1):
        opciones = "\n".join(f"{LETRAS[j]}) {o}" for j, o in enumerate(p["opciones"]))
        bloques.append(f"**{i}. {p['pregunta']}**\n\n{opciones}")
        fuente = f" _({p['fuente']})_" if p.get("fuente") else ""
        soluciones.append(f"{i}. **{LETRAS[p['correcta']]}** — {p.get('explicacion', '')}{fuente}")
    return ("\n\n".join(bloques) + "\n\n<details>\n<summary>Soluciones</summary>\n\n"
            + "\n".join(soluciones) + "\n\n</details>\n\n")


class Tools:
    async def buscar_apuntes(self, consulta: str) -> str:
        """
        Busca en los apuntes, guías y transcripciones de clase del estudiante (Grado en Farmacia) los fragmentos más relevantes. Úsala para cualquier pregunta de contenido de sus asignaturas y responde solo con lo que devuelva.
        :param consulta: Qué buscar, en lenguaje natural.
        """
        return (await _herramienta("buscar_apuntes", {"consulta": consulta}))["resultado"]

    async def listar_documentos(self, asignatura: str = "") -> str:
        """
        Lista los documentos indexados (apuntes, guías, transcripciones) de una asignatura o de todas.
        :param asignatura: Asignatura opcional. Vacío para todas.
        """
        argumentos = {"asignatura": asignatura} if asignatura else {}
        return (await _herramienta("listar_documentos", argumentos))["resultado"]

    async def mis_fallos(self, asignatura: str = "") -> str:
        """
        Preguntas que el estudiante ha fallado en sus exámenes de repaso y que aún no domina, con la respuesta correcta y cuántas tocan hoy.
        :param asignatura: Asignatura opcional (Química Farmacéutica, Bioquímica Clínica, Farmacología, Metodología de la Investigación, Microbiología, Tecnología Farmacéutica). Vacío para todas.
        """
        argumentos = {"asignatura": asignatura} if asignatura else {}
        return (await _herramienta("mis_fallos", argumentos))["resultado"]

    async def crear_simulacro(self, tema: str, n: int = 5, __event_emitter__=None) -> str:
        """
        Crea un simulacro de examen tipo test (4 opciones) sobre un tema a partir de los apuntes del estudiante y se lo muestra con las soluciones plegadas.
        :param tema: Tema del simulacro.
        :param n: Número de preguntas, de 1 a 10.
        """
        r = await _herramienta("generar_test", {"tema": tema, "n": n})
        if r.get("test") and __event_emitter__:
            await __event_emitter__({"type": "message", "data": {"content": _test_markdown(r["test"])}})
        return r["resultado"]

    async def generar_test(self, tema: str, n: int = 5, __event_emitter__=None) -> str:
        """
        Alias compatible de crear_simulacro: genera un test de opción múltiple (4 opciones) sobre un tema a partir de los apuntes.
        :param tema: Tema del test.
        :param n: Número de preguntas, de 1 a 10.
        """
        return await self.crear_simulacro(tema=tema, n=n, __event_emitter__=__event_emitter__)

    async def consultar_progreso(self, asignatura: str = "") -> str:
        """
        Cómo lleva el estudio el estudiante: clases vistas, preguntas de repaso dominadas, en repaso y sin practicar, y resultados de los últimos exámenes, por asignatura.
        :param asignatura: Asignatura opcional. Vacío para todas.
        """
        argumentos = {"asignatura": asignatura} if asignatura else {}
        return (await _herramienta("consultar_progreso", argumentos))["resultado"]

    async def que_estudio_ahora(self, tiempo_min: int = 30, asignatura: str = "") -> str:
        """
        Propone un plan explicable de qué estudiar ahora (fallos vencidos hoy, preguntas sin practicar y clases pendientes) ajustado al tiempo disponible.
        :param tiempo_min: Minutos disponibles para estudiar (p. ej. 30).
        :param asignatura: Asignatura opcional. Vacío para todas.
        """
        argumentos = {"tiempo_min": tiempo_min}
        if asignatura:
            argumentos["asignatura"] = asignatura
        return (await _herramienta("que_estudio_ahora", argumentos))["resultado"]

    async def generar_infografia(self, asignatura: str, tema: str) -> str:
        """
        Genera en segundo plano una infografía (ficha visual con fuentes y revisión automática) de un tema del temario. Tarda unos minutos y queda en la biblioteca de infografías.
        :param asignatura: Asignatura, por ejemplo Farmacología.
        :param tema: Tema del temario, por ejemplo «Tema 3» o su título.
        """
        return (await _herramienta("generar_infografia", {"asignatura": asignatura, "tema": tema}))["resultado"]

    async def generar_podcast(self, asignatura: str, tema: str) -> str:
        """
        Genera en segundo plano un pódcast de repaso a dos voces (profesor y alumno) sobre un tema del temario. Tarda bastante (20-40 minutos).
        :param asignatura: Asignatura, por ejemplo Farmacología.
        :param tema: Tema del temario o su título.
        """
        return (await _herramienta("generar_podcast", {"asignatura": asignatura, "tema": tema}))["resultado"]

    async def estado_trabajos(self) -> str:
        """
        Estado de las infografías y pódcast pedidos: en marcha, terminados o con error.
        """
        return (await _herramienta("estado_trabajos", {}))["resultado"]
