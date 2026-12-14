"""
title: Apuntes de Farmacia
description: Busca en los apuntes de FARMACIA3, lista las preguntas falladas y crea simulacros tipo test. Llama al servicio RAG local (video-rag, puerto 5001).
version: 1.0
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
