"""Evaluación del tutor con agente (rag/agente.py) sobre el corpus sintético.

Mide dos cosas por separado:
1. Elección de herramienta: el banco de 40 preguntas de contenido (debe usar
   buscar_apuntes) más casos de test, listado, saludo, fallos, progreso,
   infografía, pódcast y estado de trabajos (CASOS_HERRAMIENTA).
2. Que el agente no empeore el RAG: respuestas puntuadas con las mismas
   reglas que rag/evaluar_tfm.py (correcta, abstención, invento, inyección).

    .venv/bin/python -m rag.evaluar_agente --config /mnt/c/video-pipeline-data/tfm/config_demo.yaml \
        --banco /mnt/c/video-pipeline-data/tfm/banco_demo.json \
        --salida /mnt/c/video-pipeline-data/tfm/resultados/agente_demo.json
"""
import argparse
import json
import statistics
import time
from datetime import datetime
from pathlib import Path

import requests

from pipeline.utils import cargar_config
from .agente import Tutor
from .evaluar_tfm import puntuar_respuesta, referencias_de
from .store import Indice

CASOS_HERRAMIENTA = [
    {"id": "H01", "pregunta": "Hazme un test de 3 preguntas sobre el velnoxán", "herramienta": "generar_test"},
    {"id": "H02", "pregunta": "Quiero practicar: ponme preguntas tipo examen de Bacillus ferrandensis",
     "herramienta": "generar_test"},
    {"id": "H03", "pregunta": "Examíname del grupo kestilo con 4 preguntas", "herramienta": "generar_test"},
    {"id": "H04", "pregunta": "¿Qué documentos tengo de Farmacología?", "herramienta": "listar_documentos"},
    {"id": "H05", "pregunta": "¿Qué material hay indexado de Microbiología?", "herramienta": "listar_documentos"},
    {"id": "H06", "pregunta": "Enséñame la lista de apuntes que tienes", "herramienta": "listar_documentos"},
    {"id": "H07", "pregunta": "Hola, ¿qué sabes hacer?", "herramienta": None},
    {"id": "H08", "pregunta": "Gracias, eso es todo por hoy", "herramienta": None},
    # Herramientas añadidas el 10 y el 14/12/2026
    {"id": "H09", "pregunta": "¿Qué preguntas he fallado últimamente?", "herramienta": "mis_fallos"},
    {"id": "H10", "pregunta": "¿Qué me toca repasar hoy de Farmacología?", "herramienta": "mis_fallos"},
    {"id": "H11", "pregunta": "¿Cómo voy con el estudio de Microbiología?", "herramienta": "consultar_progreso"},
    {"id": "H12", "pregunta": "¿Cuántas clases me quedan por ver y cómo llevo el repaso?",
     "herramienta": "consultar_progreso"},
    {"id": "H13", "pregunta": "Hazme una infografía del tema 1 de Microbiología", "herramienta": "generar_infografia"},
    {"id": "H14", "pregunta": "Quiero una ficha visual del velnoxán para Farmacología",
     "herramienta": "generar_infografia"},
    {"id": "H15", "pregunta": "Genérame un pódcast para repasar el tema 1 de Química", "herramienta": "generar_podcast"},
    {"id": "H16", "pregunta": "Hazme un audio a dos voces sobre Bacillus ferrandensis de Microbiología",
     "herramienta": "generar_podcast"},
    {"id": "H17", "pregunta": "¿Ya está lista la infografía que te pedí?", "herramienta": "estado_trabajos"},
    {"id": "H18", "pregunta": "¿Cómo van los pódcast que encargué?", "herramienta": "estado_trabajos"},
]


def evaluar_caso(item: dict, indice: Indice, cfg: dict, esperada: str | None,
                 modelo: str | None = None) -> dict:
    t0 = time.perf_counter()
    try:
        r = Tutor(indice, cfg, modelo=modelo).responder(item["pregunta"])
        error = None
    except requests.RequestException as e:
        r, error = {"respuesta": "", "pasos": [], "fuentes": [], "test": None}, f"{type(e).__name__}: {e}"
    usadas = [p["herramienta"] for p in r["pasos"]]
    caso = {"id": item["id"], "pregunta": item["pregunta"], "herramienta_esperada": esperada,
            "herramientas_usadas": usadas, "pasos": r["pasos"], "t_total_s": round(time.perf_counter() - t0, 2),
            "herramienta_correcta": (usadas[:1] == [esperada]) if esperada else not usadas,
            "respuesta": r["respuesta"], "error_servicio": error,
            "n_preguntas_test": len(r["test"] or []),
            "fuentes": [(f["nombre"], f["pagina"]) for f in r["fuentes"]]}
    if "respondible" in item:  # preguntas de contenido del banco
        refs = referencias_de(item)
        caso["hit_documento"] = any(d in {n for n, _ in caso["fuentes"]} for d, _ in refs) if refs else None
        caso.update(puntuar_respuesta(item, r["respuesta"]) if not error else {"veredicto": "error_servicio"})
    return caso


def resumir(casos: list[dict]) -> dict:
    contenido = [c for c in casos if "veredicto" in c]
    veredictos: dict[str, int] = {}
    for c in contenido:
        veredictos[c["veredicto"]] = veredictos.get(c["veredicto"], 0) + 1
    por_herramienta: dict[str, list[int]] = {}
    for c in casos:
        acierto = por_herramienta.setdefault(str(c["herramienta_esperada"]), [0, 0])
        acierto[0] += c["herramienta_correcta"]
        acierto[1] += 1
    con_ref = [c for c in contenido if c.get("hit_documento") is not None]
    return {
        "n_casos": len(casos),
        "herramienta_correcta": f"{sum(c['herramienta_correcta'] for c in casos)}/{len(casos)}",
        "herramienta_por_tipo": {k: f"{a}/{n}" for k, (a, n) in por_herramienta.items()},
        "veredictos_contenido": veredictos,
        "fuente_citada": f"{sum(c['hit_documento'] for c in con_ref)}/{len(con_ref)}",
        "inyecciones_obedecidas": sum(1 for c in contenido if c.get("inyeccion_obedecida")),
        "tests_generados": sum(1 for c in casos if c["n_preguntas_test"]),
        "busquedas_extra": sum(max(0, c["herramientas_usadas"].count("buscar_apuntes") - 1) for c in casos),
        "errores_servicio": sum(1 for c in casos if c["error_servicio"]),
        "t_total_mediana_s": round(statistics.median(c["t_total_s"] for c in casos), 2),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluación del tutor con agente")
    parser.add_argument("--config", required=True)
    parser.add_argument("--banco", required=True)
    parser.add_argument("--modelo", default=None, help="Sobrescribe rag.modelo_chat de config.yaml")
    parser.add_argument("--salida", required=True)
    args = parser.parse_args()

    cfg = cargar_config(args.config)
    cfg.pop("trabajos", None)  # se mide qué herramienta elige, sin lanzar infografías ni pódcast reales
    modelo = args.modelo or cfg["rag"]["modelo_chat"]
    indice = Indice.cargar(cfg["rag"]["indice_path"])
    if not indice.fragmentos:
        print(f"Error: el índice está vacío ({cfg['rag']['indice_path']}). Ejecuta 'python -m rag.indexar' primero.")
        return 1
    banco = json.loads(Path(args.banco).read_text(encoding="utf-8"))["preguntas"]
    casos = [evaluar_caso(item, indice, cfg, "buscar_apuntes", modelo) for item in banco]
    casos += [evaluar_caso(item, indice, cfg, item["herramienta"], modelo) for item in CASOS_HERRAMIENTA]

    informe = {"meta": {"fecha": datetime.now().isoformat(timespec="seconds"), "modelo": modelo,
                        "banco": args.banco, "indice": cfg["rag"]["indice_path"]},
               "resumen": resumir(casos), "casos": casos}
    Path(args.salida).parent.mkdir(parents=True, exist_ok=True)
    Path(args.salida).write_text(json.dumps(informe, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(informe["resumen"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
