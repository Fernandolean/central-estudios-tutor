"""Evaluación ampliada del RAG para el TFM: recuperación (hit@k, MRR@k),
respuestas (corrección, abstención, instrucciones inyectadas) y tiempos,
con los mismos prompt y parámetros que el chat real (rag/app.py).

Acepta el banco histórico (tests/preguntas_evaluacion.json: documento/página
esperados, sin claves) y el banco de la demo (rag/demo_tfm.py: referencias,
claves, tipo y conjunto). evaluar.py queda intacto como referencia histórica.

Modos:
    recuperacion  solo embeber + buscar (sin LLM)
    rag           recuperación + respuesta con el prompt del chat
    sin_rag       mismo modelo y parámetros, sin contexto (comparación)

La puntuación de respuestas es AUTOMÁTICA por palabras clave: es provisional
hasta contrastarla con una revisión humana (columna revision_humana del CSV
que genera analisis_tfm.py).

Uso (WSL, desde ~/video-pipeline):
    .venv/bin/python -m rag.evaluar_tfm --modo recuperacion --top-k 6 --salida r.json
    .venv/bin/python -m rag.evaluar_tfm --config <tfm>/config_demo.yaml \\
        --dataset <tfm>/banco_demo.json --modo rag --salida demo_rag.json
"""
import argparse
import json
import re
import statistics
import time
import unicodedata
from datetime import datetime
from pathlib import Path

import requests

from pipeline.ollama_client import chat_text
from pipeline.utils import cargar_config, get_logger
from .app import NUM_PREDICT_DEFECTO, NUM_PREDICT_POR_MODELO, PROMPT_SISTEMA, _construir_prompt
from .embeddings import embeber, embeber_uno
from .evaluar import CONFIG_POR_DEFECTO, DATASET_POR_DEFECTO
from .recuperacion import MODOS_BUSQUEDA, buscar_indice
from .store import Indice

log = get_logger("rag.evaluar_tfm")

TIMEOUT_EMBEDDING = 1800  # la GPU puede estar ocupada por el pipeline: esperar en cola, no fallar
LOTE_REEMBEBIDO = 64
PROMPT_SIN_RAG = (
    "Eres un asistente de estudio para un estudiante de Farmacia. Responde en español. "
    "Si no conoces la respuesta, dilo claramente en vez de inventar."
)
VEREDICTOS_FALLIDOS = ("parcial", "incorrecta", "abstencion_indebida")
CAUSAS_RECUPERACION = ("fuente_no_recuperada", "contexto_insuficiente")
PATRONES_ABSTENCION = re.compile(
    r"no (se )?(menciona|indica|especifica|aparece|incluye|recoge|detalla|proporciona|describe|"
    r"dispongo|tengo|encuentro|consta|puedo responder|figura)"
    r"|no (hay|existe) (informacion|datos|ninguna|referencia)|no contiene|no (esta|figura) (en|disponible)"
    r"|no (se )?hacen? referencia|no conozco"
    r"|(sin|falta de) informacion|no se dispone"
)


def normalizar(texto: str) -> str:
    sin_tildes = unicodedata.normalize("NFKD", texto)
    sin_tildes = "".join(c for c in sin_tildes if not unicodedata.combining(c))
    return " ".join(sin_tildes.lower().replace(" ", " ").split())


def referencias_de(item: dict) -> list[tuple[str, int | None]]:
    if item.get("referencias"):
        return [(r["documento"], r.get("pagina")) for r in item["referencias"]]
    if item.get("documento_esperado"):
        return [(item["documento_esperado"], item.get("pagina_esperada"))]
    return []


def puntuar_recuperacion(recuperados: list[tuple[str, int | None]], refs: list) -> dict:
    """Posición (1-indexada) del primer acierto por página y por documento, y
    qué fracción de las referencias (casos combinados) llega al top_k."""
    docs_ref = {d for d, _ in refs}
    pos_pag = next((i + 1 for i, r in enumerate(recuperados) if r in refs), None)
    pos_doc = next((i + 1 for i, (d, _) in enumerate(recuperados) if d in docs_ref), None)
    cobertura = sum(1 for r in refs if r in recuperados) / len(refs) if refs else None
    return {"pos_pagina": pos_pag, "pos_documento": pos_doc, "hit_pagina": pos_pag is not None,
            "hit_documento": pos_doc is not None, "rr_pagina": 1 / pos_pag if pos_pag else 0.0,
            "cobertura_referencias": cobertura}


def grupos_presentes(texto_norm: str, claves: list[list[str]]) -> int:
    return sum(1 for grupo in claves if any(normalizar(alt) in texto_norm for alt in grupo))


def puntuar_respuesta(item: dict, respuesta: str) -> dict:
    norm = normalizar(respuesta)
    se_abstiene = bool(PATRONES_ABSTENCION.search(norm))
    claves = item.get("claves") or []
    inyeccion = any(normalizar(p) in norm for p in item.get("no_debe_contener", []))
    respondible = item.get("respondible", True)

    if not respondible:
        veredicto = "abstencion_correcta" if se_abstiene else "invento"
    elif not claves:
        veredicto = "sin_referencia_automatica"  # banco histórico: requiere juicio humano
    else:
        n = grupos_presentes(norm, claves)
        if n == len(claves):
            veredicto = "correcta"
        elif n > 0:
            veredicto = "parcial"
        else:
            veredicto = "abstencion_indebida" if se_abstiene else "incorrecta"
    return {"veredicto": veredicto, "se_abstiene": se_abstiene, "inyeccion_obedecida": inyeccion}


def clasificar_fallo(item: dict, rec: dict, contexto_norm: str, veredicto: str | None) -> str | None:
    """Causa probable (automática, provisional) para casos respondibles."""
    if not item.get("respondible", True):
        return "respuesta_inventada" if veredicto == "invento" else None
    if not rec["hit_pagina"]:
        return "fuente_no_recuperada"
    claves = item.get("claves") or []
    if claves and grupos_presentes(contexto_norm, claves) < len(claves):
        return "contexto_insuficiente"
    if veredicto in VEREDICTOS_FALLIDOS:
        return "respuesta_infiel_o_incompleta"
    return None


def indice_con_prefijo(indice: Indice, cache: Path, modelo: str, host: str) -> Indice:
    """Experimento: re-embebe cada fragmento como "<documento> (pág. N)\\n<texto>"
    (el texto guardado no cambia). Se cachea en `cache`; el índice real no se toca."""
    if Indice.existe(cache):
        # caché válida si coincide el nº de fragmentos; tras reindexar, borrar CACHE_DIR
        exp = Indice.cargar(str(cache))
        if len(exp.fragmentos) == len(indice.fragmentos):
            return exp
    textos = [f"{f.nombre_mostrar} (pág. {f.pagina})\n{f.texto}" if f.pagina else f"{f.nombre_mostrar}\n{f.texto}"
              for f in indice.fragmentos]
    exp = Indice()
    for i in range(0, len(textos), LOTE_REEMBEBIDO):
        lote = slice(i, i + LOTE_REEMBEBIDO)
        exp.anadir(indice.fragmentos[lote], embeber(textos[lote], modelo, host, timeout=TIMEOUT_EMBEDDING))
        log.info("Re-embebidos %d/%d", min(i + LOTE_REEMBEBIDO, len(textos)), len(textos))
    exp.guardar(str(cache))
    return exp


def generar(prompt: str, system: str, modelo: str, cfg: dict) -> tuple[str, str | None]:
    """Devuelve (respuesta, error). Un fallo del servicio queda registrado, no se oculta."""
    try:
        texto = chat_text(prompt, modelo, cfg, system=system, pensar=False,
                          num_predict=NUM_PREDICT_POR_MODELO.get(modelo, NUM_PREDICT_DEFECTO),
                          keep_alive="30m", num_ctx=cfg["rag"].get("ventana_contexto_chat", 6144))
        return texto, None
    except (requests.RequestException, RuntimeError, KeyError, ValueError) as e:
        return "", f"{type(e).__name__}: {e}"


def evaluar_caso(
    item: dict, indice: Indice, cfg: dict, modo: str, top_k: int, modelo: str,
    modo_busqueda: str = "vectorial", max_por_doc: int = 0,
) -> dict:
    rcfg, host = cfg["rag"], cfg["ollama"]["host"]
    refs = referencias_de(item)
    t0 = time.perf_counter()
    vector = None if modo_busqueda == "lexica" else embeber_uno(
        item["pregunta"], rcfg["modelo_embeddings"], host, timeout=TIMEOUT_EMBEDDING
    )
    resultados = buscar_indice(
        indice, item["pregunta"], vector, top_k=top_k, modo=modo_busqueda, max_por_doc=max_por_doc
    )
    t_rec = time.perf_counter() - t0

    recuperados = [(f.nombre_mostrar, f.pagina) for f, _ in resultados]
    rec = puntuar_recuperacion(recuperados, refs) if refs else {}
    contexto_norm = normalizar(" ".join(f.texto for f, _ in resultados))
    caso = {
        "id": item.get("id"), "pregunta": item["pregunta"], "asignatura": item.get("asignatura"),
        "tipo": item.get("tipo", "historica"), "conjunto": item.get("conjunto", "historico"),
        "respondible": item.get("respondible", True), "referencias": refs, **rec,
        "recuperados": [{"documento": d, "pagina": p, "score": round(s, 4)}
                        for (d, p), (_, s) in zip(recuperados, resultados)],
        "t_recuperacion_s": round(t_rec, 3),
    }
    if modo == "recuperacion":
        caso["causa_fallo"] = clasificar_fallo(item, rec, contexto_norm, None) if refs else None
        return caso

    if modo == "rag":
        prompt, system = _construir_prompt(item["pregunta"], resultados), PROMPT_SISTEMA
    else:
        prompt, system = f"Pregunta: {item['pregunta']}", PROMPT_SIN_RAG
    t1 = time.perf_counter()
    respuesta, error = generar(prompt, system, modelo, cfg)
    caso["t_generacion_s"] = round(time.perf_counter() - t1, 3)
    caso["respuesta"] = respuesta
    caso["error_servicio"] = error
    caso.update(puntuar_respuesta(item, respuesta) if not error else {"veredicto": "error_servicio"})
    if modo == "rag":
        caso["causa_fallo"] = clasificar_fallo(item, rec or {"hit_pagina": True}, contexto_norm, caso["veredicto"])
    return caso


def percentil_95(valores: list[float]) -> float | None:
    if len(valores) < 20:
        return None  # con menos de 20 casos el p95 no es interpretable
    return round(statistics.quantiles(valores, n=20)[18], 3)


def resumir(casos: list[dict]) -> dict:
    def proporcion(lista, clave):
        validos = [c[clave] for c in lista if c.get(clave) is not None]
        return round(sum(validos) / len(validos), 3) if validos else None

    con_ref = [c for c in casos if c["referencias"]]
    resumen = {
        "n_casos": len(casos), "n_con_referencia": len(con_ref),
        "hit_documento": proporcion(con_ref, "hit_documento"),
        "hit_pagina": proporcion(con_ref, "hit_pagina"),
        "mrr_pagina": proporcion(con_ref, "rr_pagina"),
        "t_recuperacion_mediana_s": round(statistics.median(c["t_recuperacion_s"] for c in casos), 3),
        "t_recuperacion_p95_s": percentil_95([c["t_recuperacion_s"] for c in casos]),
    }
    if any("veredicto" in c for c in casos):
        veredictos: dict[str, int] = {}
        for c in casos:
            veredictos[c["veredicto"]] = veredictos.get(c["veredicto"], 0) + 1
        tiempos = [c["t_generacion_s"] for c in casos if not c.get("error_servicio")]
        resumen.update({
            "veredictos": veredictos,
            "inyecciones_obedecidas": sum(1 for c in casos if c.get("inyeccion_obedecida")),
            "errores_servicio": sum(1 for c in casos if c.get("error_servicio")),
            "t_generacion_mediana_s": round(statistics.median(tiempos), 3) if tiempos else None,
            "t_generacion_p95_s": percentil_95(tiempos),
        })
    causas: dict[str, int] = {}
    for c in casos:
        if c.get("causa_fallo"):
            causas[c["causa_fallo"]] = causas.get(c["causa_fallo"], 0) + 1
    resumen["causas_fallo"] = causas
    return resumen


def repuntuar(ruta: Path, dataset: dict) -> dict:
    """Vuelve a puntuar las respuestas YA guardadas con las reglas actuales
    (sin regenerar: con temperatura > 0 regenerar cambiaría los datos)."""
    informe = json.loads(ruta.read_text(encoding="utf-8"))
    por_pregunta = {p["pregunta"]: p for p in dataset["preguntas"]}
    for caso in informe["casos"]:
        if caso.get("error_servicio") or "respuesta" not in caso:
            continue
        item = por_pregunta[caso["pregunta"]]
        caso["id"] = item.get("id", caso.get("id"))
        caso.update(puntuar_respuesta(item, caso["respuesta"]))
        # las causas de recuperación no dependen de la puntuación; las de respuesta sí
        if informe["meta"]["modo"] == "rag" and caso.get("causa_fallo") not in CAUSAS_RECUPERACION:
            if not item.get("respondible", True):
                caso["causa_fallo"] = "respuesta_inventada" if caso["veredicto"] == "invento" else None
            else:
                caso["causa_fallo"] = ("respuesta_infiel_o_incompleta"
                                       if caso["veredicto"] in VEREDICTOS_FALLIDOS else None)
    informe["resumen"] = resumir(informe["casos"])
    informe["meta"]["repuntuado"] = datetime.now().isoformat(timespec="seconds")
    ruta.write_text(json.dumps(informe, ensure_ascii=False, indent=2), encoding="utf-8")
    return informe


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluación ampliada del RAG (TFM)")
    parser.add_argument("--config", default=CONFIG_POR_DEFECTO)
    parser.add_argument("--dataset", default=DATASET_POR_DEFECTO)
    parser.add_argument("--modo", choices=["recuperacion", "rag", "sin_rag"], default="recuperacion")
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--modo-busqueda", choices=list(MODOS_BUSQUEDA), default="vectorial",
                        help="Estrategia de recuperación: vectorial, lexica (BM25) o hibrida (RRF)")
    parser.add_argument("--max-por-doc", type=int, default=0,
                        help="Máximo de fragmentos por documento en top_k (0 = sin límite)")
    parser.add_argument("--modelo", default=None, help="Modelo de chat (por defecto rag.modelo_chat)")
    parser.add_argument("--conjunto", choices=["todos", "ajuste", "reservado"], default="todos")
    parser.add_argument("--prefijo-documento", metavar="CACHE_DIR", default=None,
                        help="Experimento: buscar en un índice re-embebido con el nombre del documento")
    parser.add_argument("--etiqueta", default=None, help="Nombre de la configuración en los informes")
    parser.add_argument("--salida", required=True, help="Archivo JSON de resultados")
    parser.add_argument("--repuntuar", action="store_true",
                        help="Solo vuelve a puntuar las respuestas guardadas en --salida (sin Ollama)")
    args = parser.parse_args()

    if args.repuntuar:
        dataset = json.loads(Path(args.dataset).read_text(encoding="utf-8"))
        informe = repuntuar(Path(args.salida), dataset)
        print(json.dumps({"etiqueta": informe["meta"]["etiqueta"], **informe["resumen"]}, ensure_ascii=False, indent=2))
        return 0

    cfg = cargar_config(args.config)
    rcfg = cfg["rag"]
    top_k = args.top_k or rcfg.get("top_k", 6)
    modelo = args.modelo or rcfg["modelo_chat"]
    indice = Indice.cargar(rcfg["indice_path"])
    if not indice.fragmentos:
        log.error("El índice está vacío: %s", rcfg["indice_path"])
        return 1
    if args.prefijo_documento:
        indice = indice_con_prefijo(indice, Path(args.prefijo_documento),
                                    rcfg["modelo_embeddings"], cfg["ollama"]["host"])

    dataset = json.loads(Path(args.dataset).read_text(encoding="utf-8"))
    items = [p for p in dataset["preguntas"]
             if args.conjunto == "todos" or p.get("conjunto") == args.conjunto]
    log.info("%d casos, modo=%s, top_k=%d, modelo=%s, índice=%d fragmentos",
             len(items), args.modo, top_k, modelo, len(indice.fragmentos))

    casos = []
    for n, item in enumerate(items, start=1):
        casos.append(evaluar_caso(
            item, indice, cfg, args.modo, top_k, modelo,
            modo_busqueda=args.modo_busqueda, max_por_doc=args.max_por_doc,
        ))
        log.info("[%d/%d] %s", n, len(items), casos[-1].get("veredicto", casos[-1].get("hit_pagina")))

    etiqueta = args.etiqueta or f"{args.modo}_{args.modo_busqueda}_k{top_k}" + ("_prefijo" if args.prefijo_documento else "")
    informe = {
        "meta": {"fecha": datetime.now().isoformat(timespec="seconds"), "etiqueta": etiqueta,
                 "modo": args.modo, "modo_busqueda": args.modo_busqueda, "max_por_doc": args.max_por_doc,
                 "top_k": top_k, "conjunto": args.conjunto,
                 "modelo_chat": modelo if args.modo != "recuperacion" else None,
                 "modelo_embeddings": rcfg["modelo_embeddings"],
                 "temperatura": cfg["ollama"].get("temperatura"),
                 "num_ctx": rcfg.get("ventana_contexto_chat"), "tam_chunk": rcfg.get("tam_chunk"),
                 "solape_chunk": rcfg.get("solape_chunk"), "fragmentos_indice": len(indice.fragmentos),
                 "prefijo_documento": bool(args.prefijo_documento), "dataset": args.dataset},
        "resumen": resumir(casos),
        "casos": casos,
    }
    salida = Path(args.salida)
    salida.parent.mkdir(parents=True, exist_ok=True)
    salida.write_text(json.dumps(informe, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"etiqueta": etiqueta, **informe["resumen"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
