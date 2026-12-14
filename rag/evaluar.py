"""Mide la calidad de RECUPERACIÓN del RAG contra un dataset de preguntas con
documento/página esperados conocidos (ver tests/preguntas_evaluacion.json).

No mide si el LLM responde bien -- solo si el fragmento correcto llega a
estar entre los que se le pasan como contexto. Sin esto, cualquier cambio en
chunking/modelo de embeddings/top_k se hace a ciegas (ver
FERNANDOGPT_ANALISIS_Y_PLAN.md, punto 1).

Uso:
    python -m rag.evaluar
    python -m rag.evaluar --top-k 10   # prueba con un top_k distinto al de config.yaml
"""
import argparse
import json
from pathlib import Path

from pipeline.utils import cargar_config, get_logger
from .embeddings import embeber_uno
from .store import Indice

log = get_logger("rag.evaluar")
CONFIG_POR_DEFECTO = str(Path(__file__).resolve().parent.parent / "config.yaml")
DATASET_POR_DEFECTO = str(Path(__file__).resolve().parent / "tests" / "preguntas_evaluacion.json")


def evaluar_pregunta(indice: Indice, item: dict, modelo_emb: str, host: str, top_k: int) -> dict:
    # timeout largo (no los 300s por defecto): si Ollama está ocupado con una
    # generación larga de otro proceso (p. ej. el pipeline resumiendo una
    # clase con qwen3:30b-a3b, contexto 32k), la petición de embedding queda
    # en cola en vez de fallar -- este script no es interactivo, puede esperar.
    vector = embeber_uno(item["pregunta"], modelo_emb, host, timeout=1800)
    resultados = indice.buscar(vector, top_k=top_k)

    documentos_recuperados = [(f.nombre_mostrar, f.pagina) for f, _score in resultados]
    doc_esperado = item["documento_esperado"]
    pagina_esperada = item.get("pagina_esperada")

    doc_encontrado = any(doc == doc_esperado for doc, _pag in documentos_recuperados)
    pagina_encontrada = any(
        doc == doc_esperado and pag == pagina_esperada for doc, pag in documentos_recuperados
    )
    # posición del primer acierto de documento (1-indexado), o None si no aparece
    posicion = next(
        (i + 1 for i, (doc, _pag) in enumerate(documentos_recuperados) if doc == doc_esperado),
        None,
    )

    return {
        "pregunta": item["pregunta"],
        "asignatura": item["asignatura"],
        "doc_esperado": doc_esperado,
        "pagina_esperada": pagina_esperada,
        "doc_encontrado": doc_encontrado,
        "pagina_encontrada": pagina_encontrada,
        "posicion": posicion,
    }


def main():
    parser = argparse.ArgumentParser(description="Evalúa la calidad de recuperación del RAG de FARMACIA3")
    parser.add_argument("--config", default=CONFIG_POR_DEFECTO)
    parser.add_argument("--dataset", default=DATASET_POR_DEFECTO)
    parser.add_argument("--top-k", type=int, default=None, help="Sobrescribe rag.top_k de config.yaml")
    args = parser.parse_args()

    cfg = cargar_config(args.config)
    rcfg = cfg["rag"]
    top_k = args.top_k if args.top_k is not None else rcfg.get("top_k", 6)
    modelo_emb = rcfg["modelo_embeddings"]
    host = cfg["ollama"]["host"]

    indice = Indice.cargar(rcfg["indice_path"])
    if not indice.fragmentos:
        log.error("El índice está vacío. Ejecuta 'python -m rag.indexar' primero.")
        return 1

    dataset = json.loads(Path(args.dataset).read_text(encoding="utf-8"))
    preguntas = dataset["preguntas"]

    log.info("Evaluando %d preguntas contra un índice de %d fragmentos (top_k=%d)...",
              len(preguntas), len(indice.fragmentos), top_k)

    resultados = [evaluar_pregunta(indice, item, modelo_emb, host, top_k) for item in preguntas]

    print()
    print(f"{'':2} {'Asignatura':<38} {'Doc':^5} {'Pág':^5} {'Pos':^5}  Pregunta")
    print("-" * 110)
    aciertos_doc = 0
    aciertos_pagina = 0
    for r in resultados:
        marca_doc = "OK" if r["doc_encontrado"] else "--"
        marca_pagina = "OK" if r["pagina_encontrada"] else "--"
        pos = str(r["posicion"]) if r["posicion"] else "-"
        if r["doc_encontrado"]:
            aciertos_doc += 1
        if r["pagina_encontrada"]:
            aciertos_pagina += 1
        pregunta_corta = r["pregunta"][:55] + ("…" if len(r["pregunta"]) > 55 else "")
        print(f"{'':2} {r['asignatura']:<38} {marca_doc:^5} {marca_pagina:^5} {pos:^5}  {pregunta_corta}")

    total = len(resultados)
    print("-" * 110)
    print(f"Documento correcto en el top_{top_k}: {aciertos_doc}/{total} ({100*aciertos_doc/total:.0f}%)")
    print(f"Página exacta en el top_{top_k}:      {aciertos_pagina}/{total} ({100*aciertos_pagina/total:.0f}%)")

    fallos = [r for r in resultados if not r["doc_encontrado"]]
    if fallos:
        print()
        print("Preguntas donde el documento esperado NO apareció en el top_k (revisar chunking/embeddings/top_k):")
        for r in fallos:
            print(f"  - [{r['asignatura']}] {r['pregunta']}")
            print(f"    esperado: {r['doc_esperado']} (pág. {r['pagina_esperada']})")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
