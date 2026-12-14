"""Análisis reproducible para la memoria del TFM (pandas + matplotlib).

Lee SOLO metadatos y métricas -- nunca exporta el texto de los apuntes:
  - catálogo de la Central (academic_index.json): recursos por asignatura y tipo
  - índice del RAG: fragmentos por asignatura, archivos sin texto extraído,
    redundancia (fragmentos con texto idéntico y procedentes de material derivado)
  - resultados de rag/evaluar_tfm.py (*.json en --resultados)

Escribe en <resultados>/analisis/: tablas CSV, figuras PNG y revision_humana.csv
(muestra de respuestas para puntuar a mano y contrastar el veredicto automático).

Uso (WSL): .venv/bin/python -m rag.analisis_tfm
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from pipeline.utils import cargar_config  # noqa: E402
from .evaluar import CONFIG_POR_DEFECTO  # noqa: E402
from .store import Indice  # noqa: E402

RESULTADOS = "/mnt/c/video-pipeline-data/tfm/resultados"
# Material generado a partir de otro (transcripciones, guiones, recopilaciones):
# compite en el top_k con el documento original del que deriva.
MARCAS_DERIVADO = ("clases_video/", "audio_guiones/", "podcast_guiones/", "00_TODAS")
MUESTRA_REVISION = 20
SEMILLA = 7

# Paleta de referencia (dataviz/references/palette.md), orden fijo.
AZUL, NARANJA, AQUA, AMARILLO, MAGENTA, VERDE, VIOLETA, ROJO = (
    "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
TINTA, TINTA_2 = "#191919", "#666666"
ORDEN_VEREDICTOS = ["correcta", "parcial", "abstencion_correcta", "abstencion_indebida",
                    "incorrecta", "invento", "sin_referencia_automatica", "error_servicio"]
COLOR_VEREDICTO = dict(zip(ORDEN_VEREDICTOS, [AZUL, NARANJA, AQUA, AMARILLO, MAGENTA, ROJO, VIOLETA, TINTA_2]))


def _estilo(ax, titulo: str) -> None:
    ax.set_title(titulo, loc="left", color=TINTA, fontsize=11)
    for lado in ("top", "right"):
        ax.spines[lado].set_visible(False)
    for lado in ("left", "bottom"):
        ax.spines[lado].set_color("#cccccc")
    ax.tick_params(colors=TINTA_2, labelsize=9)
    ax.grid(axis="x", color="#eeeeee", linewidth=0.8)
    ax.set_axisbelow(True)


def cargar_resultados(carpeta: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    filas_cfg, filas_casos = [], []
    for ruta in sorted(carpeta.glob("*.json")):
        datos = json.loads(ruta.read_text(encoding="utf-8"))
        if "meta" not in datos:
            continue
        meta, res = datos["meta"], datos["resumen"]
        filas_cfg.append({**{k: meta[k] for k in ("etiqueta", "modo", "top_k", "conjunto", "modelo_chat",
                                                  "fragmentos_indice", "prefijo_documento")},
                          **{k: v for k, v in res.items() if not isinstance(v, dict)},
                          **{f"v_{k}": v for k, v in res.get("veredictos", {}).items()}})
        for c in datos["casos"]:
            filas_casos.append({"etiqueta": meta["etiqueta"], "modo": meta["modo"],
                                **{k: c.get(k) for k in ("id", "pregunta", "asignatura", "tipo", "conjunto",
                                                         "respondible", "hit_pagina", "rr_pagina", "veredicto",
                                                         "causa_fallo", "t_recuperacion_s", "t_generacion_s",
                                                         "respuesta", "inyeccion_obedecida")}})
    return pd.DataFrame(filas_cfg), pd.DataFrame(filas_casos)


def metricas_catalogo(ruta: Path) -> pd.DataFrame:
    datos = json.loads(ruta.read_text(encoding="utf-8"))
    filas = [{"asignatura": s["name"], "tipo": r["type"], "sin_tema": rid in set(s["unclassified"])}
             for s in datos["subjects"] for rid, r in s["resources"].items()]
    return pd.DataFrame(filas)


def metricas_indice(cfg: dict) -> tuple[pd.DataFrame, dict]:
    idx = Indice.cargar(cfg["rag"]["indice_path"])
    df = pd.DataFrame({"asignatura": [f.asignatura for f in idx.fragmentos],
                       "documento": [f.nombre_mostrar for f in idx.fragmentos],
                       "texto": [f.texto for f in idx.fragmentos]})
    df["derivado"] = df["documento"].map(lambda d: any(m in d for m in MARCAS_DERIVADO))
    df["duplicado_exacto"] = df.duplicated("texto", keep="first")
    con_texto = set(f.archivo for f in idx.fragmentos)
    sin_texto = [k for k in idx.manifiesto if k not in con_texto]
    extra = {"archivos_indexados": len(idx.manifiesto), "archivos_sin_texto": len(sin_texto),
             "fragmentos": len(df), "duplicados_exactos": int(df["duplicado_exacto"].sum()),
             "fragmentos_derivados": int(df["derivado"].sum())}
    return df.drop(columns="texto"), extra


def figura_recuperacion(cfg: pd.DataFrame, destino: Path) -> None:
    rec = cfg[cfg["modo"] == "recuperacion"].dropna(subset=["hit_pagina"]).sort_values("etiqueta")
    if rec.empty:
        return
    fig, ax = plt.subplots(figsize=(7, 0.55 * len(rec) + 1.4))
    y = range(len(rec))
    alto = 0.38
    for desplaz, col, color, nombre in ((-alto / 2, "hit_pagina", AZUL, "hit@k (página)"),
                                        (alto / 2, "mrr_pagina", NARANJA, "MRR@k (página)")):
        barras = ax.barh([i + desplaz for i in y], rec[col], height=alto - 0.04, color=color, label=nombre)
        ax.bar_label(barras, fmt="%.2f", padding=3, fontsize=8, color=TINTA)
    ax.set_yticks(list(y), rec["etiqueta"])
    ax.set_xlim(0, 1.12)
    ax.invert_yaxis()
    _estilo(ax, "Recuperación por configuración")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(destino / "fig_recuperacion.png", dpi=160)
    plt.close(fig)


def figura_veredictos(casos: pd.DataFrame, destino: Path) -> None:
    resp = casos.dropna(subset=["veredicto"])
    if resp.empty:
        return
    tabla = pd.crosstab(resp["etiqueta"], resp["veredicto"])
    tabla = tabla[[v for v in ORDEN_VEREDICTOS if v in tabla.columns]]
    fig, ax = plt.subplots(figsize=(8, 0.6 * len(tabla) + 1.8))
    izquierda = pd.Series(0, index=tabla.index)
    for v in tabla.columns:
        ax.barh(tabla.index, tabla[v], left=izquierda, color=COLOR_VEREDICTO[v], label=v.replace("_", " "),
                edgecolor="white", linewidth=2)
        izquierda += tabla[v]
    _estilo(ax, "Veredicto automático de las respuestas (nº de casos)")
    ax.invert_yaxis()
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    fig.tight_layout()
    fig.savefig(destino / "fig_veredictos.png", dpi=160)
    plt.close(fig)


def figura_indice(frag: pd.DataFrame, destino: Path) -> None:
    tabla = frag.groupby("asignatura")["derivado"].agg(original=lambda s: (~s).sum(), derivado="sum")
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    ax.barh(tabla.index, tabla["original"], color=AZUL, label="documento original", edgecolor="white", linewidth=2)
    ax.barh(tabla.index, tabla["derivado"], left=tabla["original"], color=NARANJA,
            label="material derivado (transcripción, guion, recopilación)", edgecolor="white", linewidth=2)
    _estilo(ax, "Fragmentos del índice RAG por asignatura y origen")
    ax.invert_yaxis()
    ax.legend(frameon=False, fontsize=8, ncol=2, loc="upper center", bbox_to_anchor=(0.4, -0.1))
    fig.tight_layout()
    fig.savefig(destino / "fig_indice_origen.png", dpi=160)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Análisis de datos del TFM")
    parser.add_argument("--resultados", default=RESULTADOS)
    parser.add_argument("--catalogo", help="academic_index.json de la Central (opcional)")
    parser.add_argument("--config", default=CONFIG_POR_DEFECTO)
    args = parser.parse_args()
    carpeta = Path(args.resultados)
    destino = carpeta / "analisis"
    destino.mkdir(parents=True, exist_ok=True)

    cfg_df, casos = cargar_resultados(carpeta)
    cfg_df.to_csv(destino / "configuraciones.csv", index=False)
    if not casos.empty:
        resp = casos.dropna(subset=["veredicto"])
        if not resp.empty:
            por_tipo = pd.crosstab([resp["etiqueta"], resp["tipo"]], resp["veredicto"])
            por_tipo.to_csv(destino / "veredictos_por_tipo.csv")
            por_conjunto = pd.crosstab([resp["etiqueta"], resp["conjunto"]], resp["veredicto"])
            por_conjunto.to_csv(destino / "veredictos_por_conjunto.csv")
            revision = destino / "revision_humana.csv"
            if revision.exists():  # contiene revisiones hechas a mano: no se regenera
                print(f"Se conserva {revision} (bórralo para generar otra muestra)")
            else:
                muestra = pd.concat(g.sample(min(len(g), MUESTRA_REVISION), random_state=SEMILLA)
                                    for _, g in resp.groupby("etiqueta"))
                muestra = muestra[["etiqueta", "id", "pregunta", "respuesta", "veredicto"]].assign(
                    revision_asistente="", revision_humana="", comentario="")
                muestra.to_csv(revision, index=False, encoding="utf-8-sig")
        casos.drop(columns=["respuesta"]).to_csv(destino / "casos.csv", index=False)
        figura_veredictos(casos, destino)
    figura_recuperacion(cfg_df, destino)

    if args.catalogo:
        cat = metricas_catalogo(Path(args.catalogo))
        cat_tabla = pd.crosstab(cat["asignatura"], cat["tipo"], margins=True, margins_name="total")
        cat_tabla["sin_tema"] = cat.groupby("asignatura")["sin_tema"].sum()
        cat_tabla.loc["total", "sin_tema"] = cat["sin_tema"].sum()
        cat_tabla.to_csv(destino / "catalogo_por_asignatura.csv")

    frag, extra = metricas_indice(cargar_config(args.config))
    frag.groupby("asignatura").agg(fragmentos=("documento", "size"), documentos=("documento", "nunique"),
                                   derivados=("derivado", "sum"), duplicados_exactos=("duplicado_exacto", "sum")
                                   ).to_csv(destino / "indice_por_asignatura.csv")
    figura_indice(frag, destino)
    (destino / "indice_resumen.json").write_text(json.dumps(extra, indent=2), encoding="utf-8")
    print(json.dumps(extra, indent=2))
    print(cfg_df.to_string(index=False))
    print(f"Análisis en {destino}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
