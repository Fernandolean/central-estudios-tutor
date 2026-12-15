"""Genera los gráficos del README (SVG claro y oscuro) en docs/img/.

Las cifras salen de las evaluaciones descritas en el README (apartado Evaluación).
Uso: python docs/graficos.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SALIDA = Path(__file__).parent / "img"

TEMAS = {
    "claro": {"fondo": "#ffffff", "tinta": "#191919", "tinta2": "#666666",
              "eje": "#c2c2c2", "s1": "#257de0", "s2": "#f47230"},
    "oscuro": {"fondo": "#191919", "tinta": "#efefef", "tinta2": "#9c9c9c",
               "eje": "#474747", "s1": "#338ced", "s2": "#e76624"},
}

# (medida, aciertos, total) con RAG y sin RAG, corpus sintético
RAG_VS_SIN = [
    ("Respuestas correctas", (30, 30), (3, 30)),
    ("Abstiene cuando no hay evidencia", (10, 10), (6, 10)),
    ("No inventa datos", (10, 10), (6, 10)),
]
# (medida, aciertos, total) del agente sobre los apuntes reales
APUNTES_REALES = [
    ("Respuestas correctas", 18, 18),
    ("Herramienta correcta", 35, 36),
    ("Cita el documento de referencia", 13, 18),
]


# Mejor velocidad medida (tokens/s) en la RTX 5080 Laptop; True = modelo elegido.
# Fuente: pruebas de Ollama del 21/09 y 10/11/2026 y prueba de Qwen4 en llama.cpp del 09/12/2026.
VELOCIDADES = [
    ("gpt-oss:20b", 112, False),
    ("qwen3:8b", 89, False),
    ("qwen3:30b-a3b", 80, False),
    ("qwen3.5:9b", 67, True),
    ("qwen3-vl:30b-a3b", 64, False),
    ("gemma4:12b", 57, False),
    ("Qwen4-35B-A3B (llama.cpp)", 53, False),
    ("qwen3.6:35b-a3b-opt", 50, True),
]


def velocidades(t: dict, ruta: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 3.4), facecolor=t["fondo"])
    for i, (_, tps, elegido) in enumerate(VELOCIDADES):
        ax.barh(i, tps, height=0.6, color=t["s1"] if elegido else t["eje"])
        ax.text(tps + 1.5, i, f"{tps}" + ("  · en uso" if elegido else ""), va="center",
                fontsize=9, color=t["tinta"], fontweight="bold" if elegido else "normal")
    ax.set_yticks(range(len(VELOCIDADES)), [m for m, _, _ in VELOCIDADES])
    _ejes(ax, t)
    ax.set_xlim(0, 135)
    ax.set_xticks([0, 25, 50, 75, 100, 125], ["0", "25", "50", "75", "100", "125"])
    ax.set_xlabel("tokens por segundo (más es más rápido)", color=t["tinta2"], fontsize=9)
    fig.tight_layout()
    fig.savefig(ruta, facecolor=t["fondo"])
    plt.close(fig)


def _ejes(ax, t: dict) -> None:
    ax.set_facecolor(t["fondo"])
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 25, 50, 75, 100], ["0 %", "25 %", "50 %", "75 %", "100 %"])
    ax.tick_params(colors=t["tinta2"], length=0, labelsize=9)
    ax.tick_params(axis="y", colors=t["tinta"], labelsize=10)
    for lado in ("top", "right", "bottom"):
        ax.spines[lado].set_visible(False)
    ax.spines["left"].set_color(t["eje"])
    ax.xaxis.grid(True, color=t["eje"], linewidth=0.5, alpha=0.5)
    ax.set_axisbelow(True)
    ax.invert_yaxis()


def _etiqueta(ax, y: float, n: int, total: int, t: dict) -> None:
    ax.text(100 * n / total + 1.2, y, f"{n}/{total}", va="center",
            fontsize=9, color=t["tinta"])


def rag_vs_sin(t: dict, ruta: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 2.9), facecolor=t["fondo"])
    alto = 0.36
    for i, (_, con, sin) in enumerate(RAG_VS_SIN):
        for desp, (n, total), color in ((-alto / 2 - 0.02, con, t["s1"]), (alto / 2 + 0.02, sin, t["s2"])):
            ax.barh(i + desp, 100 * n / total, height=alto, color=color)
            _etiqueta(ax, i + desp, n, total, t)
    ax.set_yticks(range(len(RAG_VS_SIN)), [m for m, _, _ in RAG_VS_SIN])
    _ejes(ax, t)
    ax.set_xlim(0, 112)
    ax.legend(["Con RAG (sus apuntes)", "Mismo modelo sin RAG"], loc="lower center",
              bbox_to_anchor=(0.35, 1.0), ncol=2, frameon=False, fontsize=9, labelcolor=t["tinta"])
    fig.tight_layout()
    fig.savefig(ruta, facecolor=t["fondo"])
    plt.close(fig)


def apuntes_reales(t: dict, ruta: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 2.2), facecolor=t["fondo"])
    for i, (_, n, total) in enumerate(APUNTES_REALES):
        ax.barh(i, 100 * n / total, height=0.5, color=t["s1"])
        _etiqueta(ax, i, n, total, t)
    ax.set_yticks(range(len(APUNTES_REALES)), [m for m, _, _ in APUNTES_REALES])
    _ejes(ax, t)
    ax.set_xlim(0, 112)
    fig.tight_layout()
    fig.savefig(ruta, facecolor=t["fondo"])
    plt.close(fig)


def main() -> None:
    SALIDA.mkdir(exist_ok=True)
    plt.rcParams["font.family"] = "DejaVu Sans"  # el SVG guarda el texto como trazos
    for nombre, t in TEMAS.items():
        rag_vs_sin(t, SALIDA / f"rag_vs_sin_rag_{nombre}.svg")
        apuntes_reales(t, SALIDA / f"apuntes_reales_{nombre}.svg")
        velocidades(t, SALIDA / f"velocidad_modelos_{nombre}.svg")


if __name__ == "__main__":
    main()
