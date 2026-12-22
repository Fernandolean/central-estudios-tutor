"""Estrategias comparables de recuperación (MEJ-15): vectorial, léxica (BM25) e híbrida (RRF).

Sin dependencias nuevas (solo stdlib + NumPy). Permite comparar sobre el mismo
índice y presupuesto de contexto la línea base vectorial frente a BM25 (muy útil
para códigos de receptores, enzimas, siglas y cifras como TR-7, CYP9Z1 o 6,3) y
su combinación mediante Reciprocal Rank Fusion (RRF), más diversificación por
documento para que un único archivo no acapare todo el top_k.

Nota: las puntuaciones (coseno, BM25 o RRF) ordenan relevancia relativa; nunca
deben interpretarse como una probabilidad de veracidad.
"""
from collections import Counter
import math
import re
import unicodedata

import numpy as np

from .store import Fragmento, Indice

MODOS_BUSQUEDA = ("vectorial", "lexica", "hibrida")
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-.,][a-z0-9]+)*")
_STOPWORDS_ES = {
    "el", "la", "los", "las", "un", "una", "unos", "unas", "de", "del", "al", "en", "con",
    "por", "para", "que", "como", "cual", "cuales", "que", "es", "son", "se", "su", "sus",
    "y", "o", "a", "sobre", "entre", "sin", "mas", "pero", "si", "no", "lo", "le", "les",
}


def tokenizar_tecnico(texto: str) -> list[str]:
    """Normaliza tildes y conserva términos técnicos, códigos con guion y cifras
    decimales (p. ej. 'TR-7', 'CYP9Z1', '6,3' -> '6.3')."""
    norm = "".join(c for c in unicodedata.normalize("NFKD", (texto or "").lower()) if not unicodedata.combining(c))
    norm = norm.replace(",", ".")
    tokens = []
    for tok in _TOKEN_RE.findall(norm):
        if len(tok) <= 1 and not tok.isdigit():
            continue
        if tok in _STOPWORDS_ES:
            continue
        tokens.append(tok)
        # También indexa las partes de códigos con guion ('tr-7' -> 'tr', '7')
        if "-" in tok:
            for parte in tok.split("-"):
                if parte and parte not in _STOPWORDS_ES:
                    tokens.append(parte)
    return tokens


def puntuar_bm25(
    consulta: str,
    fragmentos: list[Fragmento],
    mascara: np.ndarray | None = None,
    k1: float = 1.5,
    b: float = 0.75,
) -> np.ndarray:
    """Puntuación BM25 exacta sobre los fragmentos en memoria."""
    n_docs = len(fragmentos)
    scores = np.zeros(n_docs, dtype=np.float32)
    if n_docs == 0:
        return scores
    q_tokens = list(dict.fromkeys(tokenizar_tecnico(consulta)))
    if not q_tokens:
        return scores

    docs_tokens = [tokenizar_tecnico(f.texto) for f in fragmentos]
    longitudes = np.array([len(t) for t in docs_tokens], dtype=np.float32)
    avgdl = float(longitudes.mean()) if n_docs else 1.0
    avgdl = max(avgdl, 1.0)

    df: Counter[str] = Counter()
    tf_docs: list[Counter[str]] = []
    q_set = set(q_tokens)
    for toks in docs_tokens:
        c = Counter(t for t in toks if t in q_set)
        tf_docs.append(c)
        for term in c:
            df[term] += 1

    for i, c in enumerate(tf_docs):
        if mascara is not None and not mascara[i]:
            scores[i] = -np.inf
            continue
        if not c:
            continue
        dl = float(longitudes[i])
        total = 0.0
        for term, tf in c.items():
            idf = math.log(1.0 + (n_docs - df[term] + 0.5) / (df[term] + 0.5))
            denom = tf + k1 * (1.0 - b + b * dl / avgdl)
            total += idf * (tf * (k1 + 1.0) / denom)
        scores[i] = total
    return scores


def diversificar_por_documento(
    resultados: list[tuple[Fragmento, float]],
    top_k: int,
    max_por_doc: int = 2,
) -> list[tuple[Fragmento, float]]:
    """Evita que un único archivo (p. ej. una recopilación o transcripción larga)
    monopolice todos los huecos del top_k, completando luego si faltan candidatos."""
    if max_por_doc <= 0 or len(resultados) <= top_k:
        return resultados[:top_k]
    elegidos: list[tuple[Fragmento, float]] = []
    reserva: list[tuple[Fragmento, float]] = []
    conteo: Counter[str] = Counter()
    for frag, score in resultados:
        if conteo[frag.nombre_mostrar] < max_por_doc:
            elegidos.append((frag, score))
            conteo[frag.nombre_mostrar] += 1
            if len(elegidos) >= top_k:
                return elegidos
        else:
            reserva.append((frag, score))
    return (elegidos + reserva)[:top_k]


def buscar_indice(
    indice: Indice,
    consulta: str,
    vector_pregunta: list[float] | None = None,
    top_k: int = 6,
    asignaturas: set[str] | None = None,
    modo: str = "vectorial",
    max_por_doc: int = 0,
    peso_vec: float = 0.7,
    peso_lex: float = 0.3,
    k_rrf: int = 60,
) -> list[tuple[Fragmento, float]]:
    """Punto de entrada unificado para búsqueda vectorial, léxica (BM25) o híbrida (RRF)."""
    if modo not in MODOS_BUSQUEDA:
        raise ValueError(f"Modo de búsqueda no válido: {modo}. Usa: {', '.join(MODOS_BUSQUEDA)}")
    if not indice.fragmentos:
        return []

    k_candidatos = max(top_k * 3, top_k) if max_por_doc > 0 else top_k

    if modo == "vectorial":
        if vector_pregunta is None:
            raise ValueError("El modo vectorial requiere vector_pregunta.")
        res = indice.buscar(vector_pregunta, top_k=k_candidatos, asignaturas=asignaturas)
        return diversificar_por_documento(res, top_k, max_por_doc) if max_por_doc > 0 else res

    mascara = (
        np.array([f.asignatura in asignaturas for f in indice.fragmentos], dtype=bool)
        if asignaturas else None
    )
    scores_lex = puntuar_bm25(consulta, indice.fragmentos, mascara=mascara)

    if modo == "lexica":
        orden = np.argsort(-scores_lex)
        res = [
            (indice.fragmentos[i], float(scores_lex[i]))
            for i in orden[:k_candidatos]
            if scores_lex[i] > 0 and np.isfinite(scores_lex[i])
        ]
        return diversificar_por_documento(res, top_k, max_por_doc) if max_por_doc > 0 else res

    # Híbrida: RRF sobre el ranking denso + ranking léxico BM25
    if vector_pregunta is None or indice.embeddings is None:
        raise ValueError("El modo híbrido requiere índice con embeddings y vector_pregunta.")
    q = np.array(vector_pregunta, dtype=np.float32)
    q = q / (np.linalg.norm(q) + 1e-10)
    sims_vec = indice.embeddings @ q
    if mascara is not None:
        sims_vec = np.where(mascara, sims_vec, -np.inf)

    orden_vec = [int(i) for i in np.argsort(-sims_vec) if np.isfinite(sims_vec[i])]
    orden_lex = [int(i) for i in np.argsort(-scores_lex) if np.isfinite(scores_lex[i]) and scores_lex[i] > 0]

    rrf: dict[int, float] = {}
    for rank, idx_i in enumerate(orden_vec[: max(k_candidatos * 4, 40)], start=1):
        rrf[idx_i] = rrf.get(idx_i, 0.0) + peso_vec / (k_rrf + rank)
    for rank, idx_i in enumerate(orden_lex[: max(k_candidatos * 4, 40)], start=1):
        rrf[idx_i] = rrf.get(idx_i, 0.0) + peso_lex / (k_rrf + rank)

    orden_final = sorted(rrf.items(), key=lambda par: (-par[1], -float(sims_vec[par[0]])))
    res = [(indice.fragmentos[i], round(score, 6)) for i, score in orden_final[:k_candidatos]]
    return diversificar_por_documento(res, top_k, max_por_doc) if max_por_doc > 0 else res
