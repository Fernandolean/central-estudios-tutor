"""Almacén local de embeddings: una matriz numpy + metadatos en JSON.

Nada de servidor ni base de datos -- para un corpus de unos pocos miles de
fragmentos, una búsqueda por fuerza bruta (producto punto contra toda la
matriz) tarda milisegundos en cualquier CPU moderna, no hace falta un índice
más sofisticado (FAISS, etc.).
"""
import json
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np


@dataclass
class Fragmento:
    texto: str
    archivo: str          # ruta absoluta del archivo original
    asignatura: str
    nombre_mostrar: str    # nombre "bonito" para citar en el chat
    pagina: int | None = None  # página (pdf) o diapositiva (pptx) de origen; None si no aplica


def etiqueta_fuente(frag: Fragmento) -> str:
    """Cómo se cita un fragmento: «nombre (pág. N)» o «(diapositiva N)»."""
    if frag.pagina is None:
        return frag.nombre_mostrar
    sufijo = "diapositiva" if frag.archivo.lower().endswith(".pptx") else "pág."
    return f"{frag.nombre_mostrar} ({sufijo} {frag.pagina})"


class Indice:
    def __init__(self):
        self.fragmentos: list[Fragmento] = []
        self.embeddings: np.ndarray | None = None  # shape (n, dim), normalizada
        # manifiesto[archivo] = (mtime, size) -- para saltar archivos sin cambios al reindexar
        self.manifiesto: dict[str, list[float]] = {}

    def anadir(self, fragmentos: list[Fragmento], vectores: list[list[float]]) -> None:
        if not fragmentos:
            return
        nuevos = np.array(vectores, dtype=np.float32)
        nuevos /= np.linalg.norm(nuevos, axis=1, keepdims=True) + 1e-10
        self.fragmentos.extend(fragmentos)
        self.embeddings = nuevos if self.embeddings is None else np.vstack([self.embeddings, nuevos])

    def quitar_archivo(self, archivo: str) -> None:
        """Elimina del índice todos los fragmentos de un archivo (para poder
        reindexarlo desde cero cuando cambia)."""
        if not self.fragmentos:
            return
        conservar = [i for i, f in enumerate(self.fragmentos) if f.archivo != archivo]
        if len(conservar) == len(self.fragmentos):
            return
        self.fragmentos = [self.fragmentos[i] for i in conservar]
        if self.embeddings is not None:
            self.embeddings = self.embeddings[conservar] if conservar else None

    def buscar(
        self, vector_pregunta: list[float], top_k: int = 6,
        asignaturas: set[str] | None = None,
    ) -> list[tuple[Fragmento, float]]:
        """asignaturas=None (o vacío) busca en todas, como siempre. Si se
        pasa un conjunto no vacío, solo se consideran fragmentos de esas
        asignaturas -- el resto se descarta ANTES de aplicar top_k (no
        después), para no perder resultados relevantes de las asignaturas
        elegidas por culpa de resultados irrelevantes de otras."""
        if self.embeddings is None or len(self.fragmentos) == 0:
            return []
        q = np.array(vector_pregunta, dtype=np.float32)
        q /= np.linalg.norm(q) + 1e-10
        similitudes = self.embeddings @ q
        if asignaturas:
            mascara = np.array([f.asignatura in asignaturas for f in self.fragmentos])
            similitudes = np.where(mascara, similitudes, -np.inf)
        top_idx = np.argsort(-similitudes)[:top_k]
        return [(self.fragmentos[i], float(similitudes[i])) for i in top_idx if similitudes[i] != -np.inf]

    def guardar(self, directorio: str) -> None:
        d = Path(directorio)
        d.mkdir(parents=True, exist_ok=True)
        if self.embeddings is not None:
            np.save(d / "embeddings.npy", self.embeddings)
        (d / "fragmentos.json").write_text(
            json.dumps([asdict(f) for f in self.fragmentos], ensure_ascii=False), encoding="utf-8"
        )
        (d / "manifiesto.json").write_text(
            json.dumps(self.manifiesto, ensure_ascii=False), encoding="utf-8"
        )

    @classmethod
    def cargar(cls, directorio: str) -> "Indice":
        d = Path(directorio)
        idx = cls()
        emb_path = d / "embeddings.npy"
        frag_path = d / "fragmentos.json"
        man_path = d / "manifiesto.json"
        if emb_path.exists() and frag_path.exists():
            idx.embeddings = np.load(emb_path)
            idx.fragmentos = [Fragmento(**f) for f in json.loads(frag_path.read_text(encoding="utf-8"))]
        if man_path.exists():
            idx.manifiesto = json.loads(man_path.read_text(encoding="utf-8"))
        return idx
