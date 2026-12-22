"""Almacén local de embeddings: una matriz numpy + metadatos en JSON.

Persistencia íntegra y transaccional por generaciones (MEJ-10 y MEJ-11):
cada guardado escribe una generación completa en un directorio temporal, valida
dimensiones y finitud, la renombra y actualiza atómicamente el puntero CURRENT
bajo bloqueo de archivo. Así una interrupción conserva siempre la última
generación válida, y los cambios de modelo o parámetros de fragmentación se
detectan mediante meta_indice.json.
"""
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import uuid

import numpy as np

try:
    import fcntl
except ImportError:  # pragma: no cover (Windows nativo sin WSL)
    fcntl = None

ESQUEMA_INDICE = 2
EXTRACTOR_VERSION = "1.0"
CHUNKER_VERSION = "1.1"
GENERACIONES_RESPALDO = 2  # generación activa + 1 anterior para recuperación


class IndiceError(ValueError):
    """Error base de integridad o compatibilidad del índice."""


class IndiceIncompatibleError(IndiceError):
    """El índice en disco no corresponde al modelo o configuración actuales."""


class IndiceCorruptoError(IndiceError):
    """El índice en disco tiene archivos dañados o matriz desalineada."""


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


def id_documento(frag: Fragmento) -> str:
    """Identificador estable del documento dentro de la biblioteca (MEJ-16)."""
    clave = f"{frag.asignatura}|{frag.nombre_mostrar}".encode("utf-8")
    return "doc_" + hashlib.sha1(clave).hexdigest()[:12]


def id_fragmento(frag: Fragmento) -> str:
    """Identificador estable y verificable del fragmento (MEJ-16)."""
    clave = f"{frag.asignatura}|{frag.nombre_mostrar}|{frag.pagina}|{frag.texto[:120]}".encode("utf-8")
    return "frag_" + hashlib.sha1(clave).hexdigest()[:12]


@contextmanager
def _bloqueo_indice(directorio: Path):
    directorio.mkdir(parents=True, exist_ok=True)
    if fcntl is None:
        yield
        return
    lock_path = directorio / ".index.lock"
    with open(lock_path, "a+", encoding="utf-8") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def _validar_matriz(fragmentos: list[Fragmento], embeddings: np.ndarray | None) -> None:
    if not fragmentos:
        if embeddings is not None and len(embeddings) != 0:
            raise IndiceCorruptoError("Índice sin fragmentos pero con filas de embeddings.")
        return
    if embeddings is None:
        raise IndiceCorruptoError(f"Falta embeddings.npy para {len(fragmentos)} fragmentos.")
    if embeddings.ndim != 2:
        raise IndiceCorruptoError(f"La matriz de embeddings debe ser 2D, tiene forma {embeddings.shape}.")
    if embeddings.shape[0] != len(fragmentos):
        raise IndiceCorruptoError(
            f"Matriz desalineada: {embeddings.shape[0]} vectores frente a {len(fragmentos)} fragmentos."
        )
    if embeddings.shape[1] == 0:
        raise IndiceCorruptoError("La dimensión de los embeddings es 0.")
    if not np.all(np.isfinite(embeddings)):
        raise IndiceCorruptoError("La matriz de embeddings contiene valores NaN o infinitos.")


def _cargar_directorio_generacion(d: Path) -> "Indice":
    frag_path = d / "fragmentos.json"
    emb_path = d / "embeddings.npy"
    man_path = d / "manifiesto.json"
    meta_path = d / "meta_indice.json"

    idx = Indice()
    if frag_path.exists():
        try:
            crudos = json.loads(frag_path.read_text(encoding="utf-8"))
            if not isinstance(crudos, list):
                raise IndiceCorruptoError("fragmentos.json no contiene una lista.")
            idx.fragmentos = [Fragmento(**f) for f in crudos]
        except (OSError, ValueError, TypeError) as e:
            raise IndiceCorruptoError(f"No se pudo leer fragmentos.json: {e}") from e

    if emb_path.exists():
        try:
            idx.embeddings = np.load(emb_path, allow_pickle=False)
        except Exception as e:
            raise IndiceCorruptoError(f"No se pudo leer embeddings.npy: {e}") from e

    _validar_matriz(idx.fragmentos, idx.embeddings)
    if not idx.fragmentos:
        idx.embeddings = None

    if man_path.exists():
        try:
            man = json.loads(man_path.read_text(encoding="utf-8"))
            if not isinstance(man, dict):
                raise IndiceCorruptoError("manifiesto.json no contiene un objeto.")
            idx.manifiesto = man
        except (OSError, ValueError) as e:
            raise IndiceCorruptoError(f"No se pudo leer manifiesto.json: {e}") from e

    if meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if not isinstance(meta, dict):
                raise IndiceCorruptoError("meta_indice.json no contiene un objeto.")
            idx.meta = meta
        except (OSError, ValueError) as e:
            raise IndiceCorruptoError(f"No se pudo leer meta_indice.json: {e}") from e
    elif idx.fragmentos:
        idx.es_legado = True

    dim_meta = idx.meta.get("dimension")
    if idx.embeddings is not None and dim_meta is not None and idx.embeddings.shape[1] != dim_meta:
        raise IndiceCorruptoError(
            f"Dimensión incoherente: embeddings tiene {idx.embeddings.shape[1]} y meta_indice.json dice {dim_meta}."
        )
    return idx


class Indice:
    def __init__(self, meta: dict | None = None):
        self.fragmentos: list[Fragmento] = []
        self.embeddings: np.ndarray | None = None  # shape (n, dim), normalizada
        # manifiesto[archivo] = {"mtime": ..., "size": ..., "sha256": ...} (o [mtime, size] legado)
        self.manifiesto: dict[str, dict | list[float]] = {}
        self.meta: dict = dict(meta) if meta else {}
        self.es_legado: bool = False

    def configurar_meta(
        self,
        modelo_embeddings: str,
        tam_chunk: int,
        solape_chunk: int,
        modelo_digest: str | None = None,
    ) -> None:
        self.meta.update({
            "esquema": ESQUEMA_INDICE,
            "modelo_embeddings": modelo_embeddings,
            "modelo_digest": modelo_digest,
            "normalizado": "l2",
            "tam_chunk": tam_chunk,
            "solape_chunk": solape_chunk,
            "extractor_version": EXTRACTOR_VERSION,
            "chunker_version": CHUNKER_VERSION,
        })
        if self.embeddings is not None:
            self.meta["dimension"] = int(self.embeddings.shape[1])
        self.es_legado = False

    def verificar_compatibilidad(
        self,
        modelo_embeddings: str,
        tam_chunk: int | None = None,
        solape_chunk: int | None = None,
        modelo_digest: str | None = None,
    ) -> list[str]:
        """Devuelve lista de motivos de incompatibilidad (vacía si es compatible)."""
        if not self.fragmentos and not self.meta:
            return []
        motivos: list[str] = []
        if self.es_legado or not self.meta:
            motivos.append(
                "Índice antiguo sin meta_indice.json (esquema v1). "
                "Ejecuta 'python -m rag.indexar --reset' para migrarlo."
            )
            return motivos
        if self.meta.get("esquema") != ESQUEMA_INDICE:
            motivos.append(
                f"Versión de esquema distinta ({self.meta.get('esquema')} != {ESQUEMA_INDICE})."
            )
        modelo_guardado = self.meta.get("modelo_embeddings")
        if modelo_guardado and modelo_guardado != modelo_embeddings:
            motivos.append(
                f"Modelo de embeddings incompatible: índice creado con '{modelo_guardado}', "
                f"configuración actual usa '{modelo_embeddings}'."
            )
        digest_guardado = self.meta.get("modelo_digest")
        if digest_guardado and modelo_digest and digest_guardado != modelo_digest:
            motivos.append(
                f"Digest del modelo '{modelo_embeddings}' cambió ({digest_guardado[:12]} != {modelo_digest[:12]})."
            )
        if tam_chunk is not None and self.meta.get("tam_chunk") not in (None, tam_chunk):
            motivos.append(
                f"tam_chunk cambió ({self.meta.get('tam_chunk')} -> {tam_chunk})."
            )
        if solape_chunk is not None and self.meta.get("solape_chunk") not in (None, solape_chunk):
            motivos.append(
                f"solape_chunk cambió ({self.meta.get('solape_chunk')} -> {solape_chunk})."
            )
        if self.meta.get("extractor_version") not in (None, EXTRACTOR_VERSION):
            motivos.append(
                f"Versión de extractor cambió ({self.meta.get('extractor_version')} -> {EXTRACTOR_VERSION})."
            )
        if self.meta.get("chunker_version") not in (None, CHUNKER_VERSION):
            motivos.append(
                f"Versión de fragmentación cambió ({self.meta.get('chunker_version')} -> {CHUNKER_VERSION})."
            )
        if self.embeddings is not None and self.meta.get("dimension") is not None:
            if self.embeddings.shape[1] != self.meta["dimension"]:
                motivos.append(
                    f"Dimensión de matriz ({self.embeddings.shape[1]}) != metadatos ({self.meta['dimension']})."
                )
        return motivos

    def asegurar_compatibilidad(
        self,
        modelo_embeddings: str,
        tam_chunk: int | None = None,
        solape_chunk: int | None = None,
        modelo_digest: str | None = None,
    ) -> None:
        motivos = self.verificar_compatibilidad(modelo_embeddings, tam_chunk, solape_chunk, modelo_digest)
        if motivos:
            raise IndiceIncompatibleError(
                "Índice incompatible: " + " ".join(motivos) + " Reindexa con 'python -m rag.indexar --reset'."
            )

    def anadir(self, fragmentos: list[Fragmento], vectores: list[list[float]]) -> None:
        if not fragmentos:
            return
        if len(fragmentos) != len(vectores):
            raise ValueError(f"Número de fragmentos ({len(fragmentos)}) != número de vectores ({len(vectores)}).")
        nuevos = np.array(vectores, dtype=np.float32)
        if nuevos.ndim != 2 or nuevos.shape[1] == 0:
            raise ValueError(f"Vectores inválidos con forma {nuevos.shape}.")
        if not np.all(np.isfinite(nuevos)):
            raise ValueError("Los vectores contienen valores NaN o infinitos.")
        if self.embeddings is not None and nuevos.shape[1] != self.embeddings.shape[1]:
            raise IndiceIncompatibleError(
                f"Dimensión de embeddings incompatible ({nuevos.shape[1]} != {self.embeddings.shape[1]})."
            )
        nuevos = nuevos / (np.linalg.norm(nuevos, axis=1, keepdims=True) + 1e-10)
        self.fragmentos.extend(fragmentos)
        self.embeddings = nuevos if self.embeddings is None else np.vstack([self.embeddings, nuevos])
        if self.meta:
            self.meta["dimension"] = int(self.embeddings.shape[1])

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
        if q.ndim != 1 or q.shape[0] != self.embeddings.shape[1] or not np.all(np.isfinite(q)):
            raise IndiceIncompatibleError(
                f"Vector de consulta incompatible (forma {q.shape}, esperada ({self.embeddings.shape[1]},))."
            )
        q = q / (np.linalg.norm(q) + 1e-10)
        similitudes = self.embeddings @ q
        if asignaturas:
            mascara = np.array([f.asignatura in asignaturas for f in self.fragmentos])
            similitudes = np.where(mascara, similitudes, -np.inf)
        top_idx = np.argsort(-similitudes)[:top_k]
        return [(self.fragmentos[i], float(similitudes[i])) for i in top_idx if similitudes[i] != -np.inf]

    def obtener_fragmento(self, frag_id: str) -> Fragmento | None:
        return next((f for f in self.fragmentos if id_fragmento(f) == frag_id), None)

    def obtener_archivo_documento(self, doc_id: str) -> Fragmento | None:
        return next((f for f in self.fragmentos if id_documento(f) == doc_id), None)

    def guardar(self, directorio: str | Path) -> None:
        """Persistencia atómica por generaciones: escribe en una carpeta temporal,
        valida la integridad y cambia el puntero CURRENT mediante os.replace()."""
        d = Path(directorio)
        _validar_matriz(self.fragmentos, self.embeddings)
        if not self.fragmentos:
            self.embeddings = None

        meta_guardar = {
            "esquema": ESQUEMA_INDICE,
            "normalizado": "l2",
            "extractor_version": EXTRACTOR_VERSION,
            "chunker_version": CHUNKER_VERSION,
            **self.meta,
            "dimension": int(self.embeddings.shape[1]) if self.embeddings is not None else self.meta.get("dimension"),
            "n_fragmentos": len(self.fragmentos),
            "actualizado_en": datetime.now().isoformat(timespec="seconds"),
        }

        with _bloqueo_indice(d):
            gen_id = f"gen_{datetime.now():%Y%m%d_%H%M%S}_{uuid.uuid4().hex[:8]}"
            staging = d / f".tmp_{gen_id}"
            final_gen = d / gen_id
            staging.mkdir(parents=True, exist_ok=True)
            tmp_current = d / f".CURRENT.{uuid.uuid4().hex[:8]}.tmp"
            try:
                if self.embeddings is not None:
                    np.save(staging / "embeddings.npy", self.embeddings)
                (staging / "fragmentos.json").write_text(
                    json.dumps([asdict(f) for f in self.fragmentos], ensure_ascii=False), encoding="utf-8"
                )
                (staging / "manifiesto.json").write_text(
                    json.dumps(self.manifiesto, ensure_ascii=False), encoding="utf-8"
                )
                (staging / "meta_indice.json").write_text(
                    json.dumps(meta_guardar, ensure_ascii=False, indent=2), encoding="utf-8"
                )
                os.replace(staging, final_gen)
                tmp_current.write_text(gen_id + "\n", encoding="utf-8")
                os.replace(tmp_current, d / "CURRENT")
            except Exception:
                shutil.rmtree(staging, ignore_errors=True)
                shutil.rmtree(final_gen, ignore_errors=True)
                tmp_current.unlink(missing_ok=True)
                raise

            # Mantener la generación activa + respaldo anterior; podar las más viejas
            generaciones = sorted(
                (p for p in d.iterdir() if p.is_dir() and p.name.startswith("gen_")),
                key=lambda p: p.name,
                reverse=True,
            )
            for vieja in generaciones[GENERACIONES_RESPALDO:]:
                if vieja.name != gen_id:
                    shutil.rmtree(vieja, ignore_errors=True)

        self.meta = meta_guardar
        self.es_legado = False

    @classmethod
    def existe(cls, directorio: str | Path) -> bool:
        d = Path(directorio)
        if (d / "CURRENT").is_file():
            return True
        return (d / "embeddings.npy").is_file() and (d / "fragmentos.json").is_file()

    @classmethod
    def generaciones_validas(cls, directorio: str | Path) -> list[Path]:
        d = Path(directorio)
        if not d.is_dir():
            return []
        return sorted(
            (p for p in d.iterdir() if p.is_dir() and p.name.startswith("gen_")),
            key=lambda p: p.name,
            reverse=True,
        )

    @classmethod
    def cargar(cls, directorio: str | Path, recuperar: bool = False) -> "Indice":
        """Carga la generación apuntada por CURRENT (o formato legado v1 en raíz).
        Si la generación activa está dañada, lanza IndiceCorruptoError salvo que
        recuperar=True, en cuyo caso intenta caer a la generación válida previa."""
        d = Path(directorio)
        current_path = d / "CURRENT"
        if current_path.is_file():
            gen_name = current_path.read_text(encoding="utf-8").strip()
            gen_dir = d / gen_name
            try:
                if not gen_name or not gen_dir.is_dir():
                    raise IndiceCorruptoError(f"La generación '{gen_name}' referenciada por CURRENT no existe.")
                return _cargar_directorio_generacion(gen_dir)
            except IndiceCorruptoError:
                if not recuperar:
                    raise
                for candidata in cls.generaciones_validas(d):
                    if candidata.name == gen_name:
                        continue
                    try:
                        return _cargar_directorio_generacion(candidata)
                    except IndiceCorruptoError:
                        continue
                raise

        # Compatibilidad con índices v1 guardados directamente en la raíz
        if (d / "embeddings.npy").exists() or (d / "fragmentos.json").exists() or (d / "manifiesto.json").exists():
            return _cargar_directorio_generacion(d)
        return cls()
