"""Recorre las carpetas de asignatura configuradas, extrae texto de cada
apunte (pdf/docx/pptx/txt/md/html), lo trocea, lo embebe vía Ollama y guarda
el resultado de forma atómica en rag.indice_path.

Uso:
    python -m rag.indexar
    python -m rag.indexar --dry-run   # muestra cambios sin modificar el índice
    python -m rag.indexar --reset     # ignora el índice existente, reindexa todo

Resiliencia incremental (MEJ-12):
- Comprueba que la raíz sea accesible antes de tocar nada.
- Una carpeta de asignatura ausente o con error de lectura nunca provoca la
  poda de sus fragmentos guardados: solo se eliminan archivos confirmados como
  inexistentes tras un recorrido completo sin errores.
- Un fallo al extraer o embeber un archivo conserva intacta su versión previa.
- Registra SHA-256 de contenido además de mtime/tamaño.
"""
import argparse
import hashlib
import sys
import time
from pathlib import Path

import requests

from pipeline.utils import ConfigError, cargar_config, get_logger
from .catalogo import carpetas_asignaturas, modelo_instalado
from .chunk import trocear
from .embeddings import embeber
from .extract import extraer_paginas
from .store import Fragmento, Indice, IndiceError

log = get_logger("rag.indexar")
CONFIG_POR_DEFECTO = str(Path(__file__).resolve().parent.parent / "config.yaml")

# Alias exportado por compatibilidad con scripts externos
ASIGNATURAS = carpetas_asignaturas()

EXTENSIONES = {".pdf", ".docx", ".pptx", ".txt", ".md", ".html"}

DESCARTAR_DIR_EXACTO = {
    ".claude", "extracted", "_extraidos", "_fuentes_txt",
    "__pycache__", ".git", "node_modules", "simulador",
}
DESCARTAR_DIR_SUBCADENA = {"duplicad", "borrador"}


def _dir_descartado(nombre: str) -> bool:
    n = nombre.lower()
    if n in DESCARTAR_DIR_EXACTO:
        return True
    return any(s in n for s in DESCARTAR_DIR_SUBCADENA)


def listar_archivos(carpeta_asignatura: Path):
    for f in sorted(carpeta_asignatura.rglob("*")):
        if not f.is_file():
            continue
        if f.suffix.lower() not in EXTENSIONES:
            continue
        rel = f.relative_to(carpeta_asignatura)
        if any(_dir_descartado(parte) for parte in rel.parts[:-1]):
            continue
        yield f


def clave_manifiesto(path: Path) -> str:
    return str(path.resolve())


def sha256_archivo(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for bloque in iter(lambda: f.read(65536), b""):
            h.update(bloque)
    return h.hexdigest()


def firma_archivo(path: Path, calcular_hash: bool = True) -> dict:
    st = path.stat()
    firma: dict = {"mtime": st.st_mtime, "size": st.st_size}
    if calcular_hash:
        firma["sha256"] = sha256_archivo(path)
    return firma


def _firma_coincide_rapida(guardada, mtime: float, size: int) -> bool:
    if isinstance(guardada, dict):
        return guardada.get("mtime") == mtime and guardada.get("size") == size
    if isinstance(guardada, list) and len(guardada) == 2:
        return guardada[0] == mtime and guardada[1] == size
    return False


def obtener_digest_modelo(modelo: str, host: str, timeout: float = 3.0) -> str | None:
    try:
        resp = requests.get(f"{host.rstrip('/')}/api/tags", timeout=timeout)
        resp.raise_for_status()
        for m in resp.json().get("models", []):
            if isinstance(m, dict) and modelo_instalado(modelo, [m.get("name", "")]):
                return m.get("digest")
    except Exception:
        return None
    return None


def _pertenece_a(clave: str, carpetas: list[Path]) -> bool:
    p = Path(clave)
    for c in carpetas:
        try:
            p.relative_to(c)
            return True
        except ValueError:
            continue
    return False


def indexar(
    cfg: dict,
    reset: bool = False,
    dry_run: bool = False,
    embeber_fn=None,
    digest_fn=None,
) -> dict:
    """Ejecuta el indexado incremental (o en modo --dry-run) y devuelve un resumen."""
    rcfg = cfg["rag"]
    raiz = Path(cfg["farmacia3"]["raiz"])
    if not raiz.is_dir():
        raise FileNotFoundError(
            f"La carpeta raíz de apuntes no es accesible: {raiz}. No se modifica el índice guardado."
        )

    modelo_emb = rcfg["modelo_embeddings"]
    host = cfg["ollama"]["host"]
    tam_chunk = rcfg.get("tam_chunk", 1500)
    solape = rcfg.get("solape_chunk", 200)
    max_paginas_pdf = rcfg.get("max_paginas_pdf", 200)
    asignaturas = carpetas_asignaturas(cfg)
    embeber_fn = embeber_fn or (lambda textos: embeber(textos, modelo_emb, host))
    digest_fn = digest_fn or (lambda: obtener_digest_modelo(modelo_emb, host))
    modelo_digest = None if dry_run else digest_fn()

    idx = Indice() if reset else Indice.cargar(rcfg["indice_path"])
    if not reset and idx.fragmentos:
        idx.asegurar_compatibilidad(
            modelo_emb, tam_chunk=tam_chunk, solape_chunk=solape, modelo_digest=modelo_digest
        )
    idx.configurar_meta(modelo_emb, tam_chunk=tam_chunk, solape_chunk=solape, modelo_digest=modelo_digest)

    t0 = time.time()
    resumen = {
        "dry_run": dry_run,
        "anadidos": [],
        "actualizados": [],
        "sin_cambios": 0,
        "eliminados": [],
        "errores": [],
        "asignaturas_inaccesibles": [],
        "fragmentos_nuevos": 0,
        "total_fragmentos": len(idx.fragmentos),
    }

    claves_vistas: set[str] = set()
    carpetas_inaccesibles: list[Path] = []

    for asignatura in asignaturas:
        carpeta = (raiz / asignatura).resolve()
        if not carpeta.is_dir():
            log.warning("Carpeta de asignatura no accesible (%s): se protegen sus entradas actuales.", carpeta)
            resumen["asignaturas_inaccesibles"].append(asignatura)
            carpetas_inaccesibles.append(carpeta)
            continue

        try:
            archivos = list(listar_archivos(carpeta))
        except OSError as e:
            log.error("Error recorriendo %s: %s (no se podarán sus entradas).", carpeta, e)
            resumen["asignaturas_inaccesibles"].append(asignatura)
            carpetas_inaccesibles.append(carpeta)
            continue

        for archivo in archivos:
            clave = clave_manifiesto(archivo)
            claves_vistas.add(clave)
            try:
                st = archivo.stat()
            except OSError as e:
                log.warning("No se pudo leer stat de %s: %s (se conserva versión previa).", archivo, e)
                resumen["errores"].append({"archivo": str(archivo), "error": str(e)})
                continue

            guardada = idx.manifiesto.get(clave)
            if guardada is not None and _firma_coincide_rapida(guardada, st.st_mtime, st.st_size):
                resumen["sin_cambios"] += 1
                continue

            try:
                hash_actual = sha256_archivo(archivo)
            except OSError as e:
                log.warning("No se pudo leer %s: %s (se conserva versión previa).", archivo, e)
                resumen["errores"].append({"archivo": str(archivo), "error": str(e)})
                continue

            # Mismo contenido aunque cambió el mtime (p. ej. copia/sincronización): actualizar firma sin re-embeber
            if isinstance(guardada, dict) and guardada.get("sha256") == hash_actual:
                if not dry_run:
                    idx.manifiesto[clave] = {"mtime": st.st_mtime, "size": st.st_size, "sha256": hash_actual}
                resumen["sin_cambios"] += 1
                continue

            rel_mostrar = archivo.relative_to(raiz.resolve()).as_posix()
            if dry_run:
                (resumen["actualizados"] if guardada is not None else resumen["anadidos"]).append(rel_mostrar)
                continue

            # Extraer y embeber ANTES de quitar la versión anterior: si falla, el índice conserva la previa
            try:
                trozos_con_pagina = [
                    (pagina, trozo)
                    for pagina, texto_pagina in extraer_paginas(archivo, max_paginas_pdf=max_paginas_pdf)
                    for trozo in trocear(texto_pagina, tam_chunk, solape)
                ]
                vectores = embeber_fn([t for _, t in trozos_con_pagina]) if trozos_con_pagina else []
            except Exception as e:
                log.error("Fallo indexando %s: %s (se conserva la versión previa del documento).", archivo, e)
                resumen["errores"].append({"archivo": rel_mostrar, "error": f"{type(e).__name__}: {e}"})
                continue

            idx.quitar_archivo(clave)
            if trozos_con_pagina:
                fragmentos = [
                    Fragmento(
                        texto=trozo, archivo=clave, asignatura=asignatura,
                        nombre_mostrar=rel_mostrar, pagina=pagina,
                    )
                    for pagina, trozo in trozos_con_pagina
                ]
                idx.anadir(fragmentos, vectores)
                resumen["fragmentos_nuevos"] += len(trozos_con_pagina)
            idx.manifiesto[clave] = {"mtime": st.st_mtime, "size": st.st_size, "sha256": hash_actual}
            (resumen["actualizados"] if guardada is not None else resumen["anadidos"]).append(rel_mostrar)
            log.info("[%s] %s -> %d fragmentos", asignatura, archivo.name, len(trozos_con_pagina))

    # Podar SOLO archivos confirmados como borrados fuera de carpetas inaccesibles
    claves_borradas = sorted(set(idx.manifiesto.keys()) - claves_vistas)
    for clave in claves_borradas:
        if _pertenece_a(clave, carpetas_inaccesibles):
            continue
        if Path(clave).exists():
            continue
        resumen["eliminados"].append(clave)
        if not dry_run:
            idx.quitar_archivo(clave)
            del idx.manifiesto[clave]
            log.info("Archivo ya no existe, eliminado del índice: %s", clave)

    if not dry_run:
        idx.guardar(rcfg["indice_path"])
    resumen["total_fragmentos"] = len(idx.fragmentos)
    resumen["duracion_s"] = round(time.time() - t0, 2)
    return resumen


def main() -> int:
    parser = argparse.ArgumentParser(description="Indexa los apuntes configurados para el chat local (RAG)")
    parser.add_argument("--config", default=CONFIG_POR_DEFECTO)
    parser.add_argument("--reset", action="store_true", help="Ignora el índice existente y reindexa todo")
    parser.add_argument("--dry-run", action="store_true", help="Inspecciona los cambios sin modificar el índice")
    args = parser.parse_args()

    try:
        cfg = cargar_config(args.config)
        res = indexar(cfg, reset=args.reset, dry_run=args.dry_run)
    except (ConfigError, IndiceError, FileNotFoundError) as e:
        log.error("%s", e)
        return 1

    if args.dry_run:
        print(
            f"[dry-run] Añadir: {len(res['anadidos'])}, actualizar: {len(res['actualizados'])}, "
            f"sin cambios: {res['sin_cambios']}, eliminar: {len(res['eliminados'])}, "
            f"carpetas inaccesibles: {len(res['asignaturas_inaccesibles'])}."
        )
        for etiqueta, lista in (("+", res["anadidos"]), ("~", res["actualizados"]), ("-", res["eliminados"])):
            for item in lista[:30]:
                print(f"  {etiqueta} {item}")
        return 0

    log.info(
        "Listo en %.1f s. Añadidos: %d, actualizados: %d (%d fragmentos nuevos), sin cambios: %d, "
        "eliminados: %d, errores: %d. Total en índice: %d fragmentos.",
        res["duracion_s"], len(res["anadidos"]), len(res["actualizados"]), res["fragmentos_nuevos"],
        res["sin_cambios"], len(res["eliminados"]), len(res["errores"]), res["total_fragmentos"],
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
