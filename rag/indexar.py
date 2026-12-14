"""Recorre las carpetas de asignatura de FARMACIA3, extrae texto de cada
apunte (pdf/docx/pptx/txt/md/html), lo trocea, lo embebe con bge-m3 vía
Ollama y guarda el resultado en rag.indice_path.

Uso:
    python -m rag.indexar

Incremental: si un archivo no ha cambiado (mismo tamaño y fecha de
modificación) desde la última vez, no se vuelve a extraer ni embeber.

    python -m rag.indexar --reset   # ignora el índice existente, reindexa todo
"""
import argparse
import sys
import time
from pathlib import Path

from pipeline.utils import cargar_config, get_logger
from .extract import extraer_paginas
from .chunk import trocear
from .embeddings import embeber
from .store import Indice, Fragmento

log = get_logger("rag.indexar")
CONFIG_POR_DEFECTO = str(Path(__file__).resolve().parent.parent / "config.yaml")

ASIGNATURAS = [
    "01_Química Farmacéutica",
    "02_Bioquímica Clínica",
    "03_Farmacología",
    "04_Metodología de la Investigación",
    "05_Microbiología y Parasitología Clínica",
    "06_Tecnología Farmacéutica",
]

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


def firma_archivo(path: Path) -> list[float]:
    st = path.stat()
    return [st.st_mtime, st.st_size]


def main():
    parser = argparse.ArgumentParser(description="Indexa FARMACIA3 para el chat local (RAG)")
    parser.add_argument("--config", default=CONFIG_POR_DEFECTO)
    parser.add_argument("--reset", action="store_true", help="Ignora el índice existente y reindexa todo")
    args = parser.parse_args()

    cfg = cargar_config(args.config)
    rcfg = cfg["rag"]
    raiz = Path(cfg["farmacia3"]["raiz"])
    modelo_emb = rcfg["modelo_embeddings"]
    host = cfg["ollama"]["host"]
    tam_chunk = rcfg.get("tam_chunk", 1500)
    solape = rcfg.get("solape_chunk", 200)

    idx = Indice() if args.reset else Indice.cargar(rcfg["indice_path"])
    log.info("Fragmentos ya en el índice: %d", len(idx.fragmentos))

    t0 = time.time()
    nuevos_archivos, archivos_sin_cambios, fragmentos_nuevos = 0, 0, 0
    # Claves de todo archivo que sigue existiendo en esta pasada -- lo que
    # quede en idx.manifiesto fuera de este conjunto al final es un archivo
    # borrado de FARMACIA3 y hay que quitarlo del índice (si no, sus
    # fragmentos se seguirían citando como fuente para siempre).
    claves_vistas: set[str] = set()

    for asignatura in ASIGNATURAS:
        carpeta = raiz / asignatura
        if not carpeta.is_dir():
            log.warning("No existe la carpeta de asignatura: %s", carpeta)
            continue

        for archivo in listar_archivos(carpeta):
            clave = clave_manifiesto(archivo)
            claves_vistas.add(clave)
            firma = firma_archivo(archivo)
            if idx.manifiesto.get(clave) == firma:
                archivos_sin_cambios += 1
                continue

            # Se trocea POR PÁGINA/DIAPOSITIVA (no el documento entero de un
            # tirón) para que cada fragmento se pueda citar con su número de
            # origen -- una página/diapositiva normal ya cabe en un solo
            # trozo de todos modos, así que no se pierde solape útil.
            trozos_con_pagina = [
                (pagina, trozo)
                for pagina, texto_pagina in extraer_paginas(archivo)
                for trozo in trocear(texto_pagina, tam_chunk, solape)
            ]
            idx.quitar_archivo(clave)
            if trozos_con_pagina:
                vectores = embeber([t for _, t in trozos_con_pagina], modelo_emb, host)
                fragmentos = [
                    Fragmento(
                        texto=trozo, archivo=clave, asignatura=asignatura,
                        nombre_mostrar=archivo.relative_to(raiz).as_posix(),
                        pagina=pagina,
                    )
                    for pagina, trozo in trozos_con_pagina
                ]
                idx.anadir(fragmentos, vectores)
                fragmentos_nuevos += len(trozos_con_pagina)
            idx.manifiesto[clave] = firma
            nuevos_archivos += 1
            log.info("[%s] %s -> %d fragmentos", asignatura, archivo.name, len(trozos_con_pagina))

    # Archivos que estaban en el manifiesto de una pasada anterior pero ya no
    # se han visto en esta -- se han borrado (o renombrado/movido) de
    # FARMACIA3. args.reset no necesita este paso: idx.manifiesto ya
    # arranca vacío en ese caso.
    claves_borradas = set(idx.manifiesto.keys()) - claves_vistas
    for clave in claves_borradas:
        idx.quitar_archivo(clave)
        del idx.manifiesto[clave]
        log.info("Archivo ya no existe, eliminado del índice: %s", clave)

    idx.guardar(rcfg["indice_path"])
    log.info(
        "Listo en %.1f min. Archivos nuevos/actualizados: %d (%d fragmentos), sin cambios: %d, "
        "eliminados por no existir ya: %d. Total en índice: %d fragmentos.",
        (time.time() - t0) / 60, nuevos_archivos, fragmentos_nuevos, archivos_sin_cambios,
        len(claves_borradas), len(idx.fragmentos),
    )


if __name__ == "__main__":
    sys.exit(main())
