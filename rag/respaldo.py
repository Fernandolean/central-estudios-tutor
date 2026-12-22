"""Copia de seguridad y restauración verificable del progreso y configuración (MEJ-38).

Separa los datos irremplazables del estudiante (progreso Leitner, historial de
exámenes, tests del tutor y configuración sin secretos) del índice vectorial,
que es un artefacto reconstruible. Cada archivo del respaldo lleva su SHA-256
en `manifiesto_respaldo.json` y se verifica antes de restaurar (bloqueando rutas
fuera de destino / zip-slip y conservando copia previa de `progreso.json`).

Uso:
    tutor-respaldo exportar --config config.yaml --salida respaldo.zip
    tutor-respaldo restaurar --archivo respaldo.zip --destino datos/salida
"""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import shutil
import sys
import zipfile

import yaml

from pipeline.utils import cargar_config

ESQUEMA_RESPALDO = 1
VERSION_APP = "0.3.0"
CLAVES_SENSIBLES = {"token_local", "api_key", "secret", "password"}


def _sha256_bytes(datos: bytes) -> str:
    return hashlib.sha256(datos).hexdigest()


def _limpiar_secretos(obj):
    if isinstance(obj, dict):
        return {
            k: ("[OMITIDO]" if str(k).lower() in CLAVES_SENSIBLES else _limpiar_secretos(v))
            for k, v in obj.items()
        }
    if isinstance(obj, list):
        return [_limpiar_secretos(v) for v in obj]
    return obj


def exportar_respaldo(cfg: dict, destino_zip: Path) -> dict:
    """Empaqueta progreso.json, bancos/tests del tutor y configuración saneada en un ZIP verificable."""
    destino_zip = Path(destino_zip)
    destino_zip.parent.mkdir(parents=True, exist_ok=True)
    salida_str = (cfg.get("rutas") or {}).get("salida")
    salida_dir = Path(salida_str) if salida_str else None

    entradas: dict[str, bytes] = {}
    if salida_dir and salida_dir.is_dir():
        progreso = salida_dir / "progreso.json"
        if progreso.is_file():
            entradas["progreso.json"] = progreso.read_bytes()
        for sub in sorted(salida_dir.iterdir()):
            if not sub.is_dir():
                continue
            if sub.name == "_tutor_tests":
                for f in sorted(sub.glob("*.json")):
                    entradas[f"_tutor_tests/{f.name}"] = f.read_bytes()
            else:
                for nombre in ("meta.json", "extra.json", "repaso.json", "anotaciones.json"):
                    f = sub / nombre
                    if f.is_file():
                        entradas[f"{sub.name}/{nombre}"] = f.read_bytes()

    cfg_saneada = yaml.safe_dump(_limpiar_secretos(cfg), allow_unicode=True, sort_keys=False).encode("utf-8")
    entradas["config_sin_secretos.yaml"] = cfg_saneada

    manifiesto = {
        "esquema_respaldo": ESQUEMA_RESPALDO,
        "version_app": VERSION_APP,
        "creado_en": datetime.now().isoformat(timespec="seconds"),
        "archivos": {rel: {"bytes": len(datos), "sha256": _sha256_bytes(datos)} for rel, datos in sorted(entradas.items())},
    }

    with zipfile.ZipFile(destino_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("manifiesto_respaldo.json", json.dumps(manifiesto, ensure_ascii=False, indent=2).encode("utf-8"))
        for rel, datos in sorted(entradas.items()):
            zf.writestr(rel, datos)

    return {"archivo": str(destino_zip), "n_archivos": len(entradas), "manifiesto": manifiesto}


def _validar_ruta_relativa(nombre: str, destino_raiz: Path) -> Path:
    if not nombre or nombre.startswith(("/", "\\")) or ".." in Path(nombre).parts:
        raise ValueError(f"Ruta no segura dentro del respaldo: {nombre}")
    ruta = (destino_raiz / nombre).resolve()
    try:
        ruta.relative_to(destino_raiz.resolve())
    except ValueError as e:
        raise ValueError(f"Ruta fuera del directorio de destino: {nombre}") from e
    return ruta


def restaurar_respaldo(archivo_zip: Path, destino_salida: Path) -> dict:
    """Verifica el manifiesto y los SHA-256 de un respaldo ZIP y restaura en `destino_salida`."""
    archivo_zip = Path(archivo_zip)
    destino_salida = Path(destino_salida)
    if not archivo_zip.is_file():
        raise FileNotFoundError(f"No existe el archivo de respaldo: {archivo_zip}")

    with zipfile.ZipFile(archivo_zip, "r") as zf:
        nombres = set(zf.namelist())
        if "manifiesto_respaldo.json" not in nombres:
            raise ValueError("El archivo ZIP no contiene manifiesto_respaldo.json.")
        manifiesto = json.loads(zf.read("manifiesto_respaldo.json").decode("utf-8"))
        if manifiesto.get("esquema_respaldo") != ESQUEMA_RESPALDO:
            raise ValueError(f"Esquema de respaldo no soportado: {manifiesto.get('esquema_respaldo')}")

        archivos_meta = manifiesto.get("archivos") or {}
        por_escribir: list[tuple[Path, bytes]] = []
        for rel, info in archivos_meta.items():
            if rel not in nombres:
                raise ValueError(f"Falta en el ZIP el archivo declarado '{rel}'.")
            datos = zf.read(rel)
            if _sha256_bytes(datos) != info.get("sha256"):
                raise ValueError(f"Integridad fallida (SHA-256 no coincide) para '{rel}'.")
            if rel == "config_sin_secretos.yaml":
                continue  # se conserva como referencia, no sobrescribe rutas.salida
            ruta_dest = _validar_ruta_relativa(rel, destino_salida)
            por_escribir.append((ruta_dest, datos))

    destino_salida.mkdir(parents=True, exist_ok=True)
    progreso_actual = destino_salida / "progreso.json"
    copia_previa = None
    if progreso_actual.is_file():
        copia_previa = destino_salida / "progreso.pre_restore.json"
        shutil.copy2(progreso_actual, copia_previa)

    for ruta_dest, datos in por_escribir:
        ruta_dest.parent.mkdir(parents=True, exist_ok=True)
        ruta_dest.write_bytes(datos)

    return {
        "destino": str(destino_salida),
        "archivos_restaurados": len(por_escribir),
        "copia_previa": str(copia_previa) if copia_previa else None,
        "esquema_respaldo": ESQUEMA_RESPALDO,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Copia y restauración verificable del progreso del tutor")
    sub = parser.add_subparsers(dest="orden", required=True)

    p_exp = sub.add_parser("exportar", help="Exporta progreso y bancos de tests sin secretos ni índice")
    p_exp.add_argument("--config", default=str(Path(__file__).resolve().parent.parent / "config.yaml"))
    p_exp.add_argument("--salida", required=True, help="Ruta del archivo .zip de respaldo")

    p_res = sub.add_parser("restaurar", help="Verifica integridad SHA-256 y restaura un respaldo")
    p_res.add_argument("--archivo", required=True, help="Ruta del archivo .zip de respaldo")
    p_res.add_argument("--destino", required=True, help="Carpeta rutas.salida donde restaurar")

    args = parser.parse_args()
    try:
        if args.orden == "exportar":
            res = exportar_respaldo(cargar_config(args.config), Path(args.salida))
            print(f"Respaldo creado: {res['archivo']} ({res['n_archivos']} archivos verificados con SHA-256)")
        else:
            res = restaurar_respaldo(Path(args.archivo), Path(args.destino))
            print(f"Restaurados {res['archivos_restaurados']} archivos en {res['destino']}")
        return 0
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
