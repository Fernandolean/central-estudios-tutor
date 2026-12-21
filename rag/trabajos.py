"""Trabajos largos del tutor (infografía, pódcast) en segundo plano.

Una infografía tarda minutos y un pódcast bastante más, así que el agente no
los espera: lanza un proceso aparte y lo consulta después con estado_trabajos.
Cada trabajo espera su turno en el candado de GPU del pipeline (flock, el
mismo que los vídeos y los pódcast) y deja en <dir>/<id>.log su salida y en
<id>.rc su código de salida. Los argumentos van como lista, nunca por una
shell: el texto que propone el modelo no puede inyectar órdenes.

Los comandos se configuran en config.yaml (trabajos.<tipo>), con {asignatura}
y {tema} como huecos: dependen de dónde estén la Central y LocalPodcast.
"""
import json
import os
import subprocess
from datetime import datetime
from pathlib import Path

from pipeline.utils import RUTA_CANDADO

LINEAS_LOG = 4
MAX_LISTADOS = 8
# Ejecuta el comando y guarda su código de salida aunque el servicio se reinicie.
ENVOLTORIO = 'flock -- "$CANDADO" "$@"; echo $? > "$RC"'


def _dir(cfg: dict) -> Path:
    return Path(cfg.get("trabajos", {}).get("dir", "datos/trabajos"))


def configurado(cfg: dict, tipo: str) -> bool:
    return bool(cfg.get("trabajos", {}).get(tipo, {}).get("comando"))


def lanzar(cfg: dict, tipo: str, descripcion: str, **huecos: str) -> dict:
    """Arranca el trabajo y devuelve su registro ({id, tipo, descripcion, inicio, log})."""
    tcfg = cfg["trabajos"][tipo]
    cwd = tcfg.get("cwd")
    if cwd and not Path(cwd).is_dir():
        raise ValueError(f"el directorio de trabajo no existe: {cwd}")
    comando = [parte.format(**huecos) for parte in tcfg["comando"]]
    carpeta = _dir(cfg)
    carpeta.mkdir(parents=True, exist_ok=True)
    candado = Path(cfg["trabajos"].get("candado", RUTA_CANDADO))
    candado.parent.mkdir(parents=True, exist_ok=True)
    ident = f"{datetime.now():%Y%m%d-%H%M%S-%f}-{tipo}"
    registro = {"id": ident, "tipo": tipo, "descripcion": descripcion,
                "inicio": datetime.now().isoformat(timespec="seconds")}
    ruta_json = carpeta / f"{ident}.json"
    ruta_log = carpeta / f"{ident}.log"
    ruta_json.write_text(json.dumps(registro, ensure_ascii=False), encoding="utf-8")
    entorno = {**os.environ, "CANDADO": str(candado), "RC": str(carpeta / f"{ident}.rc")}
    try:
        with open(ruta_log, "w", encoding="utf-8") as log:
            subprocess.Popen(["bash", "-c", ENVOLTORIO, "trabajo", *comando], cwd=cwd, env=entorno,
                             stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
    except OSError:
        ruta_json.unlink(missing_ok=True)
        ruta_log.unlink(missing_ok=True)
        raise
    return registro


def _estado(carpeta: Path, ident: str) -> str:
    rc = carpeta / f"{ident}.rc"
    if not rc.exists():
        return "en marcha (o esperando a que la GPU quede libre)"
    codigo = rc.read_text(encoding="utf-8").strip()
    return "terminado" if codigo == "0" else f"falló (código {codigo})"


def _final_log(carpeta: Path, ident: str) -> str:
    try:
        lineas = (carpeta / f"{ident}.log").read_text(encoding="utf-8", errors="replace").strip().splitlines()
    except OSError:
        return ""
    return " | ".join(l.strip() for l in lineas[-LINEAS_LOG:] if l.strip())


def listar(cfg: dict) -> list[dict]:
    """Los trabajos más recientes primero, con su estado y el final del log."""
    carpeta = _dir(cfg)
    registros = []
    for ruta in sorted(carpeta.glob("*.json"), reverse=True)[:MAX_LISTADOS] if carpeta.is_dir() else []:
        try:
            r = json.loads(ruta.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        registros.append({**r, "estado": _estado(carpeta, r["id"]), "final_log": _final_log(carpeta, r["id"])})
    return registros
