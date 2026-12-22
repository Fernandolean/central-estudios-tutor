"""Trabajos largos del tutor (infografía, pódcast) en segundo plano (MEJ-24).

Una infografía tarda minutos y un pódcast bastante más, así que el agente no
los espera: lanza un proceso aparte con su propio grupo de proceso y consulta su
estado después. Cada trabajo espera su turno en el candado de GPU (flock), deja
su PID, su log (<id>.log) y su código de salida (<id>.rc). Si el proceso muere
sin escribir .rc (reinicio o SIGKILL), se detecta como 'interrumpido' en lugar
de quedarse 'en marcha' para siempre. También soporta consulta por ID y
cancelación controlada del proceso administrado.
"""
import json
import os
import signal
import subprocess
from datetime import datetime
from pathlib import Path

from pipeline.utils import RUTA_CANDADO

LINEAS_LOG = 4
MAX_LISTADOS = 8
# Guarda el PID real del wrapper, espera el candado de GPU y escribe código de salida + fin.
ENVOLTORIO = (
    'echo $$ > "$PIDFILE"; '
    'flock -- "$CANDADO" "$@"; '
    'rc=$?; echo "$rc" > "$RC"; '
    'date -Iseconds > "$FIN" 2>/dev/null || true'
)


def _dir(cfg: dict) -> Path:
    return Path(cfg.get("trabajos", {}).get("dir", "datos/trabajos"))


def configurado(cfg: dict, tipo: str) -> bool:
    return bool(cfg.get("trabajos", {}).get(tipo, {}).get("comando"))


def _pid_vivo(pid: int | None) -> bool:
    if not isinstance(pid, int) or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def lanzar(cfg: dict, tipo: str, descripcion: str, **huecos: str) -> dict:
    """Arranca el trabajo y devuelve su registro ({id, tipo, descripcion, inicio, pid})."""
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
    registro = {
        "id": ident,
        "tipo": tipo,
        "descripcion": descripcion,
        "parametros": dict(huecos),
        "inicio": datetime.now().isoformat(timespec="seconds"),
    }
    ruta_json = carpeta / f"{ident}.json"
    ruta_log = carpeta / f"{ident}.log"
    ruta_pid = carpeta / f"{ident}.pid"
    entorno = {
        **os.environ,
        "CANDADO": str(candado),
        "RC": str(carpeta / f"{ident}.rc"),
        "PIDFILE": str(ruta_pid),
        "FIN": str(carpeta / f"{ident}.fin"),
    }
    try:
        with open(ruta_log, "w", encoding="utf-8") as log:
            proc = subprocess.Popen(
                ["bash", "-c", ENVOLTORIO, "trabajo", *comando],
                cwd=cwd,
                env=entorno,
                stdout=log,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                start_new_session=True,
            )
        registro["pid"] = proc.pid
        ruta_json.write_text(json.dumps(registro, ensure_ascii=False), encoding="utf-8")
    except OSError:
        ruta_json.unlink(missing_ok=True)
        ruta_log.unlink(missing_ok=True)
        ruta_pid.unlink(missing_ok=True)
        raise
    return registro


def _leer_pid(carpeta: Path, registro: dict) -> int | None:
    ident = registro["id"]
    pidfile = carpeta / f"{ident}.pid"
    if pidfile.is_file():
        try:
            return int(pidfile.read_text(encoding="utf-8").strip())
        except (OSError, ValueError):
            pass
    pid = registro.get("pid")
    return pid if isinstance(pid, int) else None


def _estado_detallado(carpeta: Path, registro: dict) -> tuple[str, str, int | None]:
    """Devuelve (codigo_estado, texto_humano, codigo_salida)."""
    ident = registro["id"]
    if (carpeta / f"{ident}.cancelado").exists():
        return "cancelado", "cancelado", None
    rc = carpeta / f"{ident}.rc"
    if rc.exists():
        codigo_txt = rc.read_text(encoding="utf-8").strip()
        try:
            codigo = int(codigo_txt)
        except ValueError:
            codigo = None
        if codigo == 0:
            return "terminado", "terminado", 0
        return "fallido", f"falló (código {codigo_txt})", codigo
    pid = _leer_pid(carpeta, registro)
    if pid is not None and not _pid_vivo(pid):
        return "interrumpido", "interrumpido (el proceso terminó sin resultado)", None
    return "en_marcha", "en marcha (o esperando a que la GPU quede libre)", None


def _final_log(carpeta: Path, ident: str) -> str:
    try:
        lineas = (carpeta / f"{ident}.log").read_text(encoding="utf-8", errors="replace").strip().splitlines()
    except OSError:
        return ""
    return " | ".join(l.strip() for l in lineas[-LINEAS_LOG:] if l.strip())


def _enriquecer(carpeta: Path, r: dict) -> dict:
    ident = r["id"]
    estado_cod, estado_txt, rc = _estado_detallado(carpeta, r)
    fin_path = carpeta / f"{ident}.fin"
    fin = fin_path.read_text(encoding="utf-8").strip() if fin_path.is_file() else None
    return {
        **r,
        "estado_codigo": estado_cod,
        "estado": estado_txt,
        "codigo_salida": rc,
        "fin": fin,
        "final_log": _final_log(carpeta, ident),
    }


def obtener(cfg: dict, ident: str) -> dict | None:
    if not ident or "/" in ident or "\\" in ident or ".." in ident:
        return None
    carpeta = _dir(cfg)
    ruta = carpeta / f"{ident}.json"
    if not ruta.is_file():
        return None
    try:
        r = json.loads(ruta.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return _enriquecer(carpeta, r)


def cancelar(cfg: dict, ident: str) -> dict | None:
    """Cancela el grupo de proceso del trabajo administrado `ident` si sigue vivo."""
    actual = obtener(cfg, ident)
    if not actual:
        return None
    if actual["estado_codigo"] in ("terminado", "fallido", "cancelado", "interrumpido"):
        return actual
    carpeta = _dir(cfg)
    pid = _leer_pid(carpeta, actual)
    if pid and _pid_vivo(pid):
        try:
            os.killpg(pid, signal.SIGTERM)
        except OSError:
            try:
                os.kill(pid, signal.SIGTERM)
            except OSError:
                pass
    (carpeta / f"{ident}.cancelado").write_text(datetime.now().isoformat(timespec="seconds"), encoding="utf-8")
    return obtener(cfg, ident)


def listar(cfg: dict) -> list[dict]:
    """Los trabajos más recientes primero, con su estado, código de salida y final del log."""
    carpeta = _dir(cfg)
    registros = []
    for ruta in sorted(carpeta.glob("*.json"), reverse=True)[:MAX_LISTADOS] if carpeta.is_dir() else []:
        try:
            r = json.loads(ruta.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        registros.append(_enriquecer(carpeta, r))
    return registros
