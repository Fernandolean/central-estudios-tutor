"""Utilidades comunes: logging, formato de tiempos, carga y validación de config."""
import logging
import os
import shutil
import sys
import yaml
from pathlib import Path


class ConfigError(ValueError):
    """Error de configuración con un mensaje accionable antes de arrancar."""


def _es_int_positivo(v) -> bool:
    return type(v) is int and v > 0


def _es_numero(v) -> bool:
    return type(v) in (int, float)


def _resolver_ruta(valor: str, base_dir: Path) -> str:
    p = Path(valor).expanduser()
    return str(p if p.is_absolute() else (base_dir / p).resolve())


def validar_config(cfg: dict, base_dir: Path | None = None) -> dict:
    """Valida tipos/rangos de las secciones presentes y resuelve rutas relativas
    respecto a `base_dir` (el directorio del archivo config.yaml)."""
    if not isinstance(cfg, dict):
        raise ConfigError("config.yaml debe contener un objeto YAML (clave: valor) en la raíz.")

    if "ollama" in cfg and cfg["ollama"] is not None:
        ocfg = cfg["ollama"]
        if not isinstance(ocfg, dict):
            raise ConfigError("La sección 'ollama' debe ser un objeto.")
        host = ocfg.get("host")
        if not isinstance(host, str) or not host.strip().startswith(("http://", "https://")):
            raise ConfigError("ollama.host debe ser una URL http:// o https:// válida.")
        ocfg["host"] = host.strip().rstrip("/")
        if "temperatura" in ocfg:
            t = ocfg["temperatura"]
            if not _es_numero(t) or not (0.0 <= float(t) <= 2.0):
                raise ConfigError("ollama.temperatura debe ser un número entre 0.0 y 2.0.")
        if "ventana_contexto" in ocfg and not _es_int_positivo(ocfg["ventana_contexto"]):
            raise ConfigError("ollama.ventana_contexto debe ser un entero positivo.")
        if "ventana_contexto_max" in ocfg:
            if not _es_int_positivo(ocfg["ventana_contexto_max"]):
                raise ConfigError("ollama.ventana_contexto_max debe ser un entero positivo.")
            base_ctx = ocfg.get("ventana_contexto", 32768)
            if _es_int_positivo(base_ctx) and ocfg["ventana_contexto_max"] < base_ctx:
                raise ConfigError("ollama.ventana_contexto_max no puede ser menor que ollama.ventana_contexto.")

    if "rag" in cfg and cfg["rag"] is not None:
        rcfg = cfg["rag"]
        if not isinstance(rcfg, dict):
            raise ConfigError("La sección 'rag' debe ser un objeto.")
        for campo in ("indice_path", "modelo_embeddings", "modelo_chat"):
            if campo in rcfg and (not isinstance(rcfg[campo], str) or not rcfg[campo].strip()):
                raise ConfigError(f"rag.{campo} debe ser un texto no vacío.")
        if base_dir is not None and isinstance(rcfg.get("indice_path"), str):
            rcfg["indice_path"] = _resolver_ruta(rcfg["indice_path"], base_dir)
        tam = rcfg.get("tam_chunk", 1500)
        solape = rcfg.get("solape_chunk", 200)
        if not _es_int_positivo(tam):
            raise ConfigError("rag.tam_chunk debe ser un entero positivo.")
        if type(solape) is not int or not (0 <= solape < tam):
            raise ConfigError("rag.solape_chunk debe ser un entero >= 0 y menor que rag.tam_chunk.")
        if "top_k" in rcfg and not _es_int_positivo(rcfg["top_k"]):
            raise ConfigError("rag.top_k debe ser un entero positivo.")
        if "puerto_web" in rcfg:
            p = rcfg["puerto_web"]
            if type(p) is not int or not (1 <= p <= 65535):
                raise ConfigError("rag.puerto_web debe ser un puerto entero entre 1 y 65535.")
        if "ventana_contexto_chat" in rcfg:
            v = rcfg["ventana_contexto_chat"]
            if type(v) is not int or v < 512:
                raise ConfigError("rag.ventana_contexto_chat debe ser un entero >= 512.")
        if "cors_origenes" in rcfg and rcfg["cors_origenes"] is not None:
            orig = rcfg["cors_origenes"]
            if not isinstance(orig, list) or not all(isinstance(o, str) and o.strip() for o in orig):
                raise ConfigError("rag.cors_origenes debe ser una lista de orígenes (texto no vacío).")

    if "farmacia3" in cfg and cfg["farmacia3"] is not None:
        fcfg = cfg["farmacia3"]
        if not isinstance(fcfg, dict):
            raise ConfigError("La sección 'farmacia3' debe ser un objeto.")
        if "raiz" in fcfg:
            if not isinstance(fcfg["raiz"], str) or not fcfg["raiz"].strip():
                raise ConfigError("farmacia3.raiz debe ser una ruta no vacía.")
            if base_dir is not None:
                fcfg["raiz"] = _resolver_ruta(fcfg["raiz"], base_dir)
        if "asignaturas" in fcfg and fcfg["asignaturas"] is not None:
            if not isinstance(fcfg["asignaturas"], list) or not fcfg["asignaturas"]:
                raise ConfigError("farmacia3.asignaturas debe ser una lista no vacía.")

    if "rutas" in cfg and cfg["rutas"] is not None:
        rutas = cfg["rutas"]
        if not isinstance(rutas, dict):
            raise ConfigError("La sección 'rutas' debe ser un objeto.")
        if base_dir is not None:
            for clave in ("entrada", "salida", "procesados"):
                if isinstance(rutas.get(clave), str) and rutas[clave].strip():
                    rutas[clave] = _resolver_ruta(rutas[clave], base_dir)

    if "trabajos" in cfg and cfg["trabajos"] is not None:
        tcfg = cfg["trabajos"]
        if not isinstance(tcfg, dict):
            raise ConfigError("La sección 'trabajos' debe ser un objeto.")
        if base_dir is not None:
            for clave in ("dir", "candado"):
                if isinstance(tcfg.get(clave), str) and tcfg[clave].strip():
                    tcfg[clave] = _resolver_ruta(tcfg[clave], base_dir)
        for tipo in ("infografia", "podcast"):
            if tipo in tcfg and tcfg[tipo] is not None:
                sub = tcfg[tipo]
                if not isinstance(sub, dict):
                    raise ConfigError(f"trabajos.{tipo} debe ser un objeto.")
                cmd = sub.get("comando")
                if cmd is not None and (not isinstance(cmd, list) or not cmd or not all(isinstance(x, str) for x in cmd)):
                    raise ConfigError(f"trabajos.{tipo}.comando debe ser una lista no vacía de textos.")
                if base_dir is not None and isinstance(sub.get("cwd"), str) and sub["cwd"].strip():
                    sub["cwd"] = _resolver_ruta(sub["cwd"], base_dir)

    return cfg


def cargar_config(ruta: str = "config.yaml", validar: bool = True) -> dict:
    ruta_path = Path(ruta).resolve()
    try:
        with open(ruta_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
    except FileNotFoundError as e:
        raise ConfigError(f"No existe el archivo de configuración: {ruta_path}") from e
    except yaml.YAMLError as e:
        raise ConfigError(f"Error de sintaxis YAML en {ruta_path}: {e}") from e
    if validar:
        cfg = validar_config(cfg, base_dir=ruta_path.parent)
    return cfg


def get_logger(nombre: str) -> logging.Logger:
    logger = logging.getLogger(nombre)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        fmt = logging.Formatter(
            "%(asctime)s [%(levelname)s] %(name)s: %(message)s", "%H:%M:%S"
        )
        handler.setFormatter(fmt)
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger


LOGS_DIR = Path(__file__).resolve().parent.parent / "logs"


def activar_log_archivo(nombre: str) -> Path | None:
    """Copia todo lo que se loguea a logs/<nombre>_<fecha>.log (C:\\video-pipeline\\logs
    desde Windows), para que cada ejecución deje rastro aunque se lance a mano
    sin run_overnight.sh. run_overnight.sh ya hace "tee" de la salida a su propio
    log y define VP_LOG_EXTERNO=1 para no duplicarlo."""
    if os.environ.get("VP_LOG_EXTERNO"):
        return None
    from datetime import datetime
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    ruta = LOGS_DIR / f"{nombre}_{datetime.now():%Y-%m-%d_%H-%M-%S}.log"
    handler = logging.FileHandler(ruta, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s", "%Y-%m-%d %H:%M:%S"))
    raiz = logging.getLogger()
    raiz.addHandler(handler)
    raiz.setLevel(logging.INFO)
    return ruta


def seg_a_hhmmss(segundos: float) -> str:
    """Convierte segundos a 'HH:MM:SS' (para mostrar y para nombres de fichero)."""
    segundos = int(round(segundos))
    h, resto = divmod(segundos, 3600)
    m, s = divmod(resto, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def hhmmss_a_seg(t: str) -> float:
    """Convierte 'HH:MM:SS' o 'MM:SS' a segundos (float)."""
    partes = [float(p) for p in t.strip().split(":")]
    while len(partes) < 3:
        partes.insert(0, 0.0)
    h, m, s = partes
    return h * 3600 + m * 60 + s


def slug(texto: str, max_len: int = 60) -> str:
    """Nombre de fichero seguro a partir de un título."""
    import re
    texto = texto.strip().lower()
    texto = re.sub(r"[^a-z0-9áéíóúñü\s-]", "", texto)
    texto = re.sub(r"\s+", "_", texto)
    return texto[:max_len].strip("_") or "video"


def info_video(video_path: str) -> dict:
    """Duración (s) y resolución del vídeo vía ffprobe. Claves ausentes si
    ffprobe no puede leerlas -- son metadatos informativos (cabecera y pie
    del resumen HTML), nunca deben tumbar el procesado."""
    import json
    import subprocess
    cmd = [
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=width,height:format=duration",
        "-of", "json", video_path,
    ]
    resultado = subprocess.run(cmd, capture_output=True, text=True)
    info = {}
    try:
        datos = json.loads(resultado.stdout or "{}")
    except json.JSONDecodeError:
        return info
    stream = (datos.get("streams") or [{}])[0]
    if stream.get("width") and stream.get("height"):
        info["resolucion"] = f"{stream['width']}x{stream['height']}"
    try:
        info["duracion_seg"] = float(datos["format"]["duration"])
    except (KeyError, TypeError, ValueError):
        pass
    return info


def fecha_grabacion_desde_nombre(nombre: str) -> str | None:
    """OBS nombra las grabaciones 'YYYY-MM-DD HH-MM-SS.mp4': si el nombre
    lleva esa fecha, es la fecha real de grabación (la fecha de procesado
    puede ser días después). Si no la lleva, None -- no se adivina."""
    import re
    m = re.search(r"(20\d{2})-(\d{2})-(\d{2})", nombre)
    return f"{m.group(1)}-{m.group(2)}-{m.group(3)}" if m else None


# Candado único del pipeline: un solo proceso a la vez usando la GPU sobre los
# vídeos/clases (vigilancia, tanda de run_overnight.sh, regenerar). En el disco
# de Linux a propósito: flock() sobre /mnt/c (drvfs) no es fiable.
RUTA_CANDADO = Path.home() / ".cache" / "video-pipeline" / "pipeline.lock"


class Candado:
    """Uso:
        with Candado("regenerar qf03") as c:
            if not c.obtenido: ...   # otro proceso lo tiene: c.dueno dice quién
    El sistema operativo lo libera solo si el proceso muere (flock), así que
    nunca queda un candado "huérfano" que haya que borrar a mano."""

    def __init__(self, descripcion: str, esperar: bool = False):
        self.descripcion = descripcion
        self.esperar = esperar
        self.obtenido = False
        self.dueno = None
        self._f = None

    def __enter__(self):
        import fcntl
        import json
        from datetime import datetime
        RUTA_CANDADO.parent.mkdir(parents=True, exist_ok=True)
        self._f = open(RUTA_CANDADO, "a+", encoding="utf-8")
        try:
            fcntl.flock(self._f, fcntl.LOCK_EX if self.esperar else fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self.dueno = leer_dueno_candado()
            return self
        self.obtenido = True
        self._f.seek(0)
        self._f.truncate()
        json.dump({"pid": os.getpid(), "que": self.descripcion,
                   "desde": datetime.now().strftime("%Y-%m-%d %H:%M:%S")}, self._f, ensure_ascii=False)
        self._f.flush()
        return self

    def __exit__(self, *exc):
        import fcntl
        if self.obtenido:
            self._f.seek(0)
            self._f.truncate()
            self._f.flush()
            fcntl.flock(self._f, fcntl.LOCK_UN)
        self._f.close()
        return False


# Interruptor de pausa: mientras exista este archivo, la vigilancia no empieza
# ningún vídeo (el que esté a medias termina, salvo que el visor lo corte con
# "Pausar ya"). Lo crean/borran los botones de /estado; también vale a mano.
NOMBRE_PAUSA = "PAUSADO.txt"


def ruta_pausa(cfg: dict) -> Path:
    return Path(cfg["rutas"]["entrada"]) / NOMBRE_PAUSA


def en_pausa(cfg: dict) -> bool:
    return ruta_pausa(cfg).exists()


def leer_dueno_candado() -> dict | None:
    """Quién tiene el candado ahora mismo, o None si está libre. Comprueba de
    verdad (intenta cogerlo y lo suelta) en vez de fiarse del contenido."""
    import fcntl
    import json
    if not RUTA_CANDADO.exists():
        return None
    with open(RUTA_CANDADO, "a+", encoding="utf-8") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(f, fcntl.LOCK_UN)
            return None
        except BlockingIOError:
            pass
        f.seek(0)
        try:
            return json.loads(f.read() or "{}") or {"que": "otro proceso"}
        except ValueError:
            return {"que": "otro proceso"}


def escribir_json(ruta, datos) -> None:
    """Escribe JSON de forma atómica: primero a un temporal en la misma carpeta
    y luego os.replace(). Así el visor (o una regeneración en paralelo) nunca
    lee un meta.json/apuntes.json a medio escribir -- con la escritura directa,
    un JSON truncado tumbaba la portada del visor para TODAS las clases."""
    import json
    ruta = Path(ruta)
    tmp = ruta.with_name(f".{ruta.name}.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(datos, f, ensure_ascii=False, indent=2)
    os.replace(tmp, ruta)


def nombre_libre(ruta: Path) -> Path:
    """La misma ruta si no existe; si existe, la primera libre con sufijo _2,
    _3... (antes del sufijo de extensión, si lo tiene)."""
    if not ruta.exists():
        return ruta
    n = 2
    while True:
        candidata = ruta.with_name(f"{ruta.stem}_{n}{ruta.suffix}")
        if not candidata.exists():
            return candidata
        n += 1


def asegurar_dirs(*rutas):
    for r in rutas:
        Path(r).mkdir(parents=True, exist_ok=True)


def enlazar_o_copiar(origen: Path, destino: Path) -> None:
    """Crea destino como hardlink de origen (mismo archivo físico, sin gastar
    espacio extra) cuando ambos están en el mismo volumen; si no es posible
    (distinto disco, sistema de archivos sin soporte...) cae en una copia
    normal."""
    try:
        os.link(origen, destino)
    except OSError:
        shutil.copy2(origen, destino)
