"""Cliente mínimo de Azure OpenAI (gpt-4.1-mini del recurso test-fl) para el
visor (repaso, resumen semanal) y el chat RAG. Credenciales en
video-pipeline/.env, que no se versiona. Solo stdlib (urllib): sin dependencias
nuevas en el venv."""
import json
import urllib.error
import urllib.request
from collections.abc import Iterator
from pathlib import Path

ENV_PATH = Path(__file__).resolve().parent.parent / ".env"
CLAVES_ENV = ("AZURE_OPENAI_ENDPOINT", "AZURE_OPENAI_API_KEY", "AZURE_DEPLOYMENT")
TIMEOUT_S = 180
# Precio de gpt-4.1-mini (Global Standard) en USD por millón de tokens, solo
# para mostrar el gasto aproximado. Actualizar si Azure lo cambia.
PRECIO_ENTRADA, PRECIO_SALIDA = 0.40, 1.60


class AzureError(Exception):
    """Error que se le puede enseñar tal cual al usuario."""


def leer_env(ruta: Path = ENV_PATH) -> dict:
    try:
        lineas = ruta.read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        return {}
    datos = {}
    for linea in lineas:
        linea = linea.strip()
        if linea and not linea.startswith("#") and "=" in linea:
            clave, _, valor = linea.partition("=")
            datos[clave.strip()] = valor.strip().strip("\"'")
    return datos


def configurado(env: dict | None = None) -> bool:
    env = leer_env() if env is None else env
    return all(env.get(k) and not env[k].startswith("pega_aqui") for k in CLAVES_ENV)


def url_base_v1(endpoint: str) -> str:
    """https://<recurso>.../openai/v1, se escriba en el .env con o sin ese final."""
    base = endpoint.strip().rstrip("/")
    return base if base.endswith("/openai/v1") else base + "/openai/v1"


def coste_usd(entrada: int, salida: int) -> float:
    return round((entrada * PRECIO_ENTRADA + salida * PRECIO_SALIDA) / 1e6, 4)


def _abrir(mensajes: list[dict], **opciones):
    env = leer_env()
    if not configurado(env):
        raise AzureError(f"Falta la clave de Azure en {ENV_PATH}.")
    cuerpo = json.dumps({"model": env["AZURE_DEPLOYMENT"], "messages": mensajes, **opciones}).encode("utf-8")
    peticion = urllib.request.Request(url_base_v1(env["AZURE_OPENAI_ENDPOINT"]) + "/chat/completions",
                                      data=cuerpo, method="POST", headers={
                                          "Content-Type": "application/json", "api-key": env["AZURE_OPENAI_API_KEY"]})
    try:
        return urllib.request.urlopen(peticion, timeout=TIMEOUT_S)
    except urllib.error.HTTPError as e:
        detalle = e.read().decode("utf-8", "replace")[:300]
        motivo = {401: "clave incorrecta", 404: "endpoint o nombre del deployment incorrecto",
                  429: "límite de uso de Azure alcanzado, espera un minuto"}.get(e.code, detalle)
        raise AzureError(f"Azure respondió {e.code}: {motivo}") from e
    except (urllib.error.URLError, TimeoutError) as e:
        raise AzureError(f"No se pudo conectar con Azure: {e}") from e


def chat(mensajes: list[dict], **opciones) -> dict:
    """Respuesta completa de /chat/completions (choices, usage...)."""
    with _abrir(mensajes, **opciones) as r:
        return json.load(r)


def chat_stream(mensajes: list[dict], **opciones) -> Iterator[str]:
    """Trozos de texto según llegan (Server-Sent Events de Azure)."""
    with _abrir(mensajes, stream=True, **opciones) as r:
        for linea in r:
            linea = linea.decode("utf-8").strip()
            if not linea.startswith("data:"):
                continue
            datos = linea[5:].strip()
            if datos == "[DONE]":
                return
            for opcion in json.loads(datos).get("choices") or []:
                texto = (opcion.get("delta") or {}).get("content")
                if texto:
                    yield texto
