"""Cliente mínimo para Ollama (chat API) con salida forzada a JSON y reintentos."""
import json
import re

import requests

from .utils import get_logger

log = get_logger("ollama")


class OllamaError(RuntimeError):
    pass


def _extraer_json(texto: str) -> dict:
    """Ollama con format='json' ya debería devolver JSON puro, pero por si acaso
    limpiamos posibles fences ```json ... ``` o texto alrededor."""
    texto = texto.strip()
    m = re.search(r"```(?:json)?\s*(\{.*\})\s*```", texto, re.DOTALL)
    if m:
        texto = m.group(1)
    else:
        inicio = texto.find("{")
        fin = texto.rfind("}")
        if inicio != -1 and fin != -1 and fin > inicio:
            texto = texto[inicio:fin + 1]
    datos = json.loads(texto)
    # Todos los prompts piden un objeto: una lista o un null se tratan como
    # respuesta inválida (JSONDecodeError -> chat_json reintenta).
    if not isinstance(datos, dict):
        raise json.JSONDecodeError(f"se esperaba un objeto JSON, llegó {type(datos).__name__}", texto, 0)
    return datos


def estimar_tokens(texto: str) -> int:
    """Estimación gruesa (≈3,5 caracteres por token en español con Qwen3).
    Solo sirve para decidir si el prompt cabe en la ventana; el dato real lo
    devuelve Ollama (prompt_eval_count) y se registra en el log."""
    return int(len(texto) / 3.5)


# Qwen3.6 escribe apuntes largos: en farmacologia_sesión_2 la respuesta llegó a
# 16.546 tokens y con 12000 de reserva el JSON salía cortado (2026-11-12).
RESERVA_SALIDA = 20000


def ventana_para(prompt: str, cfg: dict, reserva_salida: int = RESERVA_SALIDA) -> int:
    """num_ctx suficiente para prompt + respuesta. Ollama NO avisa si el
    prompt no cabe: lo recorta por el principio y el modelo trabaja con datos
    incompletos. Se amplía en saltos de 4096 hasta ollama.ventana_contexto_max
    (más ventana = más memoria; por encima de ese tope se avisa y se sigue)."""
    ocfg = cfg["ollama"]
    base = ocfg.get("ventana_contexto", 32768)
    tope = ocfg.get("ventana_contexto_max", base)
    necesaria = estimar_tokens(prompt) + reserva_salida
    if necesaria <= base:
        return base
    ampliada = min(tope, -(-necesaria // 4096) * 4096)
    if necesaria > ampliada:
        log.warning("El prompt (~%d tokens + %d de respuesta) no cabe ni en la ventana máxima (%d): "
                    "Ollama recortará el principio. Baja chunking/vision.max_frames_analizar o sube "
                    "ollama.ventana_contexto_max.", necesaria - reserva_salida, reserva_salida, ampliada)
    else:
        log.info("Ventana de contexto ampliada %d -> %d (prompt ~%d tokens)", base, ampliada, necesaria - reserva_salida)
    return ampliada


# Si un intento falla (con Qwen3.6, sobre todo JSON cortado porque el modelo
# entra en bucle hasta llenar la ventana), repetir lo mismo falla igual. Los
# reintentos usan el muestreo que recomienda Qwen contra las repeticiones
# (2026-11-12, farmacologia_sesión_2).
MUESTREO_REINTENTO = {"temperature": 0.7, "presence_penalty": 1.5}
COLA_LOG = 400  # caracteres del final de una respuesta rota que se registran


def chat_json(prompt: str, modelo: str, cfg: dict, system: str | None = None,
              max_reintentos: int = 2, timeout: int = 1800, num_ctx: int | None = None) -> dict:
    """Llama a Ollama pidiendo salida JSON. Reintenta si el parseo falla."""
    ocfg = cfg["ollama"]
    url = f"{ocfg['host']}/api/chat"

    mensajes = []
    if system:
        mensajes.append({"role": "system", "content": system})
    mensajes.append({"role": "user", "content": prompt})

    payload = {
        "model": modelo,
        "messages": mensajes,
        "format": "json",
        "stream": False,
        "options": {
            "temperature": ocfg.get("temperatura", 0.2),
            "num_ctx": num_ctx if num_ctx is not None else ocfg.get("ventana_contexto", 32768),
        },
    }

    ultimo_error = None
    for intento in range(1, max_reintentos + 2):
        contenido = None
        if intento > 1:
            payload["options"].update(MUESTREO_REINTENTO)
        try:
            log.info("Ollama [%s] intento %d ...", modelo, intento)
            resp = requests.post(url, json=payload, timeout=timeout)
            resp.raise_for_status()
            datos = resp.json()
            # Tokens reales: si prompt_eval_count se acerca a num_ctx, el
            # prompt se ha recortado (ver ventana_para()).
            log.info("Ollama [%s] tokens: prompt=%s respuesta=%s (num_ctx=%s)", modelo,
                     datos.get("prompt_eval_count"), datos.get("eval_count"), payload["options"]["num_ctx"])
            contenido = datos["message"]["content"]
            return _extraer_json(contenido)
        except (requests.RequestException, KeyError, json.JSONDecodeError) as e:
            ultimo_error = e
            log.warning("Fallo llamando/parseando Ollama (intento %d): %s", intento, e)
            if contenido:
                log.warning("Final de la respuesta rota (%d caracteres): ...%s",
                            len(contenido), contenido[-COLA_LOG:])

    raise OllamaError(
        f"No se pudo obtener JSON válido de Ollama tras varios intentos: {ultimo_error}"
    )


def chat_text(prompt: str, modelo: str, cfg: dict, system: str | None = None,
              timeout: int = 1800, pensar: bool = True, num_predict: int | None = None,
              keep_alive: str | None = None, num_ctx: int | None = None) -> str:
    """Como chat_json pero para texto libre (sin forzar formato JSON), p.ej. guiones.

    pensar=False desactiva el modo "thinking" de Qwen3 (Ollama: campo
    `think`). Con el modo pensamiento activo (por defecto, igual que en el
    pipeline batch, donde el tiempo no importa) el modelo genera de más una
    cadena de razonamiento interna antes de la respuesta visible -- se
    comprobó que puede TRIPLICAR o más los tokens generados (275 vs 74 en
    una prueba real) sin que se note en el contenido final. Para el chat
    interactivo (rag/app.py) se desactiva a propósito porque ahí la
    latencia sí importa.

    num_ctx=None usa cfg.ollama.ventana_contexto (32768, lo que necesita el
    pipeline batch para transcripts enteros). Para el chat (rag/app.py) hay
    que pasar un num_ctx más pequeño a propósito: se comprobó que con 32768
    CADA prompt distinto (aunque el modelo ya estuviera cargado y "keep_alive"
    activo) pagaba 6-10s de "load_duration" -- con un num_ctx ajustado al
    tamaño real que necesita el chat (~6144), esa penalización solo aparece
    en la primera petición de la sesión, no en cada pregunta distinta."""
    ocfg = cfg["ollama"]
    url = f"{ocfg['host']}/api/chat"

    mensajes = []
    if system:
        mensajes.append({"role": "system", "content": system})
    mensajes.append({"role": "user", "content": prompt})

    opciones = {
        "temperature": ocfg.get("temperatura", 0.2),
        "num_ctx": num_ctx if num_ctx is not None else ocfg.get("ventana_contexto", 32768),
    }
    if num_predict is not None:
        opciones["num_predict"] = num_predict

    payload = {
        "model": modelo,
        "messages": mensajes,
        "stream": False,
        "think": pensar,
        "options": opciones,
    }
    if keep_alive is not None:
        payload["keep_alive"] = keep_alive
    log.info("Ollama [%s] (texto libre%s) ...", modelo, "" if pensar else ", sin pensar")
    resp = requests.post(url, json=payload, timeout=timeout)
    resp.raise_for_status()
    return resp.json()["message"]["content"].strip()


def chat_text_stream(prompt: str, modelo: str, cfg: dict, system: str | None = None,
                      timeout: int = 1800, pensar: bool = True, num_predict: int | None = None,
                      keep_alive: str | None = None, num_ctx: int | None = None):
    """Como chat_text pero en streaming: generador que va cediendo cada trozo
    de texto (`message.content`) segun llega de Ollama, para poder
    mostrarlo palabra a palabra en el chat en vez de esperar a que termine
    la respuesta entera. Los mismos parámetros que chat_text (ver ahí el
    porqué de `pensar`/`num_ctx`).

    Si el modelo es "razonador" (piensa aunque pensar=False, ver gpt-oss:20b
    en rag/app.py) Ollama manda además `message.thinking` en cada trozo --
    se ignora a propósito, solo se cede `message.content`, así que mientras
    el modelo está "pensando" no llega nada (el llamador debe seguir
    mostrando su propio indicador de carga hasta el primer trozo real)."""
    ocfg = cfg["ollama"]
    url = f"{ocfg['host']}/api/chat"

    mensajes = []
    if system:
        mensajes.append({"role": "system", "content": system})
    mensajes.append({"role": "user", "content": prompt})

    opciones = {
        "temperature": ocfg.get("temperatura", 0.2),
        "num_ctx": num_ctx if num_ctx is not None else ocfg.get("ventana_contexto", 32768),
    }
    if num_predict is not None:
        opciones["num_predict"] = num_predict

    payload = {
        "model": modelo,
        "messages": mensajes,
        "stream": True,
        "think": pensar,
        "options": opciones,
    }
    if keep_alive is not None:
        payload["keep_alive"] = keep_alive

    log.info("Ollama [%s] (streaming%s) ...", modelo, "" if pensar else ", sin pensar")
    with requests.post(url, json=payload, timeout=timeout, stream=True) as resp:
        resp.raise_for_status()
        for linea in resp.iter_lines():
            if not linea:
                continue
            trozo = json.loads(linea)
            contenido = trozo.get("message", {}).get("content", "")
            if contenido:
                yield contenido
            if trozo.get("done"):
                break
