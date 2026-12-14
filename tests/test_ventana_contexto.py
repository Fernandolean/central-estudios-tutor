"""La ventana del resumen final debe dejar sitio a respuestas largas de Qwen3.6."""
from pipeline.ollama_client import estimar_tokens, ventana_para
from pipeline.utils import cargar_config

RESPUESTA_MAS_LARGA_VISTA = 16546  # farmacologia_sesión_2, 2026-11-12


def test_clase_larga_cabe_con_respuesta_completa():
    cfg = cargar_config("config.yaml")
    prompt = "x" * 85000  # ~24.000 tokens, como el prompt de esa clase
    ventana = ventana_para(prompt, cfg)
    assert ventana - estimar_tokens(prompt) >= RESPUESTA_MAS_LARGA_VISTA
    assert ventana <= cfg["ollama"]["ventana_contexto_max"]


class _Respuesta:
    def __init__(self, contenido: str):
        self._datos = {"message": {"content": contenido}, "prompt_eval_count": 1, "eval_count": 1}

    def raise_for_status(self) -> None:
        pass

    def json(self) -> dict:
        return self._datos


def test_reintento_cambia_el_muestreo_tras_json_cortado(monkeypatch):
    from pipeline import ollama_client

    enviadas = []
    respuestas = iter(['{"temas": [{"titulo": "bucle", "titulo": "bucle"', '{"temas": []}'])

    def falso_post(url, json, timeout):
        enviadas.append(dict(json["options"]))
        return _Respuesta(next(respuestas))

    monkeypatch.setattr(ollama_client.requests, "post", falso_post)
    cfg = {"ollama": {"host": "http://x", "temperatura": 0.2}}
    assert ollama_client.chat_json("p", "m", cfg) == {"temas": []}
    assert enviadas[0]["temperature"] == 0.2 and "presence_penalty" not in enviadas[0]
    assert enviadas[1]["temperature"] == 0.7 and enviadas[1]["presence_penalty"] == 1.5
