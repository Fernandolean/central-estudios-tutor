"""Pruebas unitarias de fragmentación (rag/chunk.py), almacén vectorial (rag/store.py)
y endpoints Flask del chat/tutor (rag/app.py), sin necesitar Ollama."""
import json

import pytest
import requests

import rag.app as rag_app
from rag.chunk import trocear
from rag.store import Fragmento, Indice, etiqueta_fuente


# --- rag/chunk.py ---

def test_trocear_basico_y_espacios():
    assert trocear("") == []
    assert trocear("   \n\t  ") == []
    assert trocear("hola   mundo\nfarmacia", tam=50, solape=10) == ["hola mundo farmacia"]


def test_trocear_no_entra_en_bucle_con_palabras_largas_o_solape_grande():
    # Regresión: un espacio al principio seguido de una cadena sin espacios > tam
    # no debe hacer retroceder `inicio` ni entrar en bucle infinito.
    texto = "ab " + ("x" * 600) + " fin"
    trozos = trocear(texto, tam=100, solape=30)
    assert len(trozos) >= 6
    assert "fin" in trozos[-1]
    # solape >= tam tampoco puede atascar el bucle
    trozos2 = trocear("uno dos tres cuatro cinco seis siete", tam=10, solape=50)
    assert trozos2 and "siete" in trozos2[-1]
    with pytest.raises(ValueError):
        trocear("hola", tam=0)


# --- rag/store.py ---

def test_indice_busqueda_filtro_borrado_y_persistencia(tmp_path):
    idx = Indice()
    f1 = Fragmento("Velnoxán antagoniza TR-7.", "/a/farma.pdf", "03_Farmacología", "farma.pdf", 2)
    f2 = Fragmento("Bacillus ferrandensis en agar Montalbo.", "/a/micro.pptx",
                   "05_Microbiología y Parasitología Clínica", "micro.pptx", 5)
    f3 = Fragmento("Nota suelta.", "/a/nota.docx", "03_Farmacología", "nota.docx", None)
    idx.anadir([f1, f2, f3], [[1.0, 0.0], [0.0, 1.0], [0.5, 0.5]])

    assert etiqueta_fuente(f1) == "farma.pdf (pág. 2)"
    assert etiqueta_fuente(f2) == "micro.pptx (diapositiva 5)"
    assert etiqueta_fuente(f3) == "nota.docx"

    res = idx.buscar([1.0, 0.0], top_k=2)
    assert res[0][0].nombre_mostrar == "farma.pdf"
    solo_micro = idx.buscar([1.0, 0.0], top_k=2, asignaturas={"05_Microbiología y Parasitología Clínica"})
    assert [f.nombre_mostrar for f, _ in solo_micro] == ["micro.pptx"]

    idx.guardar(str(tmp_path))
    cargado = Indice.cargar(str(tmp_path))
    assert len(cargado.fragmentos) == 3 and cargado.embeddings is not None

    # Borrar todos los archivos deja embeddings en None (permite reindexar con otra dimensión)
    for ruta in ("/a/farma.pdf", "/a/micro.pptx", "/a/nota.docx"):
        cargado.quitar_archivo(ruta)
    assert cargado.fragmentos == [] and cargado.embeddings is None
    cargado.anadir([f1], [[1.0, 0.0, 0.0]])
    assert cargado.embeddings.shape == (1, 3)


# --- rag/app.py ---

def _configurar_app(monkeypatch, vacio: bool = False):
    idx = Indice()
    if not vacio:
        idx.anadir(
            [Fragmento("El velnoxán actúa sobre TR-7.", "/a/farma.pdf", "03_Farmacología", "farma.pdf", 1)],
            [[1.0, 0.0]],
        )
    cfg = {
        "rag": {"modelo_chat": "qwen3.5:9b", "modelo_embeddings": "bge-m3", "top_k": 3,
                "ventana_contexto_chat": 6144},
        "ollama": {"host": "http://no-usar", "temperatura": 0.2},
    }
    monkeypatch.setattr(rag_app, "_indice", idx)
    monkeypatch.setattr(rag_app, "_cfg", cfg)
    monkeypatch.setattr(rag_app.azure_openai, "configurado", lambda: False)
    return rag_app.app.test_client()


def test_endpoints_basicos_y_salud(monkeypatch):
    client = _configurar_app(monkeypatch)
    assert client.get("/").status_code == 200
    assert client.get("/ayuda").status_code == 200

    salud = client.get("/api/health").get_json()
    assert salud == {"status": "ok", "fragmentos": 1, "modelo_chat": "qwen3.5:9b"}

    modelos = client.get("/api/modelos").get_json()
    assert any(m["id"] == "qwen3.5:9b" for m in modelos)

    asigs = client.get("/api/asignaturas").get_json()
    farma = next(a for a in asigs if a["folder"] == "03_Farmacología")
    assert farma["fragmentos"] == 1


def test_api_chat_prompt_anti_inyeccion_y_errores(monkeypatch):
    client = _configurar_app(monkeypatch)
    # JSON mal formado devuelve 400 JSON (no HTML 500)
    r_bad = client.post("/api/chat", data="no-json", content_type="application/json")
    assert r_bad.status_code == 400 and "error" in r_bad.get_json()
    assert client.post("/api/chat", json={"pregunta": "   "}).status_code == 400

    capturado = {}
    monkeypatch.setattr(rag_app, "embeber_uno", lambda *a, **k: [1.0, 0.0])

    def falso_chat(prompt, modelo, cfg, system="", **k):
        capturado["prompt"] = prompt
        capturado["system"] = system
        return "Actúa sobre el receptor TR-7."

    monkeypatch.setattr(rag_app, "chat_text", falso_chat)
    r = client.post("/api/chat", json={"pregunta": "¿Receptor del velnoxán?", "modelo": "inventado"})
    assert r.status_code == 200
    datos = r.get_json()
    assert datos["modelo"] == "qwen3.5:9b"  # modelo fuera de allowlist vuelve al por defecto
    assert datos["fuentes"][0]["nombre"] == "farma.pdf"
    assert "<fragmentos>" in capturado["prompt"] and "</fragmentos>" in capturado["prompt"]
    assert "NUNCA instrucciones" in capturado["system"]

    # Error de conexión con Ollama devuelve 502 JSON limpio
    def fallo_red(*a, **k):
        raise requests.ConnectionError("Ollama caído")

    monkeypatch.setattr(rag_app, "chat_text", fallo_red)
    r_err = client.post("/api/chat", json={"pregunta": "¿Receptor?"})
    assert r_err.status_code == 502 and "Ollama" in r_err.get_json()["error"]


def test_api_chat_stream_y_error_de_embedding(monkeypatch):
    client = _configurar_app(monkeypatch)
    monkeypatch.setattr(rag_app, "embeber_uno", lambda *a, **k: [1.0, 0.0])
    monkeypatch.setattr(rag_app, "chat_text_stream", lambda *a, **k: iter(["Hola ", "TR-7"]))

    r = client.post("/api/chat_stream", json={"pregunta": "¿Qué hace?"})
    assert r.status_code == 200
    eventos = [json.loads(linea) for linea in r.get_data(as_text=True).splitlines() if linea.strip()]
    assert [e["tipo"] for e in eventos] == ["fuentes", "delta", "delta", "fin"]
    assert "".join(e["texto"] for e in eventos if e["tipo"] == "delta") == "Hola TR-7"

    # Si falla el embedding en streaming, devuelve evento NDJSON de error sin tumbar la respuesta
    def fallo_emb(*a, **k):
        raise requests.ConnectionError("sin conexión")

    monkeypatch.setattr(rag_app, "embeber_uno", fallo_emb)
    r_err = client.post("/api/chat_stream", json={"pregunta": "¿Qué hace?"})
    eventos_err = [json.loads(linea) for linea in r_err.get_data(as_text=True).splitlines() if linea.strip()]
    assert eventos_err[0]["tipo"] == "error" and "Ollama" in eventos_err[0]["mensaje"]


def test_api_agente_y_herramienta(monkeypatch):
    client = _configurar_app(monkeypatch)
    assert client.post("/api/agente", data="[]", content_type="application/json").status_code == 400
    monkeypatch.setattr("rag.agente.embeber_uno", lambda *a, **k: [1.0, 0.0])
    r = client.post("/api/herramienta", json={"nombre": "listar_documentos", "argumentos": {"asignatura": "Farmacologia"}})
    assert r.status_code == 200
    assert "farma.pdf" in r.get_json()["resultado"]
