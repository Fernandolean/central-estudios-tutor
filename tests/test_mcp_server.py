"""Servidor MCP del tutor sin Ollama: python -m pytest tests/test_mcp_server.py (desde ~/video-pipeline)."""
import asyncio

from rag.mcp_server import _test_texto, crear_servidor
from rag.store import Fragmento, Indice

CFG = {"rag": {"modelo_chat": "falso", "modelo_embeddings": "falso", "top_k": 1}, "ollama": {"host": "http://no-usar"}}


def _indice() -> Indice:
    idx = Indice()
    idx.anadir([Fragmento("El velnoxán antagoniza el receptor TR-7.", "/a/farma.pdf", "03_Farmacología", "farma.pdf", 1)],
               [[1.0, 0.0]])
    return idx


def _texto(resultado) -> str:
    assert not resultado.is_error
    return "".join(getattr(b, "text", "") for b in resultado.content)


def test_publica_las_herramientas_y_busca(monkeypatch):
    monkeypatch.setattr("rag.agente.embeber_uno", lambda texto, *a, **k: [1.0, 0.0])
    servidor = crear_servidor(_indice(), CFG)
    nombres = {t.name for t in asyncio.run(servidor.list_tools())}
    assert nombres == {"buscar_apuntes", "generar_test", "listar_documentos", "mis_fallos", "consultar_progreso",
                       "generar_infografia", "generar_podcast", "estado_trabajos"}
    texto = _texto(asyncio.run(servidor.call_tool("buscar_apuntes", {"consulta": "velnoxán"})))
    assert "TR-7" in texto and "farma.pdf (pág. 1)" in texto


def test_el_test_lleva_las_soluciones_al_final():
    texto = _test_texto([{"pregunta": "¿Receptor?", "opciones": ["TR-7", "H1", "D2", "M3"], "correcta": 0,
                          "explicacion": "Lo dicen los apuntes.", "fuente": "farma.pdf (pág. 1)"}])
    assert texto.index("A) TR-7") < texto.index("SOLUCIONES") < texto.index("1. A: Lo dicen")
