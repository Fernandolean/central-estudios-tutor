"""Repaso con Azure (sin red): python -m tests.test_repaso (desde ~/video-pipeline)."""
import tempfile
from pathlib import Path

from visor.repaso import anki_txt, barajar, configurado, leer_env, normalizar, url_base_v1


def test_url_base_v1():
    for endpoint in ("https://r.openai.azure.com/", "https://r.openai.azure.com/openai/v1",
                     "https://r.openai.azure.com/openai/v1/"):
        assert url_base_v1(endpoint) == "https://r.openai.azure.com/openai/v1"


def test_normalizar():
    datos = {
        "preguntas": [
            {"pregunta": "¿Qué es un agonista parcial?", "opciones": ["A", "B", "C", "D"], "correcta": 1,
             "explicacion": "Porque sí.", "minuto": "12:30"},
            {"pregunta": "Índice fuera de rango", "opciones": ["A", "B"], "correcta": 5},
            {"pregunta": "Una sola opción", "opciones": ["A"], "correcta": 0},
            {"pregunta": "Minuto raro", "opciones": ["A", "B"], "correcta": 0, "minuto": "hacia el final"},
            "no soy un dict",
        ],
        "tarjetas": [{"frente": "IC50", "reverso": "Concentración inhibitoria 50 %"},
                     {"frente": "sin reverso", "reverso": ""}],
    }
    r = normalizar(datos)
    assert [p["pregunta"] for p in r["preguntas"]] == ["¿Qué es un agonista parcial?", "Minuto raro"]
    p0 = r["preguntas"][0]
    assert p0["opciones"][p0["correcta"]] == "B"  # barajadas, pero la correcta sigue siendo la misma opción
    assert normalizar(datos)["preguntas"][0]["opciones"] == p0["opciones"]  # mismo orden cada vez
    assert r["preguntas"][0]["segundos"] == 750
    assert r["preguntas"][1]["segundos"] is None
    assert r["tarjetas"] == [{"frente": "IC50", "reverso": "Concentración inhibitoria 50 %"}]
    assert normalizar({}) == {"preguntas": [], "tarjetas": []}


def test_env_y_configurado():
    with tempfile.TemporaryDirectory() as d:
        ruta = Path(d) / ".env"
        ruta.write_text("# comentario\nAZURE_OPENAI_ENDPOINT=https://x/\nAZURE_OPENAI_API_KEY=pega_aqui_tu_clave\n"
                        "AZURE_DEPLOYMENT=\"gpt-4.1-mini\"\n", encoding="utf-8")
        env = leer_env(ruta)
        assert env["AZURE_DEPLOYMENT"] == "gpt-4.1-mini"
        assert not configurado(env)  # la clave de ejemplo no cuenta
        assert configurado({**env, "AZURE_OPENAI_API_KEY": "abc123"})
        assert leer_env(Path(d) / "no_existe") == {}


def test_barajar_reparte_la_correcta():
    posiciones = {barajar(f"pregunta {i}", ["a", "b", "c", "d"], 0)[1] for i in range(40)}
    assert posiciones == {0, 1, 2, 3}


def test_anki_txt():
    texto = anki_txt({"tarjetas": [{"frente": "a\tb", "reverso": "c"}]})
    lineas = texto.splitlines()
    assert lineas[0] == "#separator:tab"
    assert lineas[2] == '"a\tb"\tc'  # un tabulador dentro del texto va entre comillas


if __name__ == "__main__":
    test_url_base_v1()
    test_normalizar()
    test_barajar_reparte_la_correcta()
    test_env_y_configurado()
    test_anki_txt()
    print("OK")
