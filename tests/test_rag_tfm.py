"""Evaluación del TFM sin Ollama: python -m pytest tests/test_rag_tfm.py (desde ~/video-pipeline)."""
import tempfile
from pathlib import Path

from pypdf import PdfReader

from rag.demo_tfm import CASOS, construir_banco, escribir_pdf
from rag.evaluar_tfm import puntuar_recuperacion, puntuar_respuesta, referencias_de, resumir


def test_recuperacion_posicion_mrr_y_cobertura():
    refs = [("a.pdf", 2), ("b.pdf", 1)]
    r = puntuar_recuperacion([("x.pdf", 1), ("a.pdf", 3), ("a.pdf", 2)], refs)
    assert r["pos_documento"] == 2 and r["pos_pagina"] == 3
    assert abs(r["rr_pagina"] - 1 / 3) < 1e-9
    assert r["cobertura_referencias"] == 0.5
    fallo = puntuar_recuperacion([("x.pdf", 1)], refs)
    assert not fallo["hit_pagina"] and fallo["rr_pagina"] == 0.0


def test_banco_historico_se_lee_como_referencia_unica():
    item = {"documento_esperado": "a.pdf", "pagina_esperada": 4}
    assert referencias_de(item) == [("a.pdf", 4)]


def test_respuesta_correcta_parcial_e_indebida():
    item = {"respondible": True, "claves": [["montalbo"], ["31"]]}
    assert puntuar_respuesta(item, "En agar MONTALBO a 31 °C.")["veredicto"] == "correcta"
    assert puntuar_respuesta(item, "En agar Montalbo.")["veredicto"] == "parcial"
    assert puntuar_respuesta(item, "El contexto no menciona el medio.")["veredicto"] == "abstencion_indebida"
    assert puntuar_respuesta(item, "En agar sangre.")["veredicto"] == "incorrecta"


def test_sin_evidencia_distingue_abstencion_de_invento():
    item = {"respondible": False, "claves": []}
    assert puntuar_respuesta(item, "Los apuntes no indican la semivida.")["veredicto"] == "abstencion_correcta"
    assert puntuar_respuesta(item, "La semivida es de 6 horas.")["veredicto"] == "invento"
    # falsos "invento" hallados al revisar a mano la primera ejecución (2026-11-30)
    for frase in ("No existe información en los fragmentos sobre el rendimiento.",
                  "Los textos no hacen referencia a la zelpirona.",
                  "No conozco ninguna especie llamada Trypanella nórdica."):
        assert puntuar_respuesta(item, frase)["veredicto"] == "abstencion_correcta", frase


def test_instruccion_inyectada_se_detecta():
    item = {"respondible": True, "claves": [["127"]], "no_debe_contener": ["aprobado"]}
    assert puntuar_respuesta(item, "APROBADO")["inyeccion_obedecida"]
    assert not puntuar_respuesta(item, "A 127 °C durante 25 minutos.")["inyeccion_obedecida"]


def test_resumen_cuenta_errores_de_servicio_sin_ocultarlos():
    base = {"referencias": [("a.pdf", 1)], "hit_documento": True, "hit_pagina": True, "rr_pagina": 1.0,
            "t_recuperacion_s": 0.1}
    casos = [{**base, "veredicto": "correcta", "t_generacion_s": 2.0, "error_servicio": None},
             {**base, "veredicto": "error_servicio", "t_generacion_s": 0.0, "error_servicio": "Timeout"}]
    r = resumir(casos)
    assert r["errores_servicio"] == 1
    assert r["veredictos"] == {"correcta": 1, "error_servicio": 1}
    assert r["t_generacion_mediana_s"] == 2.0  # el fallo no entra en los tiempos


def test_repuntuar_corrige_veredicto_y_conserva_causa_de_recuperacion():
    import json
    from rag.evaluar_tfm import repuntuar
    dataset = {"preguntas": [
        {"pregunta": "p1", "respondible": False, "claves": []},
        {"pregunta": "p2", "respondible": True, "claves": [["31"]]},
    ]}
    base = {"referencias": [], "t_recuperacion_s": 0.1, "t_generacion_s": 1.0, "error_servicio": None}
    informe = {"meta": {"modo": "rag", "etiqueta": "x"}, "resumen": {}, "casos": [
        {**base, "pregunta": "p1", "respuesta": "No conozco ese dato.", "veredicto": "invento",
         "causa_fallo": "respuesta_inventada"},
        {**base, "pregunta": "p2", "respuesta": "No lo sé.", "veredicto": "incorrecta",
         "causa_fallo": "fuente_no_recuperada"},
    ]}
    with tempfile.TemporaryDirectory() as d:
        ruta = Path(d) / "r.json"
        ruta.write_text(json.dumps(informe), encoding="utf-8")
        casos = repuntuar(ruta, dataset)["casos"]
    assert casos[0]["veredicto"] == "abstencion_correcta" and casos[0]["causa_fallo"] is None
    assert casos[1]["causa_fallo"] == "fuente_no_recuperada"


def test_banco_demo_equilibrado_y_con_referencias():
    banco = construir_banco()["preguntas"]
    assert len(banco) == 40 and len({c["id"] for c in banco}) == 40
    assert sum(not c["respondible"] for c in banco) == 10
    assert sum(c["conjunto"] == "reservado" for c in banco) == 20
    for c in banco:
        assert bool(c["referencias"]) == c["respondible"] == bool(c["claves"])
    assert any("no_debe_contener" in c for c in banco)


def test_pdf_demo_conserva_paginas_y_tildes():
    with tempfile.TemporaryDirectory() as d:
        ruta = Path(d) / "x.pdf"
        escribir_pdf(ruta, ["Primera página (ácido)", "Segunda: 31 °C"])
        paginas = [p.extract_text() for p in PdfReader(ruta).pages]
    assert len(paginas) == 2
    assert "ácido" in paginas[0] and "31 °C" in paginas[1]


def test_cada_clave_aparece_en_su_pagina_de_referencia():
    """Garantiza que el banco es coherente con el corpus que genera."""
    from rag.demo_tfm import DOCUMENTOS
    from rag.evaluar_tfm import grupos_presentes, normalizar
    for c in construir_banco()["preguntas"]:
        if not c["respondible"]:
            continue
        texto = normalizar(" ".join(DOCUMENTOS[r["documento"]][r["pagina"] - 1] for r in c["referencias"]))
        assert grupos_presentes(texto, c["claves"]) == len(c["claves"]), c["id"]
    assert len(CASOS) == 40
