"""Apartados por parcial dentro de cada asignatura del listado."""
from visor.filtros import por_secciones


def _clase(slug, categoria="", parcial=""):
    return {"slug": slug, "extra": {"categoria": categoria, "parcial": parcial}}


def test_practicas_van_aparte_aunque_tengan_parcial():
    clases = [_clase("p1", parcial="1"), _clase("prac", "practicas", "1"),
              _clase("p2", "teoria", "2"), _clase("nada"), _clase("raro", parcial="9")]
    secciones = {sid: [c["slug"] for c in cs] for sid, _, cs in por_secciones(clases)}
    assert secciones == {"1": ["p1"], "2": ["p2"], "practicas": ["prac"], "": ["nada", "raro"]}


def test_sin_apartados_vacios():
    assert [sid for sid, _, _ in por_secciones([_clase("a", parcial="2")])] == ["2"]
