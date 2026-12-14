"""Catálogo de la clase (extra.json): python -m tests.test_datos (desde ~/video-pipeline)."""
import json
import tempfile
from pathlib import Path

from visor.datos import _leer_extra, guardar_extra

QF = "01_Química Farmacéutica"


def test_asignatura_del_pipeline_si_no_hay_catalogo():
    with tempfile.TemporaryDirectory() as d:
        c = Path(d)
        (c / "meta.json").write_text(json.dumps({"base_name": "x", "asignatura": QF}), encoding="utf-8")
        assert _leer_extra(c)["asignatura"] == QF  # sin extra.json: la del pipeline

        guardar_extra(c, {"miniatura": "01.jpg"})  # elegir portada no la borra
        assert _leer_extra(c)["asignatura"] == QF

        guardar_extra(c, {"asignatura": ""})  # quitarla a mano en el visor manda
        assert _leer_extra(c)["asignatura"] == ""


def test_sin_asignatura_en_ningun_sitio():
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "meta.json").write_text(json.dumps({"base_name": "x"}), encoding="utf-8")
        assert _leer_extra(Path(d))["asignatura"] == ""


if __name__ == "__main__":
    test_asignatura_del_pipeline_si_no_hay_catalogo()
    test_sin_asignatura_en_ningun_sitio()
    print("OK")
