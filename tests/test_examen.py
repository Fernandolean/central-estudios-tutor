"""Examen y repaso espaciado: python -m tests.test_examen (desde ~/video-pipeline)."""
import json
import tempfile
from datetime import date, timedelta
from pathlib import Path

from visor.examen import (CAJA_DOMINADA, banco, corregir, filtrar, leer_progreso, pendientes, pregunta_id,
                          registrar)

HOY = date(2026, 10, 18)
QF = "01_Química Farmacéutica"


def _salida(d: Path) -> list[dict]:
    clases = []
    for slug, asig, sadeca in (("qf1", QF, False), ("sad1", QF, True), ("bq1", "02_Bioquímica Clínica", False)):
        (d / slug).mkdir()
        (d / slug / "repaso.json").write_text(json.dumps({"preguntas": [
            {"pregunta": f"¿{slug}?", "opciones": ["a", "b", "c", "d"], "correcta": 2, "segundos": 10.0}]}),
            encoding="utf-8")
        clases.append({"slug": slug, "titulo": slug, "extra": {"asignatura": asig, "sadeca": sadeca}})
    clases.append({"slug": "sin_repaso", "titulo": "x", "extra": {"asignatura": QF, "sadeca": False}})
    return clases


def test_banco_y_filtros():
    with tempfile.TemporaryDirectory() as d:
        b = banco(Path(d), _salida(Path(d)))
        assert [p["slug"] for p in b] == ["qf1", "sad1", "bq1"]  # la clase sin repaso no rompe nada
        assert b[0]["id"] == pregunta_id("qf1", "¿qf1?")
        assert {p["slug"] for p in filtrar(b, QF)} == {"qf1"}
        assert [p["slug"] for p in filtrar(b, "_sadeca")] == ["sad1"]
        assert len(filtrar(b, "")) == 3


def test_leitner():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        b = banco(d, _salida(d))
        por_id = {p["id"]: p for p in b}
        qf, bq = b[0]["id"], b[2]["id"]

        # Acertar una pregunta nueva no la programa; fallarla sí, para mañana
        res = corregir(por_id, {qf: 1, bq: 2})
        assert [r["acierto"] for r in res] == [False, True]
        resumen = registrar(d, res, HOY, "examen", "", token="t1")
        assert (resumen["n"], resumen["aciertos"]) == (2, 1)
        prog = leer_progreso(d)
        assert prog["preguntas"][qf]["proxima"] == (HOY + timedelta(days=1)).isoformat()
        assert prog["preguntas"][bq]["proxima"] is None
        assert pendientes(b, prog, HOY) == []
        assert [p["id"] for p in pendientes(b, prog, HOY + timedelta(days=1))] == [qf]

        # El mismo examen reenviado (recargar la página) no cuenta dos veces
        registrar(d, res, HOY, "examen", "", token="t1")
        assert len(leer_progreso(d)["examenes"]) == 1
        assert leer_progreso(d)["preguntas"][qf]["fallos"] == 1

        # Cada acierto la aleja hasta darla por dominada; en blanco cuenta como fallo
        dia = HOY
        for dias in (3, 7, 14):
            dia += timedelta(days=1)
            registrar(d, corregir(por_id, {qf: 2}), dia, "fallos", "")
            assert leer_progreso(d)["preguntas"][qf]["proxima"] == (dia + timedelta(days=dias)).isoformat()
        registrar(d, corregir(por_id, {qf: 2}), dia, "fallos", "")
        entrada = leer_progreso(d)["preguntas"][qf]
        assert entrada["caja"] == CAJA_DOMINADA and entrada["proxima"] is None
        registrar(d, corregir(por_id, {qf: None}), dia, "fallos", "")
        assert leer_progreso(d)["preguntas"][qf]["caja"] == 1


if __name__ == "__main__":
    test_banco_y_filtros()
    test_leitner()
    print("OK")
