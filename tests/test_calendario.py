"""Calendario del visor: python -m tests.test_calendario (desde ~/video-pipeline)."""
from datetime import date

from visor.datos import EXTRA_DEFECTO, calendario_mes, fecha_clase

BQ, TF = "02_Bioquímica Clínica", "06_Tecnología Farmacéutica"
HORARIO = {1: [BQ, TF]}  # martes


def clase(slug, asignatura, subida="", grabacion="", sadeca=False):
    return {"slug": slug, "fecha_grabacion": grabacion, "fecha": "2026-10-20",
            "extra": {**EXTRA_DEFECTO, "asignatura": asignatura, "fecha_subida": subida, "sadeca": sadeca}}


def dia(semanas, fecha):
    return next(d for s in semanas for d in s if d["fecha"] == fecha)


def test_calendario():
    # Manda la fecha de subida; sin ella, la de grabación marcada como estimada
    assert fecha_clase(clase("a", BQ, "2026-10-13", "2026-10-15")) == (date(2026, 10, 13), False)
    assert fecha_clase(clase("a", BQ, "", "2026-10-15")) == (date(2026, 10, 15), True)
    assert fecha_clase(clase("a", BQ, "basura", "")) == (date(2026, 10, 20), True)

    clases = [clase("bq", BQ, "2026-10-13", "2026-10-15"),
              clase("sad", TF, "2026-10-13", sadeca=True)]  # SADECA ni sale ni cuenta como clase
    semanas = calendario_mes(clases, 2026, 10, HORARIO, hoy=date(2026, 10, 21), inicio_curso=date(2026, 10, 13))
    assert all(len(s) == 7 and s[0]["fecha"].weekday() == 0 for s in semanas)
    martes = dia(semanas, date(2026, 10, 13))
    assert [c["slug"] for c in martes["clases"]] == ["bq"]
    assert martes["sin_video"] == [TF]
    assert dia(semanas, date(2026, 10, 20))["sin_video"] == [BQ, TF]
    assert dia(semanas, date(2026, 10, 27))["sin_video"] == []  # futuro
    assert dia(semanas, date(2026, 10, 6))["sin_video"] == []  # antes del inicio de curso
    assert dia(semanas, date(2026, 10, 15))["clases"] == []  # la grabación no manda


if __name__ == "__main__":
    test_calendario()
    print("OK")
