"""Tutor con agente sin Ollama: python -m pytest tests/test_agente.py (desde ~/video-pipeline)."""
import json

from rag.agente import MAX_PASOS, Tutor, validar_test
from rag.store import Fragmento, Indice

CFG = {"rag": {"modelo_chat": "falso", "modelo_embeddings": "falso", "top_k": 2},
       "ollama": {"host": "http://no-usar"}}


def _indice() -> Indice:
    idx = Indice()
    idx.anadir([Fragmento("El velnoxán antagoniza el receptor TR-7.", "/a/farma.pdf", "03_Farmacología", "farma.pdf", 1),
                Fragmento("Bacillus ferrandensis crece en agar Montalbo.", "/a/micro.pdf", "05_Microbiología", "micro.pdf", 3)],
               [[1.0, 0.0], [0.0, 1.0]])
    return idx


def _llamada(nombre, argumentos):
    return {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": nombre, "arguments": argumentos}}]}


class ModeloFalso:
    """Devuelve los mensajes guionizados en orden y guarda lo que recibe."""

    def __init__(self, *respuestas):
        self.respuestas, self.recibidos = list(respuestas), []

    def __call__(self, mensajes, **extra):
        self.recibidos.append((list(mensajes), extra))
        return self.respuestas.pop(0)


def _tutor(modelo) -> Tutor:
    return Tutor(_indice(), CFG, llamar=modelo, embeber=lambda texto: [1.0, 0.0] if "velnox" in texto else [0.0, 1.0])


def test_busca_y_responde_con_fuentes():
    modelo = ModeloFalso(_llamada("buscar_apuntes", {"consulta": "velnoxán"}),
                         {"role": "assistant", "content": "Antagoniza el TR-7."})
    r = _tutor(modelo).responder("¿Qué hace el velnoxán?")
    assert r["respuesta"] == "Antagoniza el TR-7."
    assert r["pasos"] == [{"herramienta": "buscar_apuntes", "argumentos": {"consulta": "velnoxán"}}]
    assert r["fuentes"][0]["nombre"] == "farma.pdf" and r["fuentes"][0]["pagina"] == 1
    resultado_herramienta = modelo.recibidos[1][0][-1]
    assert resultado_herramienta["role"] == "tool" and "TR-7" in resultado_herramienta["content"]
    assert "[Fuente: farma.pdf (pág. 1)]" in resultado_herramienta["content"]


def test_acepta_argumentos_en_texto_y_no_filtra_por_asignatura():
    tutor = _tutor(ModeloFalso())
    assert "TR-7" in tutor.ejecutar("buscar_apuntes", json.dumps({"consulta": "velnoxán"}))
    # una asignatura adivinada por el modelo ya no se acepta en la búsqueda
    assert "no válidos" in tutor.ejecutar("buscar_apuntes", {"consulta": "velnoxán", "asignatura": "05_Microbiología"})


def test_herramienta_o_argumentos_inventados_no_rompen():
    tutor = _tutor(ModeloFalso())
    assert "no existe" in tutor.ejecutar("borrar_todo", {})
    assert "no válidos" in tutor.ejecutar("buscar_apuntes", {"pregunta": "x"})


def test_corta_el_bucle_y_obliga_a_contestar():
    bucle = [_llamada("buscar_apuntes", {"consulta": "x"})] * (MAX_PASOS - 1)
    modelo = ModeloFalso(*bucle, {"role": "assistant", "content": "No está en los apuntes."})
    r = _tutor(modelo).responder("bucle")
    assert r["respuesta"] == "No está en los apuntes."
    assert len(modelo.recibidos) == MAX_PASOS
    assert "tools" not in modelo.recibidos[-1][1]  # la última llamada ya no ofrece herramientas


def test_generar_test_valida_y_lo_devuelve_aparte():
    test_json = {"preguntas": [
        {"pregunta": "¿Receptor del velnoxán?", "opciones": ["TR-7", "H1", "D2", "M3"], "correcta": 0,
         "explicacion": "Lo dicen los apuntes.", "fuente": "[Fuente: farma.pdf (pág. 1)]"},
        {"pregunta": "Mal formada", "opciones": ["a", "b", "c"], "correcta": 0}]}
    modelo = ModeloFalso(_llamada("generar_test", {"tema": "velnoxán", "n": 3}),
                         {"role": "assistant", "content": json.dumps(test_json)},
                         {"role": "assistant", "content": "Aquí tienes tu test."})
    r = _tutor(modelo).responder("Hazme un test del velnoxán")
    assert len(r["test"]) == 1
    p = r["test"][0]
    assert p["opciones"][p["correcta"]] == "TR-7" and p["fuente"] == "farma.pdf (pág. 1)"
    assert modelo.recibidos[1][1]["format"] == "json"
    assert modelo.recibidos[1][1]["num_predict"] >= 3 * 200  # cabe el JSON de 3 preguntas
    assert "soluciones ocultas" in modelo.recibidos[2][0][-1]["content"]


def test_test_invalido_se_comunica_al_modelo():
    modelo = ModeloFalso(
        {"role": "assistant", "content": "esto no es json"},
        {"role": "assistant", "content": "sigue sin ser json"},
    )
    tutor = _tutor(modelo)
    assert "no devolvió un test válido" in tutor.generar_test("velnoxán")
    assert tutor.test is None


def test_validar_test_descarta_indices_fuera_de_rango():
    datos = {"preguntas": [
        {"pregunta": "p", "opciones": ["a", "b", "c", "d"], "correcta": 4},
        {"pregunta": "bool", "opciones": ["a", "b", "c", "d"], "correcta": True},
        {"pregunta": "bool2", "opciones": ["a", "b", "c", "d"], "correcta": False},
        "basura",
    ]}
    assert validar_test(datos, 5) == []


def test_mis_fallos_lista_las_pendientes_y_filtra(tmp_path, monkeypatch):
    from visor.examen import pregunta_id
    clases = [{"slug": "c1", "titulo": "Clase velnoxán", "extra": {"asignatura": "03_Farmacología", "sadeca": False}},
              {"slug": "c2", "titulo": "Clase bacilos", "extra": {"asignatura": "05_Microbiología", "sadeca": False}}]
    monkeypatch.setattr("rag.agente.listar_clases", lambda salida: clases)
    progreso = {}
    for c, texto, fallos, proxima in [("c1", "¿Receptor del velnoxán?", 3, "2000-01-01"),
                                       ("c2", "¿Agar del B. ferrandensis?", 1, "2999-01-01"),
                                       ("c1", "Dominada", 2, None)]:
        repaso = tmp_path / c / "repaso.json"
        repaso.parent.mkdir(exist_ok=True)
        previas = json.loads(repaso.read_text(encoding="utf-8"))["preguntas"] if repaso.exists() else []
        repaso.write_text(json.dumps({"preguntas": previas + [{"pregunta": texto, "opciones": ["TR-7", "H1"], "correcta": 0}]}),
                          encoding="utf-8")
        progreso[pregunta_id(c, texto)] = {"fallos": fallos, "proxima": proxima}
    (tmp_path / "progreso.json").write_text(json.dumps({"preguntas": progreso}), encoding="utf-8")
    tutor = Tutor(_indice(), {**CFG, "rutas": {"salida": str(tmp_path)}})

    todas = tutor.ejecutar("mis_fallos", {})
    assert todas.startswith("2 preguntas falladas en repaso, 1 tocan hoy")
    assert "Dominada" not in todas
    assert todas.index("velnoxán") < todas.index("ferrandensis")  # la más fallada primero
    assert "correcta: TR-7" in todas
    solo_farma = tutor.ejecutar("mis_fallos", {"asignatura": "farmacología"})
    assert "velnoxán" in solo_farma and "ferrandensis" not in solo_farma
    # sin tilde también encuentra la asignatura
    sin_tilde = tutor.ejecutar("mis_fallos", {"asignatura": "Farmacologia"})
    assert "velnoxán" in sin_tilde and "ferrandensis" not in sin_tilde
    assert "No hay registro" in _tutor(ModeloFalso()).mis_fallos()


def test_consultar_progreso_por_asignatura(tmp_path, monkeypatch):
    from visor.examen import CAJA_DOMINADA, pregunta_id
    clases = [{"slug": "c1", "titulo": "Clase 1", "extra": {"asignatura": "03_Farmacología", "sadeca": False, "visto": True}},
              {"slug": "c2", "titulo": "Clase 2", "extra": {"asignatura": "03_Farmacología", "sadeca": False}}]
    monkeypatch.setattr("rag.agente.listar_clases", lambda salida: clases)
    (tmp_path / "c1").mkdir()
    textos = ["¿Dominada?", "¿En repaso?", "¿Sin practicar?", "¿A la primera?"]
    (tmp_path / "c1" / "repaso.json").write_text(json.dumps({"preguntas": [
        {"pregunta": t, "opciones": ["a", "b"], "correcta": 0} for t in textos]}), encoding="utf-8")
    (tmp_path / "progreso.json").write_text(json.dumps({
        "preguntas": {pregunta_id("c1", textos[0]): {"caja": CAJA_DOMINADA, "proxima": None},
                      pregunta_id("c1", textos[1]): {"caja": 1, "proxima": "2999-01-01"},
                      pregunta_id("c1", textos[3]): {"caja": 0, "proxima": None, "aciertos": 1}},
        "examenes": [{"fecha": "2026-12-01", "asignatura": "03_Farmacología", "n": 10, "aciertos": 7}]}),
        encoding="utf-8")
    texto = Tutor(_indice(), {**CFG, "rutas": {"salida": str(tmp_path)}}).ejecutar("consultar_progreso",
                                                                                 {"asignatura": "farmacología"})
    assert "1/2 clases vistas" in texto
    assert "4 preguntas de repaso: 1 dominadas, 1 acertadas a la primera, 1 en repaso, 1 sin practicar" in texto
    assert "acertó el 70%" in texto


def test_infografia_y_podcast_se_lanzan_en_segundo_plano(tmp_path):
    import time
    cfg = {**CFG, "trabajos": {"dir": str(tmp_path), "candado": str(tmp_path / "gpu.lock"),
                               "infografia": {"comando": ["echo", "ficha de {tema}"]}}}
    tutor = Tutor(_indice(), cfg)
    assert "no está disponible" in tutor.ejecutar("generar_podcast", {"asignatura": "Farmacología", "tema": "x"})
    assert "no válidos" in tutor.ejecutar("generar_infografia", {"asignatura": "", "tema": "x"})
    # evita inyección de opciones CLI (argumentos que empiezan por '-')
    assert "no válidos" in tutor.ejecutar("generar_infografia", {"asignatura": "Farmacología", "tema": "--help"})
    assert "no válidos" in tutor.ejecutar("generar_infografia", {"asignatura": "-x", "tema": "Tema 1"})
    # cwd inexistente no deja trabajo huérfano
    cfg_mal = {**CFG, "trabajos": {"dir": str(tmp_path / "mal"), "candado": str(tmp_path / "gpu.lock"),
                                   "infografia": {"cwd": str(tmp_path / "no_existe"), "comando": ["echo", "{tema}"]}}}
    tutor_mal = Tutor(_indice(), cfg_mal)
    assert "no válidos" in tutor_mal.ejecutar("generar_infografia", {"asignatura": "Farmacología", "tema": "Tema 1"})
    assert "No se ha pedido" in tutor_mal.estado_trabajos()
    # el tema llega como argumento, no por una shell: ni se ejecuta ni rompe el comando
    aviso = tutor.ejecutar("generar_infografia", {"asignatura": "Farmacología", "tema": "Tema 1; rm -rf ~"})
    assert "segundo plano" in aviso
    for _ in range(50):
        if "terminado" in tutor.estado_trabajos():
            break
        time.sleep(0.1)
    estado = tutor.estado_trabajos()
    assert "terminado" in estado and "ficha de Tema 1; rm -rf ~" in estado


def test_listar_documentos_por_asignatura():
    tutor = _tutor(ModeloFalso())
    assert "farma.pdf" in tutor.listar_documentos("03_Farmacología")
    assert "micro.pdf" not in tutor.listar_documentos("03_Farmacología")
    # nombre corto y sin tildes también filtra correctamente
    assert "farma.pdf" in tutor.listar_documentos("Farmacologia")
    assert "micro.pdf" not in tutor.listar_documentos("Farmacologia")
    assert "micro.pdf" in tutor.listar_documentos()
