"""Pruebas de regresión de base fiable P0 (MEJ-02, 07, 08, 09, 10, 11, 12, 18, 28, 34, 36).

Sin Ollama ni datos reales: cubre configuración portable, seguridad CORS/Host,
elección explícita local vs nube, validación estricta de API, índice atómico y
versionado, indexado incremental resistente a fallos, presupuesto global del
agente, respuestas vacías, diagnóstico JSON y aislamiento de fábrica Flask.
"""
import json
import os
from pathlib import Path

import numpy as np
import pytest
import requests

import rag.app as rag_app
from pipeline.utils import ConfigError, cargar_config, validar_config
from rag.agente import Tutor
from rag.catalogo import modelo_instalado
from rag.diagnose import diagnosticar
from rag.indexar import indexar
from rag.store import (
    Fragmento,
    Indice,
    IndiceCorruptoError,
    IndiceIncompatibleError,
)


def _cfg_base(tmp_path: Path, **rag_extra) -> dict:
    return {
        "rutas": {"salida": str(tmp_path / "salida")},
        "ollama": {"host": "http://127.0.0.1:11434", "temperatura": 0.2, "ventana_contexto": 8192},
        "farmacia3": {"raiz": str(tmp_path / "apuntes")},
        "rag": {
            "indice_path": str(tmp_path / "indice"),
            "modelo_embeddings": "bge-m3",
            "modelo_chat": "qwen3.5:9b",
            "tam_chunk": 500,
            "solape_chunk": 50,
            "top_k": 3,
            "puerto_web": 5011,
            "ventana_contexto_chat": 6144,
            **rag_extra,
        },
    }


def _indice_demo(modelo: str = "bge-m3", tam: int = 500, solape: int = 50) -> Indice:
    idx = Indice()
    idx.configurar_meta(modelo, tam_chunk=tam, solape_chunk=solape)
    idx.anadir(
        [Fragmento("El velnoxán antagoniza el receptor TR-7.", "/a/farma.pdf", "03_Farmacología", "farma.pdf", 1)],
        [[1.0, 0.0]],
    )
    return idx


# --- MEJ-02: Configuración validada, rutas portables y coincidencia exacta de modelos ---

def test_cargar_config_resuelve_rutas_desde_otro_directorio(tmp_path, monkeypatch):
    sub = tmp_path / "proyecto"
    sub.mkdir()
    cfg_file = sub / "config.yaml"
    cfg_file.write_text(
        "ollama:\n  host: 'http://localhost:11434/'\n  temperatura: 0.2\n"
        "farmacia3:\n  raiz: 'datos/apuntes'\n"
        "rag:\n  indice_path: 'datos/rag_index'\n  modelo_embeddings: 'bge-m3'\n"
        "  modelo_chat: 'qwen3.5:9b'\n  tam_chunk: 1000\n  solape_chunk: 100\n",
        encoding="utf-8",
    )
    otro = tmp_path / "otro_cwd"
    otro.mkdir()
    monkeypatch.chdir(otro)
    cfg = cargar_config(str(cfg_file))
    assert cfg["farmacia3"]["raiz"] == str((sub / "datos/apuntes").resolve())
    assert cfg["rag"]["indice_path"] == str((sub / "datos/rag_index").resolve())
    assert cfg["ollama"]["host"] == "http://localhost:11434"


def test_validar_config_rechaza_valores_invalidos():
    with pytest.raises(ConfigError):
        validar_config({"ollama": {"host": "ftp://mal"}})
    with pytest.raises(ConfigError):
        validar_config({"ollama": {"host": "http://localhost:11434", "temperatura": 3.5}})
    with pytest.raises(ConfigError):
        validar_config({"rag": {"tam_chunk": 200, "solape_chunk": 200}})
    with pytest.raises(ConfigError):
        validar_config({"rag": {"puerto_web": 70000}})
    with pytest.raises(ConfigError):
        validar_config({"ollama": {"host": "http://localhost:11434", "ventana_contexto": 4096, "ventana_contexto_max": 2048}})


def test_modelo_instalado_exige_coincidencia_exacta():
    instalados = {"bge-m3:latest", "qwen3.5:9b-otro", "qwen3.6:35b-a3b-opt"}
    assert modelo_instalado("bge-m3", instalados)
    assert modelo_instalado("bge-m3:latest", instalados)
    assert not modelo_instalado("qwen3.5:9b", instalados)  # sin falso positivo por subcadena
    assert modelo_instalado("qwen3.6:35b-a3b-opt", instalados)


# --- MEJ-10 y MEJ-11: Metadatos de compatibilidad y persistencia atómica ---

def test_indice_detecta_incompatibilidad_de_modelo_digest_y_chunking(tmp_path):
    idx = _indice_demo(modelo="bge-m3", tam=500, solape=50)
    idx.configurar_meta("bge-m3", tam_chunk=500, solape_chunk=50, modelo_digest="sha256:aaa111")
    idx.guardar(tmp_path)
    cargado = Indice.cargar(tmp_path)
    assert cargado.verificar_compatibilidad("bge-m3", tam_chunk=500, solape_chunk=50, modelo_digest="sha256:aaa111") == []

    # Mismo tamaño de vector pero distinto modelo de embeddings -> incompatible
    with pytest.raises(IndiceIncompatibleError):
        cargado.asegurar_compatibilidad("embeddinggemma-biomed", tam_chunk=500, solape_chunk=50)
    # Distinto digest -> incompatible
    assert cargado.verificar_compatibilidad("bge-m3", tam_chunk=500, solape_chunk=50, modelo_digest="sha256:bbb222")
    # Distinto tam_chunk -> incompatible
    assert cargado.verificar_compatibilidad("bge-m3", tam_chunk=1500, solape_chunk=50)


def test_indice_legado_v1_carga_y_avisa_de_migracion(tmp_path):
    np.save(tmp_path / "embeddings.npy", np.array([[1.0, 0.0]], dtype=np.float32))
    (tmp_path / "fragmentos.json").write_text(
        json.dumps([{"texto": "hola", "archivo": "/a.pdf", "asignatura": "03_Farmacología",
                     "nombre_mostrar": "a.pdf", "pagina": 1}]),
        encoding="utf-8",
    )
    cargado = Indice.cargar(tmp_path)
    assert cargado.es_legado and len(cargado.fragmentos) == 1
    motivos = cargado.verificar_compatibilidad("bge-m3")
    assert any("meta_indice.json" in m for m in motivos)


def test_indice_guardado_interrumpido_y_recuperacion_de_generacion(tmp_path, monkeypatch):
    idx1 = _indice_demo()
    idx1.guardar(tmp_path)
    gen1 = (tmp_path / "CURRENT").read_text(encoding="utf-8").strip()

    # Simular fallo justo antes de actualizar CURRENT: la generación anterior sigue intacta
    idx2 = _indice_demo()
    idx2.anadir([Fragmento("Nuevo", "/a/b.pdf", "03_Farmacología", "b.pdf", 2)], [[0.0, 1.0]])
    real_replace = os.replace

    def fallo_en_current(src, dst):
        if Path(dst).name == "CURRENT":
            raise OSError("disco lleno simulado")
        return real_replace(src, dst)

    monkeypatch.setattr(os, "replace", fallo_en_current)
    with pytest.raises(OSError):
        idx2.guardar(tmp_path)
    monkeypatch.setattr(os, "replace", real_replace)

    assert (tmp_path / "CURRENT").read_text(encoding="utf-8").strip() == gen1
    assert len(Indice.cargar(tmp_path).fragmentos) == 1

    # Guardar una 2ª generación válida y luego corromperla: cargar() falla, recuperar=True vuelve a gen1
    idx2.guardar(tmp_path)
    gen2 = (tmp_path / "CURRENT").read_text(encoding="utf-8").strip()
    assert gen2 != gen1
    (tmp_path / gen2 / "fragmentos.json").write_text("{corrupto", encoding="utf-8")
    with pytest.raises(IndiceCorruptoError):
        Indice.cargar(tmp_path)
    recuperado = Indice.cargar(tmp_path, recuperar=True)
    assert len(recuperado.fragmentos) == 1


def test_indice_rechaza_nan_desalineacion_y_vaciado_limpio(tmp_path):
    idx = _indice_demo()
    with pytest.raises(ValueError):
        idx.anadir([Fragmento("x", "/x", "a", "x")], [[float("nan"), 0.0]])
    idx.quitar_archivo("/a/farma.pdf")
    idx.guardar(tmp_path)
    gen = (tmp_path / "CURRENT").read_text(encoding="utf-8").strip()
    assert not (tmp_path / gen / "embeddings.npy").exists()
    vacio = Indice.cargar(tmp_path)
    assert vacio.fragmentos == [] and vacio.embeddings is None
    vacio.anadir([Fragmento("y", "/y", "a", "y")], [[1.0, 0.0, 0.0]])
    vacio.guardar(tmp_path)
    assert Indice.cargar(tmp_path).embeddings.shape == (1, 3)


# --- MEJ-12: Indexado incremental resistente a fallos ---

def test_indexar_protege_contra_raiz_o_carpeta_inaccesible_y_errores(tmp_path):
    cfg = _cfg_base(tmp_path)
    farma = tmp_path / "apuntes" / "03_Farmacología"
    micro = tmp_path / "apuntes" / "05_Microbiología y Parasitología Clínica"
    farma.mkdir(parents=True)
    micro.mkdir(parents=True)
    doc_f = farma / "tema1.txt"
    doc_m = micro / "micro1.txt"
    doc_f.write_text("El velnoxán actúa sobre TR-7.", encoding="utf-8")
    doc_m.write_text("Bacillus ferrandensis crece en agar Montalbo.", encoding="utf-8")

    llamadas_emb = []

    def falso_emb(textos):
        llamadas_emb.append(list(textos))
        return [[1.0, 0.0] for _ in textos]

    res1 = indexar(cfg, reset=True, embeber_fn=falso_emb, digest_fn=lambda: "sha256:d1")
    assert len(res1["anadidos"]) == 2 and res1["total_fragmentos"] == 2

    # 1) Mismo contenido con mtime distinto: SHA-256 evita re-embeber
    os.utime(doc_f, (doc_f.stat().st_atime, doc_f.stat().st_mtime + 10))
    llamadas_emb.clear()
    res2 = indexar(cfg, embeber_fn=falso_emb, digest_fn=lambda: "sha256:d1")
    assert llamadas_emb == [] and res2["sin_cambios"] == 2

    # 2) Fallo de embeddings al actualizar doc_f: conserva versión previa en el índice
    doc_f.write_text("Nuevo contenido del velnoxán.", encoding="utf-8")

    def emb_falla(_textos):
        raise requests.ConnectionError("Ollama apagado")

    res_err = indexar(cfg, embeber_fn=emb_falla, digest_fn=lambda: "sha256:d1")
    assert len(res_err["errores"]) == 1
    assert "TR-7" in Indice.cargar(cfg["rag"]["indice_path"]).fragmentos[0].texto

    # 3) Carpeta de asignatura desaparecida/desmontada: NO se podan sus fragmentos
    doc_m.unlink()
    micro.rmdir()
    res_inc = indexar(cfg, embeber_fn=falso_emb, digest_fn=lambda: "sha256:d1")
    assert "05_Microbiología y Parasitología Clínica" in res_inc["asignaturas_inaccesibles"]
    assert res_inc["eliminados"] == []
    assert any("micro1.txt" in f.nombre_mostrar for f in Indice.cargar(cfg["rag"]["indice_path"]).fragmentos)

    # 4) Borrado confirmado dentro de carpeta accesible: SÍ se poda (y dry-run lo anuncia antes)
    doc_f.unlink()
    res_dry = indexar(cfg, dry_run=True, embeber_fn=falso_emb, digest_fn=lambda: "sha256:d1")
    assert len(res_dry["eliminados"]) == 1
    assert any("tema1.txt" in f.nombre_mostrar for f in Indice.cargar(cfg["rag"]["indice_path"]).fragmentos)
    res_del = indexar(cfg, embeber_fn=falso_emb, digest_fn=lambda: "sha256:d1")
    assert len(res_del["eliminados"]) == 1
    assert not any("tema1.txt" in f.nombre_mostrar for f in Indice.cargar(cfg["rag"]["indice_path"]).fragmentos)

    # 5) Raíz inaccesible falla sin tocar el índice
    cfg_mal = _cfg_base(tmp_path)
    cfg_mal["farmacia3"]["raiz"] = str(tmp_path / "no_existe")
    with pytest.raises(FileNotFoundError):
        indexar(cfg_mal, embeber_fn=falso_emb, digest_fn=lambda: "sha256:d1")


# --- MEJ-18: Presupuesto global del agente, respuestas vacías y no duplicación de trabajos ---

def test_agente_presupuesto_global_y_recuperacion_de_respuesta_vacia(tmp_path):
    cfg = _cfg_base(tmp_path)
    idx = _indice_demo()

    # Respuesta vacía inicial -> reintento acotado -> si sigue vacía, devuelve aviso claro (nunca "")
    llamadas = []

    def modelo_vacio(mensajes, **extra):
        llamadas.append(extra)
        return {"role": "assistant", "content": ""}

    res = Tutor(idx, cfg, llamar=modelo_vacio, embeber=lambda _: [1.0, 0.0]).responder("hola")
    assert res["estado"] == "respuesta_vacia"
    assert res["respuesta"] and "vacía" in res["respuesta"]
    assert res["presupuesto"]["llamadas_modelo"] == 2

    # Presupuesto global de herramientas impide spam de muchas llamadas en un solo paso
    spam = {"role": "assistant", "content": "", "tool_calls": [
        {"function": {"name": "buscar_apuntes", "arguments": {"consulta": f"q{i}"}}} for i in range(8)
    ]}
    respuestas = iter([spam, {"role": "assistant", "content": "Contestación final."}])
    tutor = Tutor(idx, cfg, llamar=lambda m, **k: next(respuestas), embeber=lambda _: [1.0, 0.0],
                  max_herramientas=2, max_llamadas_modelo=4)
    res2 = tutor.responder("pregunta")
    assert len(res2["pasos"]) == 2 and res2["respuesta"] == "Contestación final."

    # Trabajo duplicado en el mismo turno no lanza un segundo proceso
    cfg_trab = {**cfg, "trabajos": {"dir": str(tmp_path / "tr"), "candado": str(tmp_path / "g.lock"),
                                    "infografia": {"comando": ["echo", "{tema}"]}}}
    tutor_trab = Tutor(idx, cfg_trab)
    a1 = tutor_trab.ejecutar("generar_infografia", {"asignatura": "Farmacología", "tema": "Tema 1"})
    a2 = tutor_trab.ejecutar("generar_infografia", {"asignatura": "Farmacologia", "tema": "Tema 1"})
    assert "segundo plano" in a1 and "no se duplica" in a2


# --- MEJ-07, MEJ-08, MEJ-09, MEJ-28 y MEJ-36: Fábrica Flask, CORS, nube explícita, API y readiness ---

def test_fabrica_aislada_cors_host_y_token(tmp_path, monkeypatch):
    monkeypatch.setattr(rag_app.azure_openai, "configurado", lambda: False)
    app_a = rag_app.create_app(_cfg_base(tmp_path, puerto_web=5011, token_local="secreto123"), _indice_demo())
    app_b = rag_app.create_app(_cfg_base(tmp_path, puerto_web=5012), Indice())
    ca, cb = app_a.test_client(), app_b.test_client()

    # Aislamiento entre instancias
    assert ca.get("/api/health").get_json()["fragmentos"] == 1
    assert cb.get("/api/health").get_json()["fragmentos"] == 0

    # Origen ajeno rechazado con 403 y sin Access-Control-Allow-Origin
    r_evil = ca.get("/api/health", headers={"Origin": "https://evil.example"})
    assert r_evil.status_code == 403 and "Access-Control-Allow-Origin" not in r_evil.headers

    # Origin: null (file://) rechazado por defecto
    assert ca.get("/api/health", headers={"Origin": "null"}).status_code == 403

    # Origen local permitido recibe eco exacto (nunca "*")
    r_ok = ca.get("/api/health", headers={"Origin": "http://127.0.0.1:5011"})
    assert r_ok.status_code == 200
    assert r_ok.headers["Access-Control-Allow-Origin"] == "http://127.0.0.1:5011"
    assert "X-Request-ID" in r_ok.headers

    # Host no local rechazado (protección DNS rebinding)
    assert ca.get("/api/health", headers={"Host": "evil.example:5011"}).status_code == 403

    # Token local protege POST cuando está configurado
    assert ca.post("/api/herramienta", json={"nombre": "listar_documentos"}).status_code == 403
    r_tok = ca.post("/api/herramienta", json={"nombre": "listar_documentos"}, headers={"X-Tutor-Token": "secreto123"})
    assert r_tok.status_code == 200


def test_modelo_local_predeterminado_con_azure_configurado(tmp_path, monkeypatch):
    monkeypatch.setattr(rag_app.azure_openai, "configurado", lambda: True)
    monkeypatch.setattr(rag_app, "consultar_modelos_ollama", lambda *a, **k: {"qwen3.5:9b"})
    monkeypatch.setattr(rag_app, "embeber_uno", lambda *a, **k: [1.0, 0.0])
    monkeypatch.setattr(rag_app, "chat_text", lambda *a, **k: "Respuesta local.")
    monkeypatch.setattr(rag_app.azure_openai, "chat",
                        lambda *a, **k: {"choices": [{"message": {"content": "Respuesta Azure."}}]})

    client = rag_app.create_app(_cfg_base(tmp_path), _indice_demo()).test_client()
    modelos = client.get("/api/modelos").get_json()
    assert modelos[0]["local"] is True and modelos[-1]["id"] == rag_app.MODELO_AZURE

    # Sin modelo explícito: usa LOCAL aunque Azure tenga clave
    r_def = client.post("/api/chat", json={"pregunta": "¿Qué es el velnoxán?"})
    assert r_def.status_code == 200
    assert r_def.get_json()["proveedor"] == "ollama" and r_def.get_json()["modelo"] == "qwen3.5:9b"

    # Solo cuando el usuario elige Azure explícitamente usa nube
    r_az = client.post("/api/chat", json={"pregunta": "¿Qué es el velnoxán?", "modelo": rag_app.MODELO_AZURE})
    assert r_az.status_code == 200 and r_az.get_json()["proveedor"] == "azure"


def test_validacion_uniforme_de_api_y_errores_timeout_y_ready(tmp_path, monkeypatch):
    monkeypatch.setattr(rag_app.azure_openai, "configurado", lambda: False)
    cfg = _cfg_base(tmp_path)
    idx = _indice_demo()
    client = rag_app.create_app(cfg, idx).test_client()

    # Tipos inválidos devuelven 400 entrada_invalida (nunca 500)
    for body in ({"pregunta": 123}, {"pregunta": ["a"]}, {"pregunta": "x" * 5000},
                 {"pregunta": "hola", "modelo": 42}, {"pregunta": "hola", "asignaturas": "03_Farmacología"}):
        r = client.post("/api/chat", json=body)
        assert r.status_code == 400 and r.get_json()["codigo"] == "entrada_invalida"

    assert client.post("/api/herramienta", json={"nombre": 123}).status_code == 400
    assert client.post("/api/herramienta", json={"nombre": "listar_documentos", "argumentos": [1, 2]}).status_code == 400

    # Timeout -> 504 timeout_proveedor
    monkeypatch.setattr(rag_app, "embeber_uno", lambda *a, **k: (_ for _ in ()).throw(requests.Timeout("lento")))
    r_to = client.post("/api/chat", json={"pregunta": "¿Qué hace?"})
    assert r_to.status_code == 504 and r_to.get_json()["codigo"] == "timeout_proveedor"

    # /api/ready separa degradado (503) de listo (200)
    monkeypatch.setattr(rag_app, "consultar_modelos_ollama", lambda *a, **k: None)
    r_deg = client.get("/api/ready")
    assert r_deg.status_code == 503 and not r_deg.get_json()["ready"]

    monkeypatch.setattr(rag_app, "consultar_modelos_ollama", lambda *a, **k: {"bge-m3:latest", "qwen3.5:9b"})
    r_ok = client.get("/api/ready")
    assert r_ok.status_code == 200 and r_ok.get_json()["ready"] is True

    # rag.diagnose --json devuelve estructura consistente
    cfg_path = tmp_path / "config_diag.yaml"
    cfg_path.write_text(
        f"ollama:\n  host: 'http://127.0.0.1:11434'\n"
        f"farmacia3:\n  raiz: '{(tmp_path / 'apuntes').as_posix()}'\n"
        f"rag:\n  indice_path: '{(tmp_path / 'indice').as_posix()}'\n"
        f"  modelo_embeddings: 'bge-m3'\n  modelo_chat: 'qwen3.5:9b'\n",
        encoding="utf-8",
    )
    (tmp_path / "apuntes" / "03_Farmacología").mkdir(parents=True)
    idx.guardar(tmp_path / "indice")
    monkeypatch.setattr("rag.diagnose.consultar_modelos_ollama", lambda *a, **k: {"bge-m3:latest", "qwen3.5:9b"})
    inf = diagnosticar(str(cfg_path), silencioso=True)
    assert inf["ok"] is True and inf["fallos"] == 0
