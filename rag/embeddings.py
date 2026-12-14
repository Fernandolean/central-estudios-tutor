"""Cliente mínimo para el endpoint de embeddings de Ollama."""
import requests


def embeber(textos: list[str], modelo: str, host: str, timeout: int = 300,
            keep_alive: str | None = None) -> list[list[float]]:
    """Convierte una lista de textos en vectores. Ollama acepta 'input' como
    string o lista de strings y devuelve 'embeddings' en el mismo orden."""
    if not textos:
        return []
    payload = {"model": modelo, "input": textos}
    if keep_alive is not None:
        payload["keep_alive"] = keep_alive
    resp = requests.post(f"{host}/api/embed", json=payload, timeout=timeout)
    resp.raise_for_status()
    return resp.json()["embeddings"]


def embeber_uno(texto: str, modelo: str, host: str, timeout: int = 300,
                 keep_alive: str | None = None) -> list[float]:
    return embeber([texto], modelo, host, timeout, keep_alive)[0]
