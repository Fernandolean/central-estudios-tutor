"""Trocea texto largo en fragmentos solapados aptos para embeber."""


def trocear(texto: str, tam: int = 1500, solape: int = 200) -> list[str]:
    texto = " ".join(texto.split())  # normaliza espacios/saltos de línea
    if not texto:
        return []
    if len(texto) <= tam:
        return [texto]

    trozos = []
    inicio = 0
    while inicio < len(texto):
        fin = min(inicio + tam, len(texto))
        if fin < len(texto):
            # intenta cortar en un espacio para no partir una palabra a medias
            corte = texto.rfind(" ", inicio, fin)
            if corte > inicio:
                fin = corte
        trozo = texto[inicio:fin].strip()
        if trozo:
            trozos.append(trozo)
        if fin >= len(texto):
            break
        inicio = fin - solape
    return trozos
