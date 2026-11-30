"""
Evaluador objetivo de respuestas para las 5 necesidades (N1-N5).
Acierto = 1 únicamente si la respuesta es no vacía, sin error, no se niega
a responder ni repite todas las opciones sin elegir, e identifica claramente
la categoría ganadora verificada en MySQL.
"""

import re


# Patrones de cada opción posible por necesidad para detectar ambigüedad o respuestas incorrectas
OPCIONES_POR_NECESIDAD = {
    "N1": {
        "ganadora": r"18\s*[-–a]\s*25",
        "otras": [
            r"26\s*[-–a]\s*35",
            r"36\s*[-–a]\s*45",
            r"46\s*[-–a]\s*55",
            r"56\s*[-–a]\s*65",
            r"66\s*\+",
        ],
    },
    "N2": {
        "ganadora": r"13\s*\+|más de 12|13 o más",
        "otras": [
            r"0\s*[-–a]\s*2\s*llam",
            r"3\s*[-–a]\s*5\s*llam",
            r"6\s*[-–a]\s*8\s*llam",
            r"9\s*[-–a]\s*12\s*llam",
        ],
    },
    "N3": {
        "ganadora": r"120\s*\+|más de 120|120 o más",
        "otras": [
            r"0\s*[-–a]\s*7\s*d[ií]a",
            r"8\s*[-–a]\s*30\s*d[ií]a",
            r"31\s*[-–a]\s*60\s*d[ií]a",
            r"61\s*[-–a]\s*120\s*d[ií]a",
        ],
    },
    "N4": {
        "ganadora": r"35\s*\+|más de 35|35 o más",
        "otras": [
            r"<\s*15\s*min|menos de 15\s*min",
            r"15\s*[-–a]\s*25\s*min",
            r"25\s*[-–a]\s*35\s*min",
        ],
    },
    "N5": {
        "ganadora": r"\busa\b|estados unidos|united states",
        "otras": [
            r"\buk\b|reino unido",
            r"\bcanada\b|canad[aá]",
            r"\bgermany\b|alemania",
            r"\baustralia\b",
            r"\bfrance\b|francia",
            r"\bindia\b",
            r"\bjapan\b|jap[oó]n",
        ],
    },
}

FRASES_NEGATIVA = [
    "no es posible determinar",
    "no puedo determinar",
    "no tengo acceso",
    "no cuento con los datos",
    "no hay suficiente información",
    "no se proporciona",
]


def verificar_acierto(necesidad: dict, respuesta_obtenida: str) -> int:
    if not respuesta_obtenida or not respuesta_obtenida.strip():
        return 0
    low = respuesta_obtenida.lower()
    if low.startswith("error:") or "error al ejecutar" in low:
        return 0
    if any(fr in low for fr in FRASES_NEGATIVA):
        return 0

    spec = OPCIONES_POR_NECESIDAD[necesidad["id"]]
    # Tomar la parte relevante (si menciona la pregunta o compara opciones, verificar la conclusión)
    has_winner = bool(re.search(spec["ganadora"], low))
    if not has_winner:
        return 0

    # Si el modelo simplemente listó 2 o más categorías competidoras sin elegir claramente una ganadora
    other_hits = sum(1 for pat in spec["otras"] if re.search(pat, low))
    if other_hits >= 2:
        # Solo aceptar si explícitamente destaca la ganadora tras "respuesta:" o "ganadora"
        m = re.search(r"(?:respuesta|ganadora|mayor[^:\n]{0,35})[:\s]+([^\n.]+)", low)
        if m and re.search(spec["ganadora"], m.group(1)):
            other_in_ans = sum(1 for pat in spec["otras"] if re.search(pat, m.group(1)))
            return 1 if other_in_ans == 0 else 0
        return 0

    # Si menciona exactamente 1 categoría competidora (ej. "frente a..."), verificar que la ganadora sea la respuesta
    if other_hits == 1:
        # Checar si aparece primero la ganadora o después de "Respuesta:"
        m = re.search(r"respuesta[:\s]+([^\n.]+)", low)
        if m:
            return 1 if re.search(spec["ganadora"], m.group(1)) and not any(re.search(p, m.group(1)) for p in spec["otras"]) else 0
        # Si no hay prefijo "Respuesta:", comprobar que la ganadora no esté siendo descartada
        pos_w = re.search(spec["ganadora"], low).start()
        pos_o = min(re.search(p, low).start() for p in spec["otras"] if re.search(p, low))
        return 1 if pos_w < pos_o else 0

    return 1


if __name__ == "__main__":
    from prompts import NECESIDADES
    assert verificar_acierto(NECESIDADES[0], "Respuesta: 18-25 años (45.39%).") == 1
    assert verificar_acierto(NECESIDADES[0], "Respuesta: 36-45 años.") == 0
    assert verificar_acierto(NECESIDADES[0], "No es posible determinar entre 18-25 años y 26-35 años.") == 0
    assert verificar_acierto(NECESIDADES[1], "13+ llamadas.") == 1
    assert verificar_acierto(NECESIDADES[1], "Customer_Service_Calls con 9-12 llamadas.") == 0
    assert verificar_acierto(NECESIDADES[2], "Respuesta: 120+ días (53.36%).") == 1
    assert verificar_acierto(NECESIDADES[2], "0-7 días con 20.99%.") == 0
    assert verificar_acierto(NECESIDADES[3], "Respuesta: 35+ min ($2,182.75).") == 1
    assert verificar_acierto(NECESIDADES[4], "Respuesta: USA ($11,961,680.17).") == 1
    assert verificar_acierto(NECESIDADES[4], "USA, UK, Canada, Germany, Australia, France, India, Japan") == 0
    print("EVALUADOR CATEGORIA UNIT TESTS OK")
