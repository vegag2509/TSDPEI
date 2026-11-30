"""
Definición centralizada de las 5 necesidades (N1-N5) orientadas a identificar
la categoría ganadora con valor de mercado, ejemplos few-shot estrictamente
distintos de N1-N5 y plantillas de prompts para las 4 etapas:
inicial, few-shot, RAG y harness.
"""

import os

MATRICULA_DEFAULT = "PENDIENTE_MATRICULA"
DATASET_URL = "https://www.kaggle.com/datasets/srisyra02/ecommerce-customer-behavior-dataset"
TABLE_NAME = "ecommerce-dataset"
MODEL_NAME = "llama3.1:8b"
TEMPERATURE = 0.2
NUM_CTX = 2048
NUM_PREDICT = 120

NECESIDADES = [
    {
        "id": "N1",
        "csv_name": "necesidad_1.csv",
        "titulo": "Fuga de clientes por rango de edad",
        "pregunta": (
            "¿Qué rango de edad (18-25 años, 26-35 años, 36-45 años, 46-55 años, 56-65 años o 66+ años) "
            "presenta la mayor tasa de abandono (churn) en la plataforma?"
        ),
        "respuesta_esperada": "18-25 años (verificado en MySQL: 45.39% de churn sobre 3,624 clientes).",
        "categoria_esperada": "18-25 años",
    },
    {
        "id": "N2",
        "csv_name": "necesidad_2.csv",
        "titulo": "Umbral crítico de llamadas a soporte",
        "pregunta": (
            "¿Qué rango de llamadas a servicio al cliente (0-2 llamadas, 3-5 llamadas, 6-8 llamadas, "
            "9-12 llamadas o 13+ llamadas) registra la mayor tasa de abandono (churn)?"
        ),
        "respuesta_esperada": "13+ llamadas (verificado en MySQL: 57.02% de churn sobre 228 clientes).",
        "categoria_esperada": "13+ llamadas",
    },
    {
        "id": "N3",
        "csv_name": "necesidad_3.csv",
        "titulo": "Punto de no retorno por días de inactividad",
        "pregunta": (
            "¿Qué rango de días desde la última compra (0-7 días, 8-30 días, 31-60 días, 61-120 días o 120+ días) "
            "presenta la mayor tasa de abandono (churn)?"
        ),
        "respuesta_esperada": "120+ días (verificado en MySQL: 53.36% de churn sobre 431 clientes).",
        "categoria_esperada": "120+ días",
    },
    {
        "id": "N4",
        "csv_name": "necesidad_4.csv",
        "titulo": "Relación entre duración de sesión y Lifetime Value",
        "pregunta": (
            "¿Qué rango de duración promedio de sesión (< 15 min, 15 - 25 min, 25 - 35 min o 35+ min) "
            "genera el mayor Lifetime Value (LTV) promedio por cliente?"
        ),
        "respuesta_esperada": "35+ min (verificado en MySQL: $2,182.75 de LTV promedio sobre 5,979 clientes).",
        "categoria_esperada": "35+ min",
    },
    {
        "id": "N5",
        "csv_name": "necesidad_5.csv",
        "titulo": "País líder en facturación acumulada (LTV total)",
        "pregunta": (
            "¿Cuál es el país (USA, UK, Canada, Germany, Australia, France, India o Japan) "
            "con mayor facturación acumulada (Lifetime Value total)?"
        ),
        "respuesta_esperada": "USA (verificado en MySQL: $11,961,680.17 de LTV total sobre 7,988 clientes).",
        "categoria_esperada": "USA",
    },
]

DATASET_INFO = (
    "Dataset: Ecommerce Customer Behavior Dataset (plataforma global de comercio electrónico, "
    "22,936 registros válidos cargados en MySQL `tetoris`.`ecommerce-dataset`).\n"
    "Columnas principales: Age (edad, rango válido 18-90), Gender (Female/Male/Other), "
    "Country (USA, UK, Canada, Germany, Australia, France, India, Japan), City, Membership_Years, "
    "Login_Frequency, Session_Duration_Avg (minutos), Pages_Per_Session, Cart_Abandonment_Rate (%), "
    "Wishlist_Items, Total_Purchases, Average_Order_Value (USD), Days_Since_Last_Purchase (días), "
    "Discount_Usage_Rate (%), Returns_Rate (%), Email_Open_Rate (%), Customer_Service_Calls, "
    "Product_Reviews_Written, Social_Media_Engagement_Score, Mobile_App_Usage, "
    "Payment_Method_Diversity, Lifetime_Value (USD), Credit_Balance (USD), "
    "Churned (0=Activo, 1=Abandonó), Signup_Quarter (Q1-Q4)."
)

# Ejemplos few-shot ESTRICTAMENTE DISTINTOS de las necesidades N1-N5
FEW_SHOT_EXAMPLES = """EJEMPLOS RESUELTOS DEL MISMO DATASET (preguntas distintas a la evaluada):
Ejemplo 1:
Pregunta: ¿Qué rango de abandono de carrito (Bajo 0-40%, Medio 40-60%, Alto 60-80% o Crítico >80%) tiene la mayor tasa de abandono (churn)?
Respuesta: Crítico (>80%).

Ejemplo 2:
Pregunta: ¿Qué nivel de uso de app móvil (Bajo 0-10, Medio 10-20, Alto 20-30 o Muy Alto 30+) genera el mayor Lifetime Value (LTV) promedio por cliente?
Respuesta: Muy Alto (30+).

Ejemplo 3:
Pregunta: ¿Qué rango de apertura de correos de email marketing (0-10%, 10-20%, 20-35% o 35%+) genera el mayor Lifetime Value (LTV) promedio?
Respuesta: 35%+."""


def build_inicial_messages(pregunta: str, iteracion: int):
    if iteracion <= 5:
        sys_msg = (
            "Eres un analista de datos de comercio electrónico. Responde de forma concisa "
            "a la pregunta indicando cuál de las categorías mencionadas es la ganadora.\n\n"
            + DATASET_INFO
        )
        cambio = (
            "Prompt base inicial (descripción del dataset sin ejemplos ni recuperación)"
            if iteracion == 1
            else "sin cambios"
        )
    else:
        sys_msg = (
            "Eres un analista de datos de comercio electrónico. Elige ÚNICAMENTE UNA de las opciones "
            "dadas entre paréntesis en la pregunta y responde en una sola línea: 'Respuesta: <opción elegida>'.\n\n"
            + DATASET_INFO
        )
        cambio = (
            "Se restringió la salida a elegir exactamente una opción de la pregunta en una sola línea"
            if iteracion == 6
            else "sin cambios"
        )
    return [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": f"Pregunta: {pregunta}"},
    ], cambio


def build_few_shot_messages(pregunta: str, iteracion: int):
    if iteracion <= 5:
        sys_msg = (
            "Eres un analista de datos de comercio electrónico. Responde eligiendo la categoría ganadora "
            "exactamente en el mismo formato directo y conciso de los ejemplos resueltos.\n\n"
            + DATASET_INFO
            + "\n\n"
            + FEW_SHOT_EXAMPLES
        )
        cambio = (
            "Se agregaron 3 ejemplos few-shot resueltos distintos a N1-N5 (carrito, app móvil y email marketing)"
            if iteracion == 1
            else "sin cambios"
        )
    else:
        sys_msg = (
            "Eres un analista de datos de comercio electrónico. Analiza la relación de negocio con el patrón "
            "de los ejemplos y responde ÚNICAMENTE con 'Respuesta: <categoría ganadora>' sin texto adicional.\n\n"
            + DATASET_INFO
            + "\n\n"
            + FEW_SHOT_EXAMPLES
        )
        cambio = (
            "Se reforzó el formato estricto 'Respuesta: <categoría ganadora>' manteniendo los 3 ejemplos few-shot"
            if iteracion == 6
            else "sin cambios"
        )
    return [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": f"Pregunta: {pregunta}"},
    ], cambio


def build_rag_messages(pregunta: str, fragmentos: list[str], iteracion: int):
    contexto = "\n\n".join(f"[Fragmento {i+1}]\n{frag}" for i, frag in enumerate(fragmentos))
    if iteracion <= 5:
        sys_msg = (
            "Eres un analista de datos de comercio electrónico. Responde usando EXCLUSIVAMENTE "
            "las cifras de los fragmentos recuperados del dataset. Identifica la fila con el MAYOR valor "
            "para la métrica solicitada y responde de forma directa siguiendo los ejemplos.\n\n"
            + FEW_SHOT_EXAMPLES
        )
        cambio = (
            "Se incorporó RAG vectorial (nomic-embed-text, similitud coseno, chunks ~650 chars, top_k=3)"
            if iteracion == 1
            else "sin cambios"
        )
    else:
        sys_msg = (
            "Eres un analista de datos de comercio electrónico. Lee los fragmentos recuperados, compara los valores "
            "numéricos de la métrica pedida y responde ÚNICAMENTE con la categoría de valor MÁS ALTO "
            "en formato 'Respuesta: <categoría ganadora> (<valor exacto>)'.\n\n"
            + FEW_SHOT_EXAMPLES
        )
        cambio = (
            "Se ajustó recuperación a top_k=2 para reducir ruido entre fragmentos y se pidió comparar el valor máximo"
            if iteracion == 6
            else "sin cambios"
        )
    user_msg = f"FRAGMENTOS RECUPERADOS DEL DATASET:\n{contexto}\n\nPregunta: {pregunta}"
    return [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": user_msg},
    ], cambio


def build_harness_system(iteracion: int):
    if iteracion <= 5:
        sys_msg = (
            "Eres un agente analista dentro de TSDPEI-AgentHarness con acceso a dos herramientas reales: "
            "`buscar_rag` (búsqueda semántica en reportes verificados del dataset) y "
            "`consultar_mysql` (consultas SQL SELECT sobre `ecommerce-dataset`).\n"
            "INSTRUCCIONES:\n"
            "1. Antes de responder, llama a `buscar_rag` con la pregunta del usuario.\n"
            "2. Compara los valores devueltos por la herramienta, identifica la categoría con el valor MÁS ALTO "
            "y responde en UNA sola línea: 'Respuesta: <categoría ganadora> (<valor exacto>)'.\n\n"
            + FEW_SHOT_EXAMPLES
        )
        cambio = (
            "RAG integrado dentro de TSDPEI-AgentHarness con tool calling nativo (buscar_rag + consultar_mysql)"
            if iteracion == 1
            else "sin cambios"
        )
    else:
        sys_msg = (
            "Eres un agente analista dentro de TSDPEI-AgentHarness con herramientas `buscar_rag` y `consultar_mysql` "
            "(tabla MySQL `ecommerce-dataset`).\n"
            "INSTRUCCIONES ESTRICTAS:\n"
            "1. Llama SIEMPRE a `buscar_rag` con la pregunta exacta del usuario (top_k=2).\n"
            "2. Verifica cuál categoría tiene el valor numérico MÁXIMO en la tabla recuperada y responde "
            "ÚNICAMENTE en una línea: 'Respuesta: <categoría ganadora> (<valor exacto>)'.\n\n"
            + FEW_SHOT_EXAMPLES
        )
        cambio = (
            "Se fijó protocolo de recuperación con pregunta exacta y top_k=2 + verificación del valor máximo"
            if iteracion == 6
            else "sin cambios"
        )
    return sys_msg, cambio


def export_prompts_txt(base_dir: str):
    """Guarda copias legibles en texto plano de todos los prompts para la carpeta de entrega."""
    prompts_dir = os.path.join(base_dir, "prompts")
    os.makedirs(prompts_dir, exist_ok=True)
    m_ini, _ = build_inicial_messages("<PREGUNTA_DE_NECESIDAD>", 1)
    m_fs, _ = build_few_shot_messages("<PREGUNTA_DE_NECESIDAD>", 1)
    m_rag, _ = build_rag_messages("<PREGUNTA_DE_NECESIDAD>", ["<FRAGMENTO_RECUPERADO_1>", "<FRAGMENTO_RECUPERADO_2>"], 1)
    s_har, _ = build_harness_system(1)

    files = {
        "01_prompt_inicial.txt": m_ini[0]["content"] + "\n\n---\n" + m_ini[1]["content"],
        "02_prompt_few_shot.txt": m_fs[0]["content"] + "\n\n---\n" + m_fs[1]["content"],
        "03_prompt_rag.txt": m_rag[0]["content"] + "\n\n---\n" + m_rag[1]["content"],
        "04_prompt_harness.txt": s_har,
    }
    for fname, content in files.items():
        with open(os.path.join(prompts_dir, fname), "w", encoding="utf-8") as f:
            f.write(content)
