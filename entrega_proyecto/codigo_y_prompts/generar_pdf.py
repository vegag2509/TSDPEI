"""
Genera el reporte ejecutivo en PDF (máximo 3 páginas) para la entrega individual
del proyecto final utilizando los resultados reales medidos en el experimento.
"""

import argparse
import json
import os
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from prompts import (
    DATASET_URL,
    MODEL_NAME,
    NECESIDADES,
    NUM_CTX,
    NUM_PREDICT,
    TEMPERATURE,
)

CODE_DIR = os.path.dirname(os.path.abspath(__file__))
ENTREGA_DIR = os.path.dirname(CODE_DIR)
META_PATH = os.path.join(CODE_DIR, "metadatos_y_verdad.json")
RAG_INDEX_PATH = os.path.join(CODE_DIR, "rag_index.json")
RESUMEN_PATH = os.path.join(CODE_DIR, "resumen_resultados.json")
TRAZAS_DIR = os.path.join(CODE_DIR, "trazas_harness")
PDF_OUT_PATH = os.path.join(ENTREGA_DIR, "Reporte_Proyecto_Final.pdf")


def escape_xml(s: str) -> str:
    return (
        str(s)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def load_sample_trace() -> str:
    """Lee una traza real del harness para mostrarla en la Sección 2 del PDF."""
    for fname in ["traza_N1_iter1.json", "traza_N2_iter1.json", "traza_N5_iter1.json"]:
        p = os.path.join(TRAZAS_DIR, fname)
        if os.path.exists(p):
            with open(p, encoding="utf-8") as f:
                tr = json.load(f)
            lines = [
                f"Harness: {tr.get('harness')} | Modelo: {tr.get('model')} | Duración: {tr.get('duracion_seg')} s",
                f"Entrada: {tr.get('pregunta', '')}",
            ]
            for paso in tr.get("pasos", [])[:3]:
                if paso.get("tipo") == "tool_call":
                    args = paso.get("argumentos", {})
                    q_short = str(args.get("consulta", ""))[:72].rsplit(" ", 1)[0] + "..."
                    obs_lines = [ln.strip() for ln in paso.get("observacion", "").splitlines() if ln.strip()]
                    obs_summary = " | ".join(obs_lines[:3])
                    lines.append(f"Paso {paso['paso']} [TOOL {paso['herramienta']}(consulta=\"{q_short}\", top_k={args.get('top_k', 3)})]")
                    lines.append(f"   Observación: {obs_summary}")
                else:
                    ans = paso.get("contenido", "").replace("\n", " ")
                    lines.append(f"Paso {paso['paso']} [SALIDA FINAL] -> {ans}")
            return "\n".join(lines)
    return "Sin traza registrada."


def generate_pdf(nombre: str, matricula: str, grupo: str, out_path: str = PDF_OUT_PATH):
    with open(META_PATH, encoding="utf-8") as f:
        meta = json.load(f)
    with open(RAG_INDEX_PATH, encoding="utf-8") as f:
        rag_idx = json.load(f)
    with open(RESUMEN_PATH, encoding="utf-8") as f:
        resumen = json.load(f)

    specs = meta["specs"]
    matriz = resumen["matriz_acc_pct"]
    proms = resumen["promedios_por_etapa"]

    doc = SimpleDocTemplate(
        out_path,
        pagesize=letter,
        leftMargin=0.55 * inch,
        rightMargin=0.55 * inch,
        topMargin=0.48 * inch,
        bottomMargin=0.45 * inch,
        title="Proyecto Final Individual - Modelos Locales y Datos de una Empresa",
    )

    styles = getSampleStyleSheet()
    TEAL = colors.HexColor("#0F6B5B")
    DARK = colors.HexColor("#1E293B")
    MUTED = colors.HexColor("#475569")
    BG_LIGHT = colors.HexColor("#F1F5F9")
    BG_TEAL = colors.HexColor("#E6F4F1")
    BORDER = colors.HexColor("#CBD5E1")

    st_kicker = ParagraphStyle("kicker", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=8.5, textColor=TEAL, spaceAfter=2)
    st_title = ParagraphStyle("title", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=15.5, leading=18, textColor=DARK, spaceAfter=3)
    st_sub = ParagraphStyle("sub", parent=styles["Normal"], fontName="Helvetica", fontSize=8.8, leading=11.5, textColor=MUTED, spaceAfter=8)
    st_h1 = ParagraphStyle("h1", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=10.5, leading=13, textColor=TEAL, spaceBefore=7, spaceAfter=4)
    st_body = ParagraphStyle("body", parent=styles["Normal"], fontName="Helvetica", fontSize=8.3, leading=11, textColor=DARK, alignment=TA_JUSTIFY, spaceAfter=3)
    st_cell = ParagraphStyle("cell", parent=styles["Normal"], fontName="Helvetica", fontSize=7.7, leading=9.8, textColor=DARK)
    st_cell_b = ParagraphStyle("cell_b", parent=st_cell, fontName="Helvetica-Bold")
    st_cell_c = ParagraphStyle("cell_c", parent=st_cell, alignment=TA_CENTER)
    st_cell_cb = ParagraphStyle("cell_cb", parent=st_cell_b, alignment=TA_CENTER)
    st_code = ParagraphStyle("code", parent=styles["Normal"], fontName="Courier", fontSize=7.0, leading=9.2, textColor=DARK)

    story = []

    # Encabezado
    story.append(Paragraph("SISTEMAS / PROYECTO FINAL INDIVIDUAL", st_kicker))
    story.append(Paragraph("Modelos locales y datos de una empresa", st_title))
    story.append(
        Paragraph(
            "<b>Objetivo:</b> Resolver cinco necesidades analíticas de negocio sobre datos reales de comercio electrónico "
            "comparando cuatro etapas: <b>Inicial</b>, <b>Few-shot</b>, <b>RAG</b> y <b>Harness</b>.",
            st_sub,
        )
    )

    # ---------------------------------------------------------
    # SECCIÓN 1: Datos del alumno, dataset y necesidades
    # ---------------------------------------------------------
    story.append(Paragraph("1. Datos del alumno, dataset y necesidades", st_h1))

    info_rows = [
        [Paragraph("<b>Alumno</b>", st_cell), Paragraph(f"{escape_xml(nombre)} &nbsp;|&nbsp; <b>Matrícula:</b> {escape_xml(matricula)} &nbsp;|&nbsp; <b>Grupo:</b> {escape_xml(grupo)}", st_cell)],
        [Paragraph("<b>Dataset (URL)</b>", st_cell), Paragraph(f"{escape_xml(DATASET_URL)}", st_cell)],
        [
            Paragraph("<b>Caso / Empresa</b>", st_cell),
            Paragraph(
                f"Plataforma global de comercio electrónico (<i>Ecommerce Customer Behavior</i>) con registros de demografía, "
                f"sesiones web/app, compras, llamadas a soporte y abandono (<i>churn</i>). El archivo CSV original de Kaggle "
                f"contiene <b>50,000 instancias</b>; al cargarse en MySQL (<code>tetoris.`{meta['table_name']}`</code>, 25 columnas) "
                f"se conservaron las <b>{meta['total_rows_mysql']:,} instancias válidas completas</b> (excluyendo registros con celdas vacías).",
                st_cell,
            ),
        ],
    ]
    t_info = Table(info_rows, colWidths=[1.15 * inch, 6.25 * inch])
    t_info.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, -1), BG_LIGHT),
        ("GRID", (0, 0), (-1, -1), 0.4, BORDER),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 3.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(t_info)
    story.append(Spacer(1, 5))

    nec_rows = [[
        Paragraph("<b>ID</b>", st_cell_cb),
        Paragraph("<b>Pregunta concreta de negocio</b>", st_cell_b),
        Paragraph("<b>Respuesta verificada en el dataset (MySQL)</b>", st_cell_b),
    ]]
    for n in NECESIDADES:
        nec_rows.append([
            Paragraph(f"<b>{n['id']}</b>", st_cell_cb),
            Paragraph(escape_xml(n["pregunta"]), st_cell),
            Paragraph(escape_xml(n["respuesta_esperada"]), st_cell),
        ])
    t_nec = Table(nec_rows, colWidths=[0.42 * inch, 4.48 * inch, 2.50 * inch])
    t_nec.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), TEAL),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, BG_LIGHT]),
        ("GRID", (0, 0), (-1, -1), 0.4, BORDER),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 3.2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.2),
        ("LEFTPADDING", (0, 0), (-1, -1), 4.5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4.5),
    ]))
    # Fix header text color inside Paragraph
    for col_i in range(3):
        t_nec._cellvalues[0][col_i] = Paragraph(
            f"<font color='white'><b>{['ID', 'Pregunta concreta de negocio', 'Respuesta verificada en el dataset (MySQL)'][col_i]}</b></font>",
            st_cell_cb if col_i == 0 else st_cell_b,
        )
    story.append(t_nec)

    # ---------------------------------------------------------
    # SECCIÓN 2: Configuración utilizada
    # ---------------------------------------------------------
    story.append(Paragraph("2. Configuración utilizada", st_h1))

    hw_rows = [
        [
            Paragraph("<b>Computadora</b>", st_cell),
            Paragraph(
                f"<b>SO:</b> {escape_xml(specs['os'])} &nbsp;|&nbsp; <b>CPU:</b> {escape_xml(specs['cpu'])} ({specs['logical_cores']} hilos) &nbsp;|&nbsp; "
                f"<b>RAM:</b> {specs['ram_gb']} GB &nbsp;|&nbsp; <b>GPU:</b> {escape_xml(specs['gpu'])}",
                st_cell,
            ),
        ],
        [
            Paragraph("<b>Modelo local</b>", st_cell),
            Paragraph(
                f"<b>Ollama:</b> {escape_xml(specs['ollama_version'].replace('ollama version is ', ''))} &nbsp;|&nbsp; "
                f"<b>Modelo:</b> {MODEL_NAME} (8.0B) &nbsp;|&nbsp; <b>Cuantización:</b> Q4_K_M &nbsp;|&nbsp; "
                f"<b>Temperatura:</b> {TEMPERATURE} &nbsp;|&nbsp; <b>Contexto (num_ctx):</b> {NUM_CTX} &nbsp;|&nbsp; "
                f"<b>Límite salida (num_predict):</b> {NUM_PREDICT}",
                st_cell,
            ),
        ],
    ]
    t_hw = Table(hw_rows, colWidths=[1.15 * inch, 6.25 * inch])
    t_hw.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, -1), BG_LIGHT),
        ("GRID", (0, 0), (-1, -1), 0.4, BORDER),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 3.2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.2),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(t_hw)
    story.append(Spacer(1, 5))

    etapas_rows = [
        [
            Paragraph("<font color='white'><b>Etapa</b></font>", st_cell_cb),
            Paragraph("<font color='white'><b>Descripción técnica, prompts, recuperación y herramientas</b></font>", st_cell_b),
        ],
        [
            Paragraph("<b>Inicial</b>", st_cell_cb),
            Paragraph(
                "Prompt de sistema con rol de analista y descripción textual del dataset (22,936 instancias válidas y 25 columnas), "
                "sin ejemplos resueltos, sin recuperación documental y sin herramientas. En iteración 6 se restringió a elegir una sola opción en una línea.",
                st_cell,
            ),
        ],
        [
            Paragraph("<b>Few-shot</b>", st_cell_cb),
            Paragraph(
                "Mismo prompt base e información del dataset más <b>3 ejemplos resueltos distintos de N1–N5</b>: "
                "(1) abandono de carrito → Crítico (&gt;80%), (2) uso de app móvil → Muy Alto (30+) "
                "y (3) apertura de correos de email marketing → 35%+. En iteración 6 se reforzó formato estricto.",
                st_cell,
            ),
        ],
        [
            Paragraph("<b>RAG</b>", st_cell_cb),
            Paragraph(
                f"Prompt + ejemplos few-shot + <b>búsqueda semántica vectorial por similitud coseno</b> sobre "
                f"{rag_idx['num_documents']} documentos analíticos del dataset ({rag_idx['num_chunks']} fragmentos). "
                f"<b>Embeddings:</b> <code>{rag_idx['embed_model']}</code> (Ollama, {rag_idx['embedding_dim']} dim). "
                f"<b>Tamaño de fragmento:</b> {rag_idx['chunk_size_chars']} caracteres (overlap {rag_idx['chunk_overlap_chars']}). "
                f"<b>Cantidad recuperada:</b> top_k=3 (iter. 1–5) y top_k=2 con comparación de máximo (iter. 6–10).",
                st_cell,
            ),
        ],
        [
            Paragraph("<b>Harness</b>", st_cell_cb),
            Paragraph(
                "RAG integrado dentro de <b>TSDPEI-AgentHarness v1.0</b> (orquestador en Python con Ollama Tool Calling nativo, máx. 4 pasos por intento). "
                "<b>Herramientas:</b> <code>buscar_rag(consulta, top_k&gt;=2)</code> sobre el índice vectorial y "
                "<code>consultar_mysql(sql)</code> para consultas <code>SELECT</code> de solo lectura en MySQL (<code>tetoris.`ecommerce-dataset`</code>).",
                st_cell,
            ),
        ],
    ]
    t_et = Table(etapas_rows, colWidths=[0.85 * inch, 6.55 * inch])
    t_et.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), TEAL),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, BG_LIGHT]),
        ("GRID", (0, 0), (-1, -1), 0.4, BORDER),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 3.2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.2),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(t_et)
    story.append(Spacer(1, 5))

    # Traza real de uso del Harness
    trace_text = escape_xml(load_sample_trace()).replace("\n", "<br/>")
    t_trace = Table(
        [
            [Paragraph("<b>Traza real de uso del Harness (TSDPEI-AgentHarness v1.0 — N1, Iteración 1)</b>", st_cell_b)],
            [Paragraph(trace_text, st_code)],
        ],
        colWidths=[7.40 * inch],
    )
    t_trace.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), BG_TEAL),
        ("BACKGROUND", (0, 1), (-1, 1), colors.HexColor("#F8FAFC")),
        ("BOX", (0, 0), (-1, -1), 0.5, TEAL),
        ("LINEBELOW", (0, 0), (-1, 0), 0.4, BORDER),
        ("TOPPADDING", (0, 0), (-1, -1), 3.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
    ]))
    story.append(t_trace)

    # ---------------------------------------------------------
    # SECCIÓN 3: Metodología experimental y Matriz ACC (%)
    # ---------------------------------------------------------
    story.append(PageBreak())
    story.append(Paragraph("3. Resultados experimentales y matriz de exactitud (ACC %)", st_h1))
    story.append(
        Paragraph(
            f"Se ejecutaron <b>{resumen['total_iteraciones']} iteraciones reales</b> (5 necesidades × 4 etapas × 10 intentos, "
            f"sesión nueva por intento, mismo modelo <code>{MODEL_NAME}</code> y mismo dataset de {meta['total_rows_mysql']:,} "
            "instancias válidas). Los registros completos se entregan en <code>necesidad_1.csv</code> a <code>necesidad_5.csv</code> "
            "(40 filas por archivo en UTF-8). Se asignó <b>Acierto = 1</b> únicamente cuando la respuesta identificó sin ambigüedad "
            "la categoría ganadora verificada en MySQL; <b>0</b> si fue incorrecta, ambigua, vacía o devolvió JSON/error sin respuesta final. "
            "<b>Fórmula:</b> ACC = (aciertos en 10 iteraciones / 10) × 100.",
            st_body,
        )
    )

    acc_rows = [[
        Paragraph("<font color='white'><b>Necesidad</b></font>", st_cell_cb),
        Paragraph("<font color='white'><b>Dimensión evaluada</b></font>", st_cell_b),
        Paragraph("<font color='white'><b>Inicial</b></font>", st_cell_cb),
        Paragraph("<font color='white'><b>Few-shot</b></font>", st_cell_cb),
        Paragraph("<font color='white'><b>RAG</b></font>", st_cell_cb),
        Paragraph("<font color='white'><b>Harness</b></font>", st_cell_cb),
    ]]
    for n in NECESIDADES:
        nid = n["id"]
        acc_rows.append([
            Paragraph(f"<b>{nid}</b>", st_cell_cb),
            Paragraph(escape_xml(n["titulo"]), st_cell),
            Paragraph(f"{matriz[nid]['inicial']:.0f}%", st_cell_c),
            Paragraph(f"{matriz[nid]['few-shot']:.0f}%", st_cell_c),
            Paragraph(f"<b>{matriz[nid]['RAG']:.0f}%</b>", st_cell_c),
            Paragraph(f"<b>{matriz[nid]['harness']:.0f}%</b>", st_cell_c),
        ])
    acc_rows.append([
        Paragraph("<b>PROM</b>", st_cell_cb),
        Paragraph("<b>Promedio global por etapa (50 intentos c/u)</b>", st_cell_b),
        Paragraph(f"<b>{proms['inicial']:.1f}%</b>", st_cell_cb),
        Paragraph(f"<b>{proms['few-shot']:.1f}%</b>", st_cell_cb),
        Paragraph(f"<b>{proms['RAG']:.1f}%</b>", st_cell_cb),
        Paragraph(f"<b>{proms['harness']:.1f}%</b>", st_cell_cb),
    ])

    t_acc = Table(acc_rows, colWidths=[0.85 * inch, 2.95 * inch, 0.90 * inch, 0.90 * inch, 0.90 * inch, 0.90 * inch])
    t_acc.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), TEAL),
        ("ROWBACKGROUNDS", (0, 1), (-1, -2), [colors.white, BG_LIGHT]),
        ("BACKGROUND", (0, -1), (-1, -1), BG_TEAL),
        ("GRID", (0, 0), (-1, -1), 0.45, BORDER),
        ("LINEABOVE", (0, -1), (-1, -1), 1.0, TEAL),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(t_acc)
    story.append(Spacer(1, 6))

    # Análisis comparativo breve basado en los hallazgos reales
    story.append(
        Paragraph(
            f"<b>Análisis comparativo y hallazgos clave:</b> "
            f"En <b>Inicial ({proms['inicial']:.1f}%)</b>, el modelo local <code>{MODEL_NAME}</code> acierta por intuición de negocio "
            "en patrones esperables (N5=100%, N4=90%, N2=80%, N3=70%), pero falla totalmente en el hallazgo contraintuitivo del dataset "
            "(<b>N1=0%</b>, adivinando 36–45 o 56–65 años en vez de 18–25). "
            f"Con <b>Few-shot ({proms['few-shot']:.1f}%)</b>, los 3 ejemplos distintos estabilizan N2–N5 al <b>100%</b> (+16 pts globales), "
            "aunque N1 sigue limitado (20%) al carecer de datos reales. Al activar <b>RAG vectorial ({:.1f}%)</b> con "
            "<code>nomic-embed-text</code> y fragmentos de 650 caracteres, N1 salta de 0%/20% a <b>100%</b>, logrando 100% en 4 de 5 necesidades "
            "(N1, N3, N4, N5) y 90% en N2. Finalmente, <b>Harness ({:.1f}%)</b> alcanza <b>100% en N2, N3, N4 y N5</b> con trazabilidad "
            "auditable de herramientas (<code>buscar_rag</code> y <code>consultar_mysql</code>); los 3 fallos en N1 (70%) se debieron a que "
            "el modelo 8B emitió ocasionalmente el JSON de llamada a herramienta como texto plano en lugar de invocar el protocolo nativo, "
            "evidenciando la importancia de parseo de respaldo en agentes locales cuantizados.".format(proms["RAG"], proms["harness"]),
            st_body,
        )
    )

    story.append(
        Paragraph(
            "<b>Archivos incluidos en la entrega:</b> <code>Reporte_Proyecto_Final.pdf</code>, "
            "<code>necesidad_1.csv</code> a <code>necesidad_5.csv</code> (40 filas c/u, 200 en total) y carpeta "
            "<code>codigo_y_prompts/</code> (prompts en texto plano, configuración, motor RAG, harness agéntico, "
            "trazas JSON del harness, evaluador y generador del reporte).",
            st_body,
        )
    )

    st_body_left = ParagraphStyle("body_left", parent=st_body, alignment=TA_LEFT)
    story.append(Spacer(1, 4))
    story.append(Paragraph("4. Repositorio del proyecto (GitHub)", st_h1))
    story.append(
        Paragraph(
            'El código fuente del dashboard, prompts, configuración y scripts de evaluación se encuentran disponibles en:<br/>'
            '<link href="https://github.com/vegag2509/TSDPEI" color="#0F6B5B"><u>https://github.com/vegag2509/TSDPEI</u></link>',
            st_body_left,
        )
    )

    doc.build(story)
    print(f"PDF generado en: {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--nombre", default="[COMPLETAR NOMBRE COMPLETO]")
    parser.add_argument("--matricula", default="PENDIENTE_MATRICULA")
    parser.add_argument("--grupo", default="[COMPLETAR GRUPO]")
    args = parser.parse_args()
    generate_pdf(args.nombre, args.matricula, args.grupo)
