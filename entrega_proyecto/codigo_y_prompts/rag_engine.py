"""
Motor RAG local (Retrieval-Augmented Generation) para el proyecto final.
- Corpus: documentos estructurados con estadísticas verificadas del dataset `tetoris`.`ecommerce-dataset`.
- Chunking: tamaño máximo ~400 caracteres con solapamiento de 60 caracteres.
- Embeddings: modelo local `nomic-embed-text` en Ollama (768 dimensiones).
- Recuperación: búsqueda vectorial por similitud coseno (top-k configurable).
"""

import json
import math
import os
import ollama

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
META_PATH = os.path.join(BASE_DIR, "metadatos_y_verdad.json")
INDEX_PATH = os.path.join(BASE_DIR, "rag_index.json")

EMBED_MODEL = "nomic-embed-text"
CHUNK_SIZE = 650
CHUNK_OVERLAP = 80


def _chunk_text(text: str, tema: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP):
    """Divide un texto en fragmentos respetando saltos de línea cuando es posible."""
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    chunks = []
    current = ""
    for line in lines:
        candidate = f"{current}\n{line}".strip() if current else line
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            if current:
                chunks.append({"tema": tema, "texto": current})
                tail = current[-overlap:].strip() if overlap > 0 and len(current) > overlap else ""
                current = f"{tail}\n{line}".strip() if tail and len(tail) + len(line) + 1 <= chunk_size else line
            else:
                chunks.append({"tema": tema, "texto": line[:chunk_size]})
                current = ""
    if current:
        chunks.append({"tema": tema, "texto": current})
    return chunks


def build_corpus_documents(meta: dict) -> list[tuple[str, str]]:
    """Convierte las tablas verificadas del dataset en documentos textuales claros."""
    t = meta["tablas_verificadas"]
    docs = []

    docs.append((
        "Resumen General del Dataset",
        (
            f"Resumen general del dataset Ecommerce Customer Behavior (`tetoris`.`ecommerce-dataset`).\n"
            f"Total de registros válidos analizados: {meta['total_rows_mysql']:,} clientes.\n"
            f"Fuente oficial: {meta['dataset_url']}.\n"
            f"Tasa global de abandono (churn): 27.37%. Lifetime Value total: $34,411,620.05. Ticket promedio (AOV): $123.42."
        ),
    ))

    # N1: Edad
    lines = ["Análisis de fuga (churn) por generación y rango de edad (Age entre 18 y 90 años):"]
    for r in t["N1"]:
        lines.append(
            f"- Rango de edad {r['Rango_Edad']}: {r['Total_Clientes']:,} clientes, "
            f"tasa de abandono (churn) = {r['Tasa_Churn_Pct']:.2f}%, LTV promedio = ${r['LTV_Promedio']:,.2f}."
        )
    docs.append(("Fuga por Edad y Generación", "\n".join(lines)))

    # N2: Soporte
    lines = ["Análisis de abandono (churn) por volumen de llamadas a servicio al cliente (Customer_Service_Calls):"]
    for r in t["N2"]:
        lines.append(
            f"- {r['Rango_Llamadas']}: {r['Total_Clientes']:,} clientes, "
            f"tasa de abandono (churn) = {r['Tasa_Churn_Pct']:.2f}%, LTV promedio = ${r['LTV_Promedio']:,.2f}."
        )
    docs.append(("Umbral de Llamadas a Soporte", "\n".join(lines)))

    # N3: Inactividad
    lines = ["Análisis de punto de no retorno según días de inactividad desde la última compra (Days_Since_Last_Purchase):"]
    for r in t["N3"]:
        lines.append(
            f"- Inactividad de {r['Rango_Inactividad']}: {r['Total_Clientes']:,} clientes, "
            f"tasa de abandono (churn) = {r['Tasa_Churn_Pct']:.2f}%, LTV promedio = ${r['LTV_Promedio']:,.2f}."
        )
    docs.append(("Días de Inactividad y Abandono", "\n".join(lines)))

    # N4: Duración de Sesión
    lines = ["Análisis de duración promedio de sesión en sitio/app (Session_Duration_Avg) frente a Lifetime Value (LTV) y churn:"]
    for r in t["N4"]:
        lines.append(
            f"- Duración de sesión {r['Rango_Sesion']}: {r['Total_Clientes']:,} clientes, "
            f"Lifetime Value (LTV) promedio = ${r['LTV_Promedio']:,.2f}, tasa de abandono (churn) = {r['Tasa_Churn_Pct']:.2f}%."
        )
    docs.append(("Duración de Sesión y Lifetime Value", "\n".join(lines)))

    # N5: Países
    lines = ["Facturación acumulada (Lifetime Value total) y clientes por país (Country):"]
    for r in t["N5"]:
        lines.append(
            f"- País {r['Country']}: {r['Total_Clientes']:,} clientes, "
            f"Lifetime Value (LTV) total = ${r['LTV_Total']:,.2f}, LTV promedio = ${r['LTV_Promedio']:,.2f}, "
            f"tasa de churn = {r['Tasa_Churn_Pct']:.2f}%."
        )
    docs.append(("Facturación Acumulada por País", "\n".join(lines)))

    # Extras (enriquecen la base documental del RAG con el resto del dataset)
    lines = ["Impacto financiero total del abandono de clientes (Churned = 0 Activos vs Churned = 1 Abandonaron):"]
    for r in t["EXTRA_CHURN_FINANCIERO"]:
        etq = "Clientes Activos (Churned = 0)" if r["Churned"] == 0 else "Clientes que Abandonaron (Churned = 1)"
        lines.append(
            f"- {etq}: {r['Total_Clientes']:,} clientes, LTV total = ${r['LTV_Total']:,.2f}, "
            f"LTV promedio = ${r['LTV_Promedio']:,.2f}, ticket promedio = ${r['Ticket_Promedio']:,.2f}."
        )
    docs.append(("Impacto Financiero del Churn", "\n".join(lines)))

    lines = ["Relación entre tasa de abandono de carrito (Cart_Abandonment_Rate) y churn:"]
    for r in t["EXTRA_CARRITO"]:
        lines.append(
            f"- Carrito {r['Rango_Carrito']}: {r['Total_Clientes']:,} clientes, "
            f"tasa de churn = {r['Tasa_Churn_Pct']:.2f}%, LTV promedio = ${r['LTV_Promedio']:,.2f}."
        )
    docs.append(("Abandono de Carrito", "\n".join(lines)))

    lines = ["Uso de aplicación móvil (Mobile_App_Usage) frente a Lifetime Value y churn:"]
    for r in t["EXTRA_APP_MOVIL"]:
        lines.append(
            f"- App móvil nivel {r['Nivel_App']}: {r['Total_Clientes']:,} clientes, "
            f"LTV promedio = ${r['LTV_Promedio']:,.2f}, tasa de churn = {r['Tasa_Churn_Pct']:.2f}%."
        )
    docs.append(("Uso de App Móvil", "\n".join(lines)))

    lines = ["Tasa de apertura de correos de Email Marketing (Email_Open_Rate) frente a LTV y churn:"]
    for r in t["EXTRA_EMAIL"]:
        lines.append(
            f"- Apertura email {r['Rango_Email']}: {r['Total_Clientes']:,} clientes, "
            f"LTV promedio = ${r['LTV_Promedio']:,.2f}, tasa de churn = {r['Tasa_Churn_Pct']:.2f}%."
        )
    docs.append(("Email Marketing", "\n".join(lines)))

    lines = ["Uso de descuentos (Discount_Usage_Rate) frente a ticket promedio y churn:"]
    for r in t["EXTRA_DESCUENTOS"]:
        lines.append(
            f"- Descuento {r['Rango_Descuento']}: {r['Total_Clientes']:,} clientes, "
            f"ticket promedio = ${r['Ticket_Promedio']:,.2f}, tasa de churn = {r['Tasa_Churn_Pct']:.2f}%."
        )
    docs.append(("Estrategia de Descuentos", "\n".join(lines)))

    lines = ["Top 10 ciudades con mayor facturación acumulada (LTV total):"]
    for r in t["EXTRA_CIUDADES_TOP10"]:
        lines.append(
            f"- Ciudad {r['City']} ({r['Country']}): {r['Total_Clientes']:,} clientes, "
            f"LTV total = ${r['LTV_Total']:,.2f}, tasa de churn = {r['Tasa_Churn_Pct']:.2f}%."
        )
    docs.append(("Top 10 Ciudades por Facturación", "\n".join(lines)))

    lines = ["Distribución de clientes, LTV y churn por género (Gender):"]
    for r in t["EXTRA_GENERO"]:
        lines.append(
            f"- Género {r['Gender']}: {r['Total_Clientes']:,} clientes, "
            f"LTV promedio = ${r['LTV_Promedio']:,.2f}, tasa de churn = {r['Tasa_Churn_Pct']:.2f}%."
        )
    docs.append(("Segmentación por Género", "\n".join(lines)))

    lines = ["Rendimiento por trimestre de registro (Signup_Quarter Q1-Q4):"]
    for r in t["EXTRA_TRIMESTRE"]:
        lines.append(
            f"- Trimestre {r['Signup_Quarter']}: {r['Total_Clientes']:,} clientes, "
            f"LTV total = ${r['LTV_Total']:,.2f}, tasa de churn = {r['Tasa_Churn_Pct']:.2f}%."
        )
    docs.append(("Trimestres de Registro", "\n".join(lines)))

    return docs


def cosine_similarity(v1: list[float], v2: list[float]) -> float:
    dot = sum(a * b for a, b in zip(v1, v2))
    n1 = math.sqrt(sum(a * a for a in v1))
    n2 = math.sqrt(sum(b * b for b in v2))
    if n1 == 0 or n2 == 0:
        return 0.0
    return dot / (n1 * n2)


def build_and_save_index(extra_queries: list[str] | None = None):
    """Genera fragmentos, calcula embeddings con nomic-embed-text y guarda rag_index.json."""
    with open(META_PATH, encoding="utf-8") as f:
        meta = json.load(f)

    docs = build_corpus_documents(meta)
    chunks = []
    for doc_idx, (tema, texto) in enumerate(docs, 1):
        for ch_idx, ch in enumerate(_chunk_text(texto, tema), 1):
            chunks.append({
                "id": f"D{doc_idx:02d}_C{ch_idx:02d}",
                "tema": ch["tema"],
                "texto": ch["texto"],
                "chars": len(ch["texto"]),
            })

    texts = [f"search_document: {c['tema']}\n{c['texto']}" for c in chunks]
    res = ollama.embed(model=EMBED_MODEL, input=texts, keep_alive="0")
    embeddings = res["embeddings"]
    for c, emb in zip(chunks, embeddings):
        c["embedding"] = emb

    query_cache = {}
    if extra_queries:
        q_inputs = [f"search_query: {q}" for q in extra_queries]
        q_res = ollama.embed(model=EMBED_MODEL, input=q_inputs, keep_alive="0")
        for q, emb in zip(extra_queries, q_res["embeddings"]):
            query_cache[q] = emb

    index_data = {
        "embed_model": EMBED_MODEL,
        "embedding_dim": len(embeddings[0]) if embeddings else 0,
        "chunk_size_chars": CHUNK_SIZE,
        "chunk_overlap_chars": CHUNK_OVERLAP,
        "num_documents": len(docs),
        "num_chunks": len(chunks),
        "chunks": chunks,
        "query_cache": query_cache,
    }
    with open(INDEX_PATH, "w", encoding="utf-8") as f:
        json.dump(index_data, f, ensure_ascii=False)

    print(
        f"Índice RAG creado: {len(docs)} documentos -> {len(chunks)} fragmentos "
        f"(dim={index_data['embedding_dim']}, modelo={EMBED_MODEL})"
    )
    return index_data


class LocalRAG:
    def __init__(self, index_path: str = INDEX_PATH):
        with open(index_path, encoding="utf-8") as f:
            self.data = json.load(f)
        self.chunks = self.data["chunks"]
        self.query_cache = self.data.get("query_cache", {})

    def retrieve(self, query: str, top_k: int = 3) -> list[dict]:
        if query in self.query_cache:
            q_emb = self.query_cache[query]
        else:
            res = ollama.embed(
                model=self.data["embed_model"],
                input=f"search_query: {query}",
                keep_alive="0",
            )
            q_emb = res["embeddings"][0]
            self.query_cache[query] = q_emb

        scored = []
        for ch in self.chunks:
            score = cosine_similarity(q_emb, ch["embedding"])
            scored.append({
                "id": ch["id"],
                "tema": ch["tema"],
                "texto": ch["texto"],
                "score": round(score, 4),
            })
        scored.sort(key=lambda x: x["score"], reverse=True)
        return scored[:top_k]


if __name__ == "__main__":
    from prompts import NECESIDADES
    build_and_save_index([n["pregunta"] for n in NECESIDADES])
    rag = LocalRAG()
    for n in NECESIDADES:
        hits = rag.retrieve(n["pregunta"], top_k=3)
        print(f"\n[{n['id']}] Top-3 RAG hits:")
        for h in hits:
            print(f"  - {h['id']} ({h['tema']}) score={h['score']}")
