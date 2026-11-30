import streamlit as st
import pandas as pd
import plotly.express as px
from sqlalchemy import create_engine, text
import ollama
import json
import time
from datetime import datetime

# -------------------------------------------------------------
# Configuración general de la ventana del dashboard
# -------------------------------------------------------------
st.set_page_config(
    page_title="Dashboard Analítico - E-Commerce Customer Behavior",
    page_icon="🛒",
    layout="wide"
)

# -------------------------------------------------------------
# Credenciales de conexión a MySQL
# -------------------------------------------------------------
MYSQL_USER = "root"
MYSQL_PASSWORD = "831792465Ab."  # <-- Tu contraseña de MySQL Workbench
MYSQL_HOST = "localhost"
MYSQL_PORT = "3306"
MYSQL_DATABASE = "tetoris"       # Esquema verificado en Workbench
DEFAULT_TABLE_NAME = "ecommerce_dataset"


@st.cache_resource
def get_db_engine():
    return create_engine(
        f"mysql+pymysql://{MYSQL_USER}:{MYSQL_PASSWORD}@{MYSQL_HOST}:{MYSQL_PORT}/{MYSQL_DATABASE}"
    )


def detect_ecommerce_table(engine):
    """Detecta automáticamente la tabla del dataset de e-commerce dentro del esquema."""
    with engine.connect() as conn:
        res = conn.execute(
            text(
                """
                SELECT TABLE_NAME
                FROM INFORMATION_SCHEMA.COLUMNS
                WHERE TABLE_SCHEMA = :db
                  AND LOWER(COLUMN_NAME) = 'churned'
                LIMIT 1
                """
            ),
            {"db": MYSQL_DATABASE},
        ).fetchone()
        if res:
            return res[0]

        tables = [
            row[0]
            for row in conn.execute(
                text(
                    """
                    SELECT TABLE_NAME
                    FROM INFORMATION_SCHEMA.TABLES
                    WHERE TABLE_SCHEMA = :db
                    """
                ),
                {"db": MYSQL_DATABASE},
            ).fetchall()
        ]
    return None, tables


@st.cache_data
def load_data(table_name: str):
    engine = get_db_engine()
    query = f"SELECT * FROM `{table_name}`;"
    df = pd.read_sql(query, engine)
    df.columns = df.columns.str.strip().str.lower()

    # Convertir columnas numéricas de forma segura (por si el Wizard importó celdas vacías como texto)
    numeric_cols = [
        "age",
        "membership_years",
        "login_frequency",
        "session_duration_avg",
        "pages_per_session",
        "cart_abandonment_rate",
        "wishlist_items",
        "total_purchases",
        "average_order_value",
        "days_since_last_purchase",
        "discount_usage_rate",
        "returns_rate",
        "email_open_rate",
        "customer_service_calls",
        "product_reviews_written",
        "social_media_engagement_score",
        "mobile_app_usage",
        "payment_method_diversity",
        "lifetime_value",
        "credit_balance",
        "churned",
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


st.title("🛒 Dashboard Analítico de Comportamiento de Clientes E-Commerce")

try:
    db_engine = get_db_engine()
    detected = detect_ecommerce_table(db_engine)
    if isinstance(detected, tuple):
        _, existing_tables = detected
        st.error(
            f"No se encontró la tabla de E-Commerce (con columna `Churned`) dentro de la base de datos **`{MYSQL_DATABASE}`**."
        )
        if existing_tables:
            st.info(f"Tablas encontradas actualmente en `{MYSQL_DATABASE}`: {', '.join(existing_tables)}")
        else:
            st.info(
                f"La base de datos `{MYSQL_DATABASE}` aún no tiene tablas. "
                "Espera a que termine la importación en MySQL Workbench o ejecuta `python cargar_csv_mysql.py`."
            )
        st.stop()
    TABLE_NAME = detected
    df = load_data(TABLE_NAME)
except Exception as e:
    st.error(f"Error al conectar con la base de datos MySQL: {e}")
    st.info("Asegúrate de que el servicio de MySQL esté corriendo y que la contraseña y la tabla sean correctas.")
    st.stop()

st.markdown(
    f"Visualización analítica conectada a MySQL Workbench: base de datos **`{MYSQL_DATABASE}`** · "
    f"tabla **`{TABLE_NAME}`** · **{len(df):,} registros**."
)

# -------------------------------------------------------------
# Métricas globales (KPIs rápidos)
# -------------------------------------------------------------
k1, k2, k3, k4 = st.columns(4)
with k1:
    st.metric("Total de Clientes", f"{len(df):,}")
with k2:
    st.metric("Lifetime Value Total", f"${df['lifetime_value'].sum():,.2f}")
with k3:
    st.metric("Ticket Promedio (AOV)", f"${df['average_order_value'].mean():,.2f}")
with k4:
    churn_global = df["churned"].mean() * 100
    st.metric("Tasa Global de Abandono (Churn)", f"{churn_global:.2f}%")

# -------------------------------------------------------------
# Navegación por pestañas (6 preguntas de investigación + Asistente IA)
# -------------------------------------------------------------
tabs = st.tabs([
    "🔥 1. Fuga por Edad",
    "📞 2. Umbral de Soporte",
    "⏳ 3. Inactividad y Retorno",
    "⏱️ 4. Sesión y Valor",
    "🌍 5. Mercados Prioritarios",
    "📉 6. Impacto del Churn",
    "🤖 7. Asistente IA (Llama 3.1)"
])

# -------------------------------------------------------------
# Pestaña 1 (Opción 1): ¿Qué generación o rango de edad abandona más?
# -------------------------------------------------------------
with tabs[0]:
    st.subheader("1. ¿Qué generación o rango de edad abandona más la plataforma?")
    st.caption("Identifica qué segmento demográfico presenta la fuga más crítica para enfocar campañas de retención.")

    df_age = df.dropna(subset=["age"]).copy()
    df_age = df_age[(df_age["age"] >= 18) & (df_age["age"] <= 90)]
    bins_age = [17, 25, 35, 45, 55, 65, 90]
    labels_age = ["18-25 años", "26-35 años", "36-45 años", "46-55 años", "56-65 años", "66+ años"]
    df_age["rango_edad"] = pd.cut(df_age["age"], bins=bins_age, labels=labels_age)

    age_stats = (
        df_age.groupby("rango_edad", observed=False)
        .agg(
            total_clientes=("churned", "count"),
            tasa_churn_pct=("churned", lambda s: s.mean() * 100),
            ltv_promedio=("lifetime_value", "mean"),
            ticket_promedio=("average_order_value", "mean"),
        )
        .reset_index()
    )

    c1, c2 = st.columns([2, 1])
    with c1:
        fig1 = px.bar(
            age_stats,
            x="rango_edad",
            y="tasa_churn_pct",
            text=age_stats["tasa_churn_pct"].map(lambda v: f"{v:.1f}%"),
            color="tasa_churn_pct",
            color_continuous_scale="Reds",
            labels={
                "rango_edad": "Rango de Edad",
                "tasa_churn_pct": "Tasa de Abandono / Churn (%)",
            },
            title="Tasa de Abandono (Churn %) por Rango de Edad",
        )
        fig1.update_traces(textposition="outside")
        fig1.add_hline(
            y=churn_global,
            line_dash="dash",
            line_color="#555",
            annotation_text=f"Promedio global: {churn_global:.1f}%",
            annotation_position="top right",
        )
        fig1.update_layout(yaxis_range=[0, max(age_stats["tasa_churn_pct"].max() * 1.18, 55)])
        st.plotly_chart(fig1, width="stretch")

    with c2:
        top_age = age_stats.loc[age_stats["tasa_churn_pct"].idxmax()]
        st.metric("Segmento con Mayor Fuga", str(top_age["rango_edad"]), f"{top_age['tasa_churn_pct']:.1f}% churn", delta_color="inverse")
        st.dataframe(
            age_stats.style.format({
                "total_clientes": "{:,}",
                "tasa_churn_pct": "{:.2f}%",
                "ltv_promedio": "${:,.2f}",
                "ticket_promedio": "${:,.2f}",
            }),
            width="stretch",
        )

    json_1 = age_stats.to_json(orient="records", indent=4, force_ascii=False)
    st.download_button("📥 Descargar Reporte JSON (Fuga por Edad)", json_1, "fuga_por_edad.json", "application/json")

# -------------------------------------------------------------
# Pestaña 2 (Opción 2): ¿A partir de cuántas llamadas a soporte se dispara la fuga?
# -------------------------------------------------------------
with tabs[1]:
    st.subheader("2. ¿A partir de cuántas llamadas a soporte se dispara la pérdida de clientes?")
    st.caption("Define el umbral operativo de alertas tempranas en servicio al cliente antes de perder al comprador.")

    df_cs = df.dropna(subset=["customer_service_calls"]).copy()
    bins_cs = [-1, 2, 5, 8, 12, float("inf")]
    labels_cs = ["0-2 llamadas", "3-5 llamadas", "6-8 llamadas", "9-12 llamadas", "13+ llamadas"]
    df_cs["rango_llamadas"] = pd.cut(df_cs["customer_service_calls"], bins=bins_cs, labels=labels_cs)

    cs_stats = (
        df_cs.groupby("rango_llamadas", observed=False)
        .agg(
            total_clientes=("churned", "count"),
            tasa_churn_pct=("churned", lambda s: s.mean() * 100),
            ltv_promedio=("lifetime_value", "mean"),
            devoluciones_promedio=("returns_rate", "mean"),
        )
        .reset_index()
    )

    c1, c2 = st.columns([2, 1])
    with c1:
        fig2 = px.bar(
            cs_stats,
            x="rango_llamadas",
            y="tasa_churn_pct",
            text=cs_stats["tasa_churn_pct"].map(lambda v: f"{v:.1f}%"),
            color="tasa_churn_pct",
            color_continuous_scale="RdYlGn_r",
            labels={
                "rango_llamadas": "Volumen de Llamadas a Soporte",
                "tasa_churn_pct": "Tasa de Abandono / Churn (%)",
            },
            title="Incremento del Abandono según Llamadas a Servicio al Cliente",
        )
        fig2.update_traces(textposition="outside")
        fig2.add_hline(
            y=churn_global,
            line_dash="dash",
            line_color="#555",
            annotation_text=f"Promedio global: {churn_global:.1f}%",
            annotation_position="top left",
        )
        fig2.update_layout(yaxis_range=[0, max(cs_stats["tasa_churn_pct"].max() * 1.18, 65)])
        st.plotly_chart(fig2, width="stretch")

    with c2:
        low_cs = cs_stats.iloc[0]["tasa_churn_pct"]
        high_cs = cs_stats.iloc[-1]["tasa_churn_pct"]
        st.metric("Churn con 0-2 llamadas", f"{low_cs:.1f}%")
        st.metric("Churn con 13+ llamadas", f"{high_cs:.1f}%", f"+{high_cs - low_cs:.1f} pts", delta_color="inverse")
        st.dataframe(
            cs_stats.style.format({
                "total_clientes": "{:,}",
                "tasa_churn_pct": "{:.2f}%",
                "ltv_promedio": "${:,.2f}",
                "devoluciones_promedio": "{:.2f}%",
            }),
            width="stretch",
        )

    json_2 = cs_stats.to_json(orient="records", indent=4, force_ascii=False)
    st.download_button("📥 Descargar Reporte JSON (Umbral de Soporte)", json_2, "umbral_soporte.json", "application/json")

# -------------------------------------------------------------
# Pestaña 3 (Opción 4): ¿Cuántos días de inactividad marcan el punto de no retorno?
# -------------------------------------------------------------
with tabs[2]:
    st.subheader("3. ¿Cuántos días de inactividad marcan el punto de no retorno de un cliente?")
    st.caption("Determina la ventana óptima para lanzar campañas de reactivación (win-back) antes de perder definitivamente al cliente.")

    df_rec = df.dropna(subset=["days_since_last_purchase"]).copy()
    bins_rec = [-1, 7, 30, 60, 120, float("inf")]
    labels_rec = ["0-7 días", "8-30 días", "31-60 días", "61-120 días", "120+ días"]
    df_rec["rango_inactividad"] = pd.cut(df_rec["days_since_last_purchase"], bins=bins_rec, labels=labels_rec)

    rec_stats = (
        df_rec.groupby("rango_inactividad", observed=False)
        .agg(
            total_clientes=("churned", "count"),
            tasa_churn_pct=("churned", lambda s: s.mean() * 100),
            ltv_promedio=("lifetime_value", "mean"),
        )
        .reset_index()
    )

    c1, c2 = st.columns([2, 1])
    with c1:
        fig3 = px.bar(
            rec_stats,
            x="rango_inactividad",
            y="tasa_churn_pct",
            text=rec_stats["tasa_churn_pct"].map(lambda v: f"{v:.1f}%"),
            color="tasa_churn_pct",
            color_continuous_scale="OrRd",
            labels={
                "rango_inactividad": "Días desde la Última Compra",
                "tasa_churn_pct": "Tasa de Abandono / Churn (%)",
            },
            title="Riesgo de Abandono (Churn %) según Días de Inactividad",
        )
        fig3.update_traces(textposition="outside")
        fig3.add_hline(
            y=churn_global,
            line_dash="dash",
            line_color="#555",
            annotation_text=f"Promedio global: {churn_global:.1f}%",
            annotation_position="top left",
        )
        fig3.update_layout(yaxis_range=[0, max(rec_stats["tasa_churn_pct"].max() * 1.18, 65)])
        st.plotly_chart(fig3, width="stretch")

    with c2:
        churn_7d = rec_stats.iloc[0]["tasa_churn_pct"]
        churn_120d = rec_stats.iloc[-1]["tasa_churn_pct"]
        st.metric("Riesgo en 0-7 días", f"{churn_7d:.1f}%")
        st.metric("Riesgo tras 120+ días", f"{churn_120d:.1f}%", f"+{churn_120d - churn_7d:.1f} pts", delta_color="inverse")
        st.dataframe(
            rec_stats.style.format({
                "total_clientes": "{:,}",
                "tasa_churn_pct": "{:.2f}%",
                "ltv_promedio": "${:,.2f}",
            }),
            width="stretch",
        )

    json_3 = rec_stats.to_json(orient="records", indent=4, force_ascii=False)
    st.download_button("📥 Descargar Reporte JSON (Inactividad y Retorno)", json_3, "inactividad_churn.json", "application/json")

# -------------------------------------------------------------
# Pestaña 4 (Opción 7): ¿A mayor tiempo de sesión, mayor gasto (LTV) y lealtad?
# -------------------------------------------------------------
with tabs[3]:
    st.subheader("4. ¿A mayor tiempo de permanencia en el sitio/app, mayor gasto (LTV) y menor abandono?")
    st.caption("Mide el retorno económico de mejorar la experiencia de usuario (UX) y el tiempo de permanencia en plataforma.")

    df_ses = df.dropna(subset=["session_duration_avg"]).copy()
    bins_ses = [-0.01, 15, 25, 35, float("inf")]
    labels_ses = ["< 15 min", "15 - 25 min", "25 - 35 min", "35+ min"]
    df_ses["rango_sesion"] = pd.cut(df_ses["session_duration_avg"], bins=bins_ses, labels=labels_ses)

    ses_stats = (
        df_ses.groupby("rango_sesion", observed=False)
        .agg(
            total_clientes=("churned", "count"),
            ltv_promedio=("lifetime_value", "mean"),
            compras_promedio=("total_purchases", "mean"),
            tasa_churn_pct=("churned", lambda s: s.mean() * 100),
        )
        .reset_index()
    )

    c1, c2 = st.columns(2)
    with c1:
        fig4_a = px.bar(
            ses_stats,
            x="rango_sesion",
            y="ltv_promedio",
            text=ses_stats["ltv_promedio"].map(lambda v: f"${v:,.0f}"),
            color="ltv_promedio",
            color_continuous_scale="Greens",
            labels={"rango_sesion": "Duración Promedio de Sesión", "ltv_promedio": "LTV Promedio ($)"},
            title="Valor del Cliente (LTV Promedio) según Duración de Sesión",
        )
        fig4_a.update_traces(textposition="outside")
        fig4_a.update_layout(yaxis_range=[0, ses_stats["ltv_promedio"].max() * 1.18])
        st.plotly_chart(fig4_a, width="stretch")

    with c2:
        fig4_b = px.bar(
            ses_stats,
            x="rango_sesion",
            y="tasa_churn_pct",
            text=ses_stats["tasa_churn_pct"].map(lambda v: f"{v:.1f}%"),
            color="tasa_churn_pct",
            color_continuous_scale="RdYlGn_r",
            labels={"rango_sesion": "Duración Promedio de Sesión", "tasa_churn_pct": "Tasa de Churn (%)"},
            title="Tasa de Abandono (Churn %) según Duración de Sesión",
        )
        fig4_b.update_traces(textposition="outside")
        fig4_b.update_layout(yaxis_range=[0, ses_stats["tasa_churn_pct"].max() * 1.18])
        st.plotly_chart(fig4_b, width="stretch")

    st.dataframe(
        ses_stats.style.format({
            "total_clientes": "{:,}",
            "ltv_promedio": "${:,.2f}",
            "compras_promedio": "{:.2f}",
            "tasa_churn_pct": "{:.2f}%",
        }),
        width="stretch",
    )

    json_4 = ses_stats.to_json(orient="records", indent=4, force_ascii=False)
    st.download_button("📥 Descargar Reporte JSON (Duración de Sesión)", json_4, "duracion_sesion_valor.json", "application/json")

# -------------------------------------------------------------
# Pestaña 5 (Opción 9): ¿Qué países y ciudades concentran la mayor facturación?
# -------------------------------------------------------------
with tabs[4]:
    st.subheader("5. ¿Qué países y ciudades concentran la mayor facturación acumulada (Lifetime Value)?")
    st.caption("Prioriza la inversión comercial, marketing regional y logística en las plazas con mayor volumen de ingresos.")

    country_stats = (
        df.groupby("country", dropna=False)
        .agg(
            total_clientes=("churned", "count"),
            ltv_total=("lifetime_value", "sum"),
            ltv_promedio=("lifetime_value", "mean"),
            tasa_churn_pct=("churned", lambda s: s.mean() * 100),
        )
        .reset_index()
        .sort_values(by="ltv_total", ascending=False)
    )

    top_cities = (
        df.groupby(["city", "country"], dropna=False)
        .agg(
            total_clientes=("churned", "count"),
            ltv_total=("lifetime_value", "sum"),
        )
        .reset_index()
        .sort_values(by="ltv_total", ascending=False)
        .head(10)
    )

    c1, c2 = st.columns(2)
    with c1:
        fig5_a = px.bar(
            country_stats,
            x="country",
            y="ltv_total",
            text=country_stats["ltv_total"].map(lambda v: f"${v/1e6:.2f}M"),
            color="ltv_total",
            color_continuous_scale="Blues",
            labels={"country": "País", "ltv_total": "LTV Total ($)"},
            title="Facturación Acumulada (LTV Total) por País",
        )
        fig5_a.update_traces(textposition="outside")
        fig5_a.update_layout(yaxis_range=[0, country_stats["ltv_total"].max() * 1.18])
        st.plotly_chart(fig5_a, width="stretch")

    with c2:
        fig5_b = px.bar(
            top_cities,
            x="ltv_total",
            y="city",
            orientation="h",
            color="country",
            text=top_cities["ltv_total"].map(lambda v: f"${v/1e6:.2f}M"),
            labels={"city": "Ciudad", "ltv_total": "LTV Total ($)", "country": "País"},
            title="Top 10 Ciudades por Facturación Acumulada (LTV)",
        )
        fig5_b.update_traces(textposition="outside")
        fig5_b.update_layout(
            yaxis={"categoryorder": "total ascending"},
            xaxis_range=[0, top_cities["ltv_total"].max() * 1.22],
        )
        st.plotly_chart(fig5_b, width="stretch")

    st.dataframe(
        country_stats.style.format({
            "total_clientes": "{:,}",
            "ltv_total": "${:,.2f}",
            "ltv_promedio": "${:,.2f}",
            "tasa_churn_pct": "{:.2f}%",
        }),
        width="stretch",
    )

    json_5 = json.dumps(
        {
            "paises": json.loads(country_stats.to_json(orient="records")),
            "top_10_ciudades": json.loads(top_cities.to_json(orient="records")),
        },
        indent=4,
        ensure_ascii=False,
    )
    st.download_button("📥 Descargar Reporte JSON (Mercados Prioritarios)", json_5, "mercados_prioritarios.json", "application/json")

# -------------------------------------------------------------
# Pestaña 6 (Opción 10): ¿Cuánto dinero total se pierde por abandono de clientes?
# -------------------------------------------------------------
with tabs[5]:
    st.subheader("6. ¿Cuánto dinero total (Lifetime Value) estamos perdiendo por abandono de clientes?")
    st.caption("Resume el impacto financiero total de la fuga de clientes frente al valor actualmente retenido por la empresa.")

    df_estado = df.copy()
    df_estado["estado_cliente"] = df_estado["churned"].map({0: "Activo (Retenido)", 1: "Abandonó (Churned)"}).fillna("Sin dato")

    churn_stats = (
        df_estado.groupby("estado_cliente")
        .agg(
            cantidad_clientes=("churned", "count"),
            ltv_total=("lifetime_value", "sum"),
            ltv_promedio=("lifetime_value", "mean"),
            ticket_promedio=("average_order_value", "mean"),
            compras_promedio=("total_purchases", "mean"),
        )
        .reset_index()
    )

    c1, c2 = st.columns([2, 1])
    with c1:
        fig6 = px.pie(
            churn_stats,
            names="estado_cliente",
            values="ltv_total",
            hole=0.48,
            color="estado_cliente",
            color_discrete_map={
                "Activo (Retenido)": "#2ecc71",
                "Abandonó (Churned)": "#e74c3c",
            },
            labels={"estado_cliente": "Estado del Cliente", "ltv_total": "Lifetime Value ($)"},
            title="Distribución del Lifetime Value Total: Retenido vs. Perdido",
        )
        fig6.update_traces(textinfo="percent+label+value", texttemplate="%{label}<br>$%{value:,.0f} (%{percent})")
        st.plotly_chart(fig6, width="stretch")

    with c2:
        activo_row = churn_stats[churn_stats["estado_cliente"] == "Activo (Retenido)"]
        churn_row = churn_stats[churn_stats["estado_cliente"] == "Abandonó (Churned)"]
        if not activo_row.empty:
            st.metric("LTV Retenido (Activos)", f"${activo_row.iloc[0]['ltv_total']:,.2f}")
        if not churn_row.empty:
            st.metric("LTV Perdido (Churned)", f"${churn_row.iloc[0]['ltv_total']:,.2f}")
            st.metric("Clientes Perdidos", f"{int(churn_row.iloc[0]['cantidad_clientes']):,}")
        st.dataframe(
            churn_stats.style.format({
                "cantidad_clientes": "{:,}",
                "ltv_total": "${:,.2f}",
                "ltv_promedio": "${:,.2f}",
                "ticket_promedio": "${:,.2f}",
                "compras_promedio": "{:.2f}",
            }),
            width="stretch",
        )

    json_6 = churn_stats.to_json(orient="records", indent=4, force_ascii=False)
    st.download_button("📥 Descargar Reporte JSON (Impacto Financiero Churn)", json_6, "impacto_financiero_churn.json", "application/json")

# -------------------------------------------------------------
# Pestaña 7: Asistente IA Text-to-SQL con Llama 3.1
# -------------------------------------------------------------
with tabs[6]:
    st.subheader("Asistente Local con Acceso a MySQL: Llama 3.1")
    st.caption(
        f"El modelo analiza tu pregunta, genera la consulta SQL sobre `{MYSQL_DATABASE}`.`{TABLE_NAME}` "
        "y explica los resultados obtenidos."
    )

    DB_SCHEMA = f"""
    Base de datos: MySQL ({MYSQL_DATABASE})
    Tabla: `{TABLE_NAME}` (IMPORTANTE: usa siempre comillas invertidas `{TABLE_NAME}` en FROM)
    Columnas y tipos ({len(df):,} clientes de e-commerce):
    - Age (int, edad numérica del cliente — úsala SIEMPRE para "generación", "rango de edad" o "edades"; filtra WHERE Age BETWEEN 18 AND 90)
    - Gender (text: 'Female', 'Male', 'Other' — SOLO para sexo/género, NUNCA para generación ni rango de edad)
    - Country (text: 'USA', 'UK', 'Canada', 'Germany', 'Australia', 'France', 'India', 'Japan')
    - City (text, ciudad del cliente: Phoenix, New York, London, Tokyo, Munich, etc.)
    - Membership_Years (double, años de antigüedad de membresía, 0.1 a 10.0)
    - Login_Frequency (int, frecuencia de inicios de sesión)
    - Session_Duration_Avg (double, duración promedio de sesión en minutos)
    - Pages_Per_Session (double, páginas vistas por sesión)
    - Cart_Abandonment_Rate (double, porcentaje de abandono de carrito)
    - Wishlist_Items (int, cantidad de artículos en lista de deseos)
    - Total_Purchases (double, total de compras realizadas por el cliente)
    - Average_Order_Value (double, valor promedio de orden / ticket promedio en dólares)
    - Days_Since_Last_Purchase (int, días desde la última compra)
    - Discount_Usage_Rate (double, porcentaje de uso de descuentos)
    - Returns_Rate (double, tasa/porcentaje de devoluciones)
    - Email_Open_Rate (double, tasa de apertura de correos)
    - Customer_Service_Calls (int, número de llamadas a servicio al cliente)
    - Product_Reviews_Written (int, reseñas de productos escritas)
    - Social_Media_Engagement_Score (double, puntuación de interacción en redes sociales, 0 a 100)
    - Mobile_App_Usage (double, nivel de uso de la app móvil)
    - Payment_Method_Diversity (int, cantidad de métodos de pago distintos usados, 1 a 5)
    - Lifetime_Value (double, valor de vida total del cliente en dólares)
    - Credit_Balance (int, saldo de crédito disponible en dólares)
    - Churned (int: 0 = Cliente Activo, 1 = Cliente que Abandonó / Churned)
    - Signup_Quarter (text: 'Q1', 'Q2', 'Q3', 'Q4')
    """

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    col_rep, col_clear, _ = st.columns([2, 1.5, 3], vertical_alignment="bottom")
    with col_rep:
        num_repeticiones = st.number_input(
            "🔁 Veces a repetir cada mensaje",
            min_value=1,
            max_value=50,
            value=1,
            step=1,
            help="El mismo mensaje se enviará y ejecutará automáticamente esta cantidad de veces seguidas.",
        )
    with col_clear:
        if st.button("🧹 Limpiar historial del chat"):
            st.session_state.chat_history = []
            st.rerun()

    # 1. Contenedor dedicado para el historial de mensajes
    contenedor_mensajes = st.container()

    # 2. Imprimir historial existente
    with contenedor_mensajes:
        for idx_msg, msg in enumerate(st.session_state.chat_history):
            with st.chat_message(msg["role"]):
                if msg.get("is_error"):
                    st.error(msg["content"])
                else:
                    st.markdown(msg["content"])

                if msg.get("elapsed_sec") is not None:
                    st.caption(f"⏱️ Tiempo total: {msg['elapsed_sec']:.1f} s")
                if msg.get("json_export"):
                    st.divider()
                    st.download_button(
                        label=msg.get("json_label", "📥 Descargar Análisis de IA (JSON)"),
                        file_name=msg.get("json_filename", "analisis_ia.json"),
                        mime="application/json",
                        data=msg["json_export"],
                        key=f"dl_ai_{idx_msg}",
                    )
                if "query" in msg:
                    with st.expander("🔍 Consulta SQL ejecutada en MySQL"):
                        st.code(msg["query"], language="sql")
                if "data" in msg and msg["data"] is not None:
                    with st.expander("📊 Datos obtenidos de la base de datos"):
                        st.dataframe(msg["data"], width="stretch")

    # Prompts de sistema fijos (aprovechan caché de prefijo KV en Ollama y aceleran repeticiones)
    OLLAMA_MODEL = "llama3.1:8b"
    OLLAMA_KEEP_ALIVE = "30m"

    SYSTEM_PROMPT_SQL = f"""Eres un experto en MySQL. Escribe ÚNICAMENTE una consulta SQL SELECT válida para `{TABLE_NAME}`.

ESQUEMA DE `{TABLE_NAME}`:
{DB_SCHEMA}

EJEMPLOS:
Pregunta: ¿Qué generación o rango de edad abandona más la plataforma?
SQL: SELECT CASE WHEN Age BETWEEN 18 AND 25 THEN '18-25 años' WHEN Age BETWEEN 26 AND 35 THEN '26-35 años' WHEN Age BETWEEN 36 AND 45 THEN '36-45 años' WHEN Age BETWEEN 46 AND 55 THEN '46-55 años' WHEN Age BETWEEN 56 AND 65 THEN '56-65 años' ELSE '66+ años' END AS Rango_Edad, COUNT(*) AS Total_Clientes, ROUND(AVG(Churned) * 100, 2) AS Tasa_Churn_Pct, ROUND(AVG(Lifetime_Value), 2) AS LTV_Promedio FROM `{TABLE_NAME}` WHERE Age BETWEEN 18 AND 90 GROUP BY Rango_Edad ORDER BY Tasa_Churn_Pct DESC;

Pregunta: ¿A partir de cuántas llamadas a soporte se dispara la pérdida de clientes?
SQL: SELECT CASE WHEN Customer_Service_Calls <= 2 THEN '0-2 llamadas' WHEN Customer_Service_Calls <= 5 THEN '3-5 llamadas' WHEN Customer_Service_Calls <= 8 THEN '6-8 llamadas' WHEN Customer_Service_Calls <= 12 THEN '9-12 llamadas' ELSE '13+ llamadas' END AS Rango_Llamadas, COUNT(*) AS Total_Clientes, ROUND(AVG(Churned) * 100, 2) AS Tasa_Churn_Pct FROM `{TABLE_NAME}` GROUP BY Rango_Llamadas ORDER BY Tasa_Churn_Pct DESC;

Pregunta: ¿Cuántos días de inactividad marcan el punto de no retorno de un cliente?
SQL: SELECT CASE WHEN Days_Since_Last_Purchase <= 7 THEN '0-7 días' WHEN Days_Since_Last_Purchase <= 30 THEN '8-30 días' WHEN Days_Since_Last_Purchase <= 60 THEN '31-60 días' WHEN Days_Since_Last_Purchase <= 120 THEN '61-120 días' ELSE '120+ días' END AS Rango_Inactividad, COUNT(*) AS Total_Clientes, ROUND(AVG(Churned) * 100, 2) AS Tasa_Churn_Pct FROM `{TABLE_NAME}` GROUP BY Rango_Inactividad ORDER BY Tasa_Churn_Pct DESC;

Pregunta: ¿A mayor tiempo de permanencia en el sitio/app, mayor gasto (LTV) y menor abandono?
SQL: SELECT CASE WHEN Session_Duration_Avg < 15 THEN '< 15 min' WHEN Session_Duration_Avg < 25 THEN '15 - 25 min' WHEN Session_Duration_Avg < 35 THEN '25 - 35 min' ELSE '35+ min' END AS Rango_Sesion, COUNT(*) AS Total_Clientes, ROUND(AVG(Lifetime_Value), 2) AS LTV_Promedio, ROUND(AVG(Churned) * 100, 2) AS Tasa_Churn_Pct FROM `{TABLE_NAME}` GROUP BY Rango_Sesion ORDER BY LTV_Promedio DESC;

Pregunta: ¿Qué países y ciudades tienen mayor Lifetime Value total?
SQL: SELECT Country, COUNT(*) AS Total_Clientes, ROUND(SUM(Lifetime_Value), 2) AS LTV_Total, ROUND(AVG(Churned) * 100, 2) AS Tasa_Churn_Pct FROM `{TABLE_NAME}` GROUP BY Country ORDER BY LTV_Total DESC;

Pregunta: ¿Cuánto dinero total se pierde por abandono de clientes frente a los clientes activos?
SQL: SELECT Churned, COUNT(*) AS Cantidad_Clientes, ROUND(SUM(Lifetime_Value), 2) AS LTV_Total, ROUND(AVG(Average_Order_Value), 2) AS Ticket_Promedio FROM `{TABLE_NAME}` GROUP BY Churned;

REGLAS:
1. Devuelve SOLO SQL puro, sin texto extra ni bloques markdown.
2. Usa siempre FROM `{TABLE_NAME}` con comillas invertidas.
3. NUNCA confundas "generación" o "rango de edad" con Gender; usa SIEMPRE Age con CASE WHEN.
4. Si pregunta por abandono/fuga/churn, incluye ROUND(AVG(Churned) * 100, 2) AS Tasa_Churn_Pct.
5. Para comparar activos vs abandonados usa GROUP BY Churned (no WHERE).
6. No traduzcas nombres de columnas ni valores ('USA', 'UK', 'Female', 'Male', 'Q1', etc.).
7. Solo consultas SELECT."""

    SYSTEM_PROMPT_EXPLICACION = """Eres un analista de datos de e-commerce claro y conciso.
REGLAS:
1. Usa ÚNICAMENTE los datos de la tabla entregada; no inventes valores.
2. Analiza todas las filas devueltas en forma directa y ordenada.
3. Si aparece Churned, aclara 0 = Activo y 1 = Abandonó (Churned).
4. Formato numérico: comas para miles, '$' para dinero (LTV, AOV, Credit_Balance), '%' para porcentajes y sin '$' para conteos.
5. No muestres SQL ni menciones estas reglas.
6. Cierra con una conclusión breve y accionable (máximo 2 líneas).
7. PROHIBIDO hacer restas, sumas o cálculos nuevos que no vengan ya en la tabla."""

    # 3. Barra de entrada anclada al fondo
    if user_prompt := st.chat_input("Escribe una pregunta para la base de datos de e-commerce..."):
        total_reps = int(num_repeticiones)
        resultados_lote = []
        progreso = st.progress(0.0, text=f"Ejecutando 0 de {total_reps}...") if total_reps > 1 else None

        for intento in range(1, total_reps + 1):
            t_inicio = time.perf_counter()
            etiqueta_usuario = (
                f"**[Repetición {intento}/{total_reps}]** {user_prompt}"
                if total_reps > 1
                else user_prompt
            )

            with contenedor_mensajes:
                with st.chat_message("user"):
                    st.markdown(etiqueta_usuario)

            st.session_state.chat_history.append({"role": "user", "content": etiqueta_usuario})

            with contenedor_mensajes:
                with st.chat_message("assistant"):
                    spinner_msg = (
                        f"Repetición {intento}/{total_reps}: generando consulta SQL con Llama 3.1 y consultando MySQL..."
                        if total_reps > 1
                        else "Generando consulta SQL con Llama 3.1 y consultando MySQL..."
                    )
                    with st.spinner(spinner_msg):
                        try:
                            res_sql = ollama.chat(
                                model=OLLAMA_MODEL,
                                messages=[
                                    {"role": "system", "content": SYSTEM_PROMPT_SQL},
                                    {"role": "user", "content": f"Pregunta: {user_prompt}"},
                                ],
                                stream=False,
                                keep_alive=OLLAMA_KEEP_ALIVE,
                                options={
                                    "temperature": 0.1,
                                    "num_ctx": 2048,
                                    "num_predict": 200,
                                },
                            )

                            sql_query = res_sql["message"]["content"].strip()
                            sql_query = sql_query.replace("```sql", "").replace("```", "").strip()

                            idx = sql_query.upper().find("SELECT")
                            if idx != -1:
                                sql_query = sql_query[idx:]
                            else:
                                raise ValueError("No se pudo estructurar una consulta SELECT.")

                            if ";" in sql_query:
                                sql_query = sql_query.split(";")[0].strip() + ";"

                            # Verificación básica de solo lectura
                            forbidden = ["DROP ", "DELETE ", "UPDATE ", "INSERT ", "ALTER ", "TRUNCATE "]
                            if any(word in sql_query.upper() for word in forbidden):
                                raise ValueError("Por seguridad solo se permiten consultas SELECT.")

                            df_resultado = pd.read_sql(sql_query, db_engine)
                            resumen_texto = df_resultado.to_string(index=False)

                            def stream_respuesta():
                                stream = ollama.chat(
                                    model=OLLAMA_MODEL,
                                    messages=[
                                        {"role": "system", "content": SYSTEM_PROMPT_EXPLICACION},
                                        {
                                            "role": "user",
                                            "content": f"Pregunta: {user_prompt}\n\nDatos:\n{resumen_texto}",
                                        },
                                    ],
                                    stream=True,
                                    keep_alive=OLLAMA_KEEP_ALIVE,
                                    options={
                                        "temperature": 0.3,
                                        "num_ctx": 2048,
                                        "num_predict": 320,
                                    },
                                )
                                for chunk in stream:
                                    yield chunk["message"]["content"]

                            respuesta_completa = st.write_stream(stream_respuesta())
                            tiempo_seg = round(time.perf_counter() - t_inicio, 2)

                            timestamp_now = datetime.now()
                            datos_exportacion = {
                                "fecha_consulta": timestamp_now.strftime("%Y-%m-%d %H:%M:%S"),
                                "repeticion": f"{intento}/{total_reps}",
                                "tiempo_segundos": tiempo_seg,
                                "tabla_consultada": TABLE_NAME,
                                "pregunta_usuario": user_prompt,
                                "consulta_sql_generada": sql_query,
                                "respuesta_ia": respuesta_completa,
                            }
                            resultados_lote.append({"estado": "ok", **datos_exportacion})

                            json_string = json.dumps(datos_exportacion, indent=4, ensure_ascii=False)
                            json_filename = f"analisis_ia_{timestamp_now.strftime('%Y%m%d_%H%M%S')}_rep{intento}.json"

                            st.session_state.chat_history.append({
                                "role": "assistant",
                                "content": respuesta_completa,
                                "elapsed_sec": tiempo_seg,
                                "query": sql_query,
                                "data": df_resultado,
                                "json_export": json_string,
                                "json_filename": json_filename,
                            })

                        except Exception as err:
                            error_msg = f"Error en la repetición {intento}/{total_reps} al ejecutar la consulta en MySQL: {err}"
                            st.error(error_msg)
                            resultados_lote.append({
                                "estado": "error",
                                "fecha_consulta": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                                "repeticion": f"{intento}/{total_reps}",
                                "tabla_consultada": TABLE_NAME,
                                "pregunta_usuario": user_prompt,
                                "error": str(err),
                            })
                            st.session_state.chat_history.append({
                                "role": "assistant",
                                "content": error_msg,
                                "is_error": True,
                            })

            if progreso is not None:
                progreso.progress(intento / total_reps, text=f"Completadas {intento} de {total_reps} repeticiones")

        # Si se ejecutó más de 1 repetición, agregar resumen y descarga consolidada del lote
        if total_reps > 1:
            exitosas = sum(1 for r in resultados_lote if r["estado"] == "ok")
            timestamp_lote = datetime.now()
            lote_json = json.dumps(
                {
                    "fecha_lote": timestamp_lote.strftime("%Y-%m-%d %H:%M:%S"),
                    "pregunta_usuario": user_prompt,
                    "total_repeticiones": total_reps,
                    "exitosas": exitosas,
                    "fallidas": total_reps - exitosas,
                    "resultados": resultados_lote,
                },
                indent=4,
                ensure_ascii=False,
            )
            st.session_state.chat_history.append({
                "role": "assistant",
                "content": (
                    f"✅ **Lote completado:** se ejecutó la pregunta **{total_reps} veces** "
                    f"({exitosas} exitosas, {total_reps - exitosas} con error)."
                ),
                "json_export": lote_json,
                "json_filename": f"lote_ia_{total_reps}x_{timestamp_lote.strftime('%Y%m%d_%H%M%S')}.json",
                "json_label": f"📥 Descargar Lote Completo ({total_reps} repeticiones en JSON)",
            })

        st.rerun()
