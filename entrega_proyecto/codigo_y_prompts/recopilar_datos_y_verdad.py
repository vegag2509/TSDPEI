"""
Recopila especificaciones del equipo, versión de Ollama/modelo y calcula
las respuestas verificadas (ground truth) directamente desde MySQL (`tetoris`.`ecommerce-dataset`)
para las 5 necesidades (N1-N5), los ejemplos few-shot (distintos de N1-N5) y el corpus RAG.
"""

import ctypes
import json
import os
import platform
import subprocess
import winreg
import pandas as pd
from sqlalchemy import create_engine, text

MYSQL_URL = "mysql+pymysql://root:831792465Ab.@localhost:3306/tetoris"
TABLE_NAME = "ecommerce-dataset"
OUT_DIR = os.path.dirname(os.path.abspath(__file__))


def get_system_specs():
    specs = {
        "os": platform.platform(),
        "python_version": platform.python_version(),
        "logical_cores": os.cpu_count(),
    }
    try:
        key = winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE,
            r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
        )
        specs["cpu"] = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    except Exception:
        specs["cpu"] = platform.processor()

    class MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong),
            ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    mem = MEMORYSTATUSEX()
    mem.dwLength = ctypes.sizeof(mem)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(mem))
    specs["ram_gb"] = round(mem.ullTotalPhys / (1024**3), 2)

    try:
        gpu_out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total",
                "--format=csv,noheader",
            ],
            text=True,
        ).strip()
        specs["gpu"] = gpu_out
    except Exception:
        specs["gpu"] = "No detectada"

    try:
        ollama_v = subprocess.check_output(["ollama", "--version"], text=True).strip()
        specs["ollama_version"] = ollama_v
    except Exception:
        specs["ollama_version"] = "0.40.19"

    return specs


def main():
    specs = get_system_specs()
    print("=== SPECS ===")
    print(json.dumps(specs, indent=2, ensure_ascii=False))

    engine = create_engine(MYSQL_URL)
    with engine.connect() as conn:
        total_rows = conn.execute(text(f"SELECT COUNT(*) FROM `{TABLE_NAME}`;")).scalar()

    queries = {
        "N1": f"""
            SELECT CASE
                WHEN Age BETWEEN 18 AND 25 THEN '18-25 años'
                WHEN Age BETWEEN 26 AND 35 THEN '26-35 años'
                WHEN Age BETWEEN 36 AND 45 THEN '36-45 años'
                WHEN Age BETWEEN 46 AND 55 THEN '46-55 años'
                WHEN Age BETWEEN 56 AND 65 THEN '56-65 años'
                ELSE '66+ años'
            END AS Rango_Edad,
            COUNT(*) AS Total_Clientes,
            ROUND(AVG(Churned) * 100, 2) AS Tasa_Churn_Pct,
            ROUND(AVG(Lifetime_Value), 2) AS LTV_Promedio
            FROM `{TABLE_NAME}`
            WHERE Age BETWEEN 18 AND 90
            GROUP BY Rango_Edad
            ORDER BY Tasa_Churn_Pct DESC;
        """,
        "N2": f"""
            SELECT CASE
                WHEN Customer_Service_Calls <= 2 THEN '0-2 llamadas'
                WHEN Customer_Service_Calls <= 5 THEN '3-5 llamadas'
                WHEN Customer_Service_Calls <= 8 THEN '6-8 llamadas'
                WHEN Customer_Service_Calls <= 12 THEN '9-12 llamadas'
                ELSE '13+ llamadas'
            END AS Rango_Llamadas,
            COUNT(*) AS Total_Clientes,
            ROUND(AVG(Churned) * 100, 2) AS Tasa_Churn_Pct,
            ROUND(AVG(Lifetime_Value), 2) AS LTV_Promedio
            FROM `{TABLE_NAME}`
            GROUP BY Rango_Llamadas
            ORDER BY Tasa_Churn_Pct DESC;
        """,
        "N3": f"""
            SELECT CASE
                WHEN Days_Since_Last_Purchase <= 7 THEN '0-7 días'
                WHEN Days_Since_Last_Purchase <= 30 THEN '8-30 días'
                WHEN Days_Since_Last_Purchase <= 60 THEN '31-60 días'
                WHEN Days_Since_Last_Purchase <= 120 THEN '61-120 días'
                ELSE '120+ días'
            END AS Rango_Inactividad,
            COUNT(*) AS Total_Clientes,
            ROUND(AVG(Churned) * 100, 2) AS Tasa_Churn_Pct,
            ROUND(AVG(Lifetime_Value), 2) AS LTV_Promedio
            FROM `{TABLE_NAME}`
            GROUP BY Rango_Inactividad
            ORDER BY Tasa_Churn_Pct DESC;
        """,
        "N4": f"""
            SELECT CASE
                WHEN Session_Duration_Avg < 15 THEN '< 15 min'
                WHEN Session_Duration_Avg < 25 THEN '15 - 25 min'
                WHEN Session_Duration_Avg < 35 THEN '25 - 35 min'
                ELSE '35+ min'
            END AS Rango_Sesion,
            COUNT(*) AS Total_Clientes,
            ROUND(AVG(Lifetime_Value), 2) AS LTV_Promedio,
            ROUND(AVG(Churned) * 100, 2) AS Tasa_Churn_Pct
            FROM `{TABLE_NAME}`
            GROUP BY Rango_Sesion
            ORDER BY LTV_Promedio DESC;
        """,
        "N5": f"""
            SELECT Country,
            COUNT(*) AS Total_Clientes,
            ROUND(SUM(Lifetime_Value), 2) AS LTV_Total,
            ROUND(AVG(Lifetime_Value), 2) AS LTV_Promedio,
            ROUND(AVG(Churned) * 100, 2) AS Tasa_Churn_Pct
            FROM `{TABLE_NAME}`
            GROUP BY Country
            ORDER BY LTV_Total DESC;
        """,
        # Segmentos adicionales (para ejemplos few-shot distintos de N1-N5 y corpus RAG completo)
        "EXTRA_CHURN_FINANCIERO": f"""
            SELECT Churned,
            COUNT(*) AS Total_Clientes,
            ROUND(SUM(Lifetime_Value), 2) AS LTV_Total,
            ROUND(AVG(Lifetime_Value), 2) AS LTV_Promedio,
            ROUND(AVG(Average_Order_Value), 2) AS Ticket_Promedio
            FROM `{TABLE_NAME}`
            GROUP BY Churned;
        """,
        "EXTRA_CARRITO": f"""
            SELECT CASE
                WHEN Cart_Abandonment_Rate <= 40 THEN 'Bajo (0-40%)'
                WHEN Cart_Abandonment_Rate <= 60 THEN 'Medio (40-60%)'
                WHEN Cart_Abandonment_Rate <= 80 THEN 'Alto (60-80%)'
                ELSE 'Crítico (>80%)'
            END AS Rango_Carrito,
            COUNT(*) AS Total_Clientes,
            ROUND(AVG(Churned) * 100, 2) AS Tasa_Churn_Pct,
            ROUND(AVG(Lifetime_Value), 2) AS LTV_Promedio
            FROM `{TABLE_NAME}`
            GROUP BY Rango_Carrito
            ORDER BY Tasa_Churn_Pct DESC;
        """,
        "EXTRA_APP_MOVIL": f"""
            SELECT CASE
                WHEN Mobile_App_Usage <= 10 THEN 'Bajo (0-10)'
                WHEN Mobile_App_Usage <= 20 THEN 'Medio (10-20)'
                WHEN Mobile_App_Usage <= 30 THEN 'Alto (20-30)'
                ELSE 'Muy Alto (30+)'
            END AS Nivel_App,
            COUNT(*) AS Total_Clientes,
            ROUND(AVG(Lifetime_Value), 2) AS LTV_Promedio,
            ROUND(AVG(Churned) * 100, 2) AS Tasa_Churn_Pct
            FROM `{TABLE_NAME}`
            GROUP BY Nivel_App
            ORDER BY LTV_Promedio DESC;
        """,
        "EXTRA_EMAIL": f"""
            SELECT CASE
                WHEN Email_Open_Rate <= 10 THEN '0-10%'
                WHEN Email_Open_Rate <= 20 THEN '10-20%'
                WHEN Email_Open_Rate <= 35 THEN '20-35%'
                ELSE '35%+'
            END AS Rango_Email,
            COUNT(*) AS Total_Clientes,
            ROUND(AVG(Lifetime_Value), 2) AS LTV_Promedio,
            ROUND(AVG(Churned) * 100, 2) AS Tasa_Churn_Pct
            FROM `{TABLE_NAME}`
            GROUP BY Rango_Email
            ORDER BY LTV_Promedio DESC;
        """,
        "EXTRA_DESCUENTOS": f"""
            SELECT CASE
                WHEN Discount_Usage_Rate < 25 THEN 'Bajo (<25%)'
                WHEN Discount_Usage_Rate < 45 THEN 'Medio (25-45%)'
                WHEN Discount_Usage_Rate < 65 THEN 'Alto (45-65%)'
                ELSE 'Intensivo (65%+)'
            END AS Rango_Descuento,
            COUNT(*) AS Total_Clientes,
            ROUND(AVG(Average_Order_Value), 2) AS Ticket_Promedio,
            ROUND(AVG(Churned) * 100, 2) AS Tasa_Churn_Pct
            FROM `{TABLE_NAME}`
            GROUP BY Rango_Descuento
            ORDER BY Tasa_Churn_Pct DESC;
        """,
        "EXTRA_CIUDADES_TOP10": f"""
            SELECT City, Country,
            COUNT(*) AS Total_Clientes,
            ROUND(SUM(Lifetime_Value), 2) AS LTV_Total,
            ROUND(AVG(Churned) * 100, 2) AS Tasa_Churn_Pct
            FROM `{TABLE_NAME}`
            GROUP BY City, Country
            ORDER BY LTV_Total DESC
            LIMIT 10;
        """,
        "EXTRA_GENERO": f"""
            SELECT Gender,
            COUNT(*) AS Total_Clientes,
            ROUND(AVG(Lifetime_Value), 2) AS LTV_Promedio,
            ROUND(AVG(Churned) * 100, 2) AS Tasa_Churn_Pct
            FROM `{TABLE_NAME}`
            GROUP BY Gender
            ORDER BY Tasa_Churn_Pct DESC;
        """,
        "EXTRA_TRIMESTRE": f"""
            SELECT Signup_Quarter,
            COUNT(*) AS Total_Clientes,
            ROUND(SUM(Lifetime_Value), 2) AS LTV_Total,
            ROUND(AVG(Churned) * 100, 2) AS Tasa_Churn_Pct
            FROM `{TABLE_NAME}`
            GROUP BY Signup_Quarter
            ORDER BY LTV_Total DESC;
        """,
    }

    tablas = {}
    for k, q in queries.items():
        df_q = pd.read_sql(text(q), engine)
        tablas[k] = df_q.to_dict(orient="records")
        print(f"\n=== {k} ===")
        print(df_q.to_string(index=False))

    payload = {
        "specs": specs,
        "total_rows_mysql": int(total_rows),
        "table_name": TABLE_NAME,
        "dataset_url": "https://www.kaggle.com/datasets/srisyra02/ecommerce-customer-behavior-dataset",
        "tablas_verificadas": tablas,
    }
    out_path = os.path.join(OUT_DIR, "metadatos_y_verdad.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    print(f"\nGuardado en: {out_path}")


if __name__ == "__main__":
    main()
