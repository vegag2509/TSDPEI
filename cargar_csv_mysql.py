"""
Script auxiliar para cargar rápidamente los 50,000 registros de eCommerce-dataset.csv
en MySQL Workbench (esquema `tetoris`, tabla `ecommerce_dataset`).

Úsalo si el Table Data Import Wizard de MySQL Workbench tarda demasiado o omite filas
con celdas vacías.
"""

import os
import pandas as pd
from sqlalchemy import create_engine, text

CSV_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "eCommerce-dataset.csv")

MYSQL_USER = "root"
MYSQL_PASSWORD = "831792465Ab."
MYSQL_HOST = "localhost"
MYSQL_PORT = "3306"
MYSQL_DATABASE = "tetoris"
TABLE_NAME = "ecommerce_dataset"


def main():
    print(f"Leyendo {CSV_PATH} ...")
    df = pd.read_csv(CSV_PATH)
    print(f"Filas leídas: {len(df):,} | Columnas: {len(df.columns)}")

    engine = create_engine(
        f"mysql+pymysql://{MYSQL_USER}:{MYSQL_PASSWORD}@{MYSQL_HOST}:{MYSQL_PORT}/{MYSQL_DATABASE}"
    )

    print(f"Subiendo datos a MySQL ({MYSQL_DATABASE}.{TABLE_NAME})...")
    df.to_sql(
        name=TABLE_NAME,
        con=engine,
        if_exists="replace",
        index=False,
        chunksize=5000,
        method="multi",
    )

    with engine.connect() as conn:
        total = conn.execute(text(f"SELECT COUNT(*) FROM `{TABLE_NAME}`;")).scalar()

    print(f"¡Listo! Se cargaron {total:,} registros en `{MYSQL_DATABASE}`.`{TABLE_NAME}`.")


if __name__ == "__main__":
    main()
