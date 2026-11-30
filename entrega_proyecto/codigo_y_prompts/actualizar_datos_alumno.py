"""
Script auxiliar para actualizar tus datos personales (nombre completo, matrícula y grupo)
en los 5 archivos CSV (`necesidad_1.csv` a `necesidad_5.csv`) y regenerar
`Reporte_Proyecto_Final.pdf` en segundos sin volver a ejecutar las 200 iteraciones.

Ejemplo de uso:
  .venv\\Scripts\\python.exe entrega_proyecto\\codigo_y_prompts\\actualizar_datos_alumno.py ^
      --nombre "Eder Vega ..." --matricula "202312345" --grupo "IS-801"
"""

import argparse
import csv
import os

from generar_pdf import generate_pdf
from prompts import NECESIDADES

CODE_DIR = os.path.dirname(os.path.abspath(__file__))
ENTREGA_DIR = os.path.dirname(CODE_DIR)


def update_csv_matricula(matricula: str):
    for nec in NECESIDADES:
        csv_path = os.path.join(ENTREGA_DIR, nec["csv_name"])
        if not os.path.exists(csv_path):
            print(f"AVISO: No se encontró {csv_path}")
            continue
        with open(csv_path, encoding="utf-8", newline="") as f:
            rows = list(csv.reader(f))
        if not rows:
            continue
        header, data = rows[0], rows[1:]
        for row in data:
            if row:
                row[0] = matricula
        with open(csv_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(header)
            writer.writerows(data)
        print(f"Actualizado {nec['csv_name']} ({len(data)} filas) -> matricula='{matricula}'")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--nombre", required=True, help="Nombre completo del alumno")
    parser.add_argument("--matricula", required=True, help="Matrícula del alumno")
    parser.add_argument("--grupo", required=True, help="Grupo del alumno")
    args = parser.parse_args()

    update_csv_matricula(args.matricula)
    generate_pdf(args.nombre, args.matricula, args.grupo)
    print("¡Listo! Los 5 CSV y Reporte_Proyecto_Final.pdf fueron actualizados con tus datos.")


if __name__ == "__main__":
    main()
