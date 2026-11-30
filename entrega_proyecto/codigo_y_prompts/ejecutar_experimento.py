"""
Ejecutor principal del experimento: 5 necesidades (N1-N5) x 4 etapas
(inicial, few-shot, RAG, harness) x 10 iteraciones = 200 ejecuciones reales
con Ollama (`llama3.1:8b`), sesión nueva por intento y guardado incremental en CSV.

Uso:
  python ejecutar_experimento.py --smoke   # Prueba rápida (N1 x 4 etapas x 1 iteración)
  python ejecutar_experimento.py           # Experimento completo (200 iteraciones)
"""

import argparse
import csv
import json
import os
import re
import time
import ollama

from evaluador import verificar_acierto
from harness_agent import TSDPEIAgentHarness
from prompts import (
    MATRICULA_DEFAULT,
    MODEL_NAME,
    NECESIDADES,
    NUM_CTX,
    NUM_PREDICT,
    TEMPERATURE,
    build_few_shot_messages,
    build_inicial_messages,
    build_rag_messages,
    export_prompts_txt,
)
from rag_engine import LocalRAG

CODE_DIR = os.path.dirname(os.path.abspath(__file__))
ENTREGA_DIR = os.path.dirname(CODE_DIR)
TRAZAS_DIR = os.path.join(CODE_DIR, "trazas_harness")
PROGRESO_PATH = os.path.join(CODE_DIR, "resultados_crudos.jsonl")

CSV_COLUMNS = [
    "matricula",
    "necesidad_id",
    "etapa",
    "iteracion",
    "prompt",
    "respuesta_esperada",
    "respuesta_obtenida",
    "acierto",
    "cambio_aplicado",
]

ETAPAS = ["inicial", "few-shot", "RAG", "harness"]


def clean_one_line(text: str) -> str:
    """Normaliza saltos de línea para que cada fila del CSV ocupe exactamente 1 línea física."""
    if not text:
        return ""
    s = text.replace("\r\n", "\n").replace("\r", "\n")
    s = re.sub(r"\n+", " | ", s)
    s = re.sub(r"[ \t]+", " ", s)
    return s.strip()


def load_completed(path: str) -> dict:
    done = {}
    if not os.path.exists(path):
        return done
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            key = (rec["necesidad_id"], rec["etapa"], int(rec["iteracion"]))
            done[key] = rec
    return done


def append_record(path: str, rec: dict):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        f.flush()


def write_all_csvs(completed: dict, matricula: str):
    """Genera los 5 CSV finales en orden canónico (40 filas por CSV sin contar encabezado)."""
    for nec in NECESIDADES:
        csv_path = os.path.join(ENTREGA_DIR, nec["csv_name"])
        rows = []
        for etapa in ETAPAS:
            for it in range(1, 11):
                key = (nec["id"], etapa, it)
                if key in completed:
                    r = completed[key]
                    rows.append([
                        matricula,
                        r["necesidad_id"],
                        r["etapa"],
                        r["iteracion"],
                        clean_one_line(r["prompt"]),
                        clean_one_line(r["respuesta_esperada"]),
                        clean_one_line(r["respuesta_obtenida"]),
                        int(r["acierto"]),
                        clean_one_line(r["cambio_aplicado"]),
                    ])
        with open(csv_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(CSV_COLUMNS)
            writer.writerows(rows)


def run_chat_single(messages: list[dict]) -> str:
    res = ollama.chat(
        model=MODEL_NAME,
        messages=messages,
        stream=False,
        keep_alive="30m",
        options={
            "temperature": TEMPERATURE,
            "num_ctx": NUM_CTX,
            "num_predict": NUM_PREDICT,
        },
    )
    return (res["message"].get("content") or "").strip()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="Ejecuta solo 1 iteración por etapa en N1")
    parser.add_argument("--matricula", default=MATRICULA_DEFAULT, help="Matrícula del alumno")
    args = parser.parse_args()

    os.makedirs(TRAZAS_DIR, exist_ok=True)
    export_prompts_txt(CODE_DIR)

    rag = LocalRAG()
    harness = TSDPEIAgentHarness(rag=rag, keep_alive="30m")

    if args.smoke:
        print("=== MODO SMOKE TEST (N1 x 4 etapas x 1 iteración) ===")
        nec = NECESIDADES[0]
        for etapa in ETAPAS:
            t0 = time.perf_counter()
            if etapa == "inicial":
                msgs, cambio = build_inicial_messages(nec["pregunta"], 1)
                resp = run_chat_single(msgs)
            elif etapa == "few-shot":
                msgs, cambio = build_few_shot_messages(nec["pregunta"], 1)
                resp = run_chat_single(msgs)
            elif etapa == "RAG":
                hits = rag.retrieve(nec["pregunta"], top_k=3)
                msgs, cambio = build_rag_messages(nec["pregunta"], [h["texto"] for h in hits], 1)
                resp = run_chat_single(msgs)
            else:
                out = harness.run_attempt(nec["pregunta"], 1)
                resp = out["respuesta"]
                cambio = out["cambio_aplicado"]
            dt = round(time.perf_counter() - t0, 2)
            ok = verificar_acierto(nec, resp)
            print(f"[{etapa:8s}] ({dt:5.2f}s) acierto={ok} | resp={clean_one_line(resp)[:140]}")
        return

    completed = load_completed(PROGRESO_PATH)
    total_target = len(NECESIDADES) * len(ETAPAS) * 10
    print(f"=== EXPERIMENTO COMPLETO: {len(completed)}/{total_target} ya completadas ===")

    t_global = time.perf_counter()
    done_now = len(completed)

    for etapa in ETAPAS:
        for nec in NECESIDADES:
            for it in range(1, 11):
                key = (nec["id"], etapa, it)
                if key in completed:
                    continue

                t0 = time.perf_counter()
                prompt_text = ""
                resp_text = ""
                cambio = "sin cambios"
                trace = None

                try:
                    if etapa == "inicial":
                        msgs, cambio = build_inicial_messages(nec["pregunta"], it)
                        prompt_text = f"[SYSTEM] {msgs[0]['content']} [USER] {msgs[1]['content']}"
                        resp_text = run_chat_single(msgs)
                    elif etapa == "few-shot":
                        msgs, cambio = build_few_shot_messages(nec["pregunta"], it)
                        prompt_text = f"[SYSTEM] {msgs[0]['content']} [USER] {msgs[1]['content']}"
                        resp_text = run_chat_single(msgs)
                    elif etapa == "RAG":
                        top_k = 3 if it <= 5 else 2
                        hits = rag.retrieve(nec["pregunta"], top_k=top_k)
                        msgs, cambio = build_rag_messages(nec["pregunta"], [h["texto"] for h in hits], it)
                        prompt_text = f"[SYSTEM] {msgs[0]['content']} [USER] {msgs[1]['content']}"
                        resp_text = run_chat_single(msgs)
                    elif etapa == "harness":
                        out = harness.run_attempt(nec["pregunta"], it)
                        prompt_text = out["prompt"]
                        resp_text = out["respuesta"]
                        cambio = out["cambio_aplicado"]
                        trace = out["trace"]
                except Exception as err:
                    resp_text = f"ERROR: {err}"

                dt = round(time.perf_counter() - t0, 2)
                acierto = verificar_acierto(nec, resp_text)

                rec = {
                    "matricula": args.matricula,
                    "necesidad_id": nec["id"],
                    "etapa": etapa,
                    "iteracion": it,
                    "prompt": prompt_text,
                    "respuesta_esperada": nec["respuesta_esperada"],
                    "respuesta_obtenida": resp_text,
                    "acierto": acierto,
                    "cambio_aplicado": cambio,
                    "duracion_seg": dt,
                }
                append_record(PROGRESO_PATH, rec)
                completed[key] = rec
                done_now += 1

                # Guardar trazas representativas del harness (iteración 1 y 6 de cada necesidad)
                if trace is not None and it in (1, 6):
                    traza_path = os.path.join(TRAZAS_DIR, f"traza_{nec['id']}_iter{it}.json")
                    with open(traza_path, "w", encoding="utf-8") as tf:
                        json.dump(trace, tf, indent=2, ensure_ascii=False)

                # Actualizar los 5 CSV al vuelo al terminar cada necesidad/etapa
                if it == 10:
                    write_all_csvs(completed, args.matricula)

                print(
                    f"[{done_now:3d}/{total_target}] {nec['id']} | {etapa:8s} | it={it:2d} | "
                    f"{dt:5.1f}s | acierto={acierto} | {clean_one_line(resp_text)[:85]}",
                    flush=True,
                )

    write_all_csvs(completed, args.matricula)

    # Calcular matriz ACC y guardarla en resumen_resultados.json
    matriz = {}
    for nec in NECESIDADES:
        nid = nec["id"]
        matriz[nid] = {}
        for etapa in ETAPAS:
            aciertos = sum(completed[(nid, etapa, it)]["acierto"] for it in range(1, 11))
            matriz[nid][etapa] = round((aciertos / 10.0) * 100.0, 1)

    resumen = {
        "total_iteraciones": len(completed),
        "tiempo_total_seg": round(time.perf_counter() - t_global, 2),
        "matriz_acc_pct": matriz,
        "promedios_por_etapa": {
            etapa: round(sum(matriz[n["id"]][etapa] for n in NECESIDADES) / len(NECESIDADES), 1)
            for etapa in ETAPAS
        },
    }
    resumen_path = os.path.join(CODE_DIR, "resumen_resultados.json")
    with open(resumen_path, "w", encoding="utf-8") as f:
        json.dump(resumen, f, indent=2, ensure_ascii=False)

    print("\n=== MATRIZ ACC (%) ===")
    print(json.dumps(resumen, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
