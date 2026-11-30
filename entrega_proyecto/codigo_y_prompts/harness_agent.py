"""
TSDPEI-AgentHarness v1.0: Harness agéntico en Python con Ollama Tool Calling nativo.
Integra RAG vectorial (nomic-embed-text) + consultas SQL de solo lectura sobre MySQL
(`tetoris`.`ecommerce-dataset`), registrando trazas completas de ejecución.
"""

import json
import os
import time
import ollama
import pandas as pd
from sqlalchemy import create_engine, text

from prompts import MODEL_NAME, NUM_CTX, NUM_PREDICT, TEMPERATURE, build_harness_system
from rag_engine import LocalRAG

MYSQL_URL = "mysql+pymysql://root:831792465Ab.@localhost:3306/tetoris"

TOOLS_SPEC = [
    {
        "type": "function",
        "function": {
            "name": "buscar_rag",
            "description": (
                "Busca en el índice vectorial RAG (nomic-embed-text) estadísticas verificadas "
                "del dataset de e-commerce (rangos de edad, llamadas a soporte, días de inactividad, "
                "duración de sesión, países, ciudades, churn, etc.)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "consulta": {
                        "type": "string",
                        "description": "Pregunta o tema analítico a buscar en el índice RAG.",
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "Cantidad de fragmentos a recuperar (por defecto 3).",
                    },
                },
                "required": ["consulta"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "consultar_mysql",
            "description": (
                "Ejecuta una consulta SQL SELECT de solo lectura en MySQL sobre la tabla "
                "`ecommerce-dataset` (base de datos `tetoris`) y devuelve las filas resultantes."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "sql": {
                        "type": "string",
                        "description": "Consulta SQL SELECT válida usando FROM `ecommerce-dataset`.",
                    }
                },
                "required": ["sql"],
            },
        },
    },
]


class TSDPEIAgentHarness:
    def __init__(self, rag: LocalRAG, keep_alive: str = "30m"):
        self.rag = rag
        self.engine = create_engine(MYSQL_URL)
        self.keep_alive = keep_alive

    def _exec_buscar_rag(self, consulta: str, top_k: int = 2) -> str:
        k = max(2, min(int(top_k or 2), 4))
        hits = self.rag.retrieve(consulta, top_k=k)
        lines = []
        for i, h in enumerate(hits, 1):
            lines.append(f"[{h['id']} | {h['tema']} | sim={h['score']}]\n{h['texto']}")
        return "\n\n".join(lines)

    def _exec_consultar_mysql(self, sql: str) -> str:
        q = sql.strip().replace("```sql", "").replace("```", "").strip()
        if ";" in q:
            q = q.split(";")[0].strip() + ";"
        up = q.upper()
        if not up.startswith("SELECT"):
            return "ERROR: Solo se permiten consultas SELECT."
        forbidden = ["DROP ", "DELETE ", "UPDATE ", "INSERT ", "ALTER ", "TRUNCATE "]
        if any(w in up for w in forbidden):
            return "ERROR: Operación no permitida por política de solo lectura."
        try:
            df_res = pd.read_sql(text(q), self.engine)
            if len(df_res) > 15:
                df_res = df_res.head(15)
            return df_res.to_string(index=False)
        except Exception as e:
            return f"ERROR SQL: {e}"

    def run_attempt(self, pregunta: str, iteracion: int, max_steps: int = 4) -> dict:
        """Ejecuta una sesión nueva del harness agéntico y retorna respuesta + traza."""
        t0 = time.perf_counter()
        sys_msg, cambio = build_harness_system(iteracion)
        messages = [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": f"Pregunta: {pregunta}"},
        ]
        trace = {
            "harness": "TSDPEI-AgentHarness v1.0",
            "model": MODEL_NAME,
            "iteracion": iteracion,
            "pregunta": pregunta,
            "pasos": [],
        }

        final_answer = ""
        for step in range(1, max_steps + 1):
            res = ollama.chat(
                model=MODEL_NAME,
                messages=messages,
                tools=TOOLS_SPEC,
                stream=False,
                keep_alive=self.keep_alive,
                options={
                    "temperature": TEMPERATURE,
                    "num_ctx": NUM_CTX,
                    "num_predict": NUM_PREDICT,
                },
            )
            msg = res["message"]
            tool_calls = msg.get("tool_calls") or []
            content = (msg.get("content") or "").strip()

            messages.append({
                "role": "assistant",
                "content": content,
                **({"tool_calls": tool_calls} if tool_calls else {}),
            })

            if not tool_calls:
                final_answer = content
                trace["pasos"].append({
                    "paso": step,
                    "tipo": "respuesta_final",
                    "contenido": final_answer,
                })
                break

            for tc in tool_calls:
                fn = tc["function"]
                fn_name = fn["name"]
                fn_args = fn.get("arguments") or {}
                if isinstance(fn_args, str):
                    try:
                        fn_args = json.loads(fn_args)
                    except Exception:
                        fn_args = {}

                if fn_name == "buscar_rag":
                    obs = self._exec_buscar_rag(
                        consulta=fn_args.get("consulta", pregunta),
                        top_k=fn_args.get("top_k", 3),
                    )
                elif fn_name == "consultar_mysql":
                    obs = self._exec_consultar_mysql(sql=fn_args.get("sql", ""))
                else:
                    obs = f"ERROR: Herramienta desconocida '{fn_name}'."

                trace["pasos"].append({
                    "paso": step,
                    "tipo": "tool_call",
                    "herramienta": fn_name,
                    "argumentos": fn_args,
                    "observacion": obs[:900],
                })
                messages.append({
                    "role": "tool",
                    "content": obs,
                })

        if not final_answer:
            # Si consumió max_steps en tool calls, solicita respuesta final explícita sin tools
            messages.append({
                "role": "user",
                "content": "Con las observaciones obtenidas, entrega ahora tu respuesta final en una sola línea exacta.",
            })
            res = ollama.chat(
                model=MODEL_NAME,
                messages=messages,
                stream=False,
                keep_alive=self.keep_alive,
                options={
                    "temperature": TEMPERATURE,
                    "num_ctx": NUM_CTX,
                    "num_predict": NUM_PREDICT,
                },
            )
            final_answer = (res["message"].get("content") or "").strip()
            trace["pasos"].append({
                "paso": max_steps + 1,
                "tipo": "respuesta_final_forzada",
                "contenido": final_answer,
            })

        trace["duracion_seg"] = round(time.perf_counter() - t0, 2)
        trace["respuesta_final"] = final_answer
        return {
            "prompt": f"[SYSTEM]\n{sys_msg}\n\n[USER]\nPregunta: {pregunta}",
            "respuesta": final_answer,
            "cambio_aplicado": cambio,
            "trace": trace,
        }
