import ollama

# Especificamos el identificador exacto del modelo
MODELO = "gemma4:e2b"

print(f"--- Conectado a {MODELO} local ---")
print("Escribe 'salir' para terminar la conversación.\n")

historial = [
    {
        "role": "system",
        "content": "Eres un asistente técnico experto en análisis de datos y desarrollo de software. Responde siempre en español de forma clara y estructurada."
    }
]

while True:
    try:
        user_input = input("Tú: ")
        if user_input.strip().lower() in ["salir", "exit", "quit"]:
            print("Cerrando sesión...")
            break

        if not user_input.strip():
            continue

        historial.append({"role": "user", "content": user_input})

        print(f"\n{MODELO}: ", end="", flush=True)

        respuesta_completa = ""
        # Llamada en streaming a la API local de Ollama
        stream = ollama.chat(
            model=MODELO,
            messages=historial,
            stream=True
        )

        for chunk in stream:
            token = chunk['message']['content']
            print(token, end="", flush=True)
            respuesta_completa += token

        print("\n")
        historial.append({"role": "assistant", "content": respuesta_completa})

    except Exception as e:
        print(f"\nError al comunicar con Ollama: {e}")
        break