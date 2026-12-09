# Especificación del proyecto: extractor estructurado de noticias económicas

## 1. Objetivo

Construir una herramienta de línea de comandos en Python que lea archivos de texto plano (`.txt`) con noticias económicas "sucias" (por ejemplo, texto copiado y pegado de portales web) y extraiga información estructurada en formato JSON válido utilizando la API de Gemini.

El proyecto está diseñado para practicar los fundamentos de ingeniería con LLMs: llamadas a APIs, *system prompts*, salidas estructuradas estrictas, manejo de errores y *rate limits*, y seguimiento de tokens y costos por ejecución.

## 2. Stack tecnológico

* **Lenguaje:** Python 3.11+
* **Gestor de entorno y paquetes:** `uv`
* **SDK de LLM:** `google-genai` (modelo recomendado por defecto: `gemini-2.5-flash`)
* **Validación de esquemas:** `pydantic` (v2)
* **Manejo de reintentos:** `tenacity`
* **Variables de entorno:** `python-dotenv`

## 3. Estructura del proyecto

```text
news-extractor/
├── .env                  # GEMINI_API_KEY=... (no versionar)
├── .env.example          # Plantilla de variables de entorno
├── .gitignore
├── pyproject.toml        # Configuración del proyecto y dependencias (uv)
├── SPEC.md               # Este archivo
├── data/                 # Archivos .txt de entrada con noticias de prueba
├── output/               # Resultados generados (resultados.jsonl)
└── src/
    ├── __init__.py
    ├── schemas.py        # Modelos Pydantic (contrato de salida y métricas)
    ├── prompts.py        # System prompt e instrucciones de extracción
    ├── extractor.py      # Cliente de Gemini, structured output y lógica de retries
    └── main.py           # Orquestador CLI: lee data/, procesa, guarda y reporta métricas