from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, field_validator, ValidationError
import httpx
import time
from datetime import datetime
import logging

# Configurar logs
logging.basicConfig(level=logging.INFO, format="%(message)s")

app = FastAPI()

# Modelo de entrada (Validación de Entrada)
class CodeRequest(BaseModel):
    lenguaje: str
    codigo: str

    @field_validator("lenguaje", "codigo")
    @classmethod
    def not_empty(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("El campo no puede estar vacío")
        return v

# DOP: Modelo inmutable para comunicación interna
class InternalRequest(BaseModel):
    lenguaje: str
    codigo: str
    model_config = {
        "frozen": True
    }

# Modelo que usaremos (detectado qwen2.5-coder:3b en el entorno local)
OLLAMA_MODEL = "qwen2.5-coder:3b"
OLLAMA_URL = "http://localhost:11434/api/generate"

# Arquitectura del Prompt
SYSTEM_PROMPT = """Eres un experto ingeniero de software. Tu única tarea es generar pruebas unitarias funcionales para la función que el usuario proporcione.
Reglas estrictas:
1. Identifica la librería de pruebas estándar para el lenguaje dado (ej. JUnit para Java, PyTest/Unittest para Python, Jest para JavaScript).
2. Devuelve ÚNICAMENTE el código de la prueba unitaria.
3. NO incluyas explicaciones, saludos, notas, ni texto adicional de ningún tipo.
4. Tu respuesta debe ser exclusivamente código válido listo para ejecutarse."""

@app.post("/api/generate-test")
async def generate_test(request: CodeRequest):
    start_time = time.time()
    status_log = "Fallo"
    
    # Crear estructura inmutable (DOP) para uso interno
    internal_req = InternalRequest(lenguaje=request.lenguaje, codigo=request.codigo)
    
    prompt = f"Lenguaje: {internal_req.lenguaje}\nCódigo a testear:\n{internal_req.codigo}\n\nGenera la prueba unitaria siguiendo estrictamente las reglas."
    
    # Configurar parámetro de temperatura a 0.0 (determinista)
    payload = {
        "model": OLLAMA_MODEL,
        "prompt": prompt,
        "system": SYSTEM_PROMPT,
        "stream": False,
        "options": {
            "temperature": 0.0,
            "num_predict": 1024 # Context window output limit
        }
    }
    
    try:
        async with httpx.AsyncClient() as client:
            try:
                response = await client.post(OLLAMA_URL, json=payload, timeout=45.0)
                response.raise_for_status()
            except httpx.TimeoutException:
                raise HTTPException(status_code=500, detail={"error": "Timeout al conectar con el motor de inferencia (Ollama)"})
            except httpx.RequestError:
                raise HTTPException(status_code=500, detail={"error": "Motor de inferencia (Ollama) no disponible o desconectado"})

            result = response.json()
            llm_output = result.get("response", "").strip()
            
            # Validación de Salida: Verificar que contenga estructura coherente (ej. que no esté vacío y contenga llaves o indentación que sugiera código)
            if not llm_output or len(llm_output) < 15:
                raise HTTPException(status_code=500, detail={"error": "La respuesta del modelo es muy corta o inválida, no se pudo generar código estructurado."})
            
            # Si el modelo incluye las etiquetas ``` de markdown, podemos limpiarlo (opcional, pero buena práctica)
            if llm_output.startswith("```"):
                lines = llm_output.split("\n")
                if len(lines) >= 2:
                    llm_output = "\n".join(lines[1:])
                    if llm_output.endswith("```"):
                        llm_output = llm_output[:-3]
            
            latency = int((time.time() - start_time) * 1000)
            status_log = "Éxito"
            
            log_message(internal_req.lenguaje, latency, status_log)
            
            return {"test_code": llm_output.strip()}
            
    except HTTPException as e:
        latency = int((time.time() - start_time) * 1000)
        log_message(internal_req.lenguaje, latency, status_log)
        raise e
    except Exception as e:
        latency = int((time.time() - start_time) * 1000)
        log_message(internal_req.lenguaje, latency, status_log)
        raise HTTPException(status_code=500, detail={"error": f"Error interno del servidor: {str(e)}"})

def log_message(lenguaje: str, latency: int, status: str):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    log_line = f"{timestamp} | {lenguaje} | {latency} ms | {status}"
    logging.info(log_line)
    # También imprimir explícitamente por si el logger se redirige
    print(log_line)

# Para manejar errores de validación de Pydantic y devolver JSON estructurado 400
@app.exception_handler(ValidationError)
async def validation_exception_handler(request: Request, exc: ValidationError):
    return {"error": "Petición inválida, campos vacíos o estructura incorrecta.", "detalles": exc.errors()}
