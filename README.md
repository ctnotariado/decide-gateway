# decide-gateway

Un único Qwen4 en vLLM sirve el chat y evalúa preguntas de clasificación. El motor local de la fase 2 expone el contrato de [OpenAI Decisions](https://developers.openai.com/api/reference/resources/decisions/methods/create) para texto y JSON. Toda la inferencia se hace en vLLM.

## Probar la fase 2

Si el vLLM de la fase 1 ya está en marcha en el puerto 8000, puedes probarlo sin reiniciarlo. Desde la raíz del repo, con Python 3.12 o posterior y `uv`, ejecuta:

```bash
uv run scripts/demo.py --debug
uv run scripts/demo.py --debug --prewarm --temperature 1
```

La demo pregunta por intención, enfado y urgencia. Para comparar las dos estrategias de ejecución, mantén la misma temperatura y alterna solo `--prewarm`. Puedes cambiar el texto con `--input "Quiero dejar un recado"`, el modelo con `--model` y la dirección de vLLM con `--url http://127.0.0.1:8002` (sin `/v1`).

La salida estándar contiene solo la respuesta JSON. Con `--debug`, el diagnóstico va a stderr e incluye temperatura, duración total, logprobs crudos, masa de etiquetas, etiqueta generada, tokens de entrada, caché y latencia por pregunta. El tiempo total incluye la primera resolución de los tokens. Para conservar ambos resultados por separado:

```bash
uv run --quiet scripts/demo.py --debug > /tmp/decision.json 2> /tmp/decision-debug.json
```

## Validar con el SDK oficial

Arranca el adaptador local en una terminal. Escucha en localhost y **no valida claves de acceso**. Mantenlo fuera de redes públicas.

```bash
uv run uvicorn decide.api:create_app --factory --host 127.0.0.1 --port 8001
```

En otra terminal, ejecuta la misma demo a través de `AsyncOpenAI.decisions.create` con validación estricta de la respuesta:

```bash
uv run scripts/demo.py --sdk http://127.0.0.1:8001/v1
```

En una aplicación que use el SDK, configura la URL del gateway y una clave local de prueba. El SDK requiere una clave aunque el servidor local no la compruebe.

```python
from openai import OpenAI

with OpenAI(base_url="http://127.0.0.1:8001/v1", api_key="local") as client:
    result = client.decisions.create(
        model="qwen4",
        input=[
            {"role": "assistant", "content": "¿Quieres que te pase con María?"},
            {"role": "user", "content": "Sí, por favor."},
        ],
        questions=[{
            "name": "transferir",
            "type": "predicate",
            "instructions": "¿El llamante acepta la transferencia?",
        }],
    )
    print(result.answers[0])
```

El adaptador admite `POST /v1/decisions` y `GET /v1/models/{model}` para la conexión inicial de Pipecat. `gpt-6-luna` se acepta como alias local para clientes que lo usan por defecto. El campo `model` de la decisión identifica el modelo real de vLLM. No se envían peticiones a OpenAI.

| Variable del proceso del gateway | Por defecto | Uso |
| --- | --- | --- |
| `VLLM_URL` | `http://127.0.0.1:8000` | Dirección de vLLM sin `/v1` |
| `VLLM_MODEL` | `qwen4` | Nombre servido por vLLM |
| `DECIDE_TEMPERATURE` | `2.18` | Temperatura positiva de calibración |
| `DECIDE_PREWARM` | `0` | Con `1`, espera a la primera pregunta antes de lanzar las demás |

### Compatibilidad y límites

- Se aceptan texto, mensajes con roles, partes de texto y JSON y llamadas a herramientas con sus resultados. El motor trata las herramientas como evidencia y nunca las ejecuta. Las respuestas conservan el orden y el nombre de las preguntas, incluido `null` cuando se omite.
- El contrato admite de 1 a 400 preguntas, de 2 a 255 opciones únicas de texto o booleanas y de 2 a 10 niveles. Cada prompt debe caber en los 8192 tokens configurados en Compose, incluido el resumen de preguntas. Las opciones grandes requieren suficientes etiquetas de un token en el vocabulario.
- El despliegue usa `--language-model-only`. Imágenes, particiones mediante `prompt_cache_key`, TTL y puntos de caché explícitos devuelven HTTP 400. La reutilización depende de la caché automática de vLLM. El identificador opcional `safety_identifier` se valida y se excluye del prompt.
- `usage` suma los tokens reales de todas las inferencias, con un token de salida por pregunta normal. Los tokens leídos de caché ya están incluidos en la entrada. vLLM no informa de escrituras de caché y `cache_write_tokens` se devuelve a cero.
- Una negativa explícita del modelo o masa numéricamente nula produce `refusal` para esa pregunta. Si faltan logprobs, la petición falla con HTTP 502. El diagnóstico se mantiene fuera de la respuesta pública.

### Cómo se calcula una decisión

Cada petición usa un prefijo común con el resumen de las preguntas y la evidencia delimitada. El sufijo contiene la pregunta actual y sus opciones. El motor consulta `/tokenize` y guarda los IDs por instancia. Usa A–Z para elecciones pequeñas, pares de letras de un token para más de 26 opciones, A/B para sí/no y dígitos para niveles. Envía hasta cuatro inferencias simultáneas. El precalentamiento usa la primera pregunta real sin añadir llamadas de inferencia.

Siguiendo la estrategia de [Helmcode](https://helmcode.com/posts/one-backbone-three-models-qwen4), se pide un token a temperatura de inferencia cero y se leen las logprobs crudas de todos los candidatos sin restringir el vocabulario. La masa de etiquetas es `sum(exp(logprob))` antes de renormalizar. La distribución sobre los candidatos es `softmax(logprobs / T)`.

- `predicate` devuelve la probabilidad condicional de «sí».
- `choice` devuelve el valor más probable y la distribución en el orden de las opciones.
- `score` devuelve el valor esperado de los índices empezando por cero y la distribución por nivel.

Para `choice` y `score` usamos `confidence = max(probabilidades) × masa`. Esta fórmula para `score` es una decisión local. La compatibilidad con el SDK se refiere al formato. **T = 2,18 sigue pendiente de calibración con datos de Noty.** Una probabilidad condicional alta puede coincidir con una masa baja. Comprueba los diagnósticos antes de fijar umbrales.

## Arranque en la 5090

Se necesitan Docker Compose con acceso a la GPU NVIDIA, un controlador compatible con la imagen de vLLM y `uv` para la prueba. Deja libre la GPU. El [checkpoint de NVIDIA](https://huggingface.co/nvidia/Qwen4-35B-A3B-NVFP4) ocupa unos 47 GB en disco. La tabla N-gram en FP8 requiere unos 20,5 GB de RAM del host, además de la memoria de trabajo del proceso. El consumo real se medirá al arrancar.

Si aún faltan los pesos, descárgalos completos, incluidos el tokenizador y sus archivos Python. El contenedor carga código del directorio del modelo con `--trust-remote-code`. Usa un origen de confianza.

```bash
uvx hf download nvidia/Qwen4-35B-A3B-NVFP4 --local-dir /opt/models/Qwen4-35B-A3B-NVFP4
```

Por defecto se usa esa ruta en modo de solo lectura, la GPU 0 y el puerto 8000 en localhost. Para cambiarlo, copia `.env.example` a `.env` y ajusta los valores antes del arranque.

```bash
docker compose up -d
docker compose logs -f vllm
```

El primer arranque puede tardar varios minutos. Sal de los logs con Ctrl+C. Comprueba el estado con `docker compose ps` y espera a que indique `healthy`. Si el proceso termina, conserva los logs para diagnosticar el fallo. Para ver la memoria del contenedor y de la GPU:

```bash
docker stats --no-stream "$(docker compose ps -q vllm)"
nvidia-smi
docker compose logs vllm | grep -Ei 'ngram|ple embedding|weight_device|memory|KV cache|concurrency'
```

El objetivo es ver la tabla en CPU y capacidad de caché KV suficiente para 8192 tokens. El límite de cuatro secuencias no garantiza cuatro contextos completos. El modo eager y el límite de 2048 tokens por lote buscan reducir los picos de memoria.

## Prueba de bajo nivel de la fase 1

Desde la máquina que ejecuta Compose:

```bash
uv run python scripts/probe.py
```

Si cambiaste el puerto, añade por ejemplo `--url http://127.0.0.1:8002`. El script usa el alias `qwen4`. Para probar otro servidor admite `--model NOMBRE` y una URL sin `/v1`.

- Obtiene los IDs de A–D de `/tokenize` y exige un token distinto por letra.
- Envía cuatro intenciones de ejemplo a `/v1/chat/completions`. Pide las logprobs de los IDs concretos sin limitar la generación a las etiquetas. Imprime la letra generada, la más probable entre A–D y la suma de sus probabilidades crudas (`label_mass`).
- Pide un dígito como control. Espera un token fuera de A–D y menos del 50 % de masa en las cuatro letras. Es una comprobación diagnóstica, no un umbral de decisión para Noty.
- Envía un prefijo largo nuevo y lo repite dos veces. Compara los tiempos HTTP, los cambios de probabilidad y los tokens en caché. Si la caché sigue a cero o figura como `n/d`, la reutilización queda sin demostrar aunque el tiempo baje.
- Lanza chat y clasificación en paralelo y comprueba ambas respuestas. Esto prueba convivencia básica. La carga sostenida y la precisión con llamadas reales se evaluarán más adelante.

Un error de protocolo o una comprobación funcional fallida devuelve código 1. Las latencias y los aciertos de caché se inspeccionan por separado. Para parar el servicio usa `docker compose down`.

## Pruebas sin GPU

La suite usa el SDK oficial con validación estricta, la aplicación real en memoria y respuestas simuladas de vLLM. No requiere claves de OpenAI ni pesos descargados.

```bash
docker compose config --quiet
uv run --locked python -m unittest discover -s tests -v
```
