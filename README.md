# decide-gateway

Un único Qwen4 en vLLM sirve el chat y evalúa preguntas de clasificación. El motor expone el contrato de [OpenAI Decisions](https://developers.openai.com/api/reference/resources/decisions/methods/create) para texto y JSON tanto embebido directamente en vLLM (como *endpoint plugin* nativo en la misma imagen y puerto que `/v1/chat/completions`) como mediante el adaptador local independiente. Toda la inferencia se hace en vLLM.

## Imagen única (vLLM + Decisions) y publicación en GHCR

El [Dockerfile](./Dockerfile) parte de `vllm/vllm-openai:v0.36.0` e instala `decide-gateway` en su Python del sistema sin modificar ninguna dependencia de vLLM. Registra el *endpoint plugin* `decide_gateway` (`vllm.endpoint_plugins`) y mantiene el `ENTRYPOINT ["vllm", "serve"]` original, por lo que sirve en el **mismo puerto y proceso**:

- Chat nativo de vLLM (incluido streaming): `POST /v1/chat/completions`, `GET /v1/models`, `GET /health`, etc.
- OpenAI Decisions: `POST /v1/decisions` y `GET /v1/models/{model}`.

Los workflows de GitHub Actions ([ci.yml](./.github/workflows/ci.yml), [docker.yml](./.github/workflows/docker.yml) y [publish.yml](./.github/workflows/publish.yml)) siguen las convenciones de Noty (`ubuntu-ctnotariado`, `ghcr.io`):

- **Pull requests**: lint/formato con `ruff`, tests unitarios, `uv lock --check`, Trivy sobre el repo y construcción + verificación del registro del plugin en la imagen.
- **Push a `main`**: publica `ghcr.io/ctnotariado/decide-gateway:latest` y `:sha-<7chars>`.
- **Tags `v*`**: publica `ghcr.io/ctnotariado/decide-gateway:<tag>` y `:latest`.
- **Ejecución manual (`workflow_dispatch`)**: publica la rama actual (o un tag personalizado) para probar antes de mergear.

En Kubernetes (`ai-gpu-services` en la H200), basta con usar `ghcr.io/ctnotariado/decide-gateway:latest` (o el tag `sha-...` concreto) como imagen vLLM manteniendo `vllm serve` y los flags recomendados (`--enable-prefix-caching`, `--enable-prompt-tokens-details`, `--logprobs-mode raw_logprobs`, `--default-chat-template-kwargs '{"enable_thinking":false}'`).

| Variable del plugin embebido | Por defecto | Uso |
| --- | --- | --- |
| `VLLM_MODEL` | Primer `--served-model-name` | Modelo principal si se sirven varios alias |
| `DECIDE_TEMPERATURE` | `2.18` | Temperatura positiva de calibración |
| `DECIDE_PREWARM` | `0` | Con `1`, espera a la primera pregunta antes de lanzar las demás |
| `DECIDE_MAX_CONCURRENCY` | `--max-num-seqs` de vLLM | Límite de subconsultas simultáneas del motor Decisions |
| `DECIDE_MODEL_ALIASES` | `gpt-6-luna` | Alias adicionales separados por comas aceptados en `/v1/decisions` y `/v1/models/{model}` |

En local con Docker Compose, `docker compose up -d --build` construye esta misma imagen unificada y expone chat y Decisions en el puerto `8000`.

## Probar la fase 2

Si el vLLM de la fase 1 ya está en marcha en el puerto 8000, puedes probarlo sin reiniciarlo. Desde la raíz del repo, con Python 3.12 o posterior y `uv`, ejecuta:

```bash
uv run scripts/demo.py --debug
uv run scripts/demo.py --debug --prewarm
```

La demo pregunta por intención, enfado y urgencia. Para comparar las dos estrategias de ejecución, mantén la misma temperatura y alterna solo `--prewarm`. Puedes cambiar el texto con `--input "Quiero dejar un recado"`, el modelo con `--model` y la dirección de vLLM con `--url http://127.0.0.1:8002` (sin `/v1`).

La salida estándar contiene solo la respuesta JSON. Con `--debug`, el diagnóstico va a stderr e incluye temperatura, duración total, logprobs crudos, masa de etiquetas, etiqueta generada, tokens de entrada, caché y latencia por pregunta. El tiempo total incluye la primera resolución de los tokens. Para conservar ambos resultados por separado:

```bash
uv run --quiet scripts/demo.py --debug > /tmp/decision.json 2> /tmp/decision-debug.json
```

## Validar con el SDK oficial

Arranca el adaptador local en una terminal. Escucha en localhost y **no valida claves de acceso**. Mantenlo fuera de redes públicas.

```bash
uv run uvicorn decide.api:create_app --factory --host 127.0.0.1 --port 8003
```

En otra terminal, ejecuta la misma demo a través de `AsyncOpenAI.decisions.create` con validación estricta de la respuesta:

```bash
uv run scripts/demo.py --sdk http://127.0.0.1:8003/v1
```

En una aplicación que use el SDK, configura la URL del gateway y una clave local de prueba. El SDK requiere una clave aunque el servidor local no la compruebe.

```python
from openai import OpenAI

with OpenAI(base_url="http://127.0.0.1:8003/v1", api_key="local") as client:
    result = client.decisions.create(
        model="qwen4",
        input=[
            {"role": "assistant", "content": "¿Quieres que te pase con María?"},
            {"role": "user", "content": "Sí, por favor."},
        ],
        questions=[
            {
                "name": "transferir",
                "type": "predicate",
                "instructions": "¿El llamante acepta la transferencia?",
            }
        ],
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

Cada petición usa un prefijo común con el resumen de las preguntas y la evidencia delimitada por `<input>` y `</input>`. Las etiquetas son fijas para que repetir la petición produzca el mismo prompt. Los signos `<` y `>` del contenido se sustituyen por variantes de ancho completo. El sufijo contiene la pregunta actual y sus opciones. El motor consulta `/tokenize` y guarda los IDs por instancia. Usa A–Z para elecciones pequeñas, pares de letras de un token para más de 26 opciones, A/B para sí/no y dígitos para niveles. Envía hasta cuatro inferencias simultáneas. El precalentamiento usa la primera pregunta real sin añadir llamadas de inferencia.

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

El objetivo es ver la tabla en CPU y capacidad de caché KV suficiente para 8192 tokens. El límite por defecto de cuatro secuencias no garantiza cuatro contextos completos. El modo eager y el límite de 2048 tokens por lote buscan reducir los picos de memoria.

### Repetibilidad en la 5090

Compose usa `MOE_BACKEND=cutlass`. Con vLLM 0.36.0 y los mismos pesos NVFP4, este backend estabilizó las logprobs de las peticiones individuales. Con `MOE_BACKEND=auto`, vLLM eligió FlashInfer y produjo resultados distintos incluso en serie. El problema coincide con el [orden de suma de las salidas de expertos en FlashInfer](https://github.com/vllm-project/vllm/issues/54945).

Para comparar ejecuciones, deja vLLM sin otro tráfico y ejecuta desde el host de la GPU:

```bash
uv run scripts/stability.py --runs 20
```

La prueba mide `enfadado` con el mismo prompt de la demo en tres escenarios. Lo envía solo, en grupos de tres copias simultáneas y junto a intención y urgencia. Tras una ronda de calentamiento imprime una línea JSON por escenario. Compara `distinct_logprobs` y los extremos de probabilidad también entre escenarios. `round_p50_ms` mide la mediana hasta recibir todas las respuestas de la ronda.

Con `MAX_NUM_SEQS=4` el resultado puede depender del lote. En 20 rondas de la demo en la RTX 5090, la probabilidad de enfado osciló entre el 77,93 % y el 84,06 % con una mediana de 82 ms por ronda. Con una secuencia se mantuvo en el 77,93 % y la mediana subió a 128 ms. La repetibilidad de este ejemplo no garantiza la precisión con llamadas reales.

Para repetir la prueba con una secuencia, limita temporalmente vLLM como se indica abajo. Esto también hace que las clasificaciones esperen si hay un chat en curso. Cada cambio recrea el contenedor e interrumpe el servicio.

```bash
MAX_NUM_SEQS=1 docker compose up -d --wait vllm
uv run scripts/stability.py --runs 20
docker compose up -d --wait vllm
```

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

## Evaluación pública con Decision Bench v4

Para medir precisión, calibración y latencia frente a modelos públicos de decisión sobre las 949 preguntas de texto de [Decision Bench v4](https://decisionbench.ai/):

```bash
uv run scripts/benchmark.py
```

El script descarga y cachea automáticamente el corpus oficial (`test.jsonl`, verificado por SHA-256) y las predicciones de referencia en `~/.cache/decide-gateway/decision-bench-v4`. Opciones útiles:

- `--url http://127.0.0.1:8000` y `--model qwen4` para apuntar a otro despliegue (por ejemplo las H200).
- `--concurrency 1` (por defecto) para medir latencia por petición sin varianza de batching.
- `--compare-with "etiqueta=ruta.jsonl"` para comparar con ejecuciones anteriores guardadas.
- `--analyze-only ruta.jsonl` para recalcular métricas y barrido de temperatura sin repetir inferencia.
- `--no-compare` en entornos sin salida a internet.

Para medir pares contrastivos de lógica de negocio y comparar directamente frente a `Nemotron 3.5 Decision 8B NVFP4` y otros modelos de [DecideBench v2](https://github.com/choyiny/decidebench) (450 casos / 225 pares):

```bash
uv run scripts/decidebench.py
uv run scripts/decidebench.py --zero-shot
```

DecideBench v2 mantiene los dos casos de cada par en el mismo grupo de validación cruzada al estimar la temperatura. El ECE de ambos benchmarks se calcula sobre la probabilidad máxima entre las opciones. El campo `confidence` del gateway también incorpora la masa de las etiquetas y puede ser menor.

## Pruebas sin GPU

La suite usa el SDK oficial con validación estricta, la aplicación real en memoria y respuestas simuladas de vLLM. No requiere claves de OpenAI ni pesos descargados.

```bash
docker compose config --quiet
uv run --locked python -m unittest discover -s tests -v
```
