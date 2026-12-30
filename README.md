# decide-gateway

Fase 1. Comprobar si una RTX 5090 puede servir chat y clasificación de un token con la misma instancia de Qwen4. El script consulta directamente la API HTTP de vLLM. Aún no hay un servidor de decisiones ni calibración.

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

## Prueba funcional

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

```bash
docker compose config --quiet
uv run --locked python -m unittest discover -s tests -v
```
