# Qwen4 con expertos BMLX distribuidos

Piloto de CPU para **ggml-org/Qwen4-35B-A3B-GGUF** Q4_K_M, revisión `3491e7cd686ae33d406931faf76db98fc6cb9c06`. Solo texto, una secuencia, sin plantilla de chat, MTP, visión ni muestreo aleatorio. Las trazas se guardan en [OpenSpec](../../openspec/changes/qwen4-bmlx-16/).

## Qué se distribuye

El grafo de llama.cpp conserva el tokenizador, PLE, Gated DeltaNet, QSA, los estados, el router, el experto compartido, la reducción y los logits. `patch.py` introduce un operador GGML opcional en el lugar de los expertos enrutados de Qwen4. El modo local usa el grafo original. El modo distribuido sustituye ese cálculo por ocho solicitudes por capa. Reutiliza los kernels CPU de GGML para los productos cuantizados y SwiGLU dentro de cada worker. BMLX se encarga de empaquetar, asignar, validar, conservar y despachar los pesos de los expertos. El adaptador experimental usa C++ en Linux x86-64.

Cada experto tiene un identificador `256 * capa + experto` y pertenece al worker de índice `id % N` asignado por orden de conexión. N es la cantidad de workers. Cada proceso atiende una conexión y calcula sus expertos en un solo hilo. El coordinador usa dos hilos de CPU en ambos casos. Se envían primero las ocho solicitudes y se reúnen las respuestas en el orden del router. Una tarea puede recibir varias solicitudes de una ronda. Se comprueba la secuencia y se aborta si no llegan las 320 respuestas de un paso.

## Un worker por hilo de cálculo

Los [resultados de Ohio](../../openspec/changes/qwen4-bmlx-16/comparacion.md) comparan las dos configuraciones con los mismos tokens.

| Configuración de compilación | vCPU por tarea | GiB por tarea | Expertos por proceso | Tareas |
|---|---:|---:|---:|---:|
| `BMLX_WORKERS=4` (predeterminada) | 1 | 8 | 2.560 | 4 |
| `BMLX_WORKERS=16` (piloto anterior) | 0,25 | 2 | 640 | 16 |

El coordinador y los workers se compilan con la misma configuración. Al conectar se comprueba la cantidad de procesos esperada y cada uno informa de sus hilos mediante `/proc/self/status` después de cargar. Una tarea de Fargate con 1 vCPU ofrece una cuota de CPU. La ubicación física de sus hilos depende del planificador.

## Compilación reproducible

Linux x86-64 con AVX2, GCC con libstdc++ estática, CMake, Make, Git, Python 3 y sha256sum. Usar un directorio desechable de compilación. El script modifica solo la copia de llama.cpp que crea en ese directorio. El commit fijado es `0f8f3d7b93ffb4db5b0ab5b159fe94b13d6593c9`.

```sh
src="$(pwd)/tools/qwen4"
work=$(mktemp -d)
cd "$work"
BMLX_WORKERS=4 bash "$src/build.sh"
```

El script genera `coord`, `worker` y `test_wire`. La prueba verifica el recorrido de filas por sockets, el límite por bloque, los bytes originales y el rechazo de registros truncados, repetidos o fuera de orden.

Descargar los tres archivos publicados mediante [Hugging Face](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/tree/3491e7cd686ae33d406931faf76db98fc6cb9c06), en un disco con espacio suficiente. Ejemplo desde el directorio de compilación con la CLI de Hugging Face instalada.

```sh
hf download ggml-org/Qwen4-35B-A3B-GGUF \
  --revision 3491e7cd686ae33d406931faf76db98fc6cb9c06 \
  --include 'Qwen4-35B-A3B-Q4_K_M-*.gguf' --local-dir .
sha256sum -c "$src/weights.sha256"
```

## Protocolo

Para el ensayo breve dejar `BMLX_LONG` sin definir. Para el ensayo de 64 pasos ejecutar `export BMLX_LONG=1` **antes de ambas rutas** en un directorio de resultados diferente. Cualquier valor definido activa el modo largo. Usar la misma revisión y los mismos archivos ordenados en ambas rutas. El coordinador escribe una referencia temporal local de nueve vectores FP32 en `reference.f32` en su directorio actual. No reutilizarla entre prompts. No se incluyen pesos ni logits completos en Git.

```sh
# Desde el directorio de compilación
mkdir -p short
cd short
unset BMLX_LONG
../coord reference ../Qwen4-35B-A3B-Q4_K_M-*.gguf >reference.txt 2>reference.err
timeout 1100 ../coord distributed ../Qwen4-35B-A3B-Q4_K_M-*.gguf >distributed.txt 2>distributed.err
```

Una vez que aparezca `LISTEN` en el archivo distribuido, iniciar **4 procesos** (16 para el piloto anterior) con el mismo binario en la red privada. Cada uno recibe únicamente la dirección IPv4 del coordinador. Establecer un límite de tiempo externo al proceso. Un ejemplo para cada tarea es `timeout 1080 ./worker "$COORDINATOR_IP"`. Usar la memoria por tarea de la tabla. Los procesos terminan al recibir el fin de sesión o al cerrarse la conexión. El coordinador concede 240 s para reunir todos los procesos. Los workers reintentan la conexión durante 90 s.

```sh
python3 "$src/validate.py" reference.txt distributed.txt >summary.json
```

Para el segundo ensayo sustituir `short` por `long` y `unset BMLX_LONG` por `export BMLX_LONG=1`. La verificación de logits cubre el calentamiento de nueve posiciones. Se miden tres repeticiones después del calentamiento. El validador contrasta el prefijo de cada repetición, exige igualdad de la secuencia completa entre repeticiones y comprueba los 64 pasos por conteo de tokens y respuestas remotas. También admite la traza histórica de una repetición con 16 workers. Las posiciones posteriores a la novena no tienen comparación de logits independiente.

## Despliegue inicial con 16 workers

Ohio, una zona de disponibilidad. El coordinador m7i-flex.large tenía un disco gp3 de 60 GiB con lectura configurada hasta 500 MiB/s, un plazo de apagado de 85 minutos y eliminación del volumen al terminar. Las 16 tareas Fargate Linux x86-64 tenían 0,25 vCPU y 2 GiB por tarea. El transporte del modelo usa únicamente TCP privado en 19482. La corrida descargó el ejecutable de cada tarea desde un directorio temporal aislado del coordinador en el puerto privado 19483 y verificó SHA-256 antes de iniciarlo. Otra opción es incluir el mismo ejecutable directamente en la imagen de los workers. Los scripts de este directorio no aprovisionan recursos.

El protocolo experimental usa little-endian nativo, TCP sin autenticación y sin TLS, por lo que se limita a un grupo aislado de nodos de confianza sin puertos públicos de entrada. No hay persistencia de sesiones, reintentos de inferencia, recuperación de fallos ni validación contra datos hostiles. El checksum de los tres GGUF se verifica antes de procesarlos.

## Formato de los registros

BMLX v2 del piloto emplea una cabecera de ocho u32 de 32 bytes en total. El bloque completo se limita a 24.576 bytes. Los campos son magic BMLX, versión, operación, identificador de experto, tipo GGML, primera fila, cantidad de filas y bytes del cuerpo. Las altas de pesos contienen filas completas en el tipo cuantizado original. En las peticiones de inferencia se usa el campo de fila como secuencia y el cuerpo lleva 2.048 valores FP32. La respuesta conserva la cabecera y sustituye el cuerpo por la salida del experto. Los registros v1 MXFP4 usan otra estructura y siguen su ruta original.

Los tiempos incluyen la espera de los expertos dentro del grafo. La lectura inicial del archivo, el reparto de pesos y la creación de contexto se informan aparte o quedan fuera del reloj de generación. El primer token resulta del prompt. El contador de decode incluye únicamente los pasos adicionales que producen el resto de los tokens.

## Generación larga y concurrente

El modo `suite` ejecuta varios casos con un único coordinador y los mismos pesos residentes. Se inicia como el modo distribuido con cuatro workers. Tiene que ejecutarse en un directorio nuevo con permisos de escritura. No necesita `reference.f32`. El modo `reference` y la comprobación independiente del modo `distributed` siguen disponibles. Usar los binarios del mismo commit en todos los nodos.

```sh
export BMLX_CASES='0 1 8 1 0 2;0 1 64 1 0 2;0 1 64 1 1 2;0 1 64 8 1 2;0 1 32 8 1 1;2 1 16 8 1 2;3 1 16 8 1 2;4 1 16 8 1 2;1 1 256 8 1 2;1 2 256 8 1 2;1 4 128 8 1 2'
export BMLX_SAMPLE=1
timeout 1750 ../coord suite ../Qwen4-35B-A3B-Q4_K_M-*.gguf >suite.txt 2>suite.err
# En cada tarea, durante la espera LISTEN, iniciar el worker con el límite de tiempo adecuado.
# timeout 1800 ./worker "$COORDINATOR_IP"
python3 "$src/suite_report.py" suite.txt >summary.json
python3 "$src/fragment_probe.py" frames.bin >fragments.json
```

Cada caso usa seis enteros separados por espacios. Se permiten hasta 32 casos separados por punto y coma.

| Posición | Campo | Valores |
|---|---|---|
| 1 | Primer prompt | 0 para números primos, 1 a 4 para los textos en `suite.hpp` |
| 2 | Secuencias simultáneas | 1 a 4, se toman prompts consecutivos sin superar el índice 4 |
| 3 | Máximo de pasos de decode por secuencia | 1 a 2.048, además del primer token obtenido con el prompt |
| 4 | Tamaño del bloque de prefill | 1 a 32 tokens |
| 5 | Reutilizar activaciones | 0 o 1 |
| 6 | Hilos del coordinador | 1 a 16, independiente del hilo único de cada worker |

Cada caso inicia un contexto nuevo con IDs de secuencia, posiciones e historial propios. Se procesan los prompts uno tras otro en bloques. Al comenzar el decode se incorpora un token de cada secuencia activa al mismo lote. La ruta de expertos recorre las filas de este lote en orden y distribuye ocho consultas por fila y capa. El siguiente paso excluye secuencias que hayan emitido un token de fin. La prueba no admite llegadas durante el decode. Los archivos `text-CASO-PROMPT.txt` contienen los bytes de la continuación, que pueden acabar en un carácter incompleto si se alcanza el límite.

El informe distingue tasa conjunta y aporte de cada secuencia durante el intervalo común. La mediana y el percentil 95 se calculan sobre pasos de lote. El tiempo del prompt cubre toda la fase de prefill del grupo. El contador de CPU suma tiempo de usuario y sistema del coordinador en decode. El RSS es el máximo del proceso hasta ese punto. Las comparaciones por ID emplean las ejecuciones individuales anteriores del mismo prompt y exponen la longitud del prefijo común, incluso cuando se produce una divergencia. El primer caso sirve de calentamiento.

### Activaciones y fragmentos

En cada ronda de ocho expertos, el coordinador envía la activación FP32 completa una vez por worker consultado si se habilita la reutilización. Para los demás expertos del mismo worker usa `Reuse`, una cabecera con el ID de la primera consulta y sin datos. La respuesta siempre contiene la proyección completa. La referencia local al worker caduca al recibir la siguiente activación y se comprueba capa, orden y ventana de ocho solicitudes. El ahorro de tráfico en decode equivale al contador `avoided` multiplicado por 8.192 bytes. La intervención se limita a la comunicación y conserva los kernels originales.

Con `BMLX_SAMPLE` definido se guardan en `frames.bin` los primeros fragmentos de las tres proyecciones de los expertos 0 y 127 por capa. Contienen pesos del modelo. Eliminar el archivo temporal al terminar y publicar solo el resumen. Sin esa variable no se escribe la muestra. La prueba de compresión se ejecuta fuera de la medición de inferencia.
