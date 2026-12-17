# Qwen4 con expertos BMLX distribuidos

Para ejecutar el modelo de texto completo en un ThinkPad Windows x64, consulta la [versión autónoma de BMLX](../thinkpad/completo/LEEME.md). El ejecutable local lee directamente los fragmentos del SSD e incluye el tokenizador, el grafo y los kernels AVX2. El resto de este documento describe el piloto distribuido.

Piloto de CPU para **ggml-org/Qwen4-35B-A3B-GGUF** Q4_K_M, revisión `3491e7cd686ae33d406931faf76db98fc6cb9c06`. Solo texto, hasta cuatro secuencias en el piloto original, sin plantilla de chat, MTP, visión ni muestreo aleatorio. Las trazas se guardan en [OpenSpec](../../openspec/changes/qwen4-bmlx-16/).

Ver [generación de 32.000 tokens por solicitud](LONG.md) para comparar concurrencia y workers por presupuesto de CPU.

Ver [fusión SIMD de expertos entre activaciones](FUSION.md) para la evaluación conjunta de 2, 4 u 8 entradas.

Ver [macropesos residentes por bloques de L1 y productos SIMD](L1.md) para comparar la ejecución en un nodo.

Para investigar divergencias entre lotes usar [reproducción con historial forzado](REPLAY.md).

Ver [generación del DAG en Rust y despliegue completo desde S3](DAG.md) para distribuir el grafo entre dos procesos.

Ver [compilación integral y ejecución sin GGUF](FULL.md) para el modo con planificador separado. Las instrucciones con `coord` describen el control histórico.

## Qué se distribuye

El grafo de llama.cpp conserva el tokenizador, PLE, Gated DeltaNet, QSA, los estados, el router, el experto compartido, la reducción y los logits. `patch.py` introduce un operador GGML opcional en el lugar de los expertos enrutados de Qwen4. El modo `reference` usa el grafo original. El modo distribuido encarga ocho evaluaciones por fila y capa a los workers. Reutiliza los kernels CPU de GGML para los productos cuantizados y SwiGLU dentro de cada worker. BMLX se encarga de empaquetar, asignar, validar, conservar y despachar los pesos de los expertos. El adaptador experimental usa C++ en Linux x86-64.

Cada experto tiene un identificador `256 * capa + experto` y pertenece al worker de índice `id % N` asignado por orden de conexión. N es la cantidad de workers. Cada proceso atiende una conexión y calcula sus expertos en un solo hilo. Los ensayos por TCP usan dos hilos de CPU en el coordinador. El modo individual lanza ocho solicitudes y el agrupado reúne las posiciones por worker. Ambos restituyen el orden del router. Una tarea puede recibir varias solicitudes de una ronda. Se comprueba la secuencia y se aborta si no llegan las 320 respuestas de un paso.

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

El script genera `bmlx-compile`, `bmlx-core-compile`, `bmlx-graph`, `coord` y `worker`. Ejecuta `test_core` para validar el índice nativo y `test_wire` para el transporte. Esta última prueba verifica el recorrido de filas por sockets, el límite por bloque, los bytes originales y el rechazo de registros truncados, repetidos o fuera de orden.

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

BMLX v2 del piloto emplea una cabecera de ocho u32 de 32 bytes en total. Cada bloque de activación o control admite hasta 24.576 bytes. Las proyecciones de pesos admiten hasta 1 MiB, incluida la cabecera. Los campos son magic BMLX, versión, operación, identificador de experto, tipo GGML, primera fila, cantidad de filas y bytes del cuerpo. Las altas de pesos contienen filas completas en el tipo cuantizado original. En las peticiones de inferencia se usa el campo de fila como secuencia y el cuerpo lleva 2.048 valores FP32. La respuesta conserva la cabecera y sustituye el cuerpo por la salida del experto. Los registros v1 MXFP4 usan otra estructura y siguen su ruta original.

Los tiempos incluyen la espera de los expertos dentro del grafo. La lectura inicial del archivo, el reparto de pesos y la creación de contexto se informan aparte o quedan fuera del reloj de generación. El primer token resulta del prompt. El contador de decode incluye únicamente los pasos adicionales que producen el resto de los tokens.

## Fragmentos y ejecución en una máquina

En TCP, `BMLX_WEIGHT_KIB=24|256|1024` fija el máximo por registro de pesos. El valor predeterminado es 1024. Usar la misma revisión en ambos extremos. Para comunicarse con un receptor antiguo, elegir 24. La captura `BMLX_SAMPLE` fuerza 24 para mantener el formato de las muestras. El archivo experimental EML sigue separado del transporte. Cada proyección Q4_K de 576 KiB cabe en un registro de 1 MiB. El coordinador reserva la cabecera junto al bloque leído para evitar una segunda copia si la proyección cabe, está separada y no se capturan muestras. Las matrices más grandes se dividen por filas. `TRANSFER` distingue bytes de pesos y cantidad de registros. El programa ya agrupaba registros antes de escribir al socket.

### Bloques de pesos de 256 MiB

La opción experimental `BMLX_BUNDLE_MIB=256` agrupa registros por destino durante la carga TCP. Requiere ambos binarios de la misma revisión, el límite de registro de 1 MiB y capturas desactivadas. Los canales de activaciones, la ejecución compartida y el archivo EML conservan sus tamaños.

```sh
unset BMLX_SAMPLE BMLX_MACROS BMLX_LOCAL
export BMLX_CASES='1 2 8 8 1 2 1;1 2 64 8 1 2 1;1 2 64 8 1 2 1;1 2 64 8 1 2 1'
BMLX_FIXED=1 BMLX_WEIGHT_KIB=1024 BMLX_BUNDLE_MIB=256 \
  ../coord suite ../Qwen4-35B-A3B-Q4_K_M-*.gguf >bulk.txt 2>bulk.err
python3 "$src/suite_report.py" bulk.txt
```

Iniciar los workers TCP cuando aparezca LISTEN. Para los demás ejemplos dejar `BMLX_BUNDLE_MIB` sin definir. La cabecera exterior de 32 bytes declara destino, tamaño del cuerpo y número de registros interiores. Cada registro interior conserva su propia cabecera, tipo y cobertura. El worker lee directamente en la matriz final. El coordinador reserva un búfer temporal de hasta 256 MiB por destino, hasta 1 GiB con cuatro workers y 4 GiB con dieciséis, y lo libera al terminar el reparto. `BUNDLES` mide los bloques exteriores y `TRANSFER` contabiliza los registros interiores. Una escritura de aplicación puede requerir muchas operaciones del sistema y paquetes TCP.

### Plan y ejecución local

En el envío agrupado, `Plan` organiza las posiciones por dueño y despacha primero el grupo con más evaluaciones. Conserva el orden de las posiciones de cada dueño. Las respuestas se leen por conexión y se escriben en las posiciones originales. Se mantiene la barrera entre capas.

Para ejecutar el operador BMLX en un único proceso usar `BMLX_LOCAL=1` en `suite`. El banco compartido contiene los 10.240 expertos en memoria y requiere unos 16,875 GiB además del grafo, estados y páginas activas del GGUF. Se recomienda reproducir con 30 GiB de RAM. Cada hilo de GGML procesa sus posiciones de forma intercalada, con los mismos kernels que en TCP. La posición 6 de cada caso determina el número de hilos, hasta `BMLX_WORKERS`. Las opciones 5 y 7 se conservan en la traza para comparar configuraciones y solo afectan al transporte TCP. Desactivar la captura de muestras y usar un directorio de salida nuevo.

```sh
unset BMLX_SAMPLE BMLX_MACROS BMLX_BUNDLE_MIB
BMLX_LOCAL=1 BMLX_FIXED=1 \
BMLX_CASES='1 2 8 8 1 4 1;1 2 64 8 1 4 1;1 2 64 8 1 4 1;1 2 64 8 1 4 1' \
  ../coord suite ../Qwen4-35B-A3B-Q4_K_M-*.gguf >shared.txt 2>shared.err
python3 "$src/suite_report.py" shared.txt >shared.json
```

En memoria compartida `calls` cuenta evaluaciones por hilo, `requests` es cero y `moe_fraction` es nulo. El contador de tiempo de espera de la red queda en cero. El tiempo de cálculo de los expertos está incluido en el total.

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

Cada caso usa seis enteros obligatorios y uno opcional separados por espacios. Se permiten hasta 32 casos separados por punto y coma.

| Posición | Campo | Valores |
|---|---|---|
| 1 | Primer prompt | 0 para números primos, 1 a 4 para los textos en `suite.hpp` |
| 2 | Secuencias simultáneas | 1 a 4, se toman prompts consecutivos sin superar el índice 4 |
| 3 | Máximo de pasos de decode por secuencia | 1 a 2.048, además del primer token obtenido con el prompt |
| 4 | Tamaño del bloque de prefill | 1 a 32 tokens |
| 5 | Reutilizar activaciones | 0 o 1 |
| 6 | Hilos del coordinador | 1 a 16, independiente del hilo único de cada worker |
| 7 | Agrupar las solicitudes por worker | 0 por defecto, 1 habilita grupos y requiere la posición 5 en 1 |

Cada caso inicia un contexto nuevo con IDs de secuencia, posiciones e historial propios. Se procesan los prompts uno tras otro en bloques. Al comenzar el decode se incorpora un token de cada secuencia activa al mismo lote. La ruta de expertos evalúa ocho expertos por fila y capa, en rondas de una o dos filas según la opción 7. El siguiente paso excluye secuencias que hayan emitido un token de fin. La prueba no admite llegadas durante el decode. Los archivos `text-CASO-PROMPT.txt` contienen los bytes de la continuación, que pueden acabar en un carácter incompleto si se alcanza el límite.

El informe distingue tasa conjunta y aporte de cada secuencia durante el intervalo común. La mediana y el percentil 95 se calculan sobre pasos de lote. El tiempo del prompt cubre toda la fase de prefill del grupo. El contador de CPU suma tiempo de usuario y sistema del coordinador en decode. El RSS es el máximo del proceso hasta ese punto. Las comparaciones por ID emplean las ejecuciones individuales anteriores del mismo prompt y exponen la longitud del prefijo común, incluso cuando se produce una divergencia. El primer caso sirve de calentamiento.

### Activaciones y fragmentos

En el protocolo individual, en cada ronda de ocho expertos, el coordinador envía la activación FP32 completa una vez por worker consultado si se habilita la reutilización. Para los demás expertos del mismo worker usa `Reuse`, una cabecera con el ID de la primera consulta y sin datos. La respuesta siempre contiene la proyección completa. La referencia local al worker caduca al recibir la siguiente activación y se comprueba capa, orden y ventana de ocho solicitudes. El ahorro de tráfico en decode equivale al contador `avoided` multiplicado por 8.192 bytes. La intervención se limita a la comunicación y conserva los kernels originales.

Con `BMLX_SAMPLE` definido se guardan en `frames.bin` los primeros fragmentos de las tres proyecciones de los expertos 0 y 127 por capa. Contienen pesos del modelo. Eliminar el archivo temporal al terminar y publicar solo el resumen. Sin esa variable no se escribe la muestra. La prueba de compresión se ejecuta fuera de la medición de inferencia.

### Envío conjunto y longitudes fijas

`Group` permite que cada worker reciba dos filas en una sola solicitud. La cabecera identifica la capa y la primera secuencia de transporte. El cuerpo contiene pares de posición y experto, seguidos de las activaciones FP32 de las filas que tienen trabajo en ese worker. Una posición es ocho veces el número de fila más la posición del experto en el router. El receptor termina de leer el grupo completo antes de devolver una proyección por posición. El coordinador valida cada respuesta y restaura el orden del router. Se conservan los kernels monohilo. El límite superior de la solicitud es de 16.544 bytes, incluidos los 32 de cabecera. Para lotes de mayor tamaño se repiten rondas de dos filas. No se comparten activaciones entre filas.

El siguiente ensayo fija el número de pasos, con dos textos independientes. El caso 0 calienta, los casos 1 y 2 comparan el transporte individual con el conjunto y los casos 3 y 4 miden generaciones largas desde contextos nuevos. Cada worker se inicia en paralelo con un límite externo de 2.940 segundos. Siempre recompilar coordinador y workers desde la misma revisión.

```sh
export BMLX_CASES='1 2 8 8 1 2 1;1 2 64 8 1 2 0;1 2 64 8 1 2 1;1 2 1024 8 1 2 1;1 2 2048 8 1 2 1'
unset BMLX_SAMPLE
export BMLX_MACROS=1 BMLX_FIXED=1
timeout 2870 ../coord suite ../Qwen4-35B-A3B-Q4_K_M-*.gguf >suite.txt 2>suite.err
python3 "$src/suite_report.py" suite.txt >summary.json
python3 "$src/macro_residual.py" macros.bin >macro-report.json
python3 "$src/macro_archive.py" verify macros.bin >archive.json
```

`BMLX_FIXED` definido modifica la selección greedy solo si el token de mayor logit finaliza la secuencia. En ese caso se elige el mejor token que no sea de fin y se incrementa `masked` en esa secuencia. Para observar la duración natural de un texto se debe desactivar con `unset BMLX_FIXED`. El informe contabiliza los pasos posteriores al primer token, separa el prefill y valida ventanas de 256 rondas. `requests` cuenta mensajes BMLX de ida durante decode. Las respuestas son individuales, una por experto. Los bytes excluyen transporte TCP/IP.

### Generador EML con residuos

`BMLX_MACROS` escribe 12 matrices cuantizadas completas del experto cero en las capas 0, 13, 26 y 39. Se incluyen las proyecciones gate, up y down. Las muestras y archivos de pesos se mantienen fuera de Git y se eliminan al terminar. La prueba trabaja sobre las matrices Q4_K en CPU y mide el tamaño con los mismos cortes de fila del transporte.

En un grupo de 32 valores Q4_K, el peso representado es `d × scale × q − dmin × minimum`. El programa One/Magma predice el código de peso más próximo a cero a partir de los parámetros compartidos de cuantización. El residuo de cada código es `(q − predicción) mod 16`. Al sumar la predicción y el residuo módulo 16 se recuperan los cuatro bits. Se conservan los 16 bytes de metadatos de cada bloque de 256 pesos. Si no hay escala válida por ser cero, se usa el predictor cero. El archivo solo guarda un programa común de 108 bytes. El decodificador reconoce únicamente este programa, de uso experimental en el mismo entorno de coma flotante. No se ha probado la portabilidad de los redondeos entre bibliotecas matemáticas.

El control aritmético evalúa la misma razón con división ordinaria. Los otros controles usan rANS sobre todos los bytes o solo sobre los códigos, con los metadatos aparte. Si la codificación resultara mayor, se conserva la trama bruta. El archivo experimental usa los bits superiores del tipo de la cabecera para señalar el códec. Antes de entregar pesos a la ruta actual hay que decodificar el archivo. El ensayo de inferencia usa las matrices originales.

```sh
python3 "$src/macro_archive.py" pack macros.bin macros.eml
python3 "$src/macro_archive.py" unpack macros.eml restored.bin
cmp macros.bin restored.bin
```

### Comprobación de logits en una sola máquina

En Linux con GNU ld, compilar con `BMLX_WORKERS=4 BMLX_BUILD_PROBE=1`. El binario opcional `probe` envuelve las lecturas de logits del coordinador. Guarda cada vector FP32 completo del vocabulario en orden de lectura cuando se especifica `BMLX_LOGIT_DUMP`. La escritura es síncrona y se reserva para diagnóstico. Los archivos se sobrescriben al iniciar la captura. Usar un directorio temporal nuevo y dejar al menos 320 MiB libres para estos dos volcados, además del modelo.

```bash
set -euo pipefail
unset BMLX_MACROS BMLX_SAMPLE
export BMLX_FIXED=1 BMLX_WEIGHT_KIB=1024
export BMLX_CASES='1 2 8 8 1 2 1;1 2 8 8 1 4 1;1 2 64 8 1 2 1'
workers=()
for i in 1 2 3 4; do
    timeout 480 ../worker 127.0.0.1 &
    workers+=("$!")
done
BMLX_LOCAL=0 BMLX_LOGIT_DUMP=tcp.f32 timeout 420 ../probe suite ../Qwen4-35B-A3B-Q4_K_M-*.gguf >loopback.txt
for pid in "${workers[@]}"; do wait "$pid"; done
BMLX_LOCAL=1 BMLX_LOGIT_DUMP=shared.f32 timeout 420 ../probe suite ../Qwen4-35B-A3B-Q4_K_M-*.gguf >resident.txt
python3 "$src/suite_report.py" loopback.txt
python3 "$src/suite_report.py" resident.txt
test "$(stat -c %s tcp.f32)" -eq $((166*248320*4))
sha256sum tcp.f32 shared.f32
cmp tcp.f32 shared.f32
```

Cada ejecución procesa dos textos. Los casos de ocho pasos con dos y cuatro hilos producen 18 vectores cada uno, y el de 64 pasos con dos hilos produce 130. Se incluye la primera predicción de cada texto. Si las secuencias divergen, comparar los logits hasta la primera divergencia, porque tras ella las historias pueden ser distintas.

## Compilación de expertos y carga desde S3

Esta ruta separa la preparación de los 10.240 expertos del arranque de los procesos de inferencia. El compilador produce bloques de datos BMLX v2 listos para los kernels cuantizados. El operador de cálculo se compila en el binario del worker. El coordinador aún necesita los GGUF de la misma revisión para las partes restantes del grafo. No se genera un ELF por objeto.

### 1. Crear el banco sin conexión

Compilar como se indica al comienzo de la guía. Desde el directorio de los ejecutables, con los tres archivos descargados, ejecutar lo siguiente. Reservar otros 17 GiB para los objetos y el manifiesto. La carpeta de salida debe ser nueva.

```sh
export BMLX_WORKERS=4
bash "$src/compile_bank.sh" . bank-v1
```

El envoltorio verifica las tres sumas de `weights.sha256`, llama a `bmlx-compile` y ejecuta `s3_artifacts.py seal`. El compilador independiente enlaza GGML y usa las mismas reglas de filas y reparto que el modo TCP. La etapa de sellado calcula los hashes, comprueba los encabezados exteriores y escribe el manifiesto local. Si falta memoria para almacenar todos los pesos, el productor solo mantiene un bloque parcial por destino. El piloto usa cuatro destinos. Cambiar el número de workers exige volver a compilar el banco.

### 2. Publicar una vez

El publicador y el cargador usan Python 3.9 o posterior con boto3 (versión ensayada 1.37.38). Usar un bucket privado en la región de las tareas. El publicador usa `s3:PutObject` en el prefijo `q4/`. Los procesos de inferencia solo precisan `s3:GetObject` para los objetos de la revisión. Se usan las credenciales del rol de la tarea. No incluir claves en las imágenes ni en los manifiestos.

```sh
python3 "$src/s3_artifacts.py" publish bank-v1 --workers 4 --region us-east-2 --bucket "$BUCKET"
sha256sum bank-v1/manifest.json
```

Cada conjunto usa el prefijo `q4/<sha256 del manifiesto>/`. El publicador envía un checksum con cada PUT y publica el manifiesto al final. Una nueva publicación de los mismos datos produce el mismo identificador. El hash esperado se entrega al coordinador por configuración de confianza. El manifiesto no requiere listar el bucket.

### 3. Ejecutar sin volver a compilar

En el coordinador configurar el hash de 64 caracteres obtenido en el paso anterior. El modo se activa de forma explícita y excluye la captura de muestras, el banco compartido y la agrupación TCP de pesos.

```sh
unset BMLX_LOCAL BMLX_BUNDLE_MIB BMLX_SAMPLE BMLX_MACROS BMLX_WEIGHT_KIB
export BMLX_S3_MANIFEST_SHA256="$MANIFEST_SHA256"
export BMLX_FIXED=1
export BMLX_CASES='1 2 8 8 1 2 1;1 2 64 8 1 2 1;1 2 64 8 1 2 1;1 2 64 8 1 2 1'
timeout 870 ./coord suite Qwen4-35B-A3B-Q4_K_M-*.gguf >suite.txt 2>suite.err
python3 "$src/suite_report.py" suite.txt >summary.json
```

Una vez que aparezca LISTEN, lanzar en cada tarea el comando siguiente. El paquete del worker incluye el ejecutable, `s3_artifacts.py`, `weights.sha256` junto al script y sus dependencias de Python. No contiene bloques ni GGUF.

```sh
timeout 1000 python3 "$src/s3_artifacts.py" run ./worker "$COORDINATOR_IP" --bucket "$BUCKET" --region us-east-2
```

Tras el último JOIN, el coordinador entrega a cada proceso el hash. El cargador de cada tarea obtiene el manifiesto y pide únicamente los objetos de su índice, en orden. Los cuatro cargadores operan en paralelo. Cada uno calcula SHA-256 mientras transmite los bytes en tramos de 2 MiB al proceso C++ mediante un socket local. El worker comprueba las matrices, su destino y la cobertura de las filas. La confirmación requiere todos los hashes correctos y el banco completo. Si una comprobación falla, la tarea termina y se debe relanzar el grupo. No se descargan objetos completos a disco ni se usa una ruta de respaldo por TCP.

El proceso Python espera durante el decode. Hay un único hilo de cálculo de expertos por tarea. La conexión de coordinación permanece en la red privada del ensayo. Las solicitudes de inferencia y sus respuestas siguen usando TCP. El registro FETCH informa del tiempo local hasta tener el banco completo. El campo get_s suma las llamadas de apertura y lectura del SDK, incluido el manifiesto. Se solapa con el trabajo del receptor y está incluido en el tiempo local. RESIDENT mide la barrera de los cuatro workers desde la señal de inicio, sin compilación, publicación, aprovisionamiento ni prefill.
