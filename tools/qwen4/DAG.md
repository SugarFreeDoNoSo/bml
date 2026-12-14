# Grafo de Qwen4 generado en Rust y distribuido desde S3

La ruta experimental de texto soporta la revisión Q4_K_M del [piloto](README.md), sus 40 capas, el operador de expertos agrupado y el protocolo de lotes cerrados. Los puntos de corte se dan entre capas completas. Esta versión se probó con un corte en 20.

## Generación

Desde el directorio de compilación, con `src` apuntando a `tools/qwen4`, GCC con libstdc++ estática, CMake, Python 3 con boto3 y Rust 1.98.1, ejecutar lo siguiente.

```bash
set -eu
export BMLX_WORKERS=4
bash "$src/build.sh"
bash "$src/build_dag.sh"
bash "$src/compile_full.sh" "$GGUF_DIRECTORY" deployment
./bmlx-dag deployment/core.bmlx 20 >graph.dag
python3 "$src/s3_artifacts.py" publish deployment/experts --workers 4 --bucket "$BUCKET"
python3 "$src/s3_graph.py" deployment graph.dag --bucket "$BUCKET"
```

La última instrucción imprime el identificador SHA-256 de la publicación. Guardar ese identificador y `deployment/plan.json` por un canal de confianza. Los objetos de grafo usan `q4/graph/<hash_imagen>/<índice>.bmlx`. El manifiesto `q4/graph/<hash_publicación>.json` contiene el DAG, la identidad del banco de expertos y los hashes de los fragmentos. Se escribe al terminar y se verifica antes de restaurar. La compilación sigue utilizando una imagen intermedia. El worker puede arrancar en otro directorio sin esa imagen ni los GGUF.

## Operaciones del DAG

`dag.rs` lee la cabecera y el índice binario BMLX. Detecta el tipo de atención a partir de los tensores de cada capa. Emite un programa ordenado por dependencias. Cada línea de operación define un registro nuevo. Sus columnas son el operador, la capa y tres registros de entrada, donde 0 indica ausencia. Los registros de mezcla contienen el tensor y su compuerta de inyección.

| Código | Trabajo |
|---|---|
| E | Entrada y residual inicial |
| P | Incorporación de los embeddings PLE |
| M, F | Mezcla previa a atención y a la red de expertos |
| L, Q | Atención recurrente Gated DeltaNet o QSA |
| X | Router, expertos remotos y experto compartido |
| R, T | Combinar salida del bloque, residual y compuerta |
| H | Mezcla final y proyección al vocabulario |

El programa decide las operaciones por capa, las dependencias residuales y el corte. `dag_patch.py` sustituye el bucle de capas de Qwen4Exp en una copia desechable. `dag_lower.inc` traduce cada operación del plan a los subgrafos del backend fijado. Se conservan el tokenizador, la gestión de estado, los constructores de subgrafos y los kernels GGML. La topología a nivel de capa se genera fuera de la ejecución. El backend aún especializa las operaciones de bajo nivel según el lote y el contexto.

La última sección del programa asocia una máscara a cada fragmento de 256 MiB como máximo. 1 indica la primera partición, 2 la segunda y 3 ambas. El índice, los pesos comunes y los fragmentos que cruzan una frontera pueden descargarse dos veces. Cada proceso recibe únicamente los fragmentos de su máscara y verifica su longitud y SHA-256. Mantiene un archivo disperso temporal para conservar los desplazamientos de mmap. Los huecos representan datos ajenos a su partición. Se necesita almacenamiento temporal local.

## Inferencia

En un directorio nuevo con los ejecutables, `plan.json` y el identificador de confianza en `RELEASE`, elegir una de las combinaciones siguientes.

| Modalidad | MODE | BIN |
|---|---|---|
| Control con constructor original | single | ./bmlx-graph |
| DAG Rust con una partición | single | ./bmlx-stage |
| DAG Rust con dos particiones | pair | ./bmlx-stage |

```bash
export BMLX_FIXED=1
export BMLX_CASES='1 2 8 8 1 2 1;1 2 64 8 1 2 1;1 2 64 8 1 2 1;1 2 64 8 1 2 1'
timeout 880 python3 "$src/planner.py" plan.json python3 "$src/stages.py" \
    "$BUCKET" "$RELEASE" "$MODE" "$BIN" >run.txt 2>run.err
```

Tras LISTEN, iniciar los cuatro [workers de expertos](FULL.md#arranque) con el mismo banco. Mantener los sockets de expertos en una red de confianza. Los permisos para inferencia se limitan a lectura de los prefijos necesarios. Usar un directorio por corrida. Para comparar trazas completas, ejecutar `python3 "$src/compare_full.py" control.txt run.txt`. Conservar también `second.log` en modo pair.

En el modo de dos etapas, ambos procesos reproducen las posiciones de los prompts y conservan su propio contexto. La primera etapa envía el residual por un socket Unix. La segunda calcula los logits localmente y selecciona el máximo en el orden lógico de salida. En caso de empate gana el ID menor. Con `BMLX_FIXED` se excluyen los tokens de fin de generación (EOG). En generación natural, ambas etapas reciben el mismo ID de fin y retiran la solicitud del lote.

El protocolo 2 devuelve un único ID de 32 bits al terminar cada prompt y uno por solicitud activa en cada paso de generación. Las posiciones intermedias del prompt no devuelven IDs. La primera etapa termina en un operador de transporte sin salida de logits. La etapa final conserva la proyección al vocabulario y su coste local. El programa Rust y los fragmentos de S3 no cambian. Hay que actualizar ambos procesos juntos.

El mismo canal lleva por separado un acuse por ejecución del grafo con el turno, la secuencia y los contadores de RPC. Solo quien posee el turno despacha a los sockets de expertos. El planificador cierra sus copias. En modo fijo, al terminar cada caso se sincronizan los recuentos de EOG omitidos por solicitud fuera del intervalo cronometrado. El fallo de un proceso invalida la corrida completa.

La línea `PEER` separa los bytes de tensores de ida (`residual`), los de retorno (`logits=0`, `ids`, `id_bytes`) y el control de retorno (`ack_stats_bytes`, sin el saludo inicial). Para las longitudes del [ensayo histórico](../../openspec/changes/qwen4-bmlx-16/dag/parked.txt), incluidos los primeros tokens y el calentamiento, el cálculo es 408 IDs × 4 = 1.632 bytes, más 232 acuses × 64 y 32 bytes de diagnóstico. La versión anterior envió 619.806.720 bytes de logits. El cálculo de bytes para el protocolo 2 no mide el rendimiento de inferencia.

La transferencia directa requiere que ambos procesos del grafo residan en el mismo host. Las etapas se ejecutan en secuencia para un lote. No se superponen lotes ni se reparte la atención de una misma capa entre nodos. En modo pair la CPU y el RSS de MEASURE pertenecen a cada proceso por separado. El tiempo de decode del primero incluye la espera por el segundo.

## Espera entre etapas

El proceso que se queda esperando el acuse o el residual no tiene trabajo de cálculo para ese lote. En la versión inicial, los hilos auxiliares podían permanecer en la barrera de espera activa de GGML mientras el hilo principal estaba bloqueado en el socket. Con dos procesos en dos vCPU, esto puede competir por CPU con el proceso que produce el resultado.

La versión predeterminada pone a los auxiliares del operador de intercambio a dormir en una variable de condición. El último participante de la barrera despierta a los demás. No se cambia la sincronización de los kernels de cálculo ni el protocolo de expertos. Para reproducir la espera activa, definir `BMLX_ACTIVE_WAIT=1` en modo pair. Quitar la variable por completo para la espera bloqueante. `test-peer` ejecuta 300 transferencias entre dos procesos con grafos GGML de CPU y valores sintéticos. Verifica la selección, el orden, las secuencias, los bytes y la cobertura con 1, 2 y 4 hilos por proceso.
