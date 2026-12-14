# Experimentos de optimización del DAG

Trabajar en un directorio desechable con espacio suficiente. El [procedimiento](DAG.md) fija el backend y la compilación base. Desde ese directorio, con `src` apuntando a esta carpeta, ejecutar `bash "$src/build.sh"` y `bash "$src/build_dag.sh"` para cada valor de `BMLX_WORKERS`, 4 o 16. El segundo paso compila las pruebas de CPU, transporte, superposición y admisión. `./head-probe` necesita aproximadamente 1 GiB para la matriz sintética y su copia. Las mediciones nativas requieren Linux x86-64. Los analizadores de perfiles y trazas usan Python 3.12 y NumPy. La carga desde S3 requiere boto3.

## Banco integral

La publicación tiene `plan.json`, `graph.dag`, `core.bmlx`, `core.sha256` y `experts/manifest.json` más sus objetos. Tomar los tres digests de una publicación de confianza. La ruta integral se niega a arrancar si excede el presupuesto del banco o si el núcleo, el grafo o cualquier objeto no concuerdan. El límite de abajo cubre los expertos. El límite total del contenedor tiene que cubrir también grafo, memoria recurrente, KV, buffers y caché de páginas.

```sh
export BMLX_FIXED=1
export BMLX_CASES='1 2 8 8 1 2 1;1 2 64 8 1 2 1;1 2 64 8 1 2 1;1 2 64 8 1 2 1'
python3 "$src/resident.py" ./bmlx-stage model --budget 20401094656 \
    --core "$core" --dag "$dag" --bank "$bank" > timed.log
python3 "$src/suite_report.py" timed.log
```

El primer caso es calentamiento. Los campos de cada caso son prompt inicial, cantidad de textos, pasos por texto, tamaño de bloque, reutilización, hilos y agrupación. Para solicitar fin natural hay que quitar `BMLX_FIXED` del entorno. Un valor de cadena cero también activa las variables de presencia. `BMLX_MMAP_REFERENCE` se reserva al comparador de origen con `BMLX_LOCAL=1`. `loopback.py` carga las mismas matrices por TCP local para la comparación de colocación. El lector de archivos local se adapta a la interfaz de objetos. Sus tiempos etiquetados GET corresponden al disco local.

## Opciones independientes

| Variable | Uso |
|---|---|
| `BMLX_OUTPUT` | `full`, `auxiliary` o `selective`, solo en una etapa para los dos últimos. Medir cobertura por capa. |
| `BMLX_SELECT` | `portable`, `avx2`, `avx512` o `auto`. Una ISA forzada ausente se rechaza. |
| `BMLX_SHARE_INPUT` | Una preparación por entrada y tipo compatible para gate y up. |
| `BMLX_PRELOAD=1` | El planificador anuncia el digest al tener todos los sockets y sincroniza antes del primer lote. |
| `BMLX_GRAPH_READERS`, `BMLX_GRAPH_CACHE` | 1, 2 o 4 lectores por etapa y directorio opcional compartido por digest. |
| `BMLX_REPLY_GROUP` | Worker con cabecera y datos separados (0) o vectorizados en grupos 1, 2 o 4. Mantiene las tramas originales, con dos resultados por escritura como máximo. |
| `BMLX_BY_ARRIVAL` | El receptor espera al primer destino disponible y ordena por identidad del slot. |
| `BMLX_Q8_INPUT` | Solicita activaciones Q8_K solo entre peers compatibles, carga directa y agrupación obligatorias. Respuestas FP32. |
| `BMLX_OVERLAP` | Solo en DAG con expertos remotos y solicitudes agrupadas. Una rama pendiente y una unión por capa. |
| `BMLX_PROFILE` | Ruta exclusiva para intervalos de operadores y lotes. En dos procesos se añaden sufijos por etapa. `BMLX_PROFILE_ONCE` termina la captura tras el primer caso. |
| `BMLX_DISPATCH_PROFILE` | Ruta de la cronología del primer caso en una sola etapa con expertos remotos. |
| `BMLX_WORKER_PROFILE` | Prefijo de los archivos por propietario. `BMLX_WORKER_PROFILE_LIMIT` limita la captura por secuencia. |
| `BMLX_REPLAY` y `BMLX_REPLAY_DUMP` | [Diagnóstico con historial](REPLAY.md). `BMLX_LAYER_DUMP` y `BMLX_TRACE_PROMPT` capturan los 40 residuales y rutas del objetivo. |
| `BMLX_SERVICE` | Archivo de solicitudes o `@` seguido de una lista de rutas absolutas. Se crea un contexto nuevo por escenario. |
| `BMLX_FORK_TEST` | Archivo de grupos de procesos de CPU. Uso experimental local y aislado. Solo puede partir de un proceso con un hilo y sin contexto activo. |

## Servicio

La cabecera de una traza enumera cupos, capacidad de espera, espera máxima en rondas, bloque de prefill, hilos y presupuesto de snapshots en MiB. Cada línea posterior indica ronda de llegada, prompt de la suite, máximo de IDs, ronda de cancelación (-1 si no aplica) y ámbito. `service_matrix.py` genera cargas repetibles. `service_report.py` mide cola y primer ID desde la llegada, p50/p95/p99 por solicitud y una única ventana de pared para tasas agregadas. El caché de prefijos pertenece a una sola instancia de modelo, tokenizador, contexto y política. La clave adicional es el ámbito y la lista completa de tokens. Un nuevo contexto no tiene acceso a las copias anteriores. Es una prueba de servicio local. Un cliente no debe poder elegir por sí mismo un ámbito ajeno.

`fork_matrix.py` prepara pruebas aisladas sobre la misma copia de pesos. Un grupo de dos réplicas asigna un texto fijo a cada proceso y divide los cuatro hilos entre los dos. El proceso padre registra el intervalo común desde antes de crear los hijos hasta después de esperar a ambos. Los procesos no comparten estado mutable. Un resultado fallido queda excluido por separado. La matriz ampliada incluye prosa inédita y una instrucción de final breve en dos políticas. Aplicar la [rúbrica fijada](../../openspec/changes/optimize-qwen4-bmlx/evidence/gates.md).

## Verificación desde la raíz del repositorio

```sh
python3 -m unittest discover -s tools -p 'test_qwen4*.py'
python3 tools/qwen4/evidence.py
python3 tools/qwen4/ohio_report.py
python3 tools/qwen4/decision.py budget openspec/changes/optimize-qwen4-bmlx/evidence/peak-plan.json
```

`logical.py model model16` lee las dos publicaciones locales completas. Verifica cada SHA-256 y compara matrices ordenadas por identidad, núcleo sin los 64 bytes de enlace y programa sin su referencia al banco físico. `BMLX_AUDIT_SPANS=spans ./bmlx-dag model/core.bmlx 20` exporta rangos sin modificar el programa. `geometry.py model spans` comprueba los seis diseños en disco. `io_matrix.py` requiere una publicación ya verificada, `release.json` y `BUCKET`. `holdout.py model/experts "$bank"` reproduce la muestra EML. Ninguna herramienta de análisis crea infraestructura por sí sola.

## Aislar el algoritmo de multiplicación

Para el sondeo de diagnóstico, añadir `sgemm_probe.cpp`, `-I llama/ggml/src` y `-Wl,--wrap=llamafile_sgemm` al enlace de `coord` del backend fijado con GGML_LLAMAFILE activo. Usar el mismo ejecutable y el mismo historial en los ocho procesos. `on` permite la selección habitual y `off` fuerza la continuación por la implementación de GGML cuando la interfaz ofrece el trabajo a llamafile. Las cuentas son llamadas de hilos, no matrices. La intervención afecta también al prefill. No se utiliza para medir rendimiento. Con la fuente ya verificada, `work` nuevo y `BIN`, `MODEL_DIR`, `src` e `input.h1` como en [REPLAY.md](REPLAY.md), ejecutar

```sh
(
  set -eu
  export BMLX_LOCAL=1 BMLX_MMAP_REFERENCE=1 BMLX_FIXED=1 BMLX_REPLAY="$work/input.h1"
  cd "$work"
  unset BMLX_REFERENCE_MATMUL
  for mode in on off; do
    if [ "$mode" = off ]; then export BMLX_REFERENCE_MATMUL=1; fi
    for spec in 1-1 2-1 1-2 1-4; do
      tag="$mode-$spec"
      BMLX_CASES="${spec%-*} ${spec#*-} 8 8 1 2 1" BMLX_REPLAY_DUMP="$work/$tag.rp" \
        "$BIN" suite "$MODEL_DIR"/Qwen4-35B-A3B-Q4_K_M-*.gguf >"$tag.log" 2>"$tag.err"
    done
  done
  python3 "$src/matmul_report.py" "$work"
)
```

`yield_patch.py llama` cambia la barrera de CPU exclusivamente en un árbol descartable de la revisión fijada. Se aplicó a los binarios de la EC2 de dos vCPU para los casos que solicitan cuatro hilos. Recompilar la biblioteca ggml-cpu y volver a enlazar los binarios de grafo y fuente. Los workers siguen usando el binario anterior. El manifiesto de la campaña distingue los ejecutables.

`profile_report.py ops.1 ops.2` valida ambos procesos de `stages.py` en el mismo host. La captura extendida registra después de cada lote el intervalo de elección y envío en la segunda etapa y el de espera del ID en la primera. La intersección de lotes incluye esperas bloqueantes. La unión de sus intervalos excluye los huecos entre lotes y la selección, que se informa por separado. Estos eventos adicionales son posteriores a las mediciones de rendimiento de Ohio. No sumar intervalos de hosts distintos ni interpretar la intersección como ganancia de un pipeline.

Para controlar la capacidad del contexto en la reproducción local, fijar `BMLX_CONTEXT_LANES=4` en los tres anchos. La capacidad de K/V y el número máximo de secuencias quedan constantes y se conserva el número real de filas activas. Se rechazan valores fuera de 1–4, menores que el ancho o ajenos a la reproducción local. En el grafo integral, compilar con `BMLX_KERNEL_DIAGNOSTIC=1` para enlazar el sondeo de multiplicación. `campaign.py` con `RUN=isolation` usa el banco residente, dos y cuatro hilos, la misma capacidad y los dos algoritmos. Exige que el registro de llamadas confirme el modo de cada ejecución. Esta configuración es diagnóstica y no cambia el ejecutable habitual.

## Comparaciones de la campaña de Ohio

Ejecutar `python3 tools/qwen4/placement.py` para la matriz de colocación y `python3 tools/qwen4/scaling.py` para admisión, caché, réplicas y cortes. `python3 tools/qwen4/ohio_report.py` usa solo las tres repeticiones calientes para la tasa de decode. Para cada una de las dos políticas, ejecutar `quality_gate.py` con la traza de la política, costo completo atribuible y `reviews.json`. El informe de costo del conjunto debe contabilizar una sola vez el despliegue compartido. Las trazas `resident.txt`, `fixed.txt` y `natural.txt` combinan el encabezado y el registro de canal del padre con la salida de su respectivo hijo. El padre no intercambia estados con un proceso de grafo remoto en estas tres trazas.
