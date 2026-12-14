# Fusión SIMD de expertos residentes

La ejecución predeterminada conserva GGML. La variante experimental agrupa las filas de una misma llamada al grafo cuando el enrutador escoge el mismo experto, incluso si están separadas o el índice en el top 8 cambia. Cada hilo reconstruye el mismo plan para una ventana de ocho filas. El plan asigna primero los grupos más grandes al hilo que lleva menos evaluaciones y escribe cada salida en su posición original. La asignación se calcula de nuevo para cada ventana y capa.

Para cada fila de pesos Q4_K, la rutina AVX2 lee y desempaqueta una vez cada bloque de 256 elementos. Calcula productos con las distintas entradas Q8_K y conserva acumuladores independientes. Gate y Up comparten la entrada cuantizada. Down trabaja con la salida de SwiGLU. Las filas solitarias y los expertos de formato mixto usan GGML. No se modifican la representación de los pesos, el transporte ni la reducción exterior.

## Activación

En el [lanzador residente](OPTIMIZE.md), `BMLX_FUSE=2`, `4` u `8` fija el máximo de activaciones por grupo. Los restos entre dos y ocho usan la especialización de su tamaño exacto. Se necesitan AVX2, F16C y FMA. La variable adicional `BMLX_FUSE_SERIAL=1` conserva el mismo plan y evalúa cada entrada con GGML. El modo de bloques `BMLX_L1_*` es incompatible. En la rama experimental, un grupo puede mezclar solicitudes durante decode y posiciones de un mismo texto durante prefill.

## Microbenchmark de CPU

Tras [compilar el backend](DAG.md), desde el directorio de trabajo y con `src` apuntando a esta carpeta, ejecutar

```sh
g++ -O3 -std=c++17 -I llama/ggml/include "$src/test_fused.cpp" -o test-fused \
    -Wl,--start-group build/ggml/src/*.a -Wl,--end-group -ldl -pthread
taskset -c 2 ./test-fused --bench > native.txt
python3 "$src/fused_report.py" --micro native.txt
```

Elegir una CPU lógica permitida para la afinidad. El programa genera matrices de las dimensiones de Qwen4 con semilla fija, verifica las salidas completas y recorre 128 copias físicas del mismo experto. Se alterna el orden de los dos métodos. Cada tamaño tiene una pareja de calentamiento y siete parejas medidas. La unidad es una evaluación completa de Gate, Up, SwiGLU y Down para una activación. El programa también verifica la distribución con cuatro hilos, entradas con relleno y once filas.

## Panel integral

Con el entorno desechable descrito en [L1.md](L1.md), ejecutar

```sh
set -o pipefail
bash bml/tools/qwen4/run_l1.sh --fusion | tee fusion.log
python3 bml/tools/qwen4/fused_report.py fusion.log
```

El banco, el núcleo y el DAG deben coincidir con los hashes de referencia. Se usa un hijo a la vez. Cada ancho tiene calentamiento de ocho rondas y tres repeticiones rotadas de control, plan sin fusión y plan fusionado. En cada repetición se miden 128 tokens agregados de decode. Las configuraciones son 2 × 64, 4 × 32 y 8 × 16. En ocho solicitudes se agregan cuatro textos a los cuatro anteriores. Se comparan los IDs solo entre casos equivalentes.

Los registros `FUSION` separan prefill y decode. `groups` es el histograma por tamaño de grupo desde 1 hasta 8. `work` registra evaluaciones por hilo. `passes` cuenta recorridos lógicos de los pesos del experto. Se valida el número de evaluaciones, la correspondencia con el historial de llamadas, los grupos, las salidas, el orden de los trabajos y el selector portable. Los ensayos no miden el ancho de banda físico de RAM.

Los registros `PMU` cubren el ensayo completo en espacio de usuario e incluyen los trabajadores creados después de abrir los eventos. Se registran valores brutos, tiempo habilitado y tiempo efectivo. En el Xeon Platinum 8259CL se usan los eventos [MEM_LOAD_RETIRED de Intel](https://perfmon-events.intel.com/platforms/cascadelakex/core-events/core/). En otras CPU se prueban los eventos genéricos de lectura de L1D y última caché. Un evento sin soporte o sin permisos queda marcado como no disponible. No se cambian privilegios ni la configuración del host.

[Medición local y límites](../../openspec/changes/qwen4-fused-simd/RESULTS.md)
