# Qwen4 · Reproducción con historial forzado

En la generación normal, al cambiar el primer ID elegido también cambia la próxima entrada. Desde ese momento se comparan contextos distintos. El diagnóstico alimenta a cada solicitud con los mismos IDs de referencia en todas las ejecuciones. Guarda por separado lo que el modelo habría elegido y los bytes de esa elección. Una elección de fin de generación se registra y la reproducción continúa mientras haya entradas de referencia válidas.

## Comprobación sin pesos ni red

Desde la raíz del repositorio, con Python 3.10+, NumPy y un compilador C++17 en Linux, ejecutar

```sh
python3 tools/qwen4/evidence.py
python3 -m unittest discover -s tools -p 'test_qwen4_replay.py'
python3 -m unittest discover -s tools -p 'test_qwen4_evidence.py'
```

La auditoría verifica la [identidad fijada del control](../../openspec/changes/optimize-qwen4-bmlx/evidence/ohio-control.json) y los hashes de las cuatro trazas de Ohio. Reconstruye los tiempos y los bytes. Las pruebas de reproducción compilan [un backend sintético](test_replay.cpp) con el bucle real de la suite. El backend valida los tokens que recibe en cada posición, incluso tras una elección distinta. Estas pruebas no ejecutan los pesos de Qwen4.

## Preparar entradas idénticas

El caso 10 de la [serie de concurrencia](../../openspec/changes/qwen4-bmlx-16/concurrency/suite.txt) contiene cuatro textos. Tomar ocho entradas previas por texto cubre las dos primeras discrepancias conocidas. Para estudiar más posiciones, este caso admite hasta 128. Ejecutar en la raíz del repositorio

```sh
src="$PWD/tools/qwen4"
pilot="$PWD/openspec/changes/qwen4-bmlx-16"
work=$(mktemp -d)
python3 "$src/replay.py" prepare "$pilot/concurrency/suite.txt" "$work/input.h1" --case 10 --steps 8
```

`BMLXH1` registra vocabulario, pasos, primer prompt, número de solicitudes y una fila por prompt con los IDs forzados. Para N pasos se introducen N IDs y se observan N+1 predicciones. El paso 0 proviene del final del prefill. En el paso k se introduce el ID de referencia k−1. Se rechazan historias incompletas, IDs fuera de rango o de fin de generación, filas sobrantes y cohortes incompatibles.

## Ejecutar la prueba con un modelo disponible

Ejemplo para la [referencia local](README.md) con los pesos verificados y el binario `coord` de esta revisión. Fijar `BIN` a la ruta absoluta del ejecutable y `MODEL_DIR` al directorio de los tres shards. La misma interfaz está en `probe` y en el [grafo BMLX](DAG.md). Para el grafo, conservar las variables de reproducción al lanzar el planificador y omitir `BMLX_LOCAL` y los argumentos GGUF. El grafo consume su publicación BMLX habitual.

```sh
(
  set -eu
  unset BMLX_FIXED BMLX_SAMPLE BMLX_MACROS BMLX_LOGIT_DUMP
  export BMLX_LOCAL=1 BMLX_REPLAY="$work/input.h1"
  cd "$work"
  for spec in "1 1" "2 1" "1 2" "1 4"; do
    set -- $spec
    tag="$1-$2"
    BMLX_CASES="$1 $2 8 8 1 2 1" BMLX_REPLAY_DUMP="$work/$tag.rp" \
      "$BIN" suite "$MODEL_DIR"/Qwen4-35B-A3B-Q4_K_M-*.gguf >"$tag.log" 2>"$tag.err"
  done
)
```

Usar un caso por proceso y rutas absolutas nuevas. El directorio de trabajo cambia en la segunda etapa. Ambos procesos cotejan antes del primer paso la tokenización real, la máscara y el historial. Solo el proceso que selecciona el ID escribe el archivo. El sondeo binario plano `BMLX_LOGIT_DUMP` se usa por separado. La reproducción omite `MEASURE`, `WINDOW`, `LANE` y los archivos de texto de una continuación libre.

El ejemplo usa la política natural. Para probar la máscara de fin de generación, definir `BMLX_FIXED=1` en todos los procesos del par y usar otro directorio. El valor `0` también activa la opción por presencia. Con 248.320 logits FP32, cada posición ocupa 993.280 bytes más metadatos y el fragmento de texto. Los cuatro archivos del ejemplo requieren unos 69 MiB. Conservar los vectores localmente y publicar solo resúmenes adecuados para compartir.

## Comparar una solicitud

```sh
python3 "$src/replay.py" compare "$work/1-1.rp" "$work/1-2.rp" --prompt 1 >"$work/puerto.json"
python3 "$src/replay.py" compare "$work/2-1.rp" "$work/1-4.rp" --prompt 2 >"$work/estrellas.json"
```

El archivo `BMLXRP1` contiene cabecera, máscara EOG, tokens de entrada, historial y filas intercaladas por paso. Cada fila identifica prompt, paso, fila física, ID introducido, elección y longitud del fragmento. Le siguen el vector FP32 little-endian y los bytes de texto. El lector exige el cierre `COMPLETE` y fin de archivo. Procesa una posición a la vez y verifica también las filas de los vecinos.

El resultado conserva la posición absoluta de entrada, los dos mejores valores elegibles, su margen, el máximo error absoluto, el recuento fuera de tolerancia, las huellas SHA-256, el máximo natural y el máximo tras excluir EOG. En empate gana el menor ID. La tolerancia por componente es `0,001 + 0,01 × abs(control)`. Una diferencia de ganador efectivo o de bytes falla incluso dentro de esa tolerancia.

| Código de salida | Interpretación |
|---|---|
| 0 | Se cumplen los criterios de salida para el prompt seleccionado. |
| 1 | Hay una divergencia de salida. Se conserva el JSON completo, incluidas las posiciones posteriores. |
| 2 | La entrada o la comparación es inválida. Verificar los archivos y la configuración. |

El informe cubre la salida del modelo. La causalidad por capa y las rutas de expertos requieren instrumentación adicional. Para comparar velocidades usar ejecuciones independientes con el diagnóstico desactivado.
