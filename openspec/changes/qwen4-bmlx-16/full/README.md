# Qwen4 de texto con el planificador separado

Ohio, 14 de diciembre de 2026. Qwen4-35B-A3B Q4_K_M. [Preparación y ejecución](../../../../tools/qwen4/FULL.md). Se comparó el [control](control.txt) que abre los tres shards GGUF con el [worker de grafo](graph.txt) que abre únicamente la imagen BMLX. Ambos usan el mismo banco de proyecciones enrutadas de S3. No es una comparación con inferencia local de llama.cpp.

## Método

Una EC2 m7i-flex.large con dos vCPU, 8 GiB y gp3 de 80 GiB a 500 MiB/s ejecutó primero el control y luego el planificador con su worker de grafo. Cada modalidad recibió cuatro tareas nuevas de Fargate, una vCPU, un hilo de expertos y 8 GiB por tarea. Cada una leyó 17 objetos desde S3. La asignación fue por orden de conexión. Los procesos de grafo usaron dos hilos. La compilación y el cálculo de los hashes se hicieron fuera del ciclo de inferencia.

El planificador recibió los sockets TCP y los entregó al hijo. El proceso de grafo corrió como UID y GID 65534 dentro de un chroot con la imagen local de solo lectura, el ejecutable y las tres bibliotecas dinámicas requeridas. Los GGUF quedaron fuera. El worker de grafo construyó las operaciones de llama.cpp sobre datos BMLX. El binario excluye el objeto lector GGUF y conserva los nombres de la interfaz de metadatos del backend. Los workers remotos recibieron el programa, el cargador, los hashes de entrada y el SDK.

Se usaron los prompts 1 y 2 de `suite.hpp`, con 34 y 22 tokens, prefill en bloques de 8, dos solicitudes en paralelo, selección greedy, reutilización de activaciones y mensajes agrupados. Después de 8 pasos de calentamiento por texto se midieron tres repeticiones de 64 pasos por texto con estado reiniciado. El primer token de cada respuesta sale del prefill. El rendimiento agregado divide 384 tokens de decode por el tiempo total de decode. El rendimiento con prefill usa 390 tokens de salida y suma ambos tiempos. La comparación de IDs también incluye el calentamiento. Se puede recalcular desde la raíz de la rama.

```sh
d=openspec/changes/qwen4-bmlx-16/full
python3 tools/qwen4/compare_full.py "$d/control.txt" "$d/graph.txt"
```

## Preparación del despliegue

| Etapa | Tiempo |
|---|---:|
| Compilar 30.720 registros en 68 objetos | 68,92 s |
| Sellar el banco y generar el manifiesto | 64,74 s |
| Publicar el banco y el manifiesto | 65,58 s |
| Crear la imagen de 762 tensores y 60 campos | 55,97 s |
| Calcular SHA-256 de la imagen, resolución de un segundo | ~49 s |

Los 18.120.378.496 bytes de los expertos y los 14.777.028.608 bytes del grafo incluyen cabeceras y alineación. Se conservan los pesos cuantizados. La medición excluye descarga de los originales y construcción de los ejecutables. El límite de 256 MiB se aplica a cada objeto del banco de expertos. La imagen de grafo se instaló en el disco de la EC2.

## Resultado de generación

| Métrica | Control | BMLX integral |
|---|---:|---:|
| Decode agregado, tokens/s | 4,610 | 4,638 |
| Por texto simultáneo, tokens/s | 2,305 | 2,319 |
| Incluyendo prefill, tokens de salida/s | 3,557 | 3,567 |
| Decode por repetición, tokens/s | 4,634 / 4,618 / 4,579 | 4,612 / 4,603 / 4,699 |
| Segundos de decode acumulados | 83,295 | 82,801 |
| Segundos de prefill acumulados, sin calentamiento | 26,353 | 26,525 |
| Fracción de decode en la barrera de expertos | 19,16 % | 19,50 % |
| RSS máximo del proceso de cálculo en EC2 | 4,84 GiB | 2,82 GiB |

Las seis respuestas medidas coincidieron en los 390 IDs. También coincidieron los 18 del calentamiento. Ningún paso enmascaró un fin de generación. Se verificó la salida greedy, sin comparar todos los logits FP32. La diferencia agregada de +0,60 % es pequeña frente a la dispersión entre ejecuciones. Son dos prompts repetidos, con una sola asignación de máquinas por modalidad y orden fijo. No permiten concluir una aceleración del decode.

En una muestra durante la tercera repetición, el planificador tenía 11.196 KiB de RSS y solo los descriptores 0, 1 y 2. El grafo conservaba los cuatro sockets. El máximo de RSS del proceso de cálculo bajó un 41,8 %. Este contador incluye páginas mapeadas residentes, excluye el resto de la caché de archivos y los procesos remotos, y no representa el tamaño completo de los pesos.

## Arranque

| Métrica en segundos | Control | BMLX integral |
|---|---:|---:|
| Apertura del modelo, MODEL | 14,940 | 0,358 |
| Desde señal de descarga hasta RESIDENT | 45,731 | 45,841 |
| Desde lanzamiento del proceso hasta RESIDENT | 85,939 | 85,657 |
| Primer prefill de dos prompts | 10,205 | 18,685 |
| Proceso hasta RESIDENT más primer prefill, aproximado | 96,14 | 104,34 |

Los cronómetros incluyen distintas esperas hasta lanzar Fargate y hasta que se unen las tareas. El control abre el modelo antes de escuchar y el worker de grafo lo abre después del último JOIN. El último renglón omite la creación del contexto y no mide directamente el tiempo al primer token. El mapeo bajo demanda permite aplazar lecturas. Se observaron fallos mayores de página al empezar el decode con BMLX. La apertura rápida por sí sola no garantiza una respuesta inicial más rápida.

Se alternaron aperturas control, BMLX, BMLX y control con una indicación POSIX_FADV_DONTNEED sobre los archivos correspondientes y una segunda apertura inmediata. Esta indicación solicita descartar páginas de la caché del sistema y no garantiza una caché totalmente fría. Se midió MODEL sin inferencia, deteniendo el control al escuchar y usando `--check` en la ruta nativa.

| Apertura local, segundos | Control | BMLX |
|---|---:|---:|
| Tras solicitar descarte de páginas | 14,842 / 14,777 | 0,302 / 0,309 |
| Repetición inmediata | 0,350 / 0,362 | 0,279 / 0,300 |

También se compararon byte a byte los ocho archivos de salida, incluidos los de calentamiento. Los hashes están en [ohio.json](ohio.json). La prueba negativa en el entorno aislado rechazó tanto una identidad de banco alterada como una cabecera del modelo fuente.

Para optimizar el arranque, el siguiente ensayo puede iniciar la lectura de las páginas necesarias para el primer prefill mientras los expertos descargan desde S3. Para el régimen sostenido conviene perfilar el worker de grafo. La barrera de expertos ocupó cerca de una quinta parte del decode. El resto incluye cálculo y otros costes del host que esta prueba no desglosa.

## Coste estimado y recursos

A las 11:22 UTC las ocho tareas figuraban detenidas con código 0, tras 1.751 segundos acumulados desde creación hasta detención. El coste estimado hasta ese corte es USD 0,081. Con las cuatro tareas simultáneas, el ritmo de cómputo, volumen e IPv4 fue de unos USD 0,454 por hora. Las tarifas de referencia y los tiempos están en el JSON. El cálculo usa la duración completa de las tareas como aproximación, una prorrata de 730 horas para gp3, los 69 PUT y 144 GET previstos y almacenamiento S3. Excluye impuestos, posibles créditos y otros gastos de la cuenta. No es una factura.

Al corte, la EC2 tenía programado el apagado a las 12:03 UTC, con terminación y eliminación del volumen al apagar. Los objetos tenían una regla de expiración de un día. Un escenario con una hora de EC2 y 48 horas de almacenamiento da USD 0,195. Esta proyección no acredita la eliminación de recursos.
