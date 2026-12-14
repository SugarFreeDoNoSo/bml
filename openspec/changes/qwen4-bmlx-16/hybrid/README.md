# Qwen4 en una máquina y en cuatro workers TCP

Ensayo del 14 de diciembre de 2026 en Ohio, en CPU, con Qwen4-35B-A3B Q4_K_M. Las pruebas de 24 KiB, 1 MiB y memoria compartida usan los mismos binarios de [esta revisión](https://github.com/SugarFreeDoNoSo/bml/commit/819f28243710d221b6f0d9b1fbb76d83a4c24239) y los tres GGUF verificados con SHA-256. El [registro del ensayo](ohio.json) contiene horas, recursos, versiones y sumas de comprobación.

Para el modelo residente en un solo host conviene probar cuatro hilos y dos textos simultáneos. La opción de 256 MiB sigue siendo experimental. El límite predeterminado de 1 MiB simplifica el transporte de cada matriz sin reservar los búferes adicionales.

## Comparación con dos textos simultáneos

| Configuración | Registros de pesos | Carga del banco | Prefill medio | Tokens/s totales | Tokens/s por texto | p95 por ronda |
|---|---:|---:|---:|---:|---:|---:|
| [TCP, 24 KiB](control.txt) | 768.000 | 50,98 s | 8,72 s | 4,73 | 2,37 | 430–437 ms |
| [TCP, 1 MiB](tcp.txt) | 30.720 | 54,47 s | 8,44 s | 4,76 | 2,38 | 422–443 ms |
| [TCP, 256 MiB](bulk.txt) | 30.720 en 68 bloques | 79,30 s | 8,55 s | 4,78 | 2,39 | 425–432 ms |
| [Memoria compartida, 4 hilos](shared.txt) | 0 | 16,37 s | 7,23 s | 6,54 | 3,27 | 305–332 ms |

En las tres muestras de 1 MiB, 384 tokens tomaron 80,669643 segundos. En las de memoria compartida, los mismos pasos tomaron 58,697254 segundos, un 37,4 % más de tokens por segundo. Las tasas de cada muestra fueron 4,82, 4,83 y 4,63 en TCP, y 6,38, 6,59 y 6,66 en el proceso único. Antes de cargar el banco, la copia y verificación de los tres GGUF y el binario en el disco de la tarea única tomó 216,19 segundos. El coordinador TCP ya disponía de los archivos. Los tiempos de carga del banco no representan el arranque completo.

En cada configuración el caso 0 calienta con ocho pasos. Los casos 1 a 3 procesan un texto sobre Valparaíso y otro sobre formación estelar, con 34 y 22 tokens de entrada. Cada caso parte de un contexto nuevo y mide 64 pasos por texto con los pesos residentes. El primer ID de salida corresponde al procesamiento de la entrada. La tasa conjunta divide los 384 tokens posteriores por la suma de los tres tiempos de generación. Cada texto aporta la mitad de esa tasa. El p95 corresponde a una ronda que avanza ambos textos. El intervalo informado cubre los tres p95 individuales.

## Continuaciones y reproducibilidad

Las tres repeticiones de 24 KiB, 1 MiB y 256 MiB reprodujeron los 65 IDs de cada texto del [caso agrupado anterior](../long/suite.txt), incluido el primer token del prefill. Los tres casos de memoria compartida coincidieron entre sí y reprodujeron el segundo texto. Para el primero, el octavo ID fue 885 en el proceso único y 34704 en el despliegue distribuido. El resultado local también se repitió al reducir el grafo a dos hilos. El primer cambio de ID en esa misma posición ya se observaba entre los casos 8 y 9 de la [prueba anterior por lotes](../concurrency/suite.txt). La causa de la diferencia entre despliegues queda abierta.

Para aislar el transporte, se ejecutaron el mismo coordinador instrumentado y el mismo grafo en una sola tarea Fargate de 4 vCPU y 30 GiB. Primero se usaron cuatro procesos por [TCP local](loopback.txt) y después el [banco compartido](resident.txt). En ambas rutas se probaron dos textos, con 8 pasos a dos hilos, 8 pasos a cuatro hilos y 64 pasos a dos hilos. Los 166 vectores de 248.320 logits FP32 dieron [el mismo SHA-256](logits.json) sobre 164.884.480 bytes por ruta. En ambas se obtuvo 885 en la octava posición del primer texto. Los tiempos de este control incluyen el volcado de logits y se excluyen de la comparación de velocidad. La CPU del control fue Xeon Platinum 8259CL y la del coordinador remoto fue Xeon Platinum 8488C. Esta comprobación acota el problema, sin demostrar una causa relacionada con la CPU o paridad con otros backends. La [guía](../../../../tools/qwen4/README.md) explica cómo repetir el control.

## Cómo interpretar el resultado

Cada una de las 30.720 proyecciones tiene 589.824 bytes. Con el límite pequeño, el registro de 32 bytes de cabecera deja espacio para 21 filas de 1.152 bytes en gate/up o 85 filas de 288 bytes en down. Cada proyección ocupa 25 registros. Con 1 MiB basta un registro por proyección. La reducción de cabeceras es de 23.592.960 bytes, un 0,13 % del volumen previo. El emisor ya agrupaba las escrituras por proyección. Ambos ensayos leen 18.119.393.280 bytes de pesos, sin recomprimirlos con EML.

El [ensayo con bloques de hasta 256 MiB](https://github.com/SugarFreeDoNoSo/bml/commit/4c8436581f2937101f8a576f764e7e4a1f4c3605) reunió las mismas 30.720 proyecciones en 68 bloques, 17 por worker. Cada uno de los 64 bloques llenos agrupó 455 proyecciones en 268.384.512 bytes, con un bloque final de 400 proyecciones por destino. El encabezado exterior añade 2.176 bytes en total. Esta implementación acumula hasta 1 GiB temporal en el coordinador y envía un bloque por vez. Los receptores leen cada registro directamente en las matrices finales. La carga tardó 79,30 s, un 45,6 % más que la carga de 1 MiB. Las tres tasas fueron 4,76 / 4,77 / 4,81 tokens/s. La tasa agregada superó en un 0,39 % a la de 1 MiB. El RSS máximo del coordinador pasó de 4,67 GiB a 5,65 GiB. Hay una carga por configuración, con tareas y estados de caché distintos. El resultado es exploratorio.

Con los mismos binarios y el mismo coordinador, las tasas de 24 KiB y 1 MiB difirieron un 0,54 %. El banco de pesos se construye una vez y deja de usar estas tramas antes de la generación. La [medición agrupada previa](../long/summary.json) daba 4,82 tokens/s en una muestra. No se demuestra una mejora del rendimiento de TCP con el nuevo planificador.

En TCP se usaron cuatro tareas Fargate de 1 vCPU y 8 GiB más un coordinador m7i-flex.large de 2 vCPU. Por repetición de 64 pasos se procesaron 40.960 evaluaciones de expertos y 10.067 solicitudes agrupadas durante el decode, con 151.833.184 bytes de solicitudes de aplicación antes de las respuestas. Las solicitudes se ordenaron por la cantidad de evaluaciones pendientes. La espera del operador incluye cómputo, transporte y sincronización. El tercer caso de 1 MiB coincidió con una compilación breve de la prueba de transporte en el host del coordinador. Se conservan las tres muestras y no se atribuyen pequeñas diferencias al tamaño de las tramas.

En memoria compartida una sola tarea Fargate de 4 vCPU y 30 GiB ejecutó el grafo y los expertos, con un hilo lógico por worker. Un servidor temporal solo preparó los archivos y recogió la traza. La carga del banco y el envío previo de los GGUF son intervalos separados. La comparación de arquitecturas cambia a la vez la CPU disponible para el grafo, la ubicación de los pesos y el transporte. Las mediciones no aíslan el efecto de retirar TCP.

## Concurrencia en memoria compartida

| Textos | Hilos | Tokens/s totales | Tokens/s por texto | Repeticiones |
|---:|---:|---:|---:|---:|
| 1 | 4 | 5,29 | 5,29 | 1 |
| 2 | 2 | 5,35 | 2,67 | 1 |
| 2 | 4 | 6,54 | 3,27 | 3 |
| 4 | 4 | 7,11 | 1,78 | 1 |

El proceso alcanzó 21,90 GiB de RSS máximo. En las pruebas principales cada hilo realizó 14.720 evaluaciones contando el prefill. En dos textos con cuatro hilos se usaron en promedio 3,92 núcleos equivalentes de CPU. Pasar de dos a cuatro textos aumentó la tasa global en un 8,7 % y redujo el aporte individual. Los puntos de una muestra son exploratorios. Las pruebas anteriores de 1.024 y 2.048 pasos usaban otro despliegue. No se extrapolan esas longitudes al proceso único.

## Reproducción

Seguir la [guía de compilación y descarga](../../../../tools/qwen4/README.md). Usar directorios vacíos separados y desactivar la captura de muestras y macropesos. Para las tres pruebas de red iniciar cuatro workers cuando aparezca LISTEN y elegir 24 o 1024 KiB antes de arrancar el coordinador. Para la tercera prueba, activar también BMLX_BUNDLE_MIB=256 con BMLX_WEIGHT_KIB=1024.

```sh
unset BMLX_LOCAL BMLX_SAMPLE BMLX_MACROS BMLX_BUNDLE_MIB
export BMLX_FIXED=1
export BMLX_CASES='1 2 8 8 1 2 1;1 2 64 8 1 2 1;1 2 64 8 1 2 1;1 2 64 8 1 2 1'
BMLX_WEIGHT_KIB=1024 ../coord suite ../Qwen4-35B-A3B-Q4_K_M-*.gguf >tcp.txt 2>tcp.err
python3 "$src/suite_report.py" tcp.txt >tcp.json
```

Para la prueba de memoria compartida se ejecuta solo el coordinador.

```sh
unset BMLX_SAMPLE BMLX_MACROS BMLX_BUNDLE_MIB
export BMLX_CASES='1 2 8 8 1 4 1;1 2 64 8 1 4 1;1 2 64 8 1 4 1;1 2 64 8 1 4 1;1 2 64 8 1 2 1;1 1 64 8 1 4 1;1 4 64 8 1 4 1'
BMLX_LOCAL=1 BMLX_FIXED=1 ../coord suite ../Qwen4-35B-A3B-Q4_K_M-*.gguf >shared.txt 2>shared.err
python3 "$src/suite_report.py" shared.txt >shared.json
```

Las trazas originales y los informes derivados se conservan juntos. La línea STAGE de la traza compartida la añade el proceso externo que copia y verifica los archivos.

## Coste y cierre

La tarifa estimada en Ohio fue de USD 0,452/h para el despliegue distribuido y USD 0,305/h para la tarea única con 60 GiB de almacenamiento efímero. Con el servidor auxiliar de transferencia, esta última fase sumó USD 0,433/h. El gasto de la ronda completa, incluidas compilación, copia, pruebas de paridad y las tres configuraciones TCP, se estima en USD 0,223 antes de créditos e impuestos. Se aplicaron las tarifas del registro de infraestructura a las duraciones de EC2 y de creación a parada de las tareas. No es una factura conciliada. Las 14 tareas finalizaron con código cero. Se retiraron las definiciones y los recursos temporales, conservando el clúster existente.
