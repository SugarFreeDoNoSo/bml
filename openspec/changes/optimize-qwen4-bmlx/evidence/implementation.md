# Qwen4 BMLX en Ohio · 14 de diciembre de 2026

Las variantes son optativas y el protocolo de promoción sigue en vigor. La ejecución de diagnóstico usa el mismo Qwen4-35B-A3B Q4_K_M y el mismo backend del [control](ohio-control.json). Los resultados son exploratorios y los archivos no contienen pesos.

## Localización de la divergencia

El [registro de paridad](parity-ohio.json) fija el historial completo de ocho entradas por texto, revisión, hashes de la publicación, del ejecutable y de cada comparación. La serie de Fargate ejecutó un grafo integral de 243 operaciones, con dos hilos y estado nuevo por prueba. El banco tiene 30.720 matrices. Al variar el lote de 1 a 2 o 4 se conservaron las mismas entradas forzadas para el texto en estudio. El paso 0 selecciona el primer ID a partir del prompt. Las capas se numeran desde 0.

| Texto | Primer residual distinto | Primera capa fuera de tolerancia | Primera ruta distinta en ese paso | Primer ID distinto |
|---|---|---|---|---|
| Valparaíso | Paso 1, capa 0, error máximo 0,000970 | 4 | 12 | Octavo, 885 frente a 34704 |
| Estrellas | Paso 0, capa 16, error máximo 0,002745 | 16 | 24 | Cuarto, 188208 frente a 198848 |

El [segundo diagnóstico en EC2](ec2-diagnostic.json) reproduce el caso de Valparaíso con 1 y 2 textos. La EC2 de 8 GiB recurrió a paginación. Se canceló la serie redundante después del par y se excluye de las tasas. En Python 3.9 se verificó el agotamiento estricto de los dos iteradores con `zip_longest`. Los perfiles originales se obtuvieron con Python 3.12 en Fargate.

Con dos textos, quitar la captura de capas mantuvo los hashes de logits en las nueve posiciones de ambos casos. El desvío comienza antes del primer cambio de ruta observado y se reproduce sin sockets de expertos. El caso de estrellas también cambia de posición física al incluir Valparaíso. Hay que separar posición, vecino, kernel y estado recurrente antes de asignar causalidad. La [regresión](../../../../tools/test_qwen4_optimization.py) verifica dónde aparece la diferencia y mantiene abierta [4.5 del piloto](../../qwen4-bmlx-16/tasks.md). Se excluye la promoción exacta entre estos tamaños de lote.

## Motor local y CPU

`resident.py` comprueba SHA-256 de DAG, núcleo, manifiesto y cada objeto. El proceso de grafo recibe el banco por una tubería privada. Solo anuncia `RESIDENT` con propietario, orden, filas, tipo, tamaño, sello y fin de flujo verificados. El presupuesto es del banco de expertos. Hay que dimensionar adicionalmente el grafo mapeado, estado y buffers. Las particiones persistidas y el número de hilos son independientes. Cada hilo escribe slots disjuntos y se comprueba su participación. El programa de ejecución excluye el lector GGUF. El control de integridad se ejecuta antes de usar la memoria.

| Prueba aislada | Resultado | Decisión |
|---|---|---|
| [Máximo en 248.320 posiciones](local-cpu.txt) | Medianas de 229,372 µs portable, 83,043 µs AVX2 y 82,294 µs AVX-512 en EPYC 9V74. El desensamblado contiene máximos YMM y ZMM. | Mantener selección explícita, incluidos fallos de ISA, no finitos y desempate por menor ID. |
| [Proyección Q6_K sintética](head-cpu.txt) | Medianas calientes de proyección, copia y selección sumadas de 17,710 ms completa, 19,351 ms por bloques y 17,711 ms por bloques con filas rellenadas. El búfer de logits pasa de 993.280 a 16.384 bytes. | Sin amortización observada frente a la ruta completa. Preparar la copia con relleno costó 375 ms y 11.919.360 bytes adicionales en las filas. El proceso mantiene ambas matrices para comparar bit a bit. |
| [Reutilización gate/up](local-cpu.txt) | Mediana de 147,808 a 145,136 µs con una conversión menos por fila compatible. | Inferior al 5 % local. Conservar el control, exigir el mismo tipo y ancho. |
| Activación Q8_K | 2.336 frente a 8.192 bytes por fila transmitida, 71,48 % menos en ese sentido. La respuesta sigue siendo FP32. | Validado a nivel de operador. No se infiere una mejora de generación. |

`head_probe.cpp` usa pesos sintéticos deterministas, un solo hilo, tres pasadas calientes y control de logits completos. El costo de selección incluye los ganadores natural y elegible. Se comprueba invalidación por lote, contexto, ISA y bloque. Es una medición de CPU sin modelo. `test_optimized.cpp` prueba empates, máscara de fin de texto, formato incompatible, longitud, negociación, cambios de forma y cobertura de 56, 8 y 2 filas.

## Restauración y transporte

La [matriz de S3](readers.json) restaura cada etapa por separado con archivos nuevos. Las columnas de tiempo suman las operaciones por lector y pueden superar el tiempo de pared. El mapeo toca la primera página de cada objeto. No incluye el calentamiento del modelo. Cada lector limita sus bloques a 2 MiB. La cifra de búferes activos excluye bibliotecas, páginas de archivo y copias transitorias.

| Lectores por etapa | Etapa 1, 55 objetos | Etapa 2, 13 objetos |
|---|---:|---:|
| 1 | 190,081 s | 35,320 s |
| 2 | 86,807 s | 21,530 s |
| 4 | 42,221 s | 11,082 s |

Una pasada por opción, orden fijo y competencia de E/S. No se promueve un valor por defecto. `BMLX_PRELOAD=1` inicia la carga mediante el digest del plan y exige la barrera de disponibilidad. Las pruebas inyectan los dos órdenes de finalización, interrupciones, caché dañada, lecturas cortas y rangos incorrectos. La caché compartida verifica el contenido bajo bloqueo, publica mediante enlace y limita la expulsión al digest solicitado.

Los microensayos de [4](writes-4.txt) y [16](writes-16.txt) particiones usan sockets locales y 2.000 vectores por repetición. Medianas en milisegundos para cabecera separada y grupos 1, 2 y 4, respectivamente, de 49,5 / 31,9 / 47,4 / 45,3 y 36,4 / 39,1 / 38,9 / 40,5. No hay ganador estable. Se conserva el formato de trama y se subdivide un grupo de cuatro para no exceder 24 KiB por escritura. La recepción por disponibilidad valida propietario, secuencia, índice y finitud antes de escribir en el slot original. Se conserva el orden de reducción.

`BMLX_OVERLAP=1` introduce en el DAG remoto un marcador dependiente del router, ejecuta el experto compartido y une la respuesta antes de ponderar. Cada llamada copia sus entradas y solo puede haber una pendiente. Los ensayos de [4](overlap-4.txt) y [16](overlap-16.txt) particiones usan un grafo CPU real, una matriz sintética y un peer local con respuesta inmediata o demorada. El tiempo remoto anterior a la barrera es una cota del solapamiento útil, incluye planificación. Se prueban ambos órdenes, error, cancelación y unión duplicada. La ruta sigue experimental.

## EML con residuos

Se reservaron los pares capa/experto 4/101, 18/173, 29/89 y 35/225. [Las 12 matrices](eml.json) abarcan 12.582.912 pesos Q4_K y 300 tramas. Las entradas y salidas reconstruidas tienen el mismo SHA-256. El programa de 53 operaciones añade 108 bytes. Los 6.772.066 bytes finales ahorran 4,45 % respecto de 7.087.488 bytes enmarcados, o 4,33 % respecto del archivo de matrices original. rANS ocupó 6.907.935 bytes y el predictor aritmético 6.771.958. Los 300 payloads de EML coincidieron con los aritméticos. El pico de proceso fue 37.532 KiB y la lectura dispersa tardó 21,93 s con competencia de disco. Se descarta este programa EML para la ruta crítica. Reabrir con un predictor que supere al aritmético incluyendo programa, memoria y costo de restauración.

## Geometría de los objetos

El [ensayo de reconstrucción](geometry.json) recorre los 762 tensores y el índice con sus offsets y rellenos originales. Para cada límite se comparan orden de archivo y agrupación por destino. El escritor calcula SHA-256 mientras escribe. El lector verifica versión, digest del índice, rangos disjuntos y completos, cada objeto y el núcleo completo. Las seis reconstrucciones recuperaron el mismo digest. La versión experimental v2 vive en un directorio temporal y conserva intacta la publicación v1 para volver a ella sin migración destructiva.

| Límite | Objetos por variante | Bytes si ambos destinos leen el orden original | Bytes agrupados |
|---|---:|---:|---:|
| 256 MiB | 56 | 17.998.254.080 | 15.334.821.888 |
| 128 MiB | 111 | 17.192.947.712 | 15.334.821.888 |
| 64 MiB | 221 | 16.253.423.616 | 15.334.821.888 |

Agrupar a 256 MiB elimina 2.663.432.192 bytes duplicados, un 14,80 % del tráfico del núcleo con dos destinos. La matriz mide reconstrucción en el disco de EC2, con otras actividades de E/S. La cifra de transferencia suma el tamaño de los objetos que leería cada etapa. El tiempo de arranque de este formato en S3 sigue sin medirse.

## Publicaciones y costos

El [inventario de binarios y tiempos](deployments.json) separa compilador, sellado y publicación. Los dos bancos se generaron por separado desde tres fuentes con hash verificado. [Las raíces lógicas](logical.json) de las 30.720 matrices, el núcleo y las instrucciones coinciden aunque cada particionado necesite su propia publicación. La identidad lógica del núcleo excluye únicamente el campo de 64 bytes que enlaza su banco. En el programa se excluye el mismo identificador. Cada ejecución vuelve a verificar los digests físicos completos.

El [plan máximo actualizado](peak-plan.json) reserva una única flota a la vez. Incluye 4 vCPU de Fargate, hasta 32 GiB de memoria agregada, hasta 17 IPv4 contando el host, EC2, gp3 y márgenes de almacenamiento, solicitudes y disco efímero. En la variante de 16 se mantienen una zona y la red privada entre participantes. El techo conjunto estimado es USD 0,563099/h. El horizonte de 9.000 segundos arroja USD 1,45775 con el margen adicional. El inventario del plan no es un recibo de cobro. Conservar la evidencia de bajas por separado.

## Resultados locales sin perfil

La carga de Fargate reservó cuatro vCPU y 30 GiB. Los casos eligieron dos o cuatro hilos de cálculo sobre la misma tarea. El control [histórico de IDs](../../qwen4-bmlx-16/ids/ids.txt) ejecutaba el grafo en EC2 y los expertos en otras tareas. La comparación histórica tiene un cambio de host. La serie conserva todos los IDs de los dos textos con igual tamaño de lote, incluyendo calentamiento. Esto no acredita igualdad de logits entre tamaños de lote.

| Serie | Decode medido | Decode agregado | Incluyendo prefill |
|---|---:|---:|---:|
| Control histórico | 85,649 s | 4,483 t/s | 3,477 t/s |
| [Integral, dos hilos](timed-2.txt) | 77,368 s | 4,963 t/s | 3,750 t/s |
| [Integral, cuatro hilos](timed-4.txt) | 61,257 s | 6,269 t/s | 4,678 t/s |

Usar las tres repeticiones calientes de 64 pasos por texto, 384 tokens de decode o 390 con prefill. La mejora de 26,30 % entre dos y cuatro hilos es descriptiva, observada en un solo despliegue en orden fijo. Se mantuvieron el hardware y los 408 IDs. Hubo 98 fallos mayores de página durante el decode medido con cuatro hilos. La medición de tiempo del banco se separa del arranque desde cero, que incluye también restauración y verificación del núcleo. [Reproducción](../../../../tools/qwen4/OPTIMIZE.md).

## Perturbación y especialización

El [resumen del perfil](local2.json) agrupa por operación los intervalos disjuntos del callback entre las marcas de cada lote, incluyendo prefill y calentamiento. El costo de instrumentar altera la programación del backend y el tiempo entre callbacks. Los porcentajes de perturbación consideran solo el decode caliente de los mismos tres casos. El resultado es diagnóstico y supera el límite del 3 % en ambas configuraciones.

| Hilos | Lotes (s) | MUL_MAT (s) | CUSTOM (s) | Otros atribuidos (s) | Sin atribuir (s) | Sobrecosto decode |
|---|---:|---:|---:|---:|---:|---:|
| [2](prof-2.txt) | 144,953 | 73,304 | 28,120 | 40,023 | 3,506 | +30,89 % |
| [4](prof-4.txt) | 161,447 | 72,028 | 22,632 | 62,799 | 3,986 | +88,11 % |

Se aplaza la especialización desde Rust. `MUL_MAT` agrega proyecciones con pesos, dimensiones y tipos diferentes y `CUSTOM` contiene trabajo del banco. La familia dominante por sí sola no identifica una secuencia de operaciones repetida y costosa con forma y contrato estables. Para reabrir se requiere una captura por forma y tipo con perturbación inferior al umbral y paridad de la carga. En ese punto hay que comparar compilación, tamaño, tiempo de preparación, amortización, logits y tasa sostenida frente a la ruta genérica. No se atribuye mejora a código especializado.
