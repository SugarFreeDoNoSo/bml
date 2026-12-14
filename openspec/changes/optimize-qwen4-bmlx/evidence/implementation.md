# Qwen4 BMLX en Ohio · 14 de diciembre de 2026

Las variantes son optativas y el protocolo de promoción sigue en vigor. La ejecución de diagnóstico usa el mismo Qwen4-35B-A3B Q4_K_M y el mismo backend del [control](ohio-control.json). Los resultados son exploratorios y los archivos no contienen pesos.

## Localización de la divergencia

El [registro de paridad](parity-ohio.json) fija el historial completo de ocho entradas por texto, revisión, hashes de la publicación, del ejecutable y de cada comparación. La serie de Fargate ejecutó un grafo integral de 243 operaciones, con dos hilos y estado nuevo por prueba. El banco tiene 30.720 matrices. Al variar el lote de 1 a 2 o 4 se conservaron las mismas entradas forzadas para el texto en estudio. El paso 0 selecciona el primer ID a partir del prompt. Las capas se numeran desde 0.

| Texto | Primer residual distinto | Primera capa fuera de tolerancia | Primera ruta distinta en ese paso | Primer ID distinto |
|---|---|---|---|---|
| Valparaíso | Paso 1, capa 0, error máximo 0,000970 | 4 | 12 | Octavo, 885 frente a 34704 |
| Estrellas | Paso 0, capa 16, error máximo 0,002745 | 16 | 24 | Cuarto, 188208 frente a 198848 |

El [segundo diagnóstico en EC2](ec2-diagnostic.json) reproduce el caso de Valparaíso con 1 y 2 textos. La EC2 de 8 GiB recurrió a paginación. Se canceló la serie redundante después del par y se excluye de las tasas. En Python 3.9 se verificó el agotamiento estricto de los dos iteradores con `zip_longest`. Los perfiles originales se obtuvieron con Python 3.12 en Fargate.

Con dos textos, quitar la captura de capas mantuvo los hashes de logits en las nueve posiciones de ambos casos. El desvío comienza antes del primer cambio de ruta observado y se reproduce sin sockets de expertos. El caso de estrellas también cambia de posición física al incluir Valparaíso. Hay que separar posición, vecino, kernel y estado recurrente antes de asignar causalidad. La [regresión](../../../../tools/test_qwen4_optimization.py) verifica dónde aparece la diferencia y se complementa más abajo con el contraste de capacidad y kernel de [4.5 del piloto](../../qwen4-bmlx-16/tasks.md). Se excluye la promoción exacta entre estos tamaños de lote.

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

## Servicio con cuatro vCPU

La tarea `matrix-long` descargó el modelo en 212,280 s y cargó el banco local en 117,207 s. El intervalo entre ambos incluyó el control de loopback. El procesador fue Intel Xeon Platinum 8259CL. Las cuentas de este apartado son medidas únicas en el mismo despliegue. Se fijaron entradas y rondas de llegada. La ronda no equivale a un desplazamiento fijo en segundos. Las tasas en esta sección cuentan los IDs entregados de respuestas terminadas, incluidos los primeros. El reloj de cada ensayo de servicio excluye crear el contexto.

### Admisión

[Doce trazas de servicio](fork-9-0.log) y [generador](../../../../tools/qwen4/service_matrix.py). Cada fila de resultados incluye cupo, generación del cupo, admisión y tiempos absolutos dentro del ensayo. Usar `service_report.py` para obtener por solicitud la cola, latencia del primer ID y percentiles 50, 95 y 99 entre IDs. Se completaron cuatro solicitudes por escenario. En cada ráfaga se descartaron dos por saturación y se canceló una. No se contabilizan sus IDs parciales. En la tabla se muestra el máximo tiempo al primer ID entre las completadas y el mayor p95 individual de intervalo entre IDs. Con cuatro solicitudes, el percentil 95 de primer ID coincide con el máximo.

| Bloque | Simultáneas, primer ID (s) | Escalonadas, primer ID (s) | Ráfaga, primer ID (s) | Mayor p95 entre IDs de los tres escenarios (s) |
|---|---:|---:|---:|---:|
| 4 | 19,332 | 14,685 | 18,414 | 0,700 |
| 8 | 17,344 | 10,796 | 16,543 | 1,097 |
| 16 | 16,150 | 9,206 | 16,061 | 1,947 |
| 32 | 15,578 | 8,481 | 15,453 | 3,563 |

El bloque de 32 redujo el máximo de primer ID en los tres casos respecto a 8. Aumentó la pausa durante la generación por encima del límite de degradación. Se descarta su promoción. El de 4 protege mejor la continuidad y empeora la espera inicial. Conservar el bloque de 8 como control.

### Prefijos y cancelación

Para cuatro peticiones idénticas en dos ámbitos, [sin caché](fork-10-0.log) se tardaron 17,726 s. [128 MiB](fork-11-0.log) y [512 MiB](fork-12-0.log) dieron dos aciertos cada uno y tardaron 9,973 y 10,025 s. Se utilizaron 134.063.592 bytes de snapshots en cada caso. Los dos primeros accesos, uno por ámbito, fueron fallos. Coinciden las cuatro respuestas completas por ID.

Se canceló la segunda continuación mientras la primera seguía activa. El mismo cupo recibió tres nuevas peticiones con generaciones sucesivas hasta la cuarta. Contra el [control sin copia](fork-13-0.log) se mantuvieron todos los estados finales e IDs, incluidos los previos a cancelar. [32 MiB](fork-14-0.log) no admitieron una copia. [128 MiB](fork-15-0.log) provocaron dos expulsiones y ningún acierto. [512 MiB](fork-16-0.log) admitieron 200.659.372 bytes y un acierto. El ensayo pasó de 21,899 a 17,990 s con 512 MiB. En el nivel de presión probado, fallar la admisión o expulsar una copia preservó las continuaciones. No se observó agotamiento del almacén activo de estados del backend. Se aplaza paginarlo hasta medir ese límite con historiales más largos y verificar serialización y reanudación parcial. La caché sigue siendo experimental y privada por contexto y ámbito.

### Réplicas

Comparar [una réplica](fork-7-0.log) con [dos](fork-8-0.log) [concurrentes](fork-8-1.log). Dos solicitudes, 24 IDs cada una, cuatro hilos en total y afinidad por prompt. Los pesos se comparten como páginas de solo lectura. El cronómetro del padre mide desde antes de crear los procesos hasta recoger el último. Una réplica tardó 15,621 s y dos tardaron 15,453 s. Coinciden los 48 IDs y ambas configuraciones terminaron las dos solicitudes. El tiempo al primer ID en el reloj interno de cada hijo fue 4,103 y 11,024 s con una réplica, 7,829 y 5,155 s con dos. La reducción de pared de 1,08 % es insuficiente para cambiar el valor predeterminado. La medición no demuestra disponibilidad frente a la pérdida del host.

El costo marginal a USD 0,305265/h durante las ventanas de 15,621 y 15,453 s es USD 0,001325 y 0,001310 respectivamente. El costo del aprovisionamiento, pesos y espera se paga una sola vez para toda la matriz. Se informa por separado y no se acredita ahorro por ignorar ese tiempo.

## Qué cambia al variar el lote

Se cruzaron dos factores en el adaptador de fuente de EC2, primero con [capacidad igual al lote](matmul.json) y luego con [capacidad de cuatro secuencias](context.json). Cada familia comprende ocho procesos con dos hilos y dos rutas de multiplicación. El caso de una solicitud se repite de manera independiente para cada prompt. Se compararon nueve posiciones por texto con los mismos ocho IDs de entrada. Cada vector tiene 248.320 logits FP32. Se conserva el SHA-256 de cada vector, identidad de la entrada, historial y conteo de elementos fuera de tolerancia. Las llamadas al kernel se contabilizan por hilo.

| Capacidad | Multiplicación | Valparaíso, 1 frente a 2 y 4 | Estrellas, 1 frente a 2 y 4 |
|---|---|---|---|
| Variable | Selección normal | Cambia el ID 8 | Cambia el ID 4 |
| Variable | Sin llamafile | Cambia el ID 2 | Vectores idénticos |
| Cuatro | Selección normal | Cambia el ID 8 | IDs iguales, difieren logits desde el paso 1 |
| Cuatro | Sin llamafile | Vectores idénticos | Vectores idénticos |

El selector de multiplicación de la revisión fijada rechaza una fila en esta CPU. El sondeo confirma cero llamadas atendidas con una fila y 8.550 llamadas atendidas entre las 17.100 de dos filas en el caso de dos textos con capacidad variable. Forzar el retorno a GGML afecta también al prefill. Fijar la capacidad modifica conjuntamente `n_seq_max` y el tamaño total de contexto, conservando el presupuesto por secuencia. En las dos familias, los vectores de las pruebas de dos y cuatro solicitudes no cambiaron al fijar capacidad. Los de una sí cambiaron en tres de las cuatro combinaciones texto/kernel. La evidencia acota los dos factores pero no separa todas las operaciones internas de atención y recurrencia. Esta prueba de aislamiento tampoco acredita equivalencia con el control original. En las dos políticas de capacidad, sustituir el algoritmo cambia logits de una misma entrada.

## Salidas, slots y balance de capas

Se completaron los 19 grupos de la [matriz](matrix.txt). El [índice](matrix.json) conserva el procesador y la publicación. [Políticas y aislamiento](policies.json) incluye las siete comparaciones forzadas. El primer número indica el grupo y el segundo, el prompt. Los grupos 1 y 2 corresponden a auxiliar y selectiva. En ambos se preservaron los 18 vectores de la ruta completa bit a bit, con los mismos ganadores y bytes. El modo selectivo requiere la corrección de la entrada de índices del backend aplicada en el árbol de compilación. La [traza previa](selective-failed.txt) documenta el fallo antes de corregirla. La prueba comprueba continuidad observable a través de los bloques sin proyección. No acredita equivalencia para otros modelos.

Cambiar únicamente el prefijo vecino (grupo 4) mantuvo los nueve vectores de Valparaíso. Permutar las asignaciones físicas (grupo 3) alteró logits de ambos textos desde el paso 1 y el octavo ID de Valparaíso cambió de 34704 a 885. Este fallo impide la promoción exacta. No demuestra por sí solo lectura de datos de otro usuario. El control con caché apagada ante cancelación y reciclaje de cupos se conserva en el apartado de servicio.

### Cortes

Se midieron las fronteras `l_last` en [16 lotes](cuts.json), ocho de prefill y ocho de decode, usando dos hilos de grafo y un banco local. Cada intervalo llega al final de la capa anterior al corte. El segundo tramo incluye el resto de la ejecución del lote. Son intervalos observados en un proceso con perfil activo. No incluyen transferencia entre etapas y no miden dos procesos en paralelo.

| Corte | Prefill inicial y final (s) | Decode inicial y final (s) | Fracción de decode al inicio |
|---|---:|---:|---:|
| 16/24 | 3,335 y 5,708 | 1,383 y 2,427 | 36,3 % |
| 20/20 | 4,146 y 4,896 | 1,723 y 2,086 | 45,2 % |
| 24/16 | 4,951 y 4,092 | 2,063 y 1,747 | 54,1 % |

Los dos últimos cortes son cercanos en balance. El cociente entre la suma y el tramo más largo de `scaling.py` es una cota idealizada con recursos independientes. No predice la tasa aquí. La perturbación supera el 3 %, los lotes no mantienen la invariancia de cupo y el protocolo de etapas conserva un cursor por flujo. Se descarta abrir dos lotes en vuelo en esta campaña. Para reabrir se necesitan un perfil ligero bajo el límite, aislamiento al permutar cupos y evidencia de capacidad de cómputo ociosa frente a dos réplicas a igual presupuesto. Se requerirán identidad de sesión, lote, paso y generación, tope de pendientes y pruebas de pérdida y llegada tardía antes de permitir dos flujos.

## Generación sostenida

Dos textos reservados, 49 tokens de entrada en total. [Longitud fija](fixed.txt) suprime EOG y [fin natural](natural.txt) lo respeta. En las cuatro filas, las tasas son agregadas y excluyen la preparación del modelo. Las tasas con prefill cuentan los dos primeros IDs. El p95 es por ronda. El [histórico](../../qwen4-bmlx-16/long/README.md) usó otros textos y otra colocación, con 4,742 y 4,617 t/s. No es un par de comparación.

| Política y tope | Pasos por texto | Decode (s) | Decode (t/s) | Con prefill (t/s) | p95 (ms) |
|---|---|---:|---:|---:|---:|
| Fija 1.024 | 1.024 y 1.024 | 303,971 | 6,737 | 6,616 | 305,4 |
| Fija 2.048 | 2.048 y 2.048 | 686,223 | 5,969 | 5,923 | 366,2 |
| Natural 1.024 | 540 y 1.024 | 277,046 | 5,645 | 5,518 | 334,9 |
| Natural 2.048 | 540 y 2.048 | 490,924 | 5,272 | 5,206 | 340,1 |

La primera y última ventana de 256 rondas del caso fijo de 2.048 pasos dieron 6,88 y 5,64 t/s. En fin natural la tercera ventana incluye 28 pasos del primer texto y 256 del segundo. Las posteriores son de un solo texto. Todas las rondas están cubiertas por ventanas. Se suprimió una elección de EOG en el primer texto de cada caso fijo. En las corridas naturales el segundo texto no eligió EOG.

La [revisión individual](reviews.json) indexa por hash de IDs las cinco respuestas distintas entre las ocho generadas. El relato intercala explicaciones en inglés y repite en dos idiomas el hallazgo de la carta. Repite el 40,49 % de ventanas de 16 IDs con fin natural y el 66,04 % y 83,14 % con longitud fija. La respuesta sobre Chile identifica el continente y luego lo repite, con 98,71 % y 99,36 % de ventanas repetidas. El contrato exigía una oración. Ninguna respuesta cumple el umbral de 5 %. Tampoco hay una referencia de logits validada para el corpus largo. Con cero aceptadas, el costo por respuesta aceptada queda indefinido. Se descarta promover al único candidato integral ensayado. No se hicieron cinco pares independientes porque ya falló el criterio obligatorio de calidad.

### Reproducción del diagnóstico sin GGUF

Se repitió el contraste de cuatro cupos en Fargate con el DAG, [dos hilos](isolation-2.json) y [cuatro hilos](isolation-4.json). Se comprobaron el [registro de llamadas](isolation.json) y las trazas con el selector [habilitado](kernel-on.txt) e [inhabilitado](kernel-off.txt). Los SHA-256 de ambos lados de cada una de las 14 comparaciones coinciden con los del adaptador de fuente en EC2. Con cuatro cupos reservados y el kernel alternativo, todos los logits de ambas entradas coinciden bit a bit en las nueve posiciones para 1, 2 y 4 textos. Reservar cuatro cupos por sí solo no elimina el desvío. Para estrellas conserva los IDs pero incumple tolerancia desde el primer paso tras prefill.

El diagnóstico del piloto queda resuelto para esta regresión concreta. La ruta alternativa no se adopta. Con capacidad fija cambia la elección del control de Valparaíso en lote de dos y la de estrellas en una secuencia. Faltan garantías generales de invariancia al intercambiar slots y de calidad en continuaciones libres. No se extrapola la paridad de las nueve posiciones a los casos largos.

## Colocación y workers distribuidos

La [fuente](source.txt) usa GGUF mapeado en EC2 con dos vCPU y 8 GiB. El primer intento solicitó cuatro hilos sin modificar la barrera de espera y se detuvo por su duración. La repetición completa empleó [cesión de CPU](../../../../tools/qwen4/yield_patch.py) con más de dos hilos. También se usó en el grafo de D. El modo [TCP local](tcp.txt) mantiene cuatro procesos de expertos de un hilo compitiendo con el grafo en la misma tarea de cuatro vCPU. La etiqueta S3 de este control identifica la interfaz del lector, que en B se alimenta de archivos restaurados. El modo [integral](resident.txt) usa el mismo host y los mismos archivos, sin RPC de expertos. En D, EC2 ejecuta el grafo en un proceso, el planificador entrega las conexiones y cada tarea de Fargate descarga sus propios objetos directamente desde S3. El núcleo se restaura en el proceso de grafo, sin GGUF.

### Matriz corta

Seis casos por ruta. Cada caso hace ocho pasos por texto a partir del primer ID. Las tres cifras por columna corresponden a 1, 2 y 4 textos en ese orden. Se preservaron todos los IDs respecto a A dentro de cada forma. La última columna suma los seis intervalos medidos de prefill y decode por la tarifa de toda la topología. La memoria del grafo es el máximo RSS observado y no representa toda la memoria del despliegue.

| Ruta | Dos hilos (t/s) | Cuatro hilos (t/s) | RSS grafo (KiB) | Tarifa USD/h | Seis casos USD |
|---|---|---|---:|---:|---:|
| A · Fuente | 1,598 / 1,550 / 1,432 | 1,739 / 1,765 / 1,761 | 7.522.024 | 0,137746 | 0,012381 |
| B · TCP local | 3,485 / 4,540 / 5,154 | 3,847 / 4,647 / 5,267 | 3.109.592 | 0,305265 | 0,009815 |
| C · Integral | 4,350 / 5,312 / 6,367 | 5,564 / 6,951 / 7,916 | 20.804.232 | 0,305265 | 0,005821 |
| D · Cuatro | 3,234 / 4,429 / 5,209 | 3,077 / 4,333 / 5,106 | 3.120.128 | 0,462350 | 0,011801 |
| D · Dieciséis | 3,230 / 3,670 / 5,510 | 3,275 / 4,745 / 5,570 | 3.254.668 | 0,523682 | 0,012681 |

El pico al cargar B fue 4.457.392 KiB por worker en el mayor de los cuatro. En D el máximo de los perfiles fue 4.457.564 KiB y 1.117.076 KiB respectivamente. En A, entre 944 y 13.396 fallos de página mayores por caso de decode muestran que el conjunto de trabajo no se mantuvo en RAM. B y C permiten estudiar la colocación con hardware compartido. A y D tienen otra dotación de memoria y la EC2 comparte dos vCPU entre los cuatro hilos solicitados. No se puede atribuir la distancia entre A y C únicamente al cambio de formato.

### Comparación caliente

[Cuatro workers](distributed-4.txt) de 1 vCPU y 8 GiB frente a [dieciséis](distributed-16.txt) de 0,25 vCPU y 2 GiB. Las dos flotas suman 4 vCPU y 32 GiB para expertos, además del grafo a dos hilos en la misma EC2. Se ejecutaron sucesivamente en una zona, con la misma identidad lógica del modelo y un hilo por worker. El primer caso de ocho pasos sirve para calentamiento y diagnóstico. Tres casos posteriores de 64 pasos por texto producen 384 tokens de decode y 390 IDs contando el prefill. Los 408 IDs con calentamiento coinciden con el control histórico y con C. El caso duplicado de ocho pasos en la matriz corta usa el último registro sin instrumentación.

| Métrica | 4 workers | 16 workers |
|---|---:|---:|
| Objetos del banco | 68 | 80 |
| Mayor tiempo de carga del banco (s) | 46,082 | 27,426 |
| Restauración del grafo (s) | 93,076 | 91,676 |
| Disponibilidad desde precarga (s) | 94,025 | 92,689 |
| Decode caliente (s) | 86,412 | 83,351 |
| Decode agregado (t/s) | 4,444 | 4,607 |
| Incluyendo prefill (t/s) | 3,416 | 3,582 |
| p95 por ronda de cada caso (ms) | 458 / 453 / 459 | 449 / 553 / 436 |
| Bytes de ida del decode | 455.499.552 | 822.447.936 |
| Bytes de vuelta del decode | 1.010.565.120 | 1.010.565.120 |
| USD por millón de tokens de decode residente | 28,90 | 31,58 |

En el [perfil de cuatro](dispatch-4.json) y [el de dieciséis](dispatch-16.json) se correlacionaron 23.040 evaluaciones por serie, 1.440 grupos y 16 lotes físicos. Se verificaron la secuencia, propietario, capa y suma de bytes. Cada worker usa su propio reloj para trabajo y envío. La espera se mide en el grafo desde el fin del despacho hasta la última respuesta. No se suman duraciones de hosts distintos. Incluye transporte y cálculo, por lo que no identifica la cola interna del sistema operativo.

| Diagnóstico del calentamiento | Cuatro | Dieciséis |
|---|---:|---:|
| Propietarios activos por grupo, media | 3,85 | 8,94 |
| Evaluaciones del propietario más ocupado por grupo, media / p95 / máximo | 6,60 / 9 / 11 | 3,51 / 5 / 8 |
| Espera final, media / p95 / máximo (ms) | 2,22 / 2,95 / 8,39 | 1,64 / 2,36 / 25,94 |
| Bytes de ida / vuelta | 85.452.224 / 189.480.960 | 155.326.720 / 189.480.960 |
| Lotes del grafo / sin atribuir (s) | 16,207 / 0,215 | 13,174 / 0,198 |

Dieciséis reparten mejor las evaluaciones y elevan la tasa observada de decode un 3,67 %. Aumentan el tráfico de ida un 80,56 % y los USD por millón un 9,25 %. El grafo sigue determinando el arranque una vez lanzada la precarga. La diferencia de tasa queda debajo del umbral de 5 % aun sin intervalo de incertidumbre. Conservar cuatro si se necesita el despliegue remoto. El integral de cuatro hilos, USD 13,53 por millón de tokens brutos, es el mejor candidato para nuevos ensayos en una tarea con RAM suficiente. No promover ninguna variante a ruta predeterminada por calidad, variación entre cupos y falta de pares independientes.
