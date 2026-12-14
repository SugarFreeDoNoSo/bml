# Solicitudes agrupadas, generación larga y residuos EML

**AWS Ohio, 14 de diciembre de 2026 UTC.** Qwen4-35B-A3B Q4_K_M, CPU, llama.cpp y GGML con distribución de expertos por BMLX. El coordinador m7i-flex.large usó dos hilos. Las cuatro tareas Fargate, de 1 vCPU y 8 GiB cada una, informaron de un hilo de cálculo y 2.560 expertos por proceso. Los casos se ejecutaron en orden con pesos residentes y contextos independientes.

## Resultado del agrupamiento

Se calentó el sistema durante ocho pasos por texto. Se midieron después dos casos de 64 pasos con los mismos dos textos y la misma reutilización de activaciones. Cada paso del lote contiene un token por texto.

| Métrica de decode | Individual por experto | Agrupado por worker |
|---|---:|---:|
| Solicitudes BMLX | 40.960 | 10.067 |
| Evaluaciones con respuesta | 40.960 | 40.960 |
| Bytes de solicitudes | 152.494.080 | 151.833.184 |
| Tiempo del operador remoto en s | 6,678 | 5,411 |
| Tiempo de generación en s | 27,987 | 26,545 |
| Tokens/s totales | 4,574 | 4,822 |
| Fallos de página mayores del coordinador | 60 | 0 |

El agrupamiento redujo el número de solicitudes un 75,42 % y los bytes de ida un 0,43 %. Cada respuesta conserva su vector FP32 completo. La tasa observada aumentó un 5,43 %. La duración del operador, que incluye cálculo y comunicación, bajó un 18,98 %. Hubo una sola comparación con orden fijo y distinto número de fallos de página. No se puede atribuir el cambio completo al protocolo. Los 65 IDs de cada texto y los recuentos de respuestas por worker fueron iguales entre los dos métodos.

## Dos textos simultáneos

| Pasos por texto | Pasos totales | Prefill de ambos en s | Decode en s | Tokens/s del lote | Tokens/s por texto | p95 del paso en ms |
|---|---:|---:|---:|---:|---:|---:|
| 1.024 | 2.048 | 8,163 | 431,878 | 4,742 | 2,371 | 434 |
| 2.048 | 4.096 | 8,204 | 887,206 | 4,617 | 2,308 | 455 |

Se tokenizaron dos prompts de 34 y 22 tokens. El prefill se ejecutó por separado en bloques de hasta ocho. El primer token generado pertenece al prefill. En cada prueba se cuentan solo los pasos adicionales. La opción de longitud fija no tuvo que descartar ningún token de fin. Ambos textos completaron todas las rondas. Las dos corridas largas recibieron 1.966.080 respuestas durante el decode. Los tiempos excluyen la creación del contexto y el reparto de pesos, que tardó 54,66 segundos. La fase de expertos ocupó el 19,84 % y el 19,25 % del decode, respectivamente.

La primera ventana de 256 pasos de la prueba de 2.048 dio 4,81 tokens/s conjuntos y la última dio 4,43. La tasa cayó un 7,88 % entre esas ventanas. Los primeros 1.024 pasos tardaron 431,395 s, cerca de los 431,878 s de la otra corrida. Son dos mediciones puntuales con distintas capacidades de contexto.

Los dos textos coincidieron en sus primeros 1.025 IDs entre corridas largas. Este control comprueba estabilidad bajo el mismo tamaño de lote. Sigue pendiente demostrar paridad de logits con una sola secuencia. En el texto sobre estrellas apareció una lista de preguntas y respuestas en inglés que se repite. En el ensayo de 2.048, el 71,73 % de las ventanas solapadas de 16 IDs de ese texto ya habían aparecido antes. En el relato de Valparaíso no se repitió ninguna ventana de 16 IDs. Se calculó como uno menos el cociente entre ventanas únicas y totales, incluyendo el primer token. La tasa de generación incluye esas repeticiones.

Ver los [textos producidos](texts.json), los [eventos e IDs completos](suite.txt) y el [informe por ventana](summary.json). El uso de greedy sin plantilla, sin penalización de repetición y con prompts de continuación limita la interpretación de calidad.

## Generación de macropesos y residuos

Se seleccionaron las matrices gate, up y down completas del experto 0 en las capas 0, 13, 26 y 39. Se midieron 12.582.912 pesos Q4_K en 300 tramas. La muestra es intencional, sin extrapolación a todo el modelo.

El programa común tiene 53 nodos Magma y 108 bytes serializados. Recibe los metadatos de cuantización y predice por grupo de 32 pesos el código de cuatro bits más cercano al peso cero. Se calcula la razón entre el desplazamiento y la escala con Exp-Minus-Log, seguida de redondeo y saturación. Se guardan las diferencias módulo 16, las escalas, los mínimos, las cabeceras y las tablas de rANS. El programa genera una aproximación dependiente de la posición de grupo. Los residuos contienen toda la variación que falta para reconstruir el original.

| Método sobre las mismas 300 tramas | Bytes | Ahorro | Decodificación en Python, s |
|---|---:|---:|---:|
| BMLX sin compresión adicional | 7.087.488 | 0 % | — |
| rANS directo | 6.916.421 | 2,41 % | 4,17 |
| Metadatos separados y rANS en códigos | 6.879.232 | 2,94 % | 3,73 |
| Razón aritmética y residuos con rANS | 6.794.360 | 4,14 % | 4,14 |
| Programa EML y residuos con rANS | 6.794.468 | 4,13 % | 7,32 |

Los 300 cuerpos producidos por EML coincidieron con los de la división directa. El programa añadió 108 bytes y el tiempo de decodificación observado en este prototipo fue 1,77 veces el de la ruta aritmética. El beneficio proviene de la predicción y el cambio de distribución de los códigos. Para este predictor, la fórmula directa es preferible si se busca reducir el tamaño sin el costo de evaluar el DAG.

También se serializó y reconstruyó el archivo completo en memoria. El archivo de entrada tenía una cabecera por matriz, 7.078.272 bytes en total. El archivo EML, con una cabecera por trama y programa común, ocupó 6.794.468 bytes. Frente a ese contenedor de entrada el ahorro es del 4,01 %. Se recuperaron exactamente los bytes y el SHA-256 original. Los tiempos de archivo completo y las medidas por método se tomaron por separado. Este ensayo se ejecutó después de generar los textos. La inferencia mantuvo las matrices GGUF originales en los workers. La prueba no mide aceleración de inferencia ni reducción de RAM residente.

Consultar las [medidas por capa y proyección](macro.json), el [control de archivo](archive.json) y las [instrucciones de reproducción](../../../../tools/qwen4/README.md).

## Presupuesto y cierre

La tarifa estimada fue USD 0,452/h para todo el despliegue. Con 1.940 segundos de coordinador y 6.070,186 segundos-tarea, el gasto calculado asciende a USD 0,206 antes de impuestos y créditos, con las tarifas del ensayo anterior en Ohio. No se conciliaron cargos de facturación. Las cuatro tareas salieron con código cero. Se desregistró la definición, se solicitó su eliminación y se verificó el cierre del cómputo, disco y red temporales. El rol y el perfil temporales se retiraron. Se conservó el clúster existente. Ver [registro de infraestructura](ohio.json).
