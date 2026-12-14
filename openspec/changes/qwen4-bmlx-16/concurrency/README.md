# Coordinador, generación de texto y tamaño de fragmentos

Ver la [prueba de solicitudes agrupadas y residuos EML](../long/README.md) para las corridas de 1.024 y 2.048 pasos.

**Ohio, 14 de diciembre de 2026 UTC.** Se midió Qwen4-35B-A3B Q4_K_M con cuatro tareas de Fargate de 1 vCPU y 8 GiB, cada una con un worker monohilo. Se mantuvo el coordinador EC2 m7i-flex.large de 2 vCPU y 8 GiB. La cuenta estaba en el plan gratuito y las variantes m7i-flex.xlarge y m7i-flex.2xlarge figuraban como no elegibles. Solo se varió el software. El piloto usa llama.cpp y GGML con un operador BMLX para los expertos enrutados.

## Qué optimizar

Para un usuario, usar dos hilos del coordinador y prefill de ocho tokens. Para servir varios textos, probar dos secuencias por lote si importa la respuesta individual, o cuatro para maximizar la producción conjunta entre las opciones ensayadas. La equivalencia exacta con el modo individual sigue pendiente.

| Caso con el mismo prompt de 23 tokens | Prefill (s) | Decode de 64 pasos (s) | Total (s) | Tokens/s de decode |
|---|---:|---:|---:|---:|
| Control, un token por bloque | 7,172 | 19,759 | 26,931 | 3,239 |
| Reutilizar activaciones | 7,115 | 19,690 | 26,805 | 3,250 |
| Reutilizar y agrupar de ocho en ocho | 3,933 | 19,833 | 23,766 | 3,227 |

Son los casos 1 a 3 de la [traza](suite.txt), después del calentamiento. Con las dos medidas, el prefill se redujo un 45,2 % y el tiempo total un 11,8 %. La reutilización aislada evitó 11.253 envíos de 8.192 bytes en decode, un 27,37 % de los bytes BMLX sumando ambas direcciones. La diferencia en velocidad de decode fue inferior al 1 %. Los tres casos produjeron los mismos 65 IDs del control histórico, aunque cambiaron los conteos de enrutamiento con prefill por bloques. Con un hilo y bloques de ocho se midieron 2,545 tokens/s en una prueba más corta de 32 pasos.

## Carga concurrente

| Secuencias | Pasos por texto | Prefill del grupo (s) | Decode del grupo (s) | Tokens/s totales | Tokens/s por texto | p95 por paso (ms) | USD por millón en decode continuo |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 256 | 5,743 | 78,832 | 3,247 | 3,247 | 315 | 38,67 |
| 2 | 256 | 9,291 | 118,690 | 4,314 | 2,157 | 476 | 29,11 |
| 4 | 128 | 18,460 | 100,471 | 5,096 | 1,274 | 801 | 24,64 |

Los casos 8 a 10 procesaron 1.280 pasos de decode con 409.600 respuestas de expertos durante esos pasos. Cada secuencia recibe además un primer token al final de su prompt. Para las tasas de la tabla se excluyen el prompt, la carga de pesos y la creación de contexto. El rendimiento incluyendo el prefill y sus primeros tokens fue de 3,04, 4,02 y 4,34 tokens/s. Las tasas por texto usan el tiempo común de decode y en estos casos todas las secuencias completaron cada ronda. El p95 caracteriza la latencia entre pasos del lote. La prueba usa cohortes cerradas, con prefill secuencial y decode simultáneo. Se midió una vez cada caso, con diferentes textos y longitudes. La mejora conjunta del 56,9 % para cuatro secuencias es un resultado de este ensayo.

Con una secuencia, el proceso del coordinador usó en promedio 1,83 vCPU y dedicó el 17,25 % del tiempo al operador de expertos. Con cuatro, usó 1,74 vCPU y dedicó el 26,42 % al operador. El máximo RSS del proceso alcanzó 5.295.520 KiB. No se observaron fallos de página mayores durante decode. El tiempo dentro del operador incluye espera, cálculos remotos y transferencia. La CPU contabiliza también hilos que esperan activamente. Conviene medir por separado las operaciones del grafo y probar el envío conjunto de las filas de cada lote a los expertos, que hoy se despachan fila por fila.

### Comparación de los textos

Los [textos generados](texts.json) incluyen la huella SHA-256 de los bytes de cada continuación. Los números del nombre identifican caso y prompt. Los dos textos compartidos entre lotes de dos y cuatro dieron los mismos 129 IDs en las posiciones comparables de cada texto. Al pasar de ejecución individual a lotes, la historia de Valparaíso divergió en el octavo token y el texto sobre estrellas en el cuarto. Para Patagonia coincidieron 17 de las 17 posiciones comparadas y en matemáticas divergió la decimotercera. El [resumen](summary.json) registra el prefijo común.

No se ha aislado el origen de la divergencia. El siguiente control consiste en alimentar los mismos IDs previos, registrar los dos logits mayores y comparar los vectores completos entre modos. Después, mantener el tamaño del lote y variar solo los prompts vecinos. Los conteos y la coincidencia parcial no demuestran aislamiento numérico. Las nueve posiciones de referencia del experimento anterior no validan toda la prosa de este ensayo.

## EML y transporte

Se muestreó la primera trama de cada proyección gate, up y down de los expertos 0 y 127 de cada una de las 40 capas. Las 240 tramas resultaron Q4_K, de 24.320 bytes cada una con cabecera. Esta muestra dirigida solo cubre un subconjunto del GGUF. El [análisis de fragmentos](fragments.json) comprobó reconstrucción byte a byte.

| Representación | Bytes totales | Ahorro frente al original |
|---|---:|---:|
| BMLX original | 5.836.800 | 0 % |
| Índices de raíces EML empaquetados y DAG compartido | 5.836.941 | −0,0024 % |
| zlib por trama | 5.720.898 | 1,99 % |
| rANS por trama | 5.692.670 | 2,47 % |
| EML con rANS | 5.692.811 | 2,47 % |

La prueba reutiliza la construcción de enteros de [EMLLM](https://github.com/SugarFreeDoNoSo/emllm/blob/18c5b6a72b5abe29b217b126eab81ea8e9fbfa3c/src/synth/structural.rs). El DAG construido tiene 63 nodos, con One implícito, 62 pares de índices de un byte, un byte de longitud y 16 raíces. Se usa un diccionario de 141 bytes para toda la muestra. Seleccionar una entre 16 raíces a longitud fija requiere cuatro bits. Cada byte sigue usando dos índices, incluidos los bytes de metadatos de cuantización. El DAG reproduce el alfabeto pero no predice la secuencia de pesos. Esto solo evalúa dicha representación. Un generador simbólico de bloques con residuos sería otro experimento.

rANS es un codificador de entropía. Cada fragmento lleva una tabla de 16 frecuencias de dos bytes y un estado final de cuatro bytes. Se contabiliza la cabecera original y se supone que el indicador de códec cabe en un campo de la cabecera, con la longitud original deducible de las filas y el tipo. El estudio se hizo fuera del camino de inferencia y usa el menor tamaño entre datos comprimidos y originales. El ahorro sería de transporte inicial. Los kernels siguen requiriendo los bloques cuantizados en RAM. La medición no demuestra una reducción de memoria residente ni una mejora de tokens/s.

## Reproducción y gasto

Ver [instrucciones y casos](../../../../tools/qwen4/README.md) y [metadatos del despliegue](ohio.json). El costo horario estimado fue de USD 0,452 incluyendo coordinador, disco, tareas e IPv4. El costo estimado del ensayo fue de USD 0,087 antes de impuestos y créditos. Los costos por millón de la tabla suponen generación continua y se calculan dividiendo el costo horario por los tokens generados por hora. Las cuatro tareas terminaron con código cero. Se terminó EC2 y se eliminaron el disco, el grupo de seguridad y los recursos IAM temporales. Se desregistró la definición de tarea y se solicitó su eliminación.
