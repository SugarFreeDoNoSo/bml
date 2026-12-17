# Qwen 4 con expertos persistentes en el ThinkPad

El banco BMLX se preparó una vez y se reutilizó en procesos independientes. En la segunda consulta dio el primer token **0,51 s antes que BMLX desde GGUF** y **0,95 s antes que llama.cpp** al comparar las medianas. En esa misma consulta, llama.cpp generó más tokens por segundo. El tiempo total de los tres quedó dentro de un intervalo de 0,39 s. Los resultados dependen del mensaje y del estado de la caché de Windows.

## Medición local

Windows 11 Pro, Intel Core Ultra 5 226V, 16 GB de RAM, cuatro hilos en los procesadores lógicos 0 a 3. Serie del 16 de diciembre de 2026, hora de Santiago. Los tres casos usaron la misma biblioteca de llama.cpp, revisión `0f8f3d7b93ffb4db5b0ab5b159fe94b13d6593c9` y la adaptación local de Windows. CPU AVX2, F16C y FMA, sin GPU, AVX-512 ni optimización específica del procesador. El control **llama.cpp** usa el grafo estándar con la intervención de BMLX desactivada. Este ensayo solo describe esa compilación.

Seis rondas por condición. Cada celda de tiempo o velocidad muestra su propia mediana. El intervalo indica el mínimo y el máximo de las seis velocidades.

| Consulta | Motor | Primer token | Generación | Intervalo en tokens/s | Tiempo total |
|---|---|---:|---:|---:|---:|
| Proceso nuevo | BMLX con banco | 9,94 s | 5,80 tokens/s | 4,98–5,92 | 18,15 s |
| Proceso nuevo | BMLX desde GGUF | 9,00 s | 5,61 tokens/s | 5,30–5,88 | 17,39 s |
| Proceso nuevo | llama.cpp | 11,60 s | 6,24 tokens/s | 5,63–6,56 | 19,26 s |
| Segunda consulta | BMLX con banco | 6,47 s | 7,12 tokens/s | 6,17–7,85 | 13,19 s |
| Segunda consulta | BMLX desde GGUF | 6,99 s | 7,29 tokens/s | 6,19–8,20 | 13,41 s |
| Segunda consulta | llama.cpp | 7,42 s | 7,53 tokens/s | 6,60–7,86 | 13,57 s |

Al repetir, el banco dio el primer token antes que llama.cpp en las seis rondas y antes que BMLX desde GGUF en cinco. En proceso nuevo, cada comparación de esa espera favoreció al banco en tres de seis rondas. Las velocidades de generación se solapan. Estos datos no permiten atribuir al cambio de formato una aceleración general.

![Mediciones accesibles desde el chat](pruebas/Repeticion.png)

## Protocolo

- Se usó Qwen4-35B-A3B Q4_K_M en tres partes, con 2.048 tokens de contexto y lotes de hasta 32. El máximo configurado para el conjunto de trabajo fue de 7,5 GiB en las 39 consultas.
- El mensaje fue «Escribe una lista numerada de 60 animales distintos, uno por línea». La plantilla produjo 65 tokens de entrada. El límite de 48 tokens corta la lista a propósito.
- Hubo tres generaciones libres iniciales. El banco y BMLX desde GGUF eligieron los mismos 48 tokens. El grafo estándar eligió otro animal a partir del tercer token. Las 36 consultas cronometradas posteriores usaron los mismos 48 tokens de referencia. Cada motor calculó sus propias predicciones antes de incorporar el siguiente token de referencia. La serie mide rendimiento y no evalúa la calidad del texto.
- Se alternaron las seis permutaciones de los tres motores. Por cada variante se creó un proceso y se enviaron dos consultas consecutivas. Se reconstruyó el contexto para la segunda consulta y se comprobaron cero tokens de prefijo reutilizados en todas las mediciones. Se mantuvieron abiertos los archivos. La aplicación interactiva sí puede aprovechar el prefijo de una conversación real.
- El primer token incluye abrir el modelo si corresponde, crear el contexto y procesar la entrada. El reloj del motor empieza cuando recibe la solicitud. La generación se calcula dividiendo 47 por los segundos entre el primer y el último token. El tiempo total llega al final de la respuesta. El arranque de Windows y de la ventana quedan fuera de los tres tiempos.
- Se preservó la caché de archivos de Windows entre procesos. Los dos controles comparten los GGUF, mientras que el banco tiene páginas de expertos propias. El orden y la presión de memoria pueden alterar el primer acceso. Los fallos de página registrados incluyen fallos resueltos desde la RAM. No equivalen al tráfico del SSD.

## Persistencia y paridad

La [preparación inicial](pruebas/preparacion.txt) tardó **59,08 s** con la verificación de los GGUF, la conversión de filas y el sellado. La conversión sola tardó 29,54 s. La apertura del banco ya preparado tuvo una mediana de **23,3 ms** en los seis procesos medidos. Esta cifra solo incluye el lector del banco. El primer acceso a cada experto comprueba sus cabeceras y su CRC32C.

| Comprobación | Resultado |
|---|---|
| Identidad del manifiesto | `f4c3738b18e7045c3719d5cc84e50c6284d66d2217a110a6b55a753e1d15e565` |
| Directorio instalado | 84 archivos, 18.150.051.797 bytes |
| Cobertura de pesos | 18.119.393.280 bytes Q4_K idénticos a los originales de 30.720 matrices |
| Prueba de cálculo | 62.914.560 valores de salida idénticos bit a bit en los 10.240 expertos con grupos de una y dos entradas |
| Banco con la pregunta medida | 4.407 expertos distintos, 35.344 evaluaciones, 4.707 pares y 1.715.672 visitas a bloques |
| Predicciones de BMLX | Coincidieron en todas las posiciones de la serie con y sin el banco |
| Aislamiento de los GGUF | El proceso de prueba bloqueó 18.118.901.760 bytes de los 120 tensores de expertos originales. Conservó las páginas de borde que podían contener otros datos. |
| Reapertura | Dos procesos dieron las mismas dos respuestas y reutilizaron 65 tokens dentro de cada conversación. Se conservaron los identificadores, tamaños y fechas de modificación de los 84 archivos. |

El banco requiere **16,90 GiB adicionales en el SSD**. El modelo completo sigue dependiendo de la paginación de archivos en este ThinkPad. El beneficio comprobado es poder utilizar directamente el orden de filas y el índice guardados en disco. La demo anterior ya podía leer los expertos en el GGUF sin convertir todo el modelo al arrancar.

[Registros de las 39 consultas](pruebas/serie.jsonl) · [Medianas](pruebas/medianas.json) · [Prueba de aislamiento](pruebas/persistencia.json) · [Prueba de la ventana](pruebas/interfaz.log) · [Reproducción](pruebas/LEEME.md)
