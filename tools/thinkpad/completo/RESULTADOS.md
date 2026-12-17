# Qwen 4 completo en el ThinkPad

Pruebas del 17 de diciembre de 2026 en Windows 11 Pro, Intel Core Ultra 5 226V, 16 GB de RAM. El ejecutable nativo y el compilador se construyeron con GCC 16.2 de w64devkit. Se usaron los procesadores lógicos 0 a 3, AVX2, F16C y FMA. Los bloques de pesos tienen un máximo de 32 KiB. El máximo configurado para el conjunto de trabajo del motor fue de 7,5 GiB.

## Conversión y persistencia

- Dos compilaciones en directorios nuevos produjeron los mismos 139 archivos. Se compararon los SHA-256 individuales y coincidieron los 139. La primera tardó 231,916 s y la segunda 154,142 s. Incluyen validación de entrada y relectura del resultado. La segunda usó el límite de 3 GiB y la lectura por ventanas del compilador publicado. No se vació la caché del sistema entre ejecuciones.
- Se cotejaron 32.886.833.664 bytes de pesos con las tres partes originales, con cero diferencias. La cobertura incluye los 882 tensores, la tabla PLE, las proyecciones de salida, los expertos compartidos y los 10.240 expertos enrutados. El ejecutable final tardó 34,36 s en releer y verificar la instalación sin los archivos de origen como entrada.
- El SHA-256 del índice es `52de6b54f413e7c148be460612bb36990ec1ac99794343a4ca1ec50dfa1c1f12`. Los 80 archivos de expertos coinciden con los del [banco persistente](../banco/LEEME.md) y su plan está incorporado en el índice. La tabla y los pesos se conservan entre procesos.
- Se alteró un byte por prueba en una copia temporal y se restauró después de cada caso. Los seis rechazos esperados fueron el sello, el índice, el vocabulario, la cabecera de un archivo de expertos, el SHA-256 del núcleo y el CRC32C de un bloque al generar. La copia temporal se retiró tras comprobar de nuevo los 139 SHA-256.
- La prueba de aislamiento obtuvo una respuesta correcta con las tres entradas GGUF bloqueadas, un directorio de trabajo vacío y solo System32 en el PATH. No apareció ningún archivo de trabajo. El inventario de los 139 archivos BMLX conservó los nombres, tamaños y fechas de modificación. La aplicación utiliza las API de Windows para la interfaz, los archivos, la memoria y SHA-256.
- La ventana pasó las pruebas de envío, dos preguntas encadenadas, reutilización de 69 tokens, cancelación, reinicio, liberación de RAM, recuperación y cierre durante una generación. La medición de la captura de pantalla corresponde a una respuesta de tres tokens.

## Comparación numérica

El control de esta sección es **BMLX sobre GGUF** de la [demo anterior](../demo/LEEME.md), con una captura de sus logits antes de elegir cada token. Se compararon las puntuaciones de todo el vocabulario, en float32, en el mismo orden y por generación libre. Las huellas SHA-256 se guardan con los identificadores y los contadores en [verificacion.json](pruebas/verificacion.json). El control se usó solo para obtener la referencia.

| Prueba | Entrada | Predicciones | Valores float32 idénticos |
|---|---:|---:|---:|
| Capital de Chile | 62 | 8 | 1.986.560 |
| Lista de animales | 65 | 48 | 11.919.360 |
| Nombre de un faro | 2.130 | 4 | 993.280 |
| Total | | 60 | 14.899.200 |

Se comprobó por separado la secuencia de identificadores del tokenizador con [1.046 textos reproducibles](pruebas/casos.hpp), incluidos ejemplos multilingües, Unicode combinado, fragmentos de código y etiquetas de control literales. Todas las secuencias coincidieron con las de la demo sobre GGUF. La autoprueba verifica el SHA-256 de las longitudes y los identificadores de esas secuencias como enteros de 32 bits en orden little-endian.

La primera respuesta fue «La capital de Chile es Santiago.». La última recuperó «Amapola» después de 2.048 repeticiones de « mar». En la instalación final la prueba larga tardó 113,04 s hasta el primer token, con 820 consultas de atención dispersa. Esta prueba cubre un empate por la octava posición del enrutador en la capa 31. Durante la depuración coincidieron 28.633 CRC32C comparables de matrices intermedias en los 70 lotes del caso largo. Estas pruebas comprueban los mensajes observados. No garantizan identidad numérica con otras versiones del compilador, entradas o arquitecturas.

## Medición frente a llama.cpp

Aquí el control es el **grafo estándar de llama.cpp**, revisión `0f8f3d7b93ffb4db5b0ab5b159fe94b13d6593c9`, con la intervención de BMLX desactivada. Se reutilizó el binario de control de la [medición anterior](../banco/RESULTADOS.md). El motor nativo se compiló y ejecutó por separado.

Seis rondas y 24 consultas. En cada ronda cada motor se abrió en un proceso nuevo, respondió dos veces y se cerró antes de iniciar el otro. Cada motor empezó tres rondas. Se mantuvo la caché de archivos de Windows y se reinició el historial del chat entre consultas. La segunda consulta reutiliza mapas y páginas disponibles, con cero tokens de prefijo reutilizados.

El mensaje fue «Escribe una lista numerada de 60 animales distintos, uno por línea.». La plantilla da 65 tokens de entrada. Se cortó la lista a 48 tokens de salida y se usaron lotes de hasta 32 y un contexto de 2.048 tokens. BMLX generó libremente los 48 tokens de referencia. Para mantener el mismo historial, el control calculó su predicción y recibió después el token de referencia. El ensayo compara tiempos con el mismo trabajo de entrada y continuación. Las respuestas libres de ambos motores pueden ser distintas.

Cada columna de tiempo y velocidad es la mediana de seis mediciones. El intervalo muestra las velocidades mínima y máxima. El primer token se mide desde la solicitud e incluye la apertura del modelo cuando corresponde. La velocidad excluye el primer token y divide los 47 siguientes por el intervalo entre el primero y el último. El tiempo total se mide dentro de cada motor. El registro incluye además el tiempo de pared del cliente.

| Momento | Motor | Primer token | Generación | Intervalo de generación | Total |
|---|---|---:|---:|---:|---:|
| Proceso nuevo | BMLX autónomo | 11,981 s | 6,252 tokens/s | 6,067–8,981 | 19,535 s |
| Proceso nuevo | llama.cpp | 17,250 s | 6,957 tokens/s | 6,808–8,672 | 24,073 s |
| Segunda consulta | BMLX autónomo | 5,755 s | 8,900 tokens/s | 7,825–10,504 | 11,103 s |
| Segunda consulta | llama.cpp | 5,684 s | 8,037 tokens/s | 6,935–9,434 | 11,741 s |

En este ensayo, con proceso nuevo BMLX produjo el primer token 5,27 s antes y completó la consulta 4,54 s antes. llama.cpp generó más rápido una vez recibido el primer token. En la segunda consulta, llama.cpp empezó 0,07 s antes y BMLX generó un 10,7 % más de tokens por segundo. La diferencia de tiempo total en esa consulta fue de 0,64 s a favor de BMLX. Las velocidades se solapan y dependen de los expertos seleccionados y de las páginas disponibles. Un proceso nuevo no implica que las páginas del SSD hayan salido de la caché del sistema.

En cada ejecución BMLX hizo 35.344 evaluaciones de expertos, con 4.707 pares y 108.576.768 productos de fila de expertos. El control eligió 47 de los 48 tokens de referencia al calcular sus propias predicciones. Es una comparación acotada a este mensaje y a estas dos compilaciones.

[Serie de 24 consultas](pruebas/serie.jsonl) · [Comprobación de las medianas](pruebas/resumen.ps1) · [Referencias de implementación](AVISOS.md)

Para recalcular la tabla sin cargar ningún modelo, ejecuta desde `tools/thinkpad/completo` lo siguiente.

```powershell
.\pruebas\resumen.ps1 | Format-Table
```

Para repetir el ensayo comparativo se necesita también el control opcional `medir-original.exe` de [banco](../banco/LEEME.md). Se construye mediante `..\banco\compilar.ps1 -Pruebas` después de preparar las dependencias de la demo anterior. Indica como raíz del control la carpeta que contiene el subdirectorio `model` con los tres GGUF. Esta dependencia pertenece exclusivamente al lado de llama.cpp de la comparación.

```powershell
.\pruebas\comparar.ps1 -Bmlx .\bmlx.exe -Modelo .\modelo -RaizControl .. -Salida "$env:TEMP\ensayo-qwen4.jsonl"
.\pruebas\resumen.ps1 -Serie "$env:TEMP\ensayo-qwen4.jsonl"
```
