# BMLX frente a llama.cpp en este ThinkPad

**16 de diciembre de 2026 · Windows 11 Pro · Intel Core Ultra 5 226V · 16 GB instalados · 4 hilos de CPU**

Para conversar con poca espera elegiría **Qwen3.5 4B**. Para probar BMLX específicamente, usaría ese modelo o Qwen3.5 9B. Ambos permiten ejecutar el producto AVX2 de BMLX y mantener todo el modelo en memoria. De los tres modelos que caben, Bonsai tiene el mayor número de parámetros y fue el más lento.

[Guía de la demo](LEEME.md) · [Ver la comparación en pantalla](pruebas/Comparacion.png) · [Cómo se midió](comparacion/METODO.md)

## Misma compilación, mismos pesos y mismos tokens

La prueba más directa activa o desactiva el operador local de BMLX dentro del mismo ejecutable de llama.cpp. El resto del grafo y los cuatro núcleos son los mismos. En los modelos residentes, **llama.cpp acabó antes en las tres medianas**. En Qwen 4 los resultados son muy cercanos.

| Modelo | BMLX (tokens/s) | llama.cpp (tokens/s) | Cambio con BMLX | Primer token BMLX / llama.cpp | Total BMLX / llama.cpp |
|---|---:|---:|---:|---:|---:|
| [Qwen3.5 4B](comparacion/igual-4B.jsonl) | 12,97 | 13,40 | −3,2 % | 1,98 / 1,69 s | 5,62 / 5,22 s |
| [Qwen3.5 9B](comparacion/igual-9B.jsonl) | 8,49 | 9,30 | −8,7 % | 3,52 / 2,72 s | 9,00 / 7,74 s |
| [Bonsai 2.5 27B](comparacion/igual-27B.jsonl) | 2,54 | 2,67 | −4,9 % | 16,87 / 16,82 s | 35,45 / 34,60 s |
| [Qwen 4 35B-A3B · SSD](comparacion/qwen4-mmap.jsonl) | 7,22 | 7,25 | −0,3 % | 7,07 / 7,49 s | 13,67 / 13,87 s |

Medianas de cuatro turnos por motor y modelo, después del calentamiento. Se utilizó la misma pregunta en español, sin reutilizar el historial. La plantilla dio 54 tokens de entrada en los modelos residentes y 65 en Qwen 4. Ambos motores calcularon sus predicciones, pero para mantener idéntico el trabajo se les dio la misma continuación de 48 tokens. Los tokens/s se calculan sobre los 47 intervalos posteriores al primer token. La carga inicial queda fuera y el tiempo total incluye el procesamiento del mensaje. Los porcentajes se calculan antes del redondeo.

En esta primera serie, llama.cpp terminó antes en los cuatro pares de 4B. Con 9B lo hizo en tres y con Bonsai en dos. En 4B, BMLX registró entre 12,23 y 13,26 tokens/s y llama.cpp entre 12,84 y 16,75. Las diferencias pequeñas merecen cautela. Los resultados miden estas cargas concretas en este equipo.

**Repetición de 4B.** Al verificar el [lanzador de pruebas](comparacion/repetir.ps1) con su [segunda serie independiente](comparacion/serie-20261216-171722-086/igual-4B.jsonl), la mediana subió a 15,05 tokens/s en BMLX y fue de 13,27 en llama.cpp. Se usaron el mismo ejecutable, entrada y continuación. En los ocho pares acumulados, cada motor ganó cuatro en velocidad. llama.cpp empezó antes en los ocho y terminó antes en seis. Las medianas de los ocho turnos por motor fueron **13,22 frente a 13,37 tokens/s**, **1,98 frente a 1,69 s** al primer token y **5,54 frente a 5,22 s** en total, en orden BMLX / llama.cpp. La siguiente tabla de preguntas del chat usa otras entradas.

**Qwen 4 se evaluó por separado.** Se mantuvo el mismo límite de 7,5 GiB para el conjunto de trabajo del proceso y el mismo modelo mapeado desde el SSD. BMLX terminó antes en tres de cuatro pares. La mediana del tiempo al primer token bajó 0,42 s y el tiempo completo bajó 0,21 s. Durante el calentamiento libre BMLX comenzó la lista con «León» y llama.cpp con «Perro». En la continuación común solo divergió una de las 48 elecciones de token. La caché de archivos de Windows influye en esta prueba.

## Las tres preguntas de la demo

Probé una explicación sobre la caché L1, una función de Python y un día en Valparaíso. Cada motor procesó 1014 tokens de salida entre ambos modelos. Medí cada pregunta dos veces en orden inverso, manteniendo la misma continuación y los pesos en RAM. Las columnas con dos valores muestran **BMLX / llama.cpp**.

| Modelo | Tokens por motor | Tokens/s conjuntos | Mediana al primer token | Media por turno | Turnos más rápidos con llama.cpp |
|---|---:|---:|---:|---:|---:|
| Qwen3.5 4B | 510 | 13,40 / 13,57 | 2,49 / 2,10 s | 8,72 / 8,23 s | 4 de 6 |
| Qwen3.5 9B | 504 | 8,23 / 8,43 | 4,97 / 3,51 s | 15,10 / 13,33 s | 6 de 6 |

llama.cpp mostró el primer token antes en los 12 pares. Para calcular la velocidad conjunta se divide el número de intervalos entre tokens por la suma de sus duraciones. Las mediciones del chat en vivo pueden variar según la longitud del texto, la carga del modelo y la reutilización del contexto.

## Los tres modelos que cupieron enteros

| Modelo | Archivo GGUF | Pesos en RAM | Proceso BMLX | Páginas fijadas | RAM libre mínima |
|---|---:|---:|---:|---:|---:|
| [Qwen3.5 4B · Q4_K_S](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/tree/main) | 2,59 GB | 2,40 GiB | 2,63 GiB | 629.752 de 629.752 | 7,38 GiB |
| [Qwen3.5 9B · Q4_K_S](https://huggingface.co/unsloth/Qwen3.5-9B-GGUF/tree/main) | 5,39 GB | 5,01 GiB | 5,23 GiB | 1.314.241 de 1.314.241 | 4,83 GiB |
| [Ternary Bonsai 2.5 27B · Q2_0](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF/tree/main) | 7,67 GB | 7,14 GiB | 7,54 GiB | 1.870.624 de 1.870.624 | 2,56 GiB |

Las columnas de memoria corresponden a la [serie de generación libre](pruebas/resumen.csv), con un modelo a la vez. El proceso incluye los pesos y los búferes del motor. La interfaz y Windows tienen su propio consumo. Los archivos se expresan en GB decimales y la memoria en GiB binarios. Windows confirmó el 100 % de las páginas de los pesos en RAM y fijadas. El proceso registró cero bytes leídos durante la inferencia después de la carga, también en las comparaciones controladas con ambos motores. No se instalaron servicios ni se modificó la memoria virtual del sistema.

El [catálogo oficial de Qwen](https://huggingface.co/models?author=Qwen) consultado muestra Qwen4-35B-A3B y su variante FP8. No encontré un Qwen 4 compatible con esta ruta que entrara en los aproximadamente 10 GiB libres. Incluso la [variante comunitaria TableFree de 3 bits](https://huggingface.co/wolledotai/Qwen4-35B-A3B-TableFree-GGUF) ocupa 15,52 GB, unos 14,45 GiB antes de sumar el contexto y el resto del programa. La [versión Q4_K_M utilizada](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/tree/main) suma 32,90 GB y se mide en su propia prueba con el SSD.

## Por qué importa cómo se compila llama.cpp

La comparación anterior cambia únicamente el operador dentro del mismo proceso AVX2. Hice dos controles adicionales usando la misma revisión de llama.cpp. En cada celda aparece primero **BMLX** y después **llama.cpp**. Los valores son medianas de cuatro respuestas de 48 tokens por motor, con la carga inicial excluida.

| Condiciones | Modelo | Tokens/s | Primer token (s) | Turno completo (s) |
|---|---|---:|---:|---:|
| Mismo binario nativo, pesos sin reorganizar | 4B | 10,92 / 10,30 | 1,72 / 1,46 | 6,03 / 6,09 |
| Mismo binario nativo, pesos sin reorganizar | 9B | 7,47 / 7,14 | 3,29 / 2,60 | 9,59 / 9,19 |
| BMLX AVX2 frente a llama.cpp nativo original | 4B | 16,81 / 10,99 | 1,43 / 1,48 | 4,23 / 5,76 |
| BMLX AVX2 frente a llama.cpp nativo original | 9B | 8,83 / 5,89 | 3,42 / 3,39 | 8,73 / 11,37 |
| BMLX con GGML frente a llama.cpp nativo original | 27B | 2,54 / 2,33 | 17,48 / 14,77 | 35,81 / 35,68 |

Con el binario nativo y la misma disposición de pesos, BMLX generó un 6,1 % más rápido en 4B y un 4,6 % más rápido en 9B. El tiempo hasta el primer token fue mayor en ambos casos. Con 4B el tiempo total quedó muy cerca y con 9B llama.cpp terminó antes.

La diferencia del 53 % en 4B y del 50 % en 9B en las dos configuraciones completas incluye cambios de compilación, de uso de OpenMP y de reorganización de pesos. No se puede atribuir ese porcentaje a la caché L1. Tampoco se deben mezclar tiempos absolutos de series distintas. El propio 4B varió varios tokens por segundo entre sesiones.

## Cuánto aporta el bloque de 32 KiB

En la [serie de generación libre](pruebas/resumen.csv), las tres variantes de BMLX produjeron los mismos 48 tokens dentro de cada modelo. Esta comparación separa el operador sin bloques, el recorrido por bloques con GGML y el recorrido con el producto AVX2 de BMLX. El recorrido por bloques también activa el procesamiento de pares durante la lectura de la entrada.

| Modelo | BMLX sin bloques | BMLX 32 KiB con GGML | BMLX 32 KiB con AVX2 |
|---|---:|---:|---:|
| Qwen3.5 4B | 17,24 | 16,67 | 16,65 |
| Qwen3.5 9B | 8,32 | 9,34 | 8,62 |

Son medianas de cuatro repeticiones en tokens/s. El cambio de signo entre modelos y la variación entre repeticiones impiden atribuir una aceleración general al bloque de 32 KiB. En generación libre, el grafo estándar del 4B y BMLX eligieron por primera vez tokens distintos en la posición 24. Esto motivó el uso de una secuencia común al comparar velocidades. En 9B coincidieron los 48 tokens de esa primera prueba.

El bloque es el presupuesto de pesos por operación. Los [núcleos de rendimiento](../cores.json) tienen 48 KiB de caché L1 de datos cada uno. Aquí se midió tiempo de inferencia. No se usaron contadores de aciertos de L1.

## Verificación y datos

[Cómo repetir las pruebas](comparacion/METODO.md) · [Medianas por motor](comparacion/medianas.csv) · [Cambios relativos](comparacion/comparaciones.csv) · [JSON con las huellas de los registros](comparacion/resumen.json)

[Comprobación del 4B](pruebas/peso-4B.json) · [Comprobación del 9B](pruebas/peso-9B.json) · [Comprobación del 27B](pruebas/peso-27B.json) · [Resultados del chat 4B](comparacion/tarjetas-4B.json) · [Resultados del chat 9B](comparacion/tarjetas-9B.json)

[Vista de resultados](pruebas/Resultados.png) · [Dos respuestas reales](pruebas/Comparacion.png) · [Panel de memoria](pruebas/Memoria9B.png) · [Pruebas de controles](pruebas/ventana.log) · [Pruebas de motores](pruebas/motores.log) · [Pruebas de la conversación](pruebas/interfaz.log)

La demo cambia las proyecciones locales de [BMLX](https://github.com/SugarFreeDoNoSo/bml/tree/8d282f03c5377d9267905bd442ec897361a29a3f/tools/qwen4) dentro de [llama.cpp](https://github.com/ggml-org/llama.cpp/tree/0f8f3d7b93ffb4db5b0ab5b159fe94b13d6593c9). El control con biblioteca limpia usa la misma interfaz de medición. No se probó el sistema distribuido de BMLX. Las conclusiones dependen de esta CPU, estas cuantizaciones y estas preguntas. Las pruebas miden rendimiento y residencia en memoria. La calidad de las respuestas queda fuera de la evaluación.
