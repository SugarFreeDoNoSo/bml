# Evaluación de la fusión de expertos · 14 de diciembre de 2026

**Decisión.** Mantener la fusión como opción experimental hasta disponer de una comparación integral de generación de Qwen4. El resultado local mide el producto del experto con coincidencia de rutas del 100 %.

## Resultados de CPU

AMD EPYC 9V45, un hilo con afinidad a la CPU lógica 2, Linux x86-64 y GCC 14.2 con `-O3`. Se comparó la evaluación individual de GGML con la evaluación conjunta AVX2 sobre las mismas matrices Q4_K sintéticas de tamaño real y las mismas entradas. El control reutiliza la cuantización de entrada entre Gate y Up.

| Activaciones del mismo experto | GGML, evaluaciones/s | AVX2 fusionado, evaluaciones/s | Cambio de mediana |
|---:|---:|---:|---:|
| 2 | 14 796 | 17 784 | +20,19 % |
| 4 | 15 667 | 20 228 | +29,11 % |
| 8 | 15 822 | 21 608 | +36,57 % |

Cada muestra recorre un banco de 128 copias físicas, equivalente a 216 MiB de pesos. Se descarta la primera pareja de cada tamaño y se calcula la mediana de siete tasas por método. Los datos incluyen las muestras descartadas. La prueba de cuatro hilos confirma la igualdad bit a bit de todas las posiciones de salida con GGML en una ventana completa y un resto de tres filas. Los casos de una a ocho entradas también incluyen expertos mixtos.

Los contadores de caché no estaban disponibles en este entorno. La medición incluye cambios de kernel y de reutilización. No permite atribuir la mejora solo a L1. Tampoco mide tokens/s. La ganancia de una solicitud real depende de cuántas rutas coincidan y de cuánto tiempo ocupe el resto del grafo.

## Estado de la comparación integral

Se preparó un panel de 30 ejecuciones para dos, cuatro y ocho solicitudes. La autenticación de AWS no permitió iniciar la tarea de esta revisión. Los resultados históricos de Qwen4 no se utilizan como si correspondieran al kernel nuevo.

[Procedimiento](../../../tools/qwen4/FUSION.md) · [Muestras originales](evidence/native.txt) · [Medianas recalculables](evidence/native.json)
