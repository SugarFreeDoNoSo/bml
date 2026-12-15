# Evaluación de la fusión de expertos · 14 de diciembre de 2026

**Decisión.** Mantener la fusión AVX2 como opción experimental. Con ocho solicitudes simultáneas alcanzó 7,786 tokens/s agregados y cumplió el umbral exploratorio de +5 % sin empeorar la latencia p95. El caso primario de dos solicitudes quedó en +1,71 %. El control GGML sigue siendo el predeterminado.

## Qwen4 completo en AWS Ohio

Se ejecutó [BMLX 6077a09](https://github.com/SugarFreeDoNoSo/bml/commit/6077a09ceb75bc149f87d6e97817d6fc91bb2894) sobre Qwen4-35B-A3B Q4_K_M en una tarea ECS Fargate con cuatro vCPU, cuatro hilos, 30 GiB de memoria y 130 GiB de disco efímero. El host informó un Xeon Platinum 8259CL con 32 KiB de L1 de datos. La hora de Santiago corresponde al 14 de diciembre. Los registros UTC cruzan la medianoche.

Cada fila compara las mismas solicitudes en la misma tarea. El **control** conserva la ejecución original con GGML. El **plan** agrupa por experto y equilibra el trabajo, pero calcula los productos por separado con GGML. La **fusión** usa el mismo reparto y comparte el desempaquetado mediante AVX2. Las tasas agregadas son las medianas de tres repeticiones con orden rotado. Cada repetición mide 128 tokens en total durante la decodificación. La tasa por solicitud divide el total agregado por el tamaño del lote.

| Solicitudes × pasos | Control tok/s | Plan tok/s | Fusión tok/s | Fusión vs. control | Fusión vs. plan | Fusión por solicitud tok/s |
|---|---:|---:|---:|---:|---:|---:|
| 2 × 64 | 6,399 | 6,393 | 6,509 | +1,71 % | +1,81 % | 3,254 |
| 4 × 32 | 7,082 | 7,142 | 7,291 | +2,96 % | +2,09 % | 1,823 |
| 8 × 16 | 7,395 | 7,392 | 7,786 | +5,28 % | +5,33 % | 0,973 |

### Latencia y procesamiento de la entrada

Cada ronda genera un token por solicitud. Se informa la mediana de tres percentiles 95 de ronda. La preparación del modelo y el procesamiento inicial de los textos quedan fuera del tiempo de decodificación.

| Solicitudes | p95 control ms | p95 fusión ms | Cambio p95 | Prefill control s | Prefill fusión s |
|---:|---:|---:|---:|---:|---:|
| 2 | 319,600 | 313,102 | −2,03 % | 7,407 | 7,211 |
| 4 | 572,452 | 557,383 | −2,63 % | 14,395 | 13,694 |
| 8 | 1 100,421 | 1 045,367 | −5,00 % | 23,102 | 21,539 |

Con ocho solicitudes la mejora de tasa por repetición frente al control fue +3,96 %, +6,43 % y +5,30 %. El p95 de una muestra de 16 rondas equivale a su máximo. La primera repetición fusionada registró 1 262,786 ms. El control registró 83, 40 y 8 fallos mayores de página en su primera repetición para 2, 4 y 8 solicitudes respectivamente. Se conservaron todas las mediciones. Conviene validar el resultado de ocho solicitudes con más rondas, otra instancia y textos distintos antes de cambiar el valor predeterminado. La comparación entre tamaños también cambia la longitud y los textos. Para estimar el efecto de la fusión hay que comparar dentro de cada fila.

### Trabajo compartido durante la decodificación

Cada repetición medida suma 40 960 evaluaciones de experto, dadas por 128 tokens × 40 capas × 8 expertos. Los recorridos evitados son la diferencia entre el número de evaluaciones y el número de grupos incluidos los de una sola entrada.

| Solicitudes | Evaluaciones en grupos de al menos dos | Recorridos evitados | Ahorro lógico | Evaluaciones por hilo |
|---:|---:|---:|---:|---|
| 2 | 8 496 | 4 248 | 10,37 % | 10 240 en cada hilo |
| 4 | 13 890 | 8 672 | 21,17 % | Entre 10 239 y 10 241 |
| 8 | 22 538 | 15 177 | 37,05 % | 10 240 en cada hilo |

La tasa aumentó a medida que hubo más oportunidades de compartir trabajo. Estos conteos miden recorridos lógicos del experto. El host denegó acceso a los tres contadores de caché en las 30 ejecuciones. La prueba no permite cuantificar los bytes de DRAM ahorrados ni atribuir el cambio a aciertos de L1.

### Integridad y reproducción

- Se completaron 27 mediciones y tres calentamientos. Se verificaron 3 708 identificadores, incluidos 140 primeros tokens de prefill. Los 3 568 tokens de decode incluyen 112 de calentamiento y 3 456 medidos. Los IDs y las máscaras de fin de generación coincidieron con el control de igual tamaño y longitud. Los 130 IDs del control de dos solicitudes y 64 pasos también coincidieron con la [prueba anterior](../qwen4-l1-simd/RESULTS.md).
- Se conservaron las posiciones de los pesos, la correspondencia de rutas y la distribución por hilo. El banco de 18 119 393 280 bytes, sus 68 paquetes, el núcleo y el DAG se comprobaron antes de ejecutar. La inferencia utilizó los artefactos BMLX y el selector portable con EOG suprimido.
- El primer intento se detuvo durante la descarga al proyectar que excedería el tiempo límite. En el segundo se modificó solo la obtención de los dos archivos grandes. Se usaron rangos HTTP de 128 MiB, hasta 12 solicitudes en paralelo para el segundo archivo y 5 para el tercero. Se exigieron respuesta 206 y rango exacto antes de escribir cada segmento. Después se verificaron las tres sumas SHA-256. El reintento terminó la descarga a los 237 s, con compilación del binario en paralelo. La conversión comenzó a los 293 s y el lanzador residente se inició a los 1 193 s. La carga interna del banco tardó 111,908 s.
- La tarifa estimada de cada tarea fue USD 0,31248/h, incluyendo IPv4 y 110 GiB de almacenamiento adicional. Desde el inicio de descarga de imagen hasta la detención, el primer intento consumió 609 s y el segundo 2 363 s, redondeados hacia arriba. El total estimado es USD 0,25797 antes de registros e impuestos. La tarea final salió con código 0. Se retiraron el clúster temporal, el rol y su política, el grupo de seguridad y el grupo de registros. ECS aceptó la eliminación de la definición y quedaron cero tareas en ejecución o pendientes.

Desde la raíz del repositorio se puede reproducir la validación sin descargar el modelo.

```sh
python3 tools/qwen4/fused_report.py openspec/changes/qwen4-fused-simd/evidence/ohio.txt
python3 -m unittest discover -s tools -p 'test_qwen4_fused.py'
```

[Registro de las 30 ejecuciones](evidence/ohio.txt) · [Resultados por lote](evidence/ohio.json) · [Metadatos y costos](evidence/execution.json) · [Procedimiento del panel](../../../tools/qwen4/FUSION.md)

## Resultados de CPU

AMD EPYC 9V45, un hilo con afinidad a la CPU lógica 2, Linux x86-64 y GCC 14.2 con `-O3`. Se comparó la evaluación individual de GGML con la evaluación conjunta AVX2 sobre las mismas matrices Q4_K sintéticas de tamaño real y las mismas entradas. El control reutiliza la cuantización de entrada entre Gate y Up.

| Activaciones del mismo experto | GGML, evaluaciones/s | AVX2 fusionado, evaluaciones/s | Cambio de mediana |
|---:|---:|---:|---:|
| 2 | 14 796 | 17 784 | +20,19 % |
| 4 | 15 667 | 20 228 | +29,11 % |
| 8 | 15 822 | 21 608 | +36,57 % |

Cada muestra recorre un banco de 128 copias físicas, equivalente a 216 MiB de pesos. Se descarta la primera pareja de cada tamaño y se calcula la mediana de siete tasas por método. Los datos incluyen las muestras descartadas. La prueba de cuatro hilos confirma la igualdad bit a bit de todas las posiciones de salida con GGML en una ventana completa y un resto de tres filas. Los casos de una a ocho entradas también incluyen expertos mixtos.

Los contadores de caché no estaban disponibles en este entorno. La medición incluye cambios de kernel y de reutilización. No permite atribuir la mejora solo a L1. Tampoco mide tokens/s. La ganancia de una solicitud real depende de cuántas rutas coincidan y de cuánto tiempo ocupe el resto del grafo.

[Procedimiento](../../../tools/qwen4/FUSION.md) · [Muestras originales](evidence/native.txt) · [Medianas recalculables](evidence/native.json)
