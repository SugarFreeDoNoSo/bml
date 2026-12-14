# Qwen4 en AWS Ohio · 14 de diciembre de 2026

**Decisión.** Conservar el control GGML de BMLX como predeterminado. El mejor cambio de mediana fue +0,30 % con bloques de 16 KiB sin emparejamiento. La variación del propio control supera esa diferencia y ninguno de los candidatos alcanzó el umbral exploratorio de +5 %. Los productos SIMD nuevos y la agrupación quedan disponibles para experimentos.

## Comparación principal

Qwen4-35B-A3B Q4_K_M en una tarea ECS Fargate Linux x86-64 con Intel Xeon Platinum 8259CL, L1D de 32 KiB, cuatro vCPU, 30 GiB de RAM y 130 GiB de disco efímero. Un nodo con cuatro hilos, banco de expertos compartido y un contexto nuevo por caso. Se usó el DAG integral con selector portable y sin GGUF en inferencia. GGML ya emplea SIMD en el control. La ejecución usa la [revisión 6bce0b8](https://github.com/SugarFreeDoNoSo/bml/commit/6bce0b8bb37e2c8aa1fd131ecb2affd78e450554).

Dos textos en español de 34 y 22 tokens. Tres repeticiones alternadas de 64 pasos por texto, EOG suprimido, mismo prefill por bloques de ocho. La tasa es la suma de 128 tokens de decode por repetición dividida por el tiempo de pared de decode. Se informa la mediana de las tres tasas y la mediana de los tres p95 de ronda. Una ronda genera dos tokens, uno por solicitud. Los porcentajes usan cifras sin redondear.

| Variante | Rep. 1 | Rep. 2 | Rep. 3 | Mediana tok/s | Cambio | p95 ms | Prefill mediano s |
|---|---:|---:|---:|---:|---:|---:|---:|
| Control GGML | 6,365 | 6,283 | 6,384 | 6,365 | referencia | 321,23 | 7,426 |
| Reutilizar la entrada de Gate y Up | 6,365 | 6,398 | 6,360 | 6,365 | −0,004 % | 320,88 | 7,417 |
| 16 KiB, GGML sin emparejar | 6,384 | 6,316 | 6,388 | 6,384 | +0,30 % | 320,83 | 7,391 |
| 16 KiB, GGML emparejado | 6,261 | 6,296 | 6,260 | 6,261 | −1,63 % | 325,01 | 7,455 |
| 16 KiB, AVX2 emparejado | 6,276 | 6,239 | 6,308 | 6,276 | −1,40 % | 325,75 | 7,513 |
| 16 KiB, AVX-512 emparejado | 5,994 | 6,028 | 5,992 | 5,994 | −5,83 % | 336,99 | 7,800 |

Se seleccionó 16 KiB antes de medir. Todos los recorridos por bloques reutilizan la entrada cuantizada. Para aislar el efecto del producto, la comparación adecuada es entre las tres filas emparejadas. Frente al GGML emparejado, AVX2 varió +0,24 % y AVX-512 −4,27 %. La primera repetición larga del control registró 381 fallos mayores de página durante decode. El resto de las pruebas largas registró cero. Se conservaron todas las repeticiones. Al dividir los 384 tokens por el tiempo acumulado, el control da 6,343 tok/s y reutilizar la entrada da 6,374 tok/s. El orden de las primeras posiciones depende del resumen estadístico.

## Reutilización y tamaño

Cada matriz de experto ocupa 576 KiB. La opción de 16 KiB recorre como máximo 16 128 bytes de pesos por bloque, con 14 filas de Gate o Up y 56 de Down. Se mantienen los 68 paquetes de transporte de hasta 256 MiB.

Con dos solicitudes, el contador suma 5 132 pares en ocho rondas y 8 923 en 64 rondas, incluyendo el prefill en ambos casos. Los prefijos coinciden. Suponiendo las mismas rutas en la parte común, las 56 rondas adicionales aportan 3 791 pares entre 35 840 evaluaciones. El 21,16 % de las evaluaciones pertenece a un par. Si cada segunda lectura aprovecha completamente la primera, la oportunidad es el 10,58 % de los bytes de pesos de expertos de ese tramo. Ambos productos se siguen calculando. No se midieron aciertos de L1, tráfico real a DRAM ni frecuencia efectiva de la CPU.

### Barrido exploratorio de ocho rondas

Cada celda es una sola tasa agregada en tok/s con dos solicitudes y emparejamiento habilitado. El calentamiento se excluye de la comparación principal.

| KiB | GGML | AVX2 | AVX-512 |
|---:|---:|---:|---:|
| 4 | 6,276 | 5,780 | 6,014 |
| 8 | 6,340 | 6,297 | 5,992 |
| 12 | 6,354 | 6,287 | 5,973 |
| 16 | 6,265 | 6,235 | 6,057 |
| 24 | 5,844 | 6,247 | 6,068 |
| 32 | 6,271 | 6,327 | 5,910 |
| 48 | 6,357 | 6,197 | 6,003 |

| Solicitudes | Control | 16 KiB GGML | 16 KiB AVX2 | 16 KiB AVX-512 |
|---:|---:|---:|---:|---:|
| 1 | 4,478 | 5,068 | 5,042 | 4,890 |
| 4 | 6,982 | 6,749 | 7,043 | 6,623 |

En decode con una solicitud no hay segunda fila para emparejar. Su control tuvo un p95 de 401 ms frente a una mediana de 198 ms. Con cuatro solicitudes, el control registró 31 fallos mayores de página. Estas mediciones cortas no bastan para seleccionar un tamaño o estimar una mejora estable. El siguiente experimento más informativo sería evaluar un producto que desempaquete cada vector de pesos una sola vez para dos activaciones y mida el reparto por hilo. El recorrido actual vuelve a leer el bloque para la segunda activación.

## Integridad, arranque y costo

- Las 48 ejecuciones completaron 2 816 tokens de decode. Al incluir el primer token de cada secuencia se comprobaron 2 916 IDs. Todos coincidieron contra su control para el mismo número de solicitudes y longitud. Los 130 IDs de las dos solicitudes largas coincidieron además con el [control histórico](../optimize-qwen4-bmlx/evidence/timed-4.txt). Esto verifica los tokens observados. La prueba sintética adicional verificó los vectores de salida bit a bit contra GGML para los siete tamaños.
- La compilación del binario se solapó con la descarga. A los 701 s terminó la descarga y comenzó la comprobación y conversión. A los 1 587 s arrancó el lanzador residente, después de generar y verificar el banco, el núcleo y el DAG. El temporizador interno de carga del banco marcó 118,564 s para 18 119 393 280 bytes. Las fases de arranque y prefill se excluyen de la tasa.
- Una tarea sin servicios persistentes ni S3 nuevo. La tarifa horaria estimada fue USD 0,31248 por cuatro vCPU, memoria, 110 GiB adicionales e IPv4. Desde el inicio de descarga de la imagen hasta la detención transcurrieron 2 650 s redondeados hacia arriba, unos USD 0,230. Es una estimación de infraestructura, sin impuestos ni ingestión de registros. La tarea terminó con código 0 y se solicitó la eliminación de la definición. Se retiraron el grupo de seguridad, los registros de CloudWatch y el rol de ejecución con su política.

[Procedimiento y límites](../../../tools/qwen4/L1.md) · [Metadatos](evidence/meta.json) · [Trazas de cada ejecución](evidence/trials.jsonl) · [Resultados recalculables](evidence/results.json)
