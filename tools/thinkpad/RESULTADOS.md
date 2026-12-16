# BMLX y caché L1 en el ThinkPad

**16 de diciembre de 2026 · Windows 11 Pro · Intel Core Ultra 5 226V · 16 GB · CPU**

**Mantendría el control de BMLX como predeterminado.** Con una consulta, AVX2 y bloques de 32 KiB dieron 9,84 tokens/s frente a 9,64 del control. Con dos consultas y 64 pasos, esa variante fue la más rápida al sumar los tiempos de las tres ejecuciones. La ventaja fue de un 4,0 % y varió de una repetición a otra. La probaría como opción, sin asegurar una mejora estable.

## Cuánta memoria hace falta

[Qwen4-35B-A3B Q4_K_M](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/tree/main) funcionó completo mediante archivos mapeados en el SSD. Los pesos suman 32,90 GB y solo el banco de expertos ocupa 16,875 GiB. La adaptación de Windows usa el operador local de BMLX sobre las matrices GGUF. La configuración íntegramente residente del proyecto supera la capacidad física de este equipo.

Con una consulta el proceso llegó a **6,57 GiB**. Con dos consultas de 64 pasos llegó a **10,15 GiB** y Windows informó apenas **71 MiB disponibles** en una de las muestras. Para trabajar con otras aplicaciones abiertas, usaría una sola consulta. En el primer recorrido del panel de dos consultas largas, antes de repetir los mismos textos, se midieron **5,67 tokens/s agregados**. Las repeticiones posteriores pueden aprovechar páginas que permanecen en RAM.

[Ternary Bonsai 2.5 27B Q2_0](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF) ocupa 7,67 GB en disco. El proceso alcanzó **7,31 GiB**. Su arquitectura densa requiere un adaptador específico para las proyecciones y el producto Q2_0 de GGML.

## Generación de texto

Mediana de tres ejecuciones en tokens/s agregados. El control de BMLX tiene el recorrido por bloques desactivado. Se fija el proceso a los cuatro núcleos de rendimiento. Cada uno dispone de 48 KiB de L1 de datos. Las celdas vacías indican combinaciones que no se midieron.

| Modelo y carga | llama.cpp original | BMLX control | 16 KiB GGML | 16 KiB AVX2 | 32 KiB AVX2 |
|---|---:|---:|---:|---:|---:|
| [Qwen4 · 1 consulta × 32 pasos](individual.csv) | | 9,64 | 9,47 | | 9,84 |
| [Qwen4 · 2 consultas × 8 pasos](qwen.csv) | 15,73 | 16,57 | 16,57 | 16,19 | 16,39 |
| [Qwen4 · 2 consultas × 64 pasos](sostenida.csv) | | 11,99 | 13,84 | | 12,43 |
| [Bonsai · 2 consultas × 16 pasos](bonsai.csv) | 2,23 | 2,20 | 1,89 | | |

Las longitudes y los modelos cambian entre filas. Las comparaciones válidas son entre variantes de la misma fila. El panel de Bonsai coincidió con la descarga de Qwen4. La caída del 14,2 % que se observó con los bloques de 16 KiB en Bonsai debe interpretarse con esa limitación.

### Qwen4 con dos consultas de 64 pasos

| Variante | Prueba 1 | Prueba 2 | Prueba 3 | Mediana | Tasa agrupada | Mediana del p95 de ronda |
|---|---:|---:|---:|---:|---:|---:|
| Control | 10,97 | 11,99 | 14,08 | 11,99 | 12,21 | 208 ms |
| 16 KiB GGML | 14,14 | 9,21 | 13,84 | 13,84 | 11,92 | 171 ms |
| 32 KiB AVX2 | 14,69 | 11,43 | 12,43 | 12,43 | 12,71 | 208 ms |

**La elección cambia según cómo se resuman las tres ejecuciones.** Con 16 KiB y GGML la mediana subió un 15,4 %, pero al dividir los 384 tokens por la suma de los tres tiempos la tasa bajó un 2,4 %. En la segunda ejecución el p95 llegó a 746 ms. El control también tuvo una primera pasada con muchos más fallos de página que las siguientes. Los registros incluyen fallos blandos y duros. No permiten atribuir la variación a una causa única.

El resultado de AVX2 con 32 KiB fue +3,7 % por mediana y +4,0 % al agrupar tiempos. Con un solo texto, su p95 subió de 115 a 132 ms. Las series son pequeñas y no justifican cambiar la configuración general.

## Qué mejora en el kernel

En el [barrido de 64 expertos](experts.csv), con los pesos de la primera capa en RAM y dos activaciones sintéticas que usan siempre el mismo experto, el rendimiento aumentó un 18,2 % con AVX2 a 32 KiB. Al [repetir el barrido sin descargas](repeticion-20261216-153222/experts.csv), el aumento fue del 13,9 %. Los resultados coincidieron bit a bit con el control. En el segundo barrido, 16 KiB con GGML consiguió un 14,2 % en ese mismo caso.

El enrutamiento real de Qwen4 produjo **2.364 pares en 40.960 evaluaciones** durante los 64 pasos. Solo el 11,5 % de las evaluaciones formó parte de un par. La oportunidad de releer pesos del mismo experto es mucho menor que en la prueba aislada. Se midieron tiempos y cobertura de las rutas de cálculo. No se midieron los aciertos físicos de L1.

## Validación y reproducción

* Se verificaron los cuatro GGUF por SHA-256. Se probaron siete tamaños de bloque y la paridad de GGML y AVX2 en Q4_K puro y mixto con Q5_K. Pasaron también las [ocho pruebas del proyecto](tests.log).
* Coincidieron los identificadores de los tokens entre variantes dentro de cada serie. En las series corta de Qwen4 y de Bonsai se incluyó llama.cpp original. En las otras dos se usó BMLX sin bloques como referencia. Los prompts son continuaciones de texto sin plantilla de chat. El primer texto de Qwen4 continuó con «un destino turístico muy popular» y mencionó Santiago más adelante. La coincidencia entre variantes verifica la ejecución, sin evaluar la calidad de las respuestas.
* Los archivos [individual](individual.jsonl), [corta](qwen.jsonl), [sostenida](sostenida.jsonl) y [Bonsai](bonsai.jsonl) contienen los datos por ejecución, incluidos los calentamientos con `rep=0`. Los CSV excluyen esos calentamientos.
* [Método, código y comandos para repetir las pruebas](METODO.md). Los cuatro archivos de esta prueba suman 40,57 GB decimales y se descargan por separado. Los procesos finalizaron y se liberó la RAM.
