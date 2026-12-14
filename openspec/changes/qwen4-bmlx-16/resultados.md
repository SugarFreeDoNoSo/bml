# Qwen4-35B-A3B en 16 workers BMLX

Ver también la [comparación con cuatro workers monohilo](comparacion.md) con la misma capacidad total de CPU y memoria.

**Ohio, 14 de diciembre de 2026 UTC.** En una secuencia de 64 pasos se midieron **3,4513 tokens/s** con el GGUF real Q4_K_M. Se hicieron dos despliegues sucesivos de 16 tareas, con un coordinador EC2 común. El piloto mide generación de texto greedy en contexto corto.

## Medición

| Prompt | Pasos medidos | Prefill en s | Decode en s | Tokens/s | Dentro del operador BMLX en s |
|---|---:|---:|---:|---:|---:|
| Inglés, 5 tokens, repetición 1 | 8 | 1,452898 | 2,292442 | 3,4897 | 0,342755 |
| Inglés, 5 tokens, repetición 2 | 8 | 1,527675 | 2,324946 | 3,4409 | 0,344592 |
| Inglés, 5 tokens, repetición 3 | 8 | 1,473765 | 2,317130 | 3,4525 | 0,344326 |
| Español, 23 tokens | 64 | 7,509367 | 18,543570 | 3,4513 | 2,825242 |

El primer prompt fue «The capital of Chile is» y el segundo «Los primeros cien números primos son 2, 3, 5, 7, 11,». Después del segundo, el modelo continuó con 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71 y 73. Es una continuación de texto sin plantilla ni evaluación de calidad conversacional.

Cada secuencia parte de un estado nuevo. La selección del primer ID se incluye en el tiempo de procesamiento del prompt. Los pasos posteriores incluyen el avance de las 40 capas, sincronización, lectura de logits y argmax. El reloj excluye la tokenización, creación de contexto, el formateo de la salida y las comprobaciones externas de la referencia. La tasa conjunta de las tres muestras cortas es 24 / 6,934518 = 3,4609 tokens/s. En el caso de 64 pasos, el prompt y el decode sumaron 26,052937 s con pesos ya residentes. Solo hubo una muestra de esa longitud.

La preparación tuvo su propio costo. Con los GGUF ya descargados, el empaquetado y reparto a partir de la incorporación de los 16 workers tardó 53,20 y 53,92 s respectivamente. El RSS máximo registrado en un worker justo después de cargar fue de 1.116.300 KiB. Cada tarea recibió 1.133.998.080 bytes de pesos con cabeceras, correspondientes a 640 expertos. En cada despliegue se realizó un calentamiento de nueve posiciones de salida antes de cronometrar las muestras.

## Corrección y atribución

- En cada prompt se compararon las primeras nueve posiciones del calentamiento contra el modo local del mismo GGUF. En las 18 posiciones hubo igualdad de argmax y error absoluto máximo cero sobre 248.320 logits por posición. Es una comparación de ejecución con kernels compartidos. No comprueba la exactitud frente al checkpoint BF16.
- Los 16 workers respondieron en cada corrida. En el ensayo largo hubo 27.840 evaluaciones remotas contando el prompt y 20.480 durante el decode. Cada paso exigió 320 respuestas. El prefijo de IDs de la medición coincide con el calentamiento. No se calcularon logits de referencia para los 56 pasos finales.
- El backend de llama.cpp ejecutó el resto del grafo y proporcionó kernels GGML. El operador BMLX ejecutó en Fargate las proyecciones gate/up, SwiGLU y down de todos los expertos enrutados en las 40 capas. La ruta de referencia local sirvió para comprobar los resultados, sin un control de caché y calentamiento que permita atribuirle una aceleración comparable.
- Durante el decode largo, el operador BMLX ocupó un 15,24 % del tiempo, 44,14 ms por paso. Esa medida conjunta incluye transferencia, espera y cálculo remoto. Quedaron unos 245,60 ms por paso fuera de ese operador. Como cota ideal, eliminar su tiempo completo sin alterar el resto daría 4,07 tokens/s. Conviene perfilar primero la atención, el experto compartido, la cabeza de salida y los fallos de página del coordinador.

## Entorno y reproducción

El coordinador fue un m7i-flex.large de 2 vCPU y 8 GiB. Cada tarea Fargate Linux x86-64 tuvo 0,25 vCPU y 2 GiB. El total simultáneo fue de 6 vCPU y 40 GiB incluida la coordinación. Se usó una zona, tráfico privado y 16 tareas a la vez. En la segunda prueba se empleó el mismo código del worker y se extendió el ejecutable del coordinador para el caso de 64 pasos.

Consultar [las instrucciones](../../../tools/qwen4/README.md), [la evidencia breve](traces/summary.json) y [la evidencia de 64 pasos](traces64/summary.json). Se conservan también los registros de cada referencia y ejecución distribuida. Los espacios al final de línea se eliminaron para Git. Los IDs preservan los tokens de espacio.

## Costo estimado y cierre

La configuración activa cuesta aproximadamente USD 0,51 por hora. Se usaron las tarifas de Ohio con IPv4 pública para descargar los artefactos, gp3 de 60 GiB y un supuesto de 500 MiB/s durante toda la prueba. Se cuentan 950 s para el coordinador y 4.257,82 segundos-tarea de Fargate sumando las dos tandas, desde creación hasta detención. La estimación arroja USD 0,062 antes de créditos e impuestos, redondeada a USD 0,06. Es una estimación de infraestructura y no una conciliación de la factura.

Las 32 tareas terminaron con código 0. Se terminó el coordinador, se eliminó el disco y se retiraron el grupo de seguridad, el rol, su política y el perfil temporales. Se desregistró la definición de tarea y AWS aceptó su eliminación. El clúster preexistente se conservó. [Configuración, recuentos y huellas](ohio.json).
