# Qwen4 con expertos precompilados y carga directa desde S3

Ensayo en Ohio el 14 de diciembre de 2026. El [código medido](https://github.com/SugarFreeDoNoSo/bml/commit/cf83f567cbdee6245c232f05febcbb1cca11cf1c) separa la compilación, la publicación y la inferencia para Qwen4-35B-A3B Q4_K_M. El modelo y el backend están fijados en la [guía de reproducción](../../../../tools/qwen4/README.md).

La mediana de las tres cargas desde S3 fue de **45,89 s**, frente a 81,22 s para repartir los bloques por TCP. La diferencia fue de 35,33 s por arranque (43,5 %). El resultado compara tres grupos de S3 con un control TCP. Para esta prueba conviene reutilizar los bloques si se reinicia el despliegue con frecuencia.

## Preparación por versión y topología

| Etapa | Tiempo |
|---|---:|
| Leer el GGUF verificado, empaquetar y escribir los objetos | 70,33 s |
| Volver a leer, calcular SHA-256 y crear el manifiesto | 64,74 s |
| Publicar los objetos y al final el manifiesto | 64,06 s |
| **Total medido una vez** | **199,13 s** |

La [traza de preparación](preparation.txt) comienza con el modelo ya descargado y verificado y los ejecutables ya construidos. La compilación produce datos BMLX para los kernels del worker. No genera código de máquina por experto. Se conservaron los 18.119.393.280 bytes de pesos cuantizados. Las cabeceras de 30.720 registros y 68 bloques suman 985.216 bytes. El manifiesto ocupa 8.124 bytes. El límite de 256 MiB incluye cabeceras. Cada destino recibe 16 bloques de 455 proyecciones y uno de 400.

## Arranques independientes

| Grupo | Arranque hasta el último JOIN | Carga de expertos | Total desde ECS | Caudal útil agregado |
|---|---:|---:|---:|---:|
| [S3 1](s3-1.txt) | 16,21 s | 45,88 s | 62,08 s | 3,16 Gbit/s |
| [S3 2](s3-2.txt) | 17,69 s | 45,89 s | 63,58 s | 3,16 Gbit/s |
| [S3 3](s3-3.txt) | 20,15 s | 45,90 s | 66,05 s | 3,16 Gbit/s |
| [TCP](tcp.txt) | 16,77 s | 81,22 s | 97,99 s | 1,78 Gbit/s |

La mediana desde la creación de las tareas fue de 63,58 s para S3. Para calcular la amortización en tiempo se divide la preparación única de 199,13 s por el ahorro de 35,33 s por carga. Redondeando al entero superior, el punto de equilibrio estimado es de 6 arranques completos del mismo banco, suponiendo que se repitan estos tiempos. El cálculo excluye las esperas de aprovisionamiento y el almacenamiento entre pruebas.

Se mantuvo un único coordinador m7i-flex.large de dos vCPU con los GGUF en un volumen gp3 en Ohio. En cada arranque se crearon cuatro tareas Fargate nuevas de 1 vCPU y 8 GiB, con un hilo de cálculo por worker. Cada tarea obtuvo el ejecutable y las bibliotecas mediante un paquete con SHA-256 fijado. Ese paquete de 14.728.679 bytes se sirvió desde el host del coordinador en la red privada y no contiene pesos. Se ejecutaron primero los tres grupos S3 y al final el control TCP con los mismos binarios y límites. La ubicación física de las tareas y el estado de la caché del host pueden cambiar entre pruebas.

La columna de arranque mide desde la creación de las tareas en ECS hasta la última conexión. El coordinador abre el GGUF en paralelo con parte del aprovisionamiento. La carga mide desde la señal de inicio, después del último JOIN, hasta validar todos los acuses. El total desde ECS incluye las dos etapas. Los tiempos de ECS y el host proceden de relojes distintos. El tiempo de carga se midió íntegramente con el reloj monotónico del coordinador. El caudal efectivo cuenta los 18.120.378.496 bytes de datos con sus cabeceras divididos por el tiempo de carga. Incluye verificación y reconstrucción y no mide el máximo del enlace.

Los grupos S3 reutilizaron el mismo hash. Cada tarea hizo un GET del manifiesto y 17 GET de sus propios objetos, 4.530.094.624 bytes de bloques por worker. El campo get_s incluye aperturas y lecturas del SDK. La verificación y el envío por socket local se solapan con el consumo de las matrices en C++. Para la inicialización de pesos, el coordinador envió una asignación y el identificador del manifiesto, sin transmitir las matrices. La cifra de bytes del coordinador corresponde a la ruta del programa, sin instrumentación de paquetes. El tráfico de inferencia siguió por TCP.

## Generación y controles

El primer grupo de S3 y el control TCP ejecutaron un calentamiento de ocho pasos y tres repeticiones de 64 pasos para dos secuencias simultáneas. Las otras dos cargas terminaron tras el calentamiento. La primera predicción de cada texto se obtiene al procesar el prompt y queda fuera del contador de generación.

| Origen de pesos | Prefill medio | Pasos generados totales | Tiempo de generación | Tokens/s totales | Tokens/s por texto |
|---|---:|---:|---:|---:|---:|
| S3 1 | 8,27 s | 384 | 83,013 s | 4,626 | 2,313 |
| TCP | 8,58 s | 384 | 84,884 s | 4,524 | 2,262 |

Variación relativa de S3 frente a TCP en generación, 2,25 %. El cambio interviene en la carga inicial y los kernels de los expertos son los mismos. El ensayo con dos textos no determina la velocidad sostenida en contextos de 1.024 o 2.048 pasos. Coincidieron los 65 identificadores de cada texto en las tres repeticiones y los prefijos del calentamiento. No se cotejaron los logits completos en esta ronda.

## Costes del ensayo

El [registro de Ohio](ohio.json) contiene las tarifas utilizadas, fechas, hashes de los binarios, tiempos del coordinador y comprobaciones de cierre. Estimación de USD 0,107 para la ronda, incluidos unos USD 0,0006 de [S3](https://aws.amazon.com/s3/pricing/). El despliegue máximo de cómputo, almacenamiento de bloque e IPv4 se estimó en USD 0,452/h. Para S3 se usaron 69 PUT y 216 GET de aplicación y el tamaño final desde el primer objeto hasta el borrado. No se incluyen operaciones de administración, posibles reintentos, impuestos ni créditos. Es una aproximación, pendiente de conciliación con la factura. Las 16 tareas salieron con código cero. Se retiraron las instancias, los objetos y el bucket de prueba junto con los demás recursos temporales. Para desplegar el banco de forma persistente hay que publicarlo en un bucket de servicio.
