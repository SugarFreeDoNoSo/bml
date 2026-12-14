# Medición de Qwen4 con el grafo Rust

Ohio, 14 de diciembre de 2026. [Cómo construir y ejecutar](../../../../tools/qwen4/DAG.md). Los archivos de entrada son Qwen4-35B-A3B Q4_K_M de la revisión fijada del piloto. El control y las variantes usan BMLX sin leer GGUF en inferencia.

## Compilación y publicación

El [programa generado](graph.dag) contiene 243 operaciones. Hay una entrada, una operación PLE en la capa 1, 30 bloques de atención recurrente, 10 de QSA, 40 grupos de expertos, 80 mezclas, 80 combinaciones residuales y una cabeza de salida. Cada operación se convierte en un subgrafo del backend de CPU. Este conteo no corresponde al número de kernels individuales.

| Etapa de preparación | Tiempo en segundos |
|---|---:|
| Compilar el banco MoE | 69,347 |
| Sellar y verificar el banco | 64,882 |
| Crear la imagen intermedia de 762 tensores | 58,492 |
| Generar el DAG con el binario Rust desde el índice de la imagen | 0,047 |
| Publicar 68 fragmentos MoE y manifiesto | 65,992 |
| Publicar 56 fragmentos del grafo y manifiesto | 205,193 |

Los 47 ms incluyen leer el índice, identificar operaciones y asignar fragmentos. Excluyen una conversión de pesos y la construcción de grafos dinámicos durante la inferencia. El inventario de S3 registró 126 objetos, 32.897.422.931 bytes en total, con un máximo de 268.435.456 bytes por objeto.

## Diseño de la comparación

La EC2 m7i-flex.large, dos vCPU, 8 GiB de RAM y gp3 de 110 GiB a 500 MiB/s, aloja el planificador y los procesos de grafo. Cada variante recibe cuatro tareas nuevas de Fargate de una vCPU y 8 GiB, con un hilo de expertos por tarea. Se compara el constructor de capas anterior con el DAG de Rust en uno o dos procesos. Los tres casos usan el mismo cargador S3, pesos, kernels, parámetros y banco de expertos. Cada proceso crea su propio archivo temporal a partir de GET con verificación de integridad.

La partición separa las capas 0–19 y 20–39. Los procesos comparten los sockets TCP de los expertos por turnos y se comunican directamente mediante un socket Unix. Terminar la primera etapa es un requisito para comenzar la segunda en el mismo lote. Este ensayo no mide una tubería de varios lotes en vuelo ni la red entre dos máquinas de grafo.

Se usaron los textos 1 y 2 de la suite en español con 34 y 22 tokens de entrada respectivamente, 8 pasos de calentamiento y tres repeticiones de 64 pasos por solicitud. Los tokens/s agregados son 384 divididos por la suma de los segundos de decode. El valor con prefill incluye un token inicial adicional por respuesta y usa 390 tokens. La carga del modelo y las esperas de aprovisionamiento se excluyen de ambas métricas.

## Generación

| Variante | Tokens/s de las tres repeticiones | Agregado | Por texto | Con prefill | Cambio agregado vs. control |
|---|---:|---:|---:|---:|---:|
| Constructor anterior | 4,523 / 4,552 / 4,359 | 4,476 | 2,238 | 3,450 | 0,00 % |
| Rust, un proceso | 4,451 / 4,531 / 4,503 | 4,495 | 2,247 | 3,457 | 0,41 % |
| Rust, dos procesos, espera activa | 1,660 / 1,670 / 1,702 | 1,677 | 0,839 | 1,321 | -62,54 % |
| Rust, dos procesos, espera bloqueante | 4,174 / 4,166 / 4,164 | 4,168 | 2,084 | 3,234 | -6,90 % |

Cada solicitud aporta el mismo número de pasos. La velocidad por texto es la mitad de la agregada. Las repeticiones usaron el mismo grupo de tareas dentro de cada variante. El orden real fue control, dos procesos con espera activa, un proceso y dos procesos con espera bloqueante. Se usan cuatro grupos independientes de Fargate. Las diferencias pequeñas entre variantes pueden deberse a variación de la infraestructura. No se calculó significación estadística.

| Variante | GET, verificación y escritura por proceso, s | Banco de expertos, s | Inicio a RESIDENT, s | Primer prefill, s |
|---|---:|---:|---:|---:|
| Constructor anterior | 148,69 | 46,05 | 228,50 | 14,38 |
| Rust, un proceso | 148,87 | 45,77 | 227,65 | 9,09 |
| Rust, dos procesos, espera activa | 146,70 / 35,11 | 46,20 | 231,05 | 35,56 |
| Rust, dos procesos, espera bloqueante | 145,67 / 35,10 | 45,61 | 233,16 | 12,49 |

Los tiempos del grafo en pareja se superponen. La señal a los expertos se da una vez abierto el grafo. El tiempo a RESIDENT incluye espera de conexiones, descarga de los fragmentos, carga del modelo y banco de expertos. No incluye el prefill. La compilación del binario de la cuarta variante tuvo lugar durante el arranque de la tercera, antes de medir su generación.

## Tráfico y sincronización

La primera etapa descargó 55 partes (14.508.593.152 bytes). La segunda descargó 13 (3.489.660.928 bytes). Las 12 compartidas agregan 3 GiB frente a una descarga única de la imagen. El corte por cantidad de capas no equilibra los bytes. Reordenar tensores por destino y separar el índice del primer fragmento permitiría evaluar una reducción de tráfico.

Cada pareja registró 232 intercambios, con 20.447.232 bytes de residuales y 619.806.720 bytes de logits entre procesos, excluyendo las cabeceras. El 96,8 % de los bytes de estos tensores correspondió al regreso de logits FP32. Es tráfico de socket local, distinto del tráfico TCP de expertos y del acceso a S3. El porcentaje de bytes no equivale al porcentaje del tiempo de ejecución. Para generación greedy se podría ensayar transmitir el ID elegido desde la última etapa y conservar la opción de logits completos para validación.

La espera bloqueante alcanzó 2,49 veces el rendimiento de la variante con espera activa. La modificación solo afecta a la sincronización del operador entre etapas. Se duerme al hilo auxiliar durante el intercambio en lugar de mantenerlo en la barrera activa. Esta comparación es compatible con contención de CPU en el host de dos vCPU, con la salvedad de que cambió el grupo de tareas. No demuestra escalado en hosts independientes.

## Reproducir

Las trazas completas están en [control.txt](control.txt), [single.txt](single.txt), [active.txt](active.txt) y [parked.txt](parked.txt). Para repetir la comparación de identificadores y tiempos desde la raíz del repositorio, ejecutar lo siguiente.

```sh
d=openspec/changes/qwen4-bmlx-16/dag
for variant in single active parked; do
    python3 tools/qwen4/compare_full.py "$d/control.txt" "$d/$variant.txt"
done
```

Se verificaron los 390 IDs medidos por configuración y los 18 de calentamiento. Los ocho archivos de texto de cada configuración se compararon con los del control mediante `cmp`. Todos coincidieron byte por byte. En las dos configuraciones distribuidas también coincidieron las líneas de salida LANE de los dos procesos. La comprobación de paridad corresponde a la selección greedy y al texto. No se midió la desviación entre vectores completos de logits de distintas configuraciones.

## Elección para este host

Con dos textos simultáneos y dos vCPU en la EC2, conviene mantener un proceso de grafo y cuatro workers de expertos. Rust en un proceso se mantuvo cerca del control. Usar dos procesos con espera bloqueante recuperó buena parte de la velocidad, pero quedó un 6,90 % por debajo del control y leyó más datos de S3. Para probar escalado horizontal habría que transportar las activaciones entre hosts y medir los costes con lotes independientes solapados.

## Coste y cierre

El [registro de Ohio](ohio.json) contiene versiones, hashes, marcas de tiempo de las cuatro corridas y comprobaciones de cierre. El coste de referencia fue de unos USD 0,458 por hora para el host y las cuatro tareas simultáneas, incluidos IPv4 y gp3. El total estimado fue USD 0,261 con 2.915 segundos de EC2 y 6.745,363 segundos acumulados de Fargate. Se reutilizaron las tarifas de la medición previa ajustando gp3 a 110 GiB. La estimación usa el intervalo creación–detención de las tareas, 730 horas mensuales para el disco, 126 PUT y 543 GET previstos, y el tamaño total de los objetos desde el primero hasta su eliminación. No incluye impuestos, créditos ni otros consumos de la cuenta.

Las 16 tareas terminaron con código 0. Se solicitó la eliminación de la definición de tarea y se comprobó que no quedaban definiciones activas. Se verificaron la terminación de la EC2 y la ausencia de discos, interfaces, grupo de seguridad y bucket del ensayo. Se eliminaron los 126 objetos, los roles, el perfil de instancia y las políticas temporales. Para repetir la prueba hay que publicar de nuevo los pesos. El repositorio contiene código, programa y trazas.
