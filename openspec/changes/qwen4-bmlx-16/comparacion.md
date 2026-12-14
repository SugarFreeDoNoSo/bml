# Qwen4 en Ohio con un worker por vCPU

Ver la [prueba de concurrencia y EML](concurrency/README.md) para las mediciones posteriores del coordinador.
**14 de diciembre de 2026 UTC.** Para esta continuación corta, cuatro workers monohilo redujeron un 11,72 % el costo horario estimado con un tiempo medio de prompt y generación prácticamente igual. Si se prioriza exclusivamente la velocidad de generación, los 16 workers obtuvieron la mayor tasa observada.

| Medición | 4 × 1 vCPU y 8 GiB | 16 × 0,25 vCPU y 2 GiB |
|---|---:|---:|
| Repeticiones de 64 pasos con pesos residentes | 3 | 1 |
| Generación conjunta en tokens/s | 3,3312 | 3,4513 |
| Tiempo medio del prompt de 23 tokens en s | 6,8567 | 7,5094 |
| Tiempo medio de 64 pasos en s | 19,2125 | 18,5436 |
| Prompt y generación en s, media | 26,0692 | 26,0529 |
| Tiempo dentro del operador remoto en ms por paso | 54,37 | 44,14 |
| Tiempo fuera del operador en ms por paso | 245,83 | 245,60 |
| Empaquetado y distribución de pesos en s | 54,4349 | 53,9177 |
| Tasa útil agregada durante la carga en Gbit/s | 2,67 | 2,69 |
| Infraestructura en USD/h, estimación | 0,4520 | 0,5120 |
| USD por millón de tokens a generación continua, proyección | 37,69 | 41,21 |

Los valores de tiempo de la tabla son medias aritméticas. Los JSON informan también la mediana del prompt. La tasa de generación divide todos los pasos por la suma de los tiempos de decode. El primer token sale del prompt. Se excluyen preparación, calentamiento, tokenización y creación del contexto. Se comparan dos despliegues sucesivos del mismo modelo Qwen4-35B-A3B Q4_K_M y prompt en español, una sola secuencia greedy en ambos, con un coordinador m7i-flex.large de dos hilos y 4 vCPU y 32 GiB totales para expertos. Las condiciones de red y el host pueden variar. Una única muestra de 16 workers impide establecer una ventaja general.

## Evidencia y límites

La [traza nueva](traces4/distributed.txt) muestra cuatro procesos de inferencia con un hilo cada uno al cargar y 2.560 expertos por proceso. El mayor RSS en ese punto fue de 4.457.500 KiB. Los workers comprueban de nuevo el número de hilos antes de salir. Las cuatro tareas salieron con código cero. La vCPU representa la capacidad asignada por Fargate y no garantiza afinidad a un núcleo físico.

Las tres tasas fueron 3,3269, 3,3229 y 3,3437 tokens/s. Los 192 pasos tardaron 57,637621 s. Las tres secuencias de 65 IDs coincidieron con la [ejecución de 16 workers](traces64/summary.json). Los nueve primeros vectores de 248.320 logits del calentamiento coincidieron exactamente con la [referencia local](traces4/reference.txt) del mismo backend. La comparación de las posiciones restantes cubre los IDs. Se comprobaron 27.840 respuestas de expertos por repetición contando el prompt, con 7.144, 7.277, 6.507 y 6.912 por proceso. El [resumen](traces4/summary.json) se regenera con el [validador](../../../tools/qwen4/validate.py). Una prueba de regresión reproduce ambas trazas y compara sus tokens.

La tasa de carga divide 18.143.969.280 bytes de registros BMLX por el tiempo de empaquetado y envío. Incluye lectura de disco y sincronización. No mide la capacidad máxima del enlace. Durante el decode se transfieren 320 pares de mensajes de 8.224 bytes por paso, unos 140 Mbit/s de datos BMLX agregados en ambas direcciones con cuatro workers. La cifra se infiere del protocolo y de los tiempos, sin contar cabeceras TCP/IP ni retransmisiones.

El 18,11 % del decode transcurrió dentro del operador de expertos, que incluye cálculo, comunicación y espera. Al mantener fijo el resto del grafo y suponer un operador instantáneo, la cota ideal sería de 4,07 tokens/s. El siguiente experimento útil sería perfilar el coordinador y variar solo sus recursos, manteniendo los cuatro workers y el prompt fijos.

## Costos

Se aplican las [tarifas del ensayo anterior](ohio.json), con una IPv4 pública por tarea y una para el coordinador, más el almacenamiento gp3 de 60 GiB a 500 MiB/s. El ahorro de USD 0,06/h corresponde a doce direcciones menos. Sin ese cargo diferencial se igualaría el costo horario de ambas configuraciones. La proyección por millón de tokens supone utilización continua durante decode y excluye pausas, carga y prompts. En estas condiciones el costo por token baja un 8,53 % con cuatro workers.

El [registro de Ohio](traces4/ohio.json) suma 546 segundos de coordinador y 750,155 segundos-tarea desde creación hasta detención. El costo estimado de esta prueba fue de USD 0,0363 antes de impuestos y créditos. Se terminó la instancia EC2, se eliminó su disco y se retiraron el grupo de seguridad y los recursos IAM temporales. AWS desregistró la definición de tarea y aceptó su eliminación. Se conservó el clúster preexistente.
