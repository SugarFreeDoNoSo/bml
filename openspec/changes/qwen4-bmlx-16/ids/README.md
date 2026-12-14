# Qwen4 en Ohio con retorno de IDs

El 14 de diciembre de 2026, los dos procesos de grafo alcanzaron **4,483 tokens/s** con selección greedy en la última etapa. El control con logits en la misma EC2 alcanzó **4,383 tokens/s**. La diferencia observada fue **+2,30 %**. Para generar 384 tokens de decode se ahorraron 1,972 s.

| Retorno | Tres repeticiones en tokens/s | Agregado | Por solicitud | Incluyendo prefill |
|---|---|---:|---:|---:|
| Logits FP32 | 4,401 / 4,366 / 4,381 | 4,383 | 2,191 | 3,419 |
| ID de 32 bits | 4,511 / 4,465 / 4,475 | 4,483 | 2,242 | 3,477 |

## Método

Se ejecutó primero el protocolo de IDs y luego el control. Ambos usaron la misma m7i-flex.large de dos vCPU, cuatro tareas nuevas de Fargate por versión (1 vCPU, 8 GiB y un hilo por tarea), el mismo ejecutable de expertos, el mismo modelo Qwen4-35B-A3B Q4_K_M, el mismo [programa Rust](../dag/graph.dag), la misma publicación S3 y espera bloqueante. El corte separó las capas 0–19 y 20–39. Se compiló cada ejecutable con su propio adaptador y el mismo backend. El inventario y las revisiones están en [ohio.json](ohio.json).

Cada variante procesó dos textos simultáneos de 34 y 22 tokens de entrada con lotes de prefill de hasta ocho posiciones. Se excluyó el calentamiento de ocho pasos. Las tres repeticiones de 64 pasos por texto generaron 384 tokens de decode. Se dividió ese total por la suma de segundos de decode (85,648800 con IDs y 87,621185 con logits). La tasa con prefill incluye los seis primeros tokens y la preparación de los prompts. Excluye aprovisionamiento y carga de pesos. La mejora con prefill fue del 1,69 %. Las dos ejecuciones completas desde el planificador tardaron unos 350 y 351 s, respectivamente.

## Paridad y tráfico

Coincidieron los 390 identificadores medidos y los 18 de calentamiento en las dos etapas de ambas versiones y con el control histórico. Los ocho archivos de texto de cada versión tuvieron los mismos SHA-256 que los guardados en el [registro anterior](../dag/ohio.json). Se comprobaron los IDs y el texto. La prueba no compara cada valor de los logits.

| Bytes por corrida, incluido el calentamiento | Logits | IDs |
|---|---:|---:|
| Residuales de ida | 20.447.232 | 20.447.232 |
| Logits de regreso | 619.806.720 | 0 |
| IDs de regreso | 0 | 1.632 |
| Control de regreso | 14.848 | 14.880 |

Las 232 rondas enviaron 624 filas en el control. Cada una llevaba 248.320 valores FP32. El protocolo 2 devolvió cuatro bytes por selección y omitió las posiciones intermedias del prompt. En el control se calculan 232 cabeceras de 64 bytes. El protocolo 2 registra además 32 bytes de diagnósticos de fin de generación. Se excluyen los saludos iniciales. La suma de residuales y resultados bajó 96,81 %. Se trata del socket Unix local entre procesos. Las conexiones TCP de expertos y las lecturas de S3 son independientes.

## Interpretación

Frente al [registro anterior](../dag/README.md) de 4,168 tokens/s con logits, el cambio observado sería +7,58 %. Sin embargo, el propio control mejoró 5,15 % al repetirlo. La comparación en la misma EC2 proporciona una referencia más cercana. El orden fue fijo y cada variante tuvo un grupo distinto de tareas. Tres repeticiones por grupo no permiten aislar causalmente toda la diferencia ni extrapolarla a otros hosts. El registro histórico de un solo proceso fue 4,495 tokens/s, un resultado muy cercano al actual. No se repitió esa variante.

## Reproducción y coste

Seguir la [guía del DAG](../../../../tools/qwen4/DAG.md) en modo pair con cada revisión de ohio.json. En la raíz del repositorio se pueden recalcular las tasas con los archivos de la primera etapa.

```bash
d=openspec/changes/qwen4-bmlx-16
python3 tools/qwen4/compare_full.py "$d/ids/logits.txt" "$d/ids/ids.txt"
python3 tools/qwen4/compare_full.py "$d/dag/parked.txt" "$d/ids/ids.txt"
```

Trazas de [IDs](ids.txt), [segunda etapa con IDs](ids-second.txt), [logits](logits.txt) y [segunda etapa con logits](logits-second.txt). El [resumen](comparison.json) incluye tiempos de CPU por proceso y la mediana de los percentiles de latencia de las tres repeticiones.

El coste estimado de todo el ensayo fue USD 0,134. Se utilizaron las tarifas del ensayo anterior, 1.768 s de EC2, 2.974 s acumulados de tareas, gp3, IPv4, 127 PUT y 293 GET previstos. El almacenamiento se estimó con el tamaño final desde el primer objeto hasta borrar el bucket. El cómputo con las cuatro tareas simultáneas se estimó en USD 0,458/h. Estos importes excluyen impuestos, créditos y consumos ajenos. Las ocho tareas terminaron con código 0. Se verificó el cierre de los recursos temporales y se eliminaron los 127 objetos.
