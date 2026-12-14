# Cierre de la campaña de Ohio

## Decisión

Para nuevos ensayos de un solo host usar como candidato el banco BMLX residente con cuatro hilos. Si la distribución es necesaria, mantener cuatro workers de un hilo. Conservar la política vigente de producción. La mayor tasa corta de cuatro textos, 7,916 t/s, procede de ocho pasos por texto. La comparación caliente de dos textos es la base más estable de esta campaña. [Resultados y trazas](implementation.md).

| Comparación con dos textos | Decode agregado | Incluyendo prefill | USD por millón de tokens de decode continuo |
|---|---:|---:|---:|
| BMLX integral, dos hilos | 4,963 | 3,750 | 17,08 |
| BMLX integral, cuatro hilos | 6,269 | 4,678 | 13,53 |
| Cuatro workers remotos | 4,444 | 3,416 | 28,90 |
| Dieciséis workers remotos | 4,607 | 3,582 | 31,58 |

Tasas en tokens/s. Cada fila mide 384 tokens calientes más seis IDs al incluir prefill. La fila integral y las distribuidas corresponden a plataformas distintas. La diferencia de costo observada no acredita equivalencia en todos los escenarios. Una sola pareja 4/16, sin aleatorizar y sin intervalo de confianza, no da base para adoptar una arquitectura. El mayor p95 de las tres corridas de dieciséis workers alcanzó 553 ms. Con cuatro, 459 ms.

Las nueve posiciones de los dos historiales del piloto coinciden en el diagnóstico que fija cuatro cupos y el kernel de referencia. Se cerró la tarea de aislamiento de la divergencia. Quedan diferencias al permutar cupos en la ruta habitual. La prueba reservada produjo cero respuestas aceptadas de ocho. El costo por respuesta válida no es calculable. Una campaña de adopción requerirá resolver estos fallos y completar los pares del [protocolo](../benchmarks.md).

## Trazabilidad

| Requisitos | Evidencia y decisión |
|---|---|
| E1–E2 | [Reconstrucción](README.md), [historial](parity-ohio.json), [políticas](policies.json), [capacidad](context.json) y [BMLX](isolation-4.json). Conservar los fallos como regresiones. |
| E3–E5 | [Perturbación](local2.json), [intervalos de despacho](dispatch-16.json), [plan](extended-plan.json) e [inventario de cierre](resources.json). Los perfiles instrumentados quedan fuera de la tasa. |
| L1–L4 | [Banco](logical.json), [CPU](local-cpu.txt), [proyección](head-cpu.txt) y [matriz real](matrix.json). Mantener las variantes de salida como optativas. |
| D1–D5 | [Lecturas](readers.json), [geometría](geometry.json), [transporte](writes-4.txt), [solapamiento](overlap-16.txt), [cuatro](distributed-4.txt) y [dieciséis](distributed-16.txt). Las micropruebas de red y Q8_K no bastan para promover una política. |
| S1–S2 | [Llegadas](fork-9-0.log), [cancelación](fork-13-0.log), [expulsión](fork-15-0.log) y [restauración](fork-16-0.log). Conservar el caché privado y experimental. |
| S3–S4 | [Réplicas](matrix.txt), [cortes](cuts.json), [longitud fija](fixed.txt), [fin natural](natural.txt) y [revisión](reviews.json). Aplazar un segundo lote en vuelo. |
| S5 | [EML](eml.json) no mejora el control aritmético. [Condiciones](gates.md) para GPU, MTP, especialización y aproximaciones. No se implementaron los experimentos cuya condición de entrada falló. |

## Recursos y costo

[Registro de duración y bajas](resources.json). Se amplió la ventana máxima de 9.000 a 14.400 segundos antes de prolongar el apagado programado para cubrir las pruebas restantes. El máximo previsto de USD 0,563099/h incluye todas las familias de recursos y márgenes. El límite del usuario fue USD 5/h. El presupuesto de cuatro horas con margen fijo era USD 2,302396. Se usó una flota de Fargate por vez. Las horas corresponden a UTC del 14 de diciembre de 2026.

| Partida | USD estimados |
|---|---:|
| EC2 durante 9.630 s, con disco e IPv4 | 0,36847 |
| Fargate, primer intento incompleto y repetición | 0,26075 |
| Fargate, matriz y generación larga | 0,25244 |
| Fargate, verificación integral de aislamiento | 0,07369 |
| Fargate, cuatro workers | 0,03329 |
| Fargate, dieciséis workers | 0,04121 |
| Total de la infraestructura medida por duración | 1,02985 |
| Reserva completa para almacenamiento, solicitudes, auxiliares e imprevistos | 0,20200 |
| Estimación con reserva | 1,23185 |

Se usan las tarifas del plan y duraciones redondeadas hacia arriba, desde creación hasta parada por tarea, y hasta la solicitud de apagado en EC2. La reserva incluye USD 0,05 fijos y cuatro horas a USD 0,038/h, aunque el ensayo duró menos. No es una factura. La estimación supone comunicación privada dentro de la zona y acceso regional a S3. Las tareas distribuidas y su grafo durante la ventana de cada flota costaron unos USD 0,0475 y USD 0,0561, respectivamente. Están incluidas en el total. La ruta A ocupó USD 0,0127 de la EC2 en la repetición completa y USD 0,0330 al incluir el intento detenido. B y C comparten el cargo de la matriz, que incluye servicio, calentamiento, descarga, verificación y salidas rechazadas. Los dos grupos largos suman USD 0,1513 de esa ventana.

Se verificó la baja de la EC2, su volumen, ambos roles con sus políticas temporales, el perfil, el grupo de seguridad y el bucket privado tras borrar 392 objetos. Las 24 tareas terminaron, incluidos los 20 workers distribuidos con salida 0. Se confirmó que la definición salió de los estados activo, inactivo y pendiente de eliminación. Se preservaron el clúster compartido y la red existente.

## Verificación de la implementación

Se comprobó el árbol de `c447ea40` contra GitHub y la base `51775a02` de la PR. OpenSpec 2.4.1 validó estrictamente el cambio y los 21 elementos del repositorio. La [CI](https://github.com/SugarFreeDoNoSo/bml/actions/runs/49353744911) ejecutó `./scripts/check.sh` con el SHA de la base de la PR y el toolchain fijado, incluyendo `cargo test --workspace --locked`. Las tres verificaciones concluyeron con éxito. Python ejecutó 507 pruebas con tres omisiones. Las pruebas nativas en Linux x86-64 cubrieron transporte y respuesta con 4 y 16 destinos, transferencia entre etapas, solapamiento, selección y admisión. Se ejercitaron el DAG y la equivalencia con los pesos reales en Ohio. Los cuatro controles específicos de la matriz y los historiales también pasaron en la EC2 de validación.

Cerrar la evaluación de una hipótesis no modifica el valor predeterminado. Se conserva el cambio activo para consulta y seguimiento de los requisitos de promoción.
