# Protocolo de evaluación de Qwen4 en BMLX

Este documento fija controles y decisiones para las cuatro etapas. Los números de referencia provienen de ejecuciones previas. Los umbrales de adopción son propuestas de ingeniería para la campaña futura. El techo de USD 5/h corresponde al límite del usuario.

## 1. Referencia reproducible

- Qwen4-35B-A3B Q4_K_M de texto, revisión `3491e7cd686ae33d406931faf76db98fc6cb9c06`. Verificar los [tres hashes](../../../tools/qwen4/weights.sha256), llama.cpp `0f8f3d7b93ffb4db5b0ab5b159fe94b13d6593c9` y la [identidad de la publicación](../qwen4-bmlx-16/ids/ohio.json). Una revisión nueva abre otra serie.
- Mantener selección greedy, mismo desempate, fin de texto, tokenización, prompts y revisión del backend en cada pareja. Preservar el control de nueve posiciones del [piloto](../qwen4-bmlx-16/design.md) como prueba corta independiente.
- Carga de dos textos, prompts 1 y 2 de [suite.hpp](../../../tools/qwen4/suite.hpp), con 34 y 22 tokens. Bloques de ocho, reutilización y agrupación activas. Un calentamiento de ocho pasos por texto y tres repeticiones de 64 con estado nuevo y pesos residentes. En el control distribuido usar dos hilos de grafo, espera bloqueante, corte 20/20 y cuatro workers de una vCPU. Cada uno conserva un hilo de cálculo.
- En esta carga fija hay 384 tokens medidos de decode, 390 salidas incluyendo prefill, 408 IDs incluyendo calentamiento y 232 intercambios de etapa en el modo de dos procesos. No imponer estas constantes a otras cargas.

| Serie histórica | Decode agregado | Con prefill | Qué se puede comparar |
|---|---:|---:|---|
| [Logits, misma EC2](../qwen4-bmlx-16/ids/logits.txt) | 4,383 t/s | 3,419 t/s | Control emparejado por host con otros workers |
| [IDs, misma EC2](../qwen4-bmlx-16/ids/ids.txt) | 4,483 t/s | 3,477 t/s | +2,30 % observado, sin aislar el efecto de cada cambio |
| [Grafo en un proceso](../qwen4-bmlx-16/dag/single.txt) | 4,495 t/s | 3,457 t/s | Expertos remotos, ejecución anterior |
| [Memoria compartida](../qwen4-bmlx-16/hybrid/shared.txt) | 6,542 t/s | 4,852 t/s | Cuatro hilos, primeros tres casos medidos, ruta con GGUF |

El protocolo de IDs registró 20.447.232 bytes de residuales, 1.632 de IDs y 14.880 de control de retorno. El control previo devolvió 619.806.720 bytes de logits. La reducción de 96,81 % se refiere a datos de ida y vuelta del socket local, excluyendo control. El TCP de expertos es independiente.

El [resumen](../qwen4-bmlx-16/ids/comparison.json) permite recalcular la sensibilidad. Si a y b son fracciones eliminadas del tiempo dentro y fuera del operador remoto, la tasa hipotética es `384 / (16,29416 × (1 − a) + 69,35464 × (1 − b))`. Si solo se reduce a la mitad el primero, da 4,955 t/s. Si desaparece, 5,537 t/s. Para 6 t/s con el tiempo remoto fijo se necesitan 64 s de decode y un recorte del 31,2 % del resto. Los cambios de arquitectura pueden alterar ambas componentes.

Para verificar los registros de ambas etapas y reproducir el control histórico sin usar AWS, ejecutar desde la raíz del repositorio

```sh
python3 tools/qwen4/evidence.py
d=openspec/changes/qwen4-bmlx-16/ids
python3 tools/qwen4/compare_full.py "$d/logits.txt" "$d/ids.txt"
```

El comparador histórico exige la misma publicación S3. Para local frente a remoto, la herramienta futura debe cotejar la identidad lógica y permitir inventarios físicos distintos explícitos. Conservar el comparador original como regresión.

## 2. Matriz de pruebas

| Serie | Variable aislada | Controles y resultado solicitado |
|---|---|---|
| P · Diagnóstico | Posición, vecino, orden, tamaño o hilos de uno en uno | Historial forzado a 1, 2 y 4 textos, repetir el caso idéntico y localizar el primer cambio. Medir con y sin perfil. |
| A · Referencia | Adaptador | Modelo fuente local, mismo backend, historial y cuantización. Único control que necesita GGUF durante ejecución. |
| B · TCP local | Transporte en el mismo host | Imagen y banco BMLX, grafo y cuatro workers por loopback. Registrar competencia por CPU y hilos totales. |
| C · Local integral | Banco compartido | Mismo host que B y mismo BMLX. Comparar 2 y 4 hilos a 1, 2 y 4 textos. Incluir ocho hilos solo si el plan y las comprobaciones lo admiten. |
| D · Distribuido | Colocación | Mismos artefactos, cuatro tareas y grafo en uno o dos procesos. Comparar el costo del despliegue completo. |
| H · Cabeza y CPU | Una intervención por prueba | Todas las filas, solo finales o auxiliares. Bloques 1, 4, 8, 16 y 32. Medir proyección, copia, reducción y memoria por forma y kernel. |
| I · Arranque | Concurrencia y caché | Frío, reutilización parcial y caliente. Medir por separado 1/2/4 lecturas, solapamiento de cargas, distribución por destino y tamaño de objeto. |
| R · Red | Respuesta, recepción, cuantización o solapamiento | Reproducir rutas fijadas, propagar errores, medir bytes por sentido, tiempos por propietario y cola hasta el último experto. |
| S · Servicio | Demanda fija al comparar políticas | Cohortes cerradas, admisión por ronda, réplicas y pipeline. Misma traza de llegadas, CPU, RAM y costo declarados. Separar comparaciones con recursos distintos. |
| X · Investigación | Una técnica opcional por serie | Comparar con el mejor control compatible, incluir preparación y verificar elegibilidad, calidad y amortización. |

Para comparar 4 × 1 vCPU y 16 × 0,25 vCPU, conservar 4 vCPU y 32 GiB totales de expertos. Los bancos físicos pueden cambiar con el reparto. Exigir la misma identidad de las matrices lógicas, publicar los dos manifiestos y contabilizar las IPv4. La [prueba original](../qwen4-bmlx-16/comparacion.md) solo tiene una repetición de 16 workers. Probar más destinos si la cola del propietario más cargado limita la ronda. Mantener como referencia la regla de un hilo por worker.

En S, incluir solicitudes con llegada simultánea, escalonada y en ráfaga. Mantener un texto largo mientras se completan y cancelan textos cortos. Correr los finalistas con 1.024 y 2.048 pasos por texto, ventanas de 256, longitud fija y terminación natural en series separadas. Separar los prompts históricos de un conjunto reservado con prosa, español y casos de fin de texto. Fijar corpus, huellas, rúbrica y límites de repetición antes de observar resultados. Comparar con [las ventanas históricas](../qwen4-bmlx-16/long/README.md).

## 3. Registro y comprobaciones

Cada serie futura tendrá un directorio de evidencia por revisión, variante y repetición. Usar identificadores estables de despliegue y pareja. Los nombres son propuestas de salida. Guardar artefactos pequeños y hashes, sin pesos, credenciales, URL firmadas ni textos privados.

| Archivo propuesto | Contenido mínimo |
|---|---|
| `manifest.json` | Modelo, DAG, banco, backend, binarios y hashes. CPU efectiva, ISA, opciones, límites, topología, región, costo previsto, factor variado y controles. |
| `events.jsonl` | Reloj monótono local, unidad y proceso. Solicitud, generación del cupo, secuencia, lote, paso, etapa, capa, operación e intervalos cuando apliquen. Identidad correlacionable sin sumar relojes de hosts distintos. |
| `parity.json` | Huellas de entradas, historial, rutas, filas, logits y texto. Primer desvío, top dos, error máximo, máscara, política y clasificación. |
| `summary.json` | Estado válido o fallo con motivo, tiempos brutos por caso, percentiles y denominadores, tokens, bytes por canal, fallos de página, CPU, RSS, pico del contenedor y ocupación. |
| `decision.md` | Hipótesis previa, criterio primario, pares completos e incompletos, incertidumbre, costo observado o estimado, límites y decisión. |
| `resources.json` | Solo para nube. Inventario de recursos propios, inicio y término, tarifas fechadas, consumo, motivo de cierre y pendientes de eliminación si los hay. |

### Paridad y calidad

- Exigir finitud y, para las posiciones comparadas con el control cuantizado original, error absoluto por elemento como máximo `0,001 + 0,01 × abs(referencia)`, mismo ganador elegible e IDs y texto iguales bajo la misma política. Es la tolerancia del piloto. Las operaciones declaradas bit a bit requieren igualdad exacta adicional.
- En la prueba forzada, comparar las mismas filas y posiciones antes de alimentar el token de referencia. En generación libre, contrastar las continuaciones completas. No confundir coincidencia de IDs con paridad de vectores.
- Reproducir el octavo ID de Valparaíso (885 frente a 34704) y el primer desvío del texto de estrellas. Si el desvío no aparece, preservar las circunstancias y declarar el diagnóstico pendiente. Nunca cerrar la tarea 4.5 únicamente por una pareja coincidente.
- Verificar EOG natural, EOG enmascarado, empate, ID fuera de rango, entradas no finitas, aislamiento tras cancelación y salida sin filas auxiliares. Conservar hashes de salidas del control y del candidato.
- Una variante aproximada declara antes de medir su contrato y corpus. Informar errores, calidad, repeticiones y longitud por idioma. Para ventanas de 16 IDs reportar `1 − ventanas distintas / ventanas totales`, o no aplicable si no existen ventanas. Conservar fallos y el costo de las solicitudes descartadas.

### Métricas y decisión

- **Arranque.** Desde la solicitud de aprovisionamiento hasta disponibilidad de todos los participantes. Desglosar por separado compilación, publicación, aprovisionamiento, GET, verificación, escritura, mapeo y calentamiento. Si el reloj empieza en el planificador, etiquetar ese intervalo.
- **Primer token y servicio.** Desde llegada hasta primer ID por solicitud, incluyendo cola. Separar cola y prefill, y medir latencias entre tokens p50/p95/p99, espera máxima, solicitudes terminadas por hora, rechazos y cancelaciones. No sustituir el primer token individual por el tiempo de prefill del grupo.
- **Generación.** Sumar tokens posteriores al primer ID y dividir por la suma de los tiempos de pared de decode de las cohortes secuenciales. Para servicio solapado usar la ventana común una sola vez. Contar el primer ID en la tasa con prefill. Medir cada texto con su tiempo real y registrar también su contribución a la tasa conjunta.
- **Eficiencia.** Para servicio residente, `USD/millón = USD/h × 1.000.000 / (3.600 × tokens/s)`. Para campañas y servicio real, dividir costo completo por tokens válidos o respuestas aceptadas. Declarar los casos sin denominador. No mezclar horas de CPU con horas de pared.
- **Inferencia estadística.** Para finalistas preparar al menos cinco pares independientes de despliegues, alternar A/B y B/A y realizar tres repeticiones calientes por variante. Predefinir métrica, umbral y tamaño de muestra. Reportar valores por par e intervalo de incertidumbre del 95 % remuestreando pares completos con semilla registrada. Si hay pocos pares, señalar la baja precisión. No tratar tokens como réplicas. Registrar el motivo de series incompletas y repetir la pareja completa.
- **Decisiones propuestas.** Perfil por debajo de 3 % de sobrecosto para usar sus tiempos comparativamente. Para cambiar de arquitectura buscar al menos 15 % menos costo por token válido. Para optimizaciones puntuales buscar 10 % menos tiempo al primer token o 5 % más decode según objetivo elegido antes de medir. Para servicio, aumentar respuestas válidas por dólar con el mismo límite de latencia. En todos los casos preservar el contrato de calidad y evitar que el p95 entre tokens aumente más de 5 % frente al control. Exigir que el intervalo respalde el umbral predeclarado para promover. Si es inconcluso, mantener el control y ampliar evidencia antes de adoptar.
- **Resultado por variante.** Adoptar, descartar, inconclusa o aplazada, con motivo reproducible. Un experimento negativo puede cerrar su evaluación. Una variante aplazada no puede figurar como implementada. Cambios de valor predeterminado requieren una decisión posterior explícita.

## 4. Presupuesto y seguridad operativa

Con las [tarifas históricas de Ohio](../qwen4-bmlx-16/ids/ohio.json), 4,483 t/s a USD 0,458/h equivalían a USD 28,35 por millón en decode continuo. Una tarea de 4 vCPU y 30 GiB, 60 GiB efímeros y una IPv4 se estima en USD 0,305/h y empataría en costo a 2,986 t/s. Una de 8 vCPU y 32 GiB costaría unos USD 0,476/h y empataría a 4,660 t/s. Estos cálculos usan tarifas sin redondear y excluyen arranque, ociosidad y auxiliares. Son referencias de planificación.

Antes de una ejecución futura en AWS, comprobar tarifas y elegibilidad vigentes, cuotas y máximo simultáneo. Sumar cómputo, IPv4, discos, almacenamiento, solicitudes, transferencia y auxiliares. Estimar por separado el total por duración y el consumo acumulado contra cualquier presupuesto vigente. Si el máximo supera USD 5/h o no se puede acotar, reducir simultaneidad o usar pruebas locales. Mantener la misma zona cuando corresponda, S3 privado, permisos mínimos y sockets entre participantes autorizados. Establecer límite de tiempo y retirada de recursos temporales identificados incluso ante error. Preservar recursos ajenos y registrar todo cierre pendiente.
