# Controles de servicio e investigación

Decisiones fijadas antes de observar las respuestas reservadas. Ninguna de estas pruebas cambia la política de producción.

## Corpus y calidad útil

El corpus `held-out-v1` usa las dos entradas literales de `held_out` en `suite.hpp`, independientes de las cinco históricas. La primera pide prosa en español con una guardaparques, una carta y un glaciar. La segunda pide una sola oración sobre el continente de Chile y fin inmediato. La política fija suprime EOG y la política natural lo respeta. Son series separadas, con dos solicitudes por caso y límites de 1.024 y 2.048 pasos. Una ejecución terminada anticipadamente conserva su longitud real. Una serie truncada no cuenta como completada.

Para aceptar una respuesta exigir revisión individual por hash de IDs, texto en español, continuidad coherente, pertinencia respecto del encargo, final apropiado y cumplimiento del contrato de paridad. En la segunda entrada exigir Sudamérica o América del Sur y una sola oración completa. Si se repite más del 5 % de las ventanas superpuestas de 16 tokens, rechazar incluso con los demás controles aprobados. Calcular por separado tiempos, ventanas de 256 pasos y remanente. `quality_gate.py` considera cualquier revisión faltante como no aceptada. Si el denominador es cero, el costo por aceptada queda indeterminado. El costo incluye tiempo inactivo, calentamiento, reintentos y respuestas descartadas.

## Controles para cambios aproximados

Usar pares independientes y las mismas llegadas, modelo, semillas, tokenizador, máscara y corte que el control. Cambiar un único factor por serie. Mantener los límites de latencia y de costo de [benchmarks.md](../benchmarks.md). Rechazar no finitos, pérdida o duplicación de slots, mezcla de ámbitos, desorden o contaminación tras cancelación. No etiquetar una aproximación como exacta. En cada candidato comparar contra resultados de historial forzado y continuaciones libres. Exigir el mismo número de respuestas aceptadas que el control y documentar por posición los cambios de ganador. Si la referencia aún incumple aislamiento o no se dispone de respuesta aceptada, aplazar la medición de calidad de las aproximaciones.

| Variante | Control | Variables y límites de la primera etapa |
|---|---|---|
| Respuesta FP16 | Retorno FP32 y acumulación original | Redondear exclusivamente la respuesta. Medir saturación, máximo error por elemento, cambio de top dos y bytes incluidos metadatos. Rechazar desbordamiento. |
| Reducción parcial | Ocho respuestas ponderadas en el orden del router | Fijar árbol, precisión y orden por propietario. Registrar cobertura de cada slot, error de suma por capa y bytes reales. Rechazar cualquier slot ambiguo. |
| Caché de menor precisión | Estado híbrido completo del backend | Cambiar solo K/V. Registrar escala, memoria de metadatos y error por ventana y posición. Proteger memoria recurrente y PLE. Prohibir reutilizar entradas de caché de otro formato. |
| Cambios de expertos | Los ocho expertos originales y sus pesos | Declarar top-k y renormalización antes del ensayo. Registrar masa omitida, distribución por experto y texto. Revalidar cobertura con el nuevo contrato. |

## Condiciones de reapertura

El índice del núcleo de 762 tensores no contiene nombres `nextn`, `mtp` ni bloques posteriores al 39. El DAG termina en H y el banco cubre solo 40 capas. No hay borrador compatible verificado en esta publicación. Para ensayar dos o cuatro propuestas se requiere un artefacto identificado, medición de costo de verificación y comprobación de restauración de K/V, recurrencia y PLE tras todo prefijo rechazado y EOG. No se estima aceleración.

El inventario elegible de la cuenta de pruebas en Ohio no incluye GPU. El backend de la serie fija `n_gpu_layers=0`. El núcleo ocupa 14.777.028.608 bytes y el banco 18.119.393.280 bytes sin envoltorios. Comparar primero un tramo contiguo con ambos extremos fuera de él, incluyendo memoria de estados y tráfico para 8.192 valores FP32 por posición y cruce de residual. Reabrir cuando existan un dispositivo y una cuota autorizados con memoria para el tramo, un backend compatible y una tarifa conjunta permitida. Incluir preparación, ambas transferencias, sincronización y residencia dentro del costo observado.
