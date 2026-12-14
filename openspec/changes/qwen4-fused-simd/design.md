## Context

La mediana de referencia anterior con dos solicitudes fue de 6,365 tokens/s. El ensayo de bloques de 16 KiB sin fusión cambió la tasa menos del 1 %. Hace falta comparar en la misma CPU, carga y grafo.

## Goals / Non-Goals

Conservar las posiciones de salida, el orden de reducción y los IDs. Limitar la memoria auxiliar por hilo. No cambiar el modelo, el enrutador, el almacenamiento ni el control por defecto.

## Decisions

1. Ventanas de hasta ocho filas. Agrupación por ID de experto con orden determinista. Distribución de grupos de mayor a menor en el hilo con menos evaluaciones asignadas. Una sola escritura por slot sin exclusión mutua.
2. Productos AVX2 Q4_K por Q8_K con escala, mínimos y reducción FP32 de la referencia. GGML para entradas solitarias y formatos no elegibles. Comparar con el mismo plan sin compartir el desempaquetado.
3. En el ensayo de Qwen4, usar el mismo banco y selector portable, EOG suprimido, cuatro hilos, prefill de ocho posiciones y orden alternado. Comparación primaria de dos solicitudes con 64 pasos cada una y tres repeticiones. Evaluar también cuatro y ocho solicitudes. Excluir el primer ID del numerador de decode. Rechazar cambios de ID y contabilidad incompleta.
4. Exigir al menos 5 % de mejora en la mediana, aumento de p95 de ronda de hasta 5 % y evidencia reproducible antes de considerar un cambio predeterminado. Limitar la tarea de AWS a USD 5/h en Ohio.

## Risks / Trade-offs

Los registros vectoriales y el ancho de banda pueden limitar la ganancia. La distribución de rutas depende del lote. Distinguir cobertura lógica de lecturas físicas. Si el sistema bloquea contadores, indicar su indisponibilidad sin elevar permisos.
