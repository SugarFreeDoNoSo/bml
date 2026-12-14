## Context

La ruta integral de cuatro hilos es la referencia. Los pesos residen en un banco de solo lectura. Separar capacidad objetivo, tamaño del fragmento de transporte y datos realmente accedidos.

## Goals / Non-Goals

Acotar las filas de pesos reutilizadas por experto. Medir las tasas agregadas y rechazar cambios de salida. Queda fuera asegurar residencia física sin contadores o promover un backend por un único despliegue.

## Decisions

1. Mantener GGML como control, el selector portable y la conversión de entrada original como variables independientes. Recorrer cada matriz con filas contiguas completas, incluidos los restos. Agrupar como máximo dos filas de solicitudes con igual experto antes de pasar al bloque siguiente. Conservar las posiciones y el orden de la reducción externa.
2. Presupuestos de pesos de 4, 8, 12, 16, 24, 32 y 48 KiB. Activaciones, pila y salidas requieren espacio adicional. La última variante prueba presión de caché. No confundir tamaño pedido con huella total.
3. Comprobar instrucción soportada, vectores de salida, secuencias de IDs y cobertura. Nunca degradar silenciosamente una ISA forzada. Comparar la implementación de referencia con kernels de enteros y misma reducción FP32.
4. Usar Qwen4-35B-A3B Q4_K_M y dos textos históricos con bloques de ocho y EOG suprimido. Ensayar tamaños en una fase corta y declarar por separado una validación más larga alternada con el control. Medir por tiempo de pared, sin prefill ni compilación en decode. Mantener el control si cambian los IDs. Umbral exploratorio de +5 % con p95 de ronda sin degradación superior al 5 %. Una sola máquina no demuestra mejora general.
5. Una tarea como máximo en us-east-2, cuatro vCPU, 30 GiB de RAM y almacenamiento efímero para la conversión. Sin publicación de pesos. Tope conjunto de USD 5/h.

## Risks / Trade-offs

La tasa depende de la coincidencia de expertos, ancho de banda y frecuencia. En lotes pequeños el coste de agrupación puede superar el ahorro. Reportar fallos y resultados negativos. El cálculo por bloques conserva los pesos originales y evita un segundo banco.
