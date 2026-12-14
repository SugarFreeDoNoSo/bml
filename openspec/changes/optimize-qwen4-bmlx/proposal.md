## Why

En [la comparación de Ohio](../qwen4-bmlx-16/ids/README.md), devolver solo el ID elevó la generación de 4,383 a 4,483 tokens/s con dos textos. Los expertos remotos ocuparon 16,294 de 85,649 s. Falta localizar qué consume los 69,355 s restantes. El mejor antecedente local, [6,542 tokens/s](../qwen4-bmlx-16/hybrid/README.md), aún usaba GGUF y produjo una divergencia en el octavo ID de un texto.

La pregunta es qué combinación de grafo, banco de expertos y planificación entrega más texto correcto por dólar sin empeorar la latencia individual. Primero hay que explicar las divergencias al variar el lote y medir el trabajo real de cada proceso.

## What Changes

1. Medir tiempos por operador, recursos y calidad con historial forzado y controles repetibles. Vincular el diagnóstico a la [tarea 4.5 del piloto](../qwen4-bmlx-16/tasks.md).
2. Habilitar la ruta integral local sin GGUF en ejecución, reducir trabajo de prefill y comparar kernels y configuraciones de CPU.
3. Mejorar la carga desde S3 y los intercambios con expertos. Separar el arranque de la generación residente y verificar cada cambio de representación.
4. Comparar admisión dinámica, réplicas y dos etapas solapadas con demanda y presupuesto iguales. Evaluar por separado EML, especulación, especialización del DAG, cuantización adicional y aceleradores cuando el perfil lo justifique.

Metas exploratorias de 6 tokens/s con dos textos y más de 10 agregados al escalar. La [decisión de adopción](benchmarks.md) depende también de equivalencia, latencia, incertidumbre y costo.

## Capabilities

### New Capabilities

- `qwen4-bmlx-evidence` — trazabilidad numérica, perfilado por fase, experimentos emparejados y control de gasto.
- `qwen4-bmlx-local` — banco integral compartido, cálculo selectivo de salidas y ejecución CPU especializada.
- `qwen4-bmlx-distribution` — preparación concurrente, caché verificable, respuestas agrupadas y solapamiento dentro de una capa.
- `qwen4-bmlx-serving` — servicio de solicitudes independientes, escalado y evaluación aislada de variantes experimentales.

### Modified Capabilities

Ninguna especificación canónica cambia. El piloto `qwen4-bmlx-16` sigue activo. Sus controles y su contrato de 320 evaluaciones por posición se conservan. Las variantes de trabajo selectivo tienen modo y contadores propios.

## Impact

Alcance futuro en [tools/qwen4](../../../tools/qwen4/), pruebas Python y de CPU, compilador del DAG Rust y adaptador experimental C++ de Linux. Mantener los contratos de tensores de BML, las rutas GPT-OSS y los valores predeterminados. El planificador conserva funciones de control. Los pesos, estados y activaciones permanecen en los procesos de cálculo.

Esta propuesta especifica el trabajo. No activa infraestructura, publica pesos, cambia el runtime ni da por concluidas las pruebas. Los ensayos futuros en Ohio quedan sujetos al máximo agregado de USD 5/h.
