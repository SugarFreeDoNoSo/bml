## Context
La base d7cec06 incluye proyecciones F32 y lectores GGUF. La búsqueda de MXFP4 en el código no identifica un decodificador ni un kernel probado. Empaquetar bytes es el primer hito.

## Decisions
Leer prefijo y cabecera Safetensors con límite propio; ubicar tensores U8 hermanos *_blocks y *_scales por offsets relativos a los datos. Conservar la secuencia de 16 octetos de 32 nibbles y su escala de un octeto sin reinterpretación. Seleccionar experto y tramo de grupos antes de leer. El formato de transporte experimental BMLX v1 usa cabecera little-endian de 12 bytes (magic, versión u32, grupos u32), grupos intercalados y un índice JSONL externo con procedencia, primer grupo, offset y longitud. Sin relleno. La compatibilidad con otros formatos BMLX requiere evaluación.

Cada etapa futura usa una sola Lambda Rust genérica, una invocación y un GET Range por bloque seleccionado en paralelo. Clave de resultado: corrida, token, capa, etapa, experto, partición y versión de pesos. Deduplicar por clave y digest, fallar ante conflicto; ordenar por partición para sumar columnas o concatenar filas. El comparador usa una imagen genérica y un macropeso residente por contenedor con asignación directa, sin dependencia de Redis.

## Verification
Primero probar localmente usando archivos como S3 y llamadas locales como Lambda. Comparar top-k (mismos IDs y orden) y salida de una capa MoE 20b con implementación independiente para entrada y revisión fijas, tolerancia inicial por elemento |err| <= 1e-3 + 1e-2*|ref|, rechazar no finitos. 120b espera ese resultado. Medir latencia por tanda, token completo (meta 20 ms), bytes válidos, cabeceras, relleno, índice, temporales, pico RAM, corrección y coste. La residencia L1 requiere medición.

## Budget
Aplicar el límite acumulado del operador entre modelos y corridas. Antes de autorizar una corrida estimar máximo de cómputo, invocaciones incluidas repeticiones, peticiones y almacenamiento S3, red, logs y almacenamiento residual hasta limpieza. Reservar ese máximo atómicamente, descontando cargos conciliados, compromisos pendientes y margen. Rechazar estimación incompleta o superior al saldo. Exigir límites configurables de tiempo, concurrencia y volumen, primera corrida pequeña y autorización AWS separada. Al vencer plazo cancelar despacho, drenar lo comprometido, apagar y verificar inventario y limpieza de artefactos y logs. Conciliar estimado y facturado por separado; alertas de presupuesto solo notifican.

## Capacidad del piloto en Ohio (us-east-2)

Verificar la cuota regional vigente y la capacidad libre antes de cada corrida.

Para una futura corrida autorizada, probar en secuencia 1, 2 y 4 tareas Fargate de 1 vCPU cada una. Antes de cada escalón verificar el saldo, el margen de vCPU y que todas las tareas del escalón anterior estén detenidas. Si falta capacidad, aplazar el escalón. Registrar el tamaño efectivo de cada corrida.

Para Lambda, iniciar con 1 invocación en vuelo y limitar el piloto a un máximo configurable de 16 en vuelo en total, incluidos reintentos y tandas simultáneas. El orquestador aplica el menor entre ese máximo, el margen regional observado y el límite admitido por el presupuesto. Con margen cero suspende el despacho. Ante throttling reduce la concurrencia y mantiene la barrera de etapa hasta recibir todas las particiones.

## Local Rust measurement
Keep each indexed record at or below 24576 bytes. Preload one projection by validated ranges. Use one local worker thread with channels to measure dispatch granularity at fixed concurrency. Warm up before five measured iterations. Alternate ordering of the one-block and eight-block variants. Measure hot resident computation separately, and isolate dispatch and ordered gathering by replaying precomputed partials through the same channels. Report combined wall time independently. Compare both groupings bitwise and verify both layer inputs against FP32. Keep the USD 0.20/million request calculation separate from measurements.
