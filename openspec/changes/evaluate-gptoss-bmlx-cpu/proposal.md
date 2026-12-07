## Why
El piloto valida dos entradas posteriores a atención. Falta medir esa misma carga en AWS y distinguirla de la generación del modelo completo.

## What Changes
- Medir en CPU las dos modalidades de carga de expertos BMLX con las mismas entradas.
- Completar la ruta del checkpoint desde IDs hasta logits, validar dos posiciones y cronometrar prefill y decode.

## Capabilities
- Nueva: `gptoss-bmlx-cpu-evaluation`.

## Impact
Herramientas del piloto, evidencia numérica y resultados del benchmark. Tope AWS acumulado: USD 50.
