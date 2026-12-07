## Why
Medir si la distribución por bloques de expertos permite ejecutar una capa MoE de gpt-oss-20b con resultados reproducibles y costes acotados.

## What Changes
Añadir un lector Safetensors por ventanas y un formato experimental indexado para grupos MXFP4. Empezar por transporte local y reservar la evaluación numérica y la nube para hitos posteriores.

## Capabilities
### New Capabilities
- `distributed-bmlx-pilot`: transporte y ejecución selectiva de expertos.

## Impact
Herramientas locales aisladas. Sin cambios en la inferencia por defecto.
