## Why

Una matriz de experto ocupa en promedio 576 KiB. El ensayo anterior no aisló el efecto del orden de filas, la reutilización entre solicitudes y las instrucciones empleadas por los productos cuantizados.

## What Changes

- Incorporar bloques de filas y agrupar solicitudes del mismo experto en un intervalo de trabajo por hilo.
- Seleccionar explícitamente el producto Q4_K por Q8_K con AVX2 o AVX-512 comprobando la CPU.
- Medir contra GGML en la misma tarea de Ohio, con selección final invariable.

## Capabilities

### New Capabilities

- `qwen4-expert-tiles` cubre el contrato de partición y los controles de inferencia.

## Impact

Solo afecta a herramientas experimentales de Qwen4. Se conserva el formato de paquetes de 256 MiB, el DAG, el protocolo y la política de generación.
