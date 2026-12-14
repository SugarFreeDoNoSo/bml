## Why

El recorrido de L1 anterior lee dos veces un bloque para un experto compartido. Las dos entradas también repiten el desempaquetado de los mismos pesos Q4_K. Medir el efecto de evitar esa repetición con un plan de trabajo equilibrado.

## What Changes

- Agrupar por experto dentro de una ventana del grafo de hasta ocho filas, con topes configurables de 2, 4 y 8.
- Desempaquetar una vez por bloque de cuantización y mantener acumuladores independientes por activación.
- Comparar contra el control residente y contra el mismo plan con productos separados. Registrar cobertura, reparto y disponibilidad de contadores de hardware.

## Capabilities

### New Capabilities

- `qwen4-fused-experts` añade productos compartidos con reducción independiente.

## Impact

Runtime residente de Qwen4 y herramientas de evaluación en CPU. Se mantienen el banco, los artefactos de transporte y la ejecución predeterminada.
