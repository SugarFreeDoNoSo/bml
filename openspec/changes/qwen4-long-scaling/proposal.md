## Why

Las pruebas cortas de Qwen4 no muestran el coste de mantener el contexto ni el efecto de reducir los núcleos por proceso al aumentar la concurrencia.

## What Changes

- Añadir una prueba residente optativa de 32.000 pasos por solicitud con grupos de procesos fijados a CPU disjuntas y el banco de expertos compartido.
- Medir el rendimiento por ventana y por solicitud, la latencia de los pasos y las diferencias de generación.
- Comparar 1, 2 y 4 solicitudes y procesos con 4 vCPU, y 2, 4 y 8 con 8 vCPU. Admitir el mismo diseño con 16 vCPU.

## Capabilities

### New Capabilities

- `qwen4-long-scaling` mide la generación larga de Qwen4 y la separación entre concurrencia y paralelismo.

### Modified Capabilities

Ninguna.

## Impact

El cambio se limita al banco de prueba local de BMLX sobre Linux x86-64 y a sus herramientas. Conserva la ruta normal y los formatos del compilador. Dos tareas Fargate temporales en Ohio quedan sujetas al límite conjunto de USD 5/h.
