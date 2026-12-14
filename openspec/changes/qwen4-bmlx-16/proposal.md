## Why
La medición anterior de TCP en Ohio no ejecutaba el modelo. Hace falta medir generación autorregresiva con los pesos reales y detectar cualquier sustitución de trabajo remoto por cómputo local.

## What Changes
- Integrar el cálculo remoto de los expertos seleccionados por el router de Qwen4-35B-A3B en un grafo de CPU.
- Conservar bloques GGUF cuantizados, agruparlos por experto y comprobar su cobertura antes de evaluar.
- Medir el procesamiento del prompt y el decode de forma separada, comparando primero con la ruta local del mismo modelo.

## Capabilities
- Nueva capacidad `qwen4-bmlx` en herramientas experimentales.

## Impact
Adaptador C++ de Linux, parche sobre una copia temporal de llama.cpp y validación de evidencia Python. El formato BMLX v1 de GPT-OSS se conserva. Presupuesto máximo de la prueba en AWS Ohio de USD 5 por hora.
