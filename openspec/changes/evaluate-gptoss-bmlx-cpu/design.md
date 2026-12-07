## Context
La revisión fijada de gpt-oss-20b tiene 24 capas, atención completa alternada con ventana 128, y en cada capa selecciona cuatro de 32 expertos. Sólo la subcapa MoE 0 dispone hoy de un replay BMLX validado.

## Goals / Non-Goals
G1: resultados de subcapa comparables en una CPU AWS. G2: medir generación BMLX real. No usar una proyección, llama.cpp ni costes teóricos como sustituto del motor medido.

## Decisions
D1: reutilizar el checker NumPy independiente y el lector BMLX, con el checkpoint del piloto. Medir la carga y la ejecución residente por separado. D2: exigir embeddings, RMSNorm, RoPE, GQA con sinks, atención causal, KV por capa, MoE y cabeza antes de cronometrar tokens. Verificar logits finitos, error frente a oráculo y los mismos IDs greedy en dos posiciones consecutivas.

## Risks / Trade-offs
La medición AWS puede fallar antes de producir números: conservar la fase y el diagnóstico, limitar la duración y verificar la eliminación de recursos. No extrapolar tokens/s desde una subcapa.
