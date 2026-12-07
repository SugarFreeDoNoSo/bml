## 1. Subcapa en AWS
- [x] 1.1 Ejecutar el replay BMLX MoE 0 de dos entradas en Ohio y verificar la referencia independiente.
- [x] 1.2 Comparar ambas modalidades, conservar muestras, bytes, RSS, límites de coste y limpieza (`ohio-moe0.json`).

## 2. Generación completa
- [x] 2.1 Implementar recorrido de IDs a logits para las 24 capas con expertos BMLX y KV causal.
- [x] 2.2 Comparar dos posiciones con referencia independiente, incluidos logits y tokens.
- [x] 2.3 Medir prefill y decode con el modelo real, publicar muestras y tokens/s verificables (`local-full-cpu.json`, AArch64 local).

## 3. Cierre
- [ ] 3.1 Validar OpenSpec y los tests aplicables.
- [ ] 3.2 Commit y push de resultados reproducibles.
