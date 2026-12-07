## 1. Subcapa en AWS
- [x] 1.1 Ejecutar el replay BMLX MoE 0 de dos entradas en Ohio y verificar la referencia independiente.
- [x] 1.2 Comparar ambas modalidades, conservar muestras, bytes, RSS, límites de coste y limpieza (`ohio-moe0.json`).

## 2. Generación completa
- [ ] 2.1 Implementar recorrido de IDs a logits para las 24 capas con expertos BMLX y KV causal.
- [ ] 2.2 Comparar dos posiciones con referencia independiente, incluidos logits y tokens.
- [ ] 2.3 Medir prefill y decode con el modelo real, publicar muestras y tokens/s verificables.

## 3. Cierre
- [ ] 3.1 Validar OpenSpec y los tests aplicables.
- [ ] 3.2 Commit y push de resultados reproducibles.
