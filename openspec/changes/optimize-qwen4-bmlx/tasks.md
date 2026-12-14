# Tareas de optimización de Qwen4 en BMLX

Los identificadores entre corchetes enlazan con la [matriz de requisitos](README.md). Cada casilla requiere evidencia revisable. El [diagnóstico de la tarea 4.5 original](../qwen4-bmlx-16/tasks.md) se cerró con [dos intervenciones controladas](evidence/implementation.md). La promoción exacta sigue bloqueada. El protocolo y los criterios de comparación están en [benchmarks.md](benchmarks.md).

[Decisión, costos y verificación de cierre](evidence/closure.md) · [Evidencia de implementación en CPU y Ohio](evidence/implementation.md) · [Regresión con pesos reales](evidence/parity-ohio.json)

## 1. Instrumentación y precisión

[Resultados y pruebas de 1.1–1.3](evidence/README.md) · [Guía de reproducción](../../../tools/qwen4/REPLAY.md)

- [x] 1.1 [E1] Fijar las identidades del control, las cargas y la intervención. Probar que el validador distingue un cambio de revisión, política, topología o entrada no declarado.
- [x] 1.2 [E1, E4] Recalcular sin AWS ambas trazas de IDs y logits con los tres casos calientes. Verificar 384 tokens de decode, 390 salidas medidas, 408 IDs totales y contabilidad de bytes por canal. Agregar casos truncados y alterados.
- [x] 1.3 [E2] Añadir reproducción con historial forzado a la suite y al sondeo de logits, con comparación por posición, margen de los dos máximos, errores, huellas y selección natural y enmascarada.
- [x] 1.4 [E2] Reproducir las divergencias de Valparaíso y estrellas con lotes de 1, 2 y 4. Cambiar una variable por vez, localizar la primera capa divergente y adjuntar prueba de regresión a la tarea 4.5 del piloto.
- [x] 1.5 [E2] Comprobar aislamiento al permutar vecinos, retirar y reutilizar cupos, forzar empates y EOG e inyectar logits no finitos. Probar que un fallo invalida la promoción exacta.
- [x] 1.6 [E3] Instrumentar operaciones y fases de ambos procesos y workers. Correlacionar eventos, separar intervalos solapados y medir CPU, memoria, fallos de página y bytes de ida y vuelta.
- [x] 1.7 [E3, E4] Comparar perfil desactivado y activado, medir perturbación y publicar el tiempo exclusivo de los operadores dominantes con el tiempo sin atribuir. Excluir diagnósticos pesados de las tasas.
- [x] 1.8 [E4, E5] Validar el informe de pares y recursos con datos locales, incluidas series incompletas, tiempos desiguales, sobrepresupuesto, fallo y cierre parcial. Exigir el control de gasto antes de cualquier serie en AWS.

## 2. Motor integral local y reducción del trabajo

- [x] 2.1 [L1] Incorporar una ruta local explícita al ejecutable integral y restaurar el banco completo por digest. Arrancar sin acceso a GGUF ni sockets de expertos.
- [x] 2.2 [L1] Rechazar propietario incorrecto, fila ausente o repetida, tensor truncado, digest inválido y exceso de memoria antes de anunciar disponibilidad.
- [x] 2.3 [L1, L4] Compartir pesos de solo lectura, desacoplar particiones persistidas e hilos, comprobar una evaluación por slot, participación y cero RPC de expertos.
- [x] 2.4 [L4, E2] Comparar A, B, C y D según la matriz. Repetir con 2 y 4 hilos, 1, 2 y 4 solicitudes. Registrar paridad, tiempo, picos de memoria y costo total por ruta.
- [x] 2.5 [L2] Implementar modos independientes de salida completa, selectiva y auxiliar. Verificar que un bloque sin salida conserva los estados y que la última fila se selecciona por secuencia.
- [x] 2.6 [L2, E2] Declarar cobertura por capa antes de ejecutar y adaptar validadores para la última FFN. Probar N = 56, F = 56, 8 y 2, y fallos con totales correctos pero identidades incorrectas.
- [x] 2.7 [L3] Evaluar máximo por bloques, máscara de EOG y desempate global, conservando el diagnóstico de vector completo. Comparar costos de proyección, copia y selección.
- [x] 2.8 [L3] Ensayar variante portable, AVX2 y AVX-512 cuando sean compatibles. Auditar selección e instrucciones ejecutadas, paridad y rechazo de una ISA forzada ausente.
- [x] 2.9 [L3, E3] Evaluar reempaquetado y reutilización de planes o buffers por forma. Cambiar lote y contexto para comprobar invalidación. Incluir preparación, memoria y punto de amortización.

## 3. Carga y cálculo distribuido

- [x] 3.1 [D1] Iniciar la carga del banco desde el plan verificado en paralelo con la restauración del grafo. Probar ambos órdenes de finalización y una rama interrumpida.
- [x] 3.2 [D2] Comparar 1, 2 y 4 lecturas por etapa con memoria acotada. Registrar GET, hash, escritura, mapeo y fallos de página. Inyectar lecturas cortas y rangos incorrectos.
- [x] 3.3 [D2] Evaluar caché compartida por contenido, lectores concurrentes y publicación atómica. Probar fallo de un escritor, expulsión durante lectura y archivos dispersos incompletos.
- [x] 3.4 [D2] Evaluar agrupación por destino, objetos de 64, 128 y 256 MiB y hash durante escritura. Verificar reconstrucción, identidad, versionado y reversión antes de comparar arranques.
- [x] 3.5 [D3] Medir cabecera y vector por experto frente a escritura vectorizada y grupos de 2 y 4. Verificar negociación, subtramas de hasta 24 KiB, vaciado parcial y tiempos de espera.
- [x] 3.6 [D3] Comparar lectura fija y por disponibilidad. Dispersar por identidad y conservar la reducción original. Simular retraso, duplicado, respuesta obsoleta, desconexión y falta de finitud.
- [x] 3.7 [D4] Preparar una entrada por fila y tipo compatible para gate y up. Verificar byte a byte contra dos conversiones independientes y medir el ahorro real.
- [x] 3.8 [D4] Evaluar Q8_K negociado en el envío de activaciones, con respuestas FP32. Probar un vector de 2.048 valores, tipos mixtos, longitud inválida y peer incompatible.
- [x] 3.9 [D5] Solapar despacho remoto y cálculo del experto compartido. Ensayar ambos órdenes de finalización, fallo y cancelación. Verificar una unión por capa y medir solapamiento efectivo.
- [x] 3.10 [D3, E4, S3] Repetir 4 y 16 workers con capacidad agregada fija. Comparar propietarios activos, trabajo máximo por capa, latencia de cola, tráfico y costo por token de salida.

## 4. Servicio, escalado e investigación condicionada

[Contratos de calidad y condiciones de reapertura](evidence/gates.md) · [Capacidad EC2 elegible](evidence/eligible.json)


- [x] 4.1 [S1] Implementar admisión por ronda con cupos versionados, cola limitada y cohortes cerradas de control. Probar saturación, cancelación, límites y EOG durante otra solicitud.
- [x] 4.2 [S1, S4] Intercalar prefill de 4, 8, 16 y 32 posiciones con decode. Medir cola, primer token, p50, p95 y p99 por solicitud ante llegadas simultáneas, escalonadas y en ráfaga.
- [x] 4.3 [S2] Evaluar caché de prefijos con ámbito de acceso y copia privada del estado híbrido. Probar incompatibilidad, expulsión y cancelación. Evaluar paginación si se verifica presión de memoria.
- [x] 4.4 [S3] Comparar una y dos réplicas con afinidad por solicitud. Registrar costos reales y disponibilidad. Evaluar más destinos solo con evidencia de saturación y contrato de reparto validado.
- [x] 4.5 [S3, E3] Medir tiempo útil por etapa y factibilidad de cortes 16/24, 20/20 y 24/16. Justificar o descartar el ensayo de solapamiento frente a réplicas con recursos equivalentes.
- [x] 4.6 [S3] Si 4.5 lo permite, ensayar dos lotes independientes en vuelo, canales correlacionados y límite de pendientes. Inyectar resultados tardíos, cruces de sesión y pérdida de etapa. En caso contrario, registrar el impedimento y el criterio de reapertura.
- [x] 4.7 [S4, E4] Comparar finalistas a 1.024 y 2.048 pasos, ventanas de 256, fin natural y longitud fija. Validar conteos, repeticiones, calidad en corpus reservado y costo por respuesta aceptada.
- [x] 4.8 [S5] Evaluar EML con residuos sobre expertos y capas reservados, frente a rANS, predictor aritmético y bytes originales. Incluir metadatos, restauración exacta, memoria y lectura.
- [x] 4.9 [S5] Determinar elegibilidad de borrador o MTP según pesos y perfil. Si procede, probar 2 y 4 propuestas, rechazo parcial, reversión completa del estado, EOG y rendimiento neto verificado.
- [x] 4.10 [S5, L3] Evaluar especialización desde el DAG Rust si hay un subgrafo dominante repetido. Comparar compilación, tamaño, amortización, paridad y tasa sostenida.
- [x] 4.11 [S5] Definir controles propios para FP16 de respuesta, reducción parcial, menor precisión de caché y cambios de expertos. Medir solo candidatos con rúbrica previa, separados de la ruta exacta.
- [x] 4.12 [S5, E5] Contrastar la viabilidad de un subgrafo contiguo en GPU con la CPU. Si es elegible, medir transferencias, tiempo y costo completos. Registrar causa y condición de reapertura por cada opción de investigación sin ensayo.

## 5. Cierre

- [x] 5.1 [E4, E5] Revisar evidencias de finalistas y publicar decisiones por variante, límites, costos y cierre de recursos cuando corresponda. Distinguir descartes y líneas aplazadas de funcionalidades implementadas.
- [x] 5.2 Ejecutar al cierre de la implementación `openspec validate optimize-qwen4-bmlx --strict` y `openspec validate --all --strict`. Auditar trazabilidad de requisitos, escenarios, pruebas y tareas del piloto.
- [x] 5.3 Ejecutar `./scripts/check.sh origin/master` con la base actualizada y el toolchain fijado, incluida la suite de workspace con `--locked`. Ejecutar las pruebas específicas de transporte, DAG y equivalencia en los entornos disponibles y documentar faltantes.
- [x] 5.4 Hacer commit y push de la implementación y la evidencia revisadas. Comprobar el árbol remoto y la CI. Mantener el cambio abierto hasta resolver los requisitos obligatorios.
