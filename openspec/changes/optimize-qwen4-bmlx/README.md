# Optimización integral de Qwen4 en BMLX

**En implementación** · [Tareas 1.1–1.3 verificadas localmente](evidence/README.md). Las [mediciones existentes](../qwen4-bmlx-16/ids/README.md) pertenecen al piloto.

[Propuesta](proposal.md) · [Diseño](design.md) · [Protocolo y presupuesto](benchmarks.md) · [Lista de tareas](tasks.md)

## Próximo ensayo

Reproducir Valparaíso y estrellas con [historial forzado](../../../tools/qwen4/REPLAY.md) para localizar la primera capa divergente entre lotes. Después, perfilar el tiempo fuera de los expertos. El siguiente control de arquitectura es el banco BMLX integral compartido en una tarea de cuatro hilos. Comparar réplicas antes de invertir en un pipeline.

| Etapa | Contrato y tareas | Dependencia | Resultado para decidir |
|---|---|---|---|
| 1 · Precisión | [E1–E5](specs/qwen4-bmlx-evidence/spec.md) · 1.1–1.8 | [Piloto](../qwen4-bmlx-16/tasks.md), incluida su tarea 4.5 | Historial reproducible, perfil y criterios de validez. Bloquear promoción exacta si hay divergencias sin explicar. |
| 2 · CPU local | [L1–L4](specs/qwen4-bmlx-local/spec.md) · 2.1–2.9 | Controles E1–E4 | Comparar BMLX sin GGUF, trabajo selectivo y kernels. Mantener la referencia de salida completa. |
| 3 · Distribución | [D1–D5](specs/qwen4-bmlx-distribution/spec.md) · 3.1–3.10 | E1–E5. La carga puede evaluarse en paralelo con 2. La comparación final requiere L4. | Separar arranque, tiempo por capa, bytes y mejora neta de generación. |
| 4 · Escala | [S1–S5](specs/qwen4-bmlx-serving/spec.md) · 4.1–4.12 | Rutas validadas en 2 y 3. Pipeline condicionado a 4.5 de este cambio. | Elegir por respuestas aceptadas, costo y latencia. Investigación con decisiones independientes. |

El [cierre](tasks.md#5-cierre) conserva las variantes negativas y las decisiones de no continuar. Los ensayos opcionales se abren si hay evidencia y recursos suficientes. Registrar la causa de aplazamiento por separado. El historial del piloto no se modifica con esta propuesta.

## Comprobación

Desde la raíz del proyecto, con OpenSpec 1.13.1 y telemetría desactivada

```sh
export OPENSPEC_TELEMETRY=0
openspec status --change optimize-qwen4-bmlx
openspec instructions apply --change optimize-qwen4-bmlx --json
openspec validate optimize-qwen4-bmlx --strict
openspec validate --all --strict
```

El estado de los artefactos acredita que el plan está completo. El avance de la implementación se obtiene de las casillas de tareas. Ninguna casilla de ejecución se cierra por crear el plan.
