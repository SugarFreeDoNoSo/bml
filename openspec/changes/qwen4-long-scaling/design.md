## Context

Qwen4 usa atención y estado recurrente por secuencia. La longitud del contexto y las oportunidades de agrupar expertos cambian durante la generación. Las pruebas anteriores duraban de 16 a 64 pasos.

## Goals / Non-Goals

Medir 32.000 pasos reales por solicitud y una carga de 1.440.000 tokens en dos paneles con cinco cohortes cerradas cada uno. Medir el escalado local antes de atribuir efectos a una red o a máquinas independientes. Excluir rendimiento de llegada abierta, servicio HTTP y evaluación de calidad.

## Decisions

- Cada grupo arranca procesos desde un padre monohilo con pesos residentes verificados. Cada hijo dispone de un conjunto disjunto de CPU y contexto privado. Se conservan cuatro particiones físicas de pesos con independencia del número de procesos.
- Fijar el máximo de fusión en cuatro, selector portable, prefill en bloques de ocho y prompts anidados. Se miden los pasos posteriores al primer ID emitido en prefill. Se registran finales enmascarados.
- Iniciar decode después de una única barrera común. Ordenar finalizaciones por reloj monotónico del host y contar tokens entregados en cada ventana equivalente a 1.000 rondas medias. El final de cada ventana es una entrega real. No se impone una barrera entre ventanas.
- Conservar SHA-256 de los 32.001 IDs por solicitud, primera divergencia frente al primer caso del mismo texto y estadísticas de repetición. No inferir equivalencia entre anchos.
- Proteger el presupuesto con dos tareas independientes de 4 y 8 vCPU. Cada contenedor termina al completar su panel o alcanzar 36 horas. La cuenta solo admite EC2 del nivel gratuito y la cuota Fargate es 12 vCPU.

## Risks / Trade-offs

Un recorrido por configuración permite estudiar deriva dentro del recorrido. No estima variabilidad entre arranques. El orden fijo, la contención del ancho de banda, los cambios de agrupación y las trayectorias de tokens pueden influir. La cola final puede tener menos solicitudes activas. La memoria residente por proceso incluye páginas compartidas.
