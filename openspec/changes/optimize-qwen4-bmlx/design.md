## Context

La [revisión de partida](https://github.com/SugarFreeDoNoSo/bml/commit/29da18738712589fd43d631b3c8e27dde6ee76ac) ejecuta Qwen4-35B-A3B Q4_K_M de texto. El compilador Rust deriva 243 operaciones lógicas. El backend de CPU construye subgrafos GGML. Hay 30 capas recurrentes y 10 QSA. En cada capa el router elige 8 de 256 expertos. La rama del experto compartido se calcula en el grafo.

La configuración distribuida usa una EC2 de dos vCPU, cuatro tareas de expertos monohilo y dos procesos de grafo que se turnan los sockets TCP. El intercambio entre etapas usa un socket Unix. El protocolo 2 ya devuelve un ID de 32 bits por elección. El planificador entrega los descriptores y sale de la ruta de datos. Los [resultados anteriores](../qwen4-bmlx-16/ids/comparison.json) son el punto de partida.

## Goals / Non-Goals

- G1. Distinguir diferencias numéricas, fallos de aislamiento y cambios en la trayectoria autorregresiva. Medir tiempo útil, esperas y consumo por operación.
- G2. Ejecutar la misma publicación BMLX en un proceso y en varios. Comparar rendimiento agregado, experiencia individual y costo por texto válido.
- G3. Acortar el tiempo hasta estar listo y el tiempo hasta el primer token. Aumentar producción sostenida sin mezclar efectos de carga.
- G4. Determinar cuándo añadir CPU, destinos, réplicas o lotes en vuelo. Obtener una decisión reproducible por variante, incluso cuando la mejora sea nula.
- NG1. Sin sustitución del backend completo, cambios a los códecs generales de BML, ni modificación del contrato F32 nativo o de la semántica simbólica.
- NG2. Fuera del alcance inicial quedan visión, entrenamiento, compatibilidad universal de modelos y operaciones en Cloudflare. El modo de texto greedy sigue siendo el control.
- NG3. La disponibilidad de hardware avanzado, el ahorro de EML y las metas de velocidad son hipótesis. Este cambio documental no autoriza desplegar un servicio permanente.

## Decisions

### D1. Obtener una explicación antes de promover optimizaciones

Añadir un modo de reproducción a [suite.hpp](../../../tools/qwen4/suite.hpp) y al [sondeo de logits](../../../tools/qwen4/logit_probe.cpp). Capturar los tokens de una ejecución de control y alimentar exactamente el mismo historial a todos los candidatos. Registrar por posición la fila lógica, las dos mejores puntuaciones válidas, el margen, el ID natural y el elegido tras aplicar la política de fin. Comparar el vector completo localmente y guardar la huella. Si difiere, acotar por capa con capturas selectivas del router, mezclas, atención y estado.

Al variar vecinos, orden o tamaño, mantener fijo el texto que se sigue. Volver a ejecutar el mismo lote antes de atribuir un cambio al dispositivo. Si el margen del control supera dos veces el máximo error absoluto de logits y cambia el ganador, revisar la correspondencia de filas, máscara o desempate. Distinguir divergencia de redondeo, contaminación de estado y causa no aislada. La igualdad dentro de una pareja no resuelve automáticamente la [tarea 4.5](../qwen4-bmlx-16/tasks.md).

Registrar intervalos con identificadores de solicitud, lote, paso, etapa, capa y operación. Medir PLE, atención QSA, recurrencia, mezclas HC, normalización, router, experto compartido, expertos remotos, proyección al vocabulario, copia y selección. Distinguir tiempo exclusivo, inclusivo y espera. Calcular el camino crítico con dependencias. Evitar restar relojes absolutos entre hosts o sumar intervalos concurrentes. El perfil detallado y los volcados se ejecutan fuera de las muestras de rendimiento.

### D2. Admitir un banco local desde la publicación integral

La ruta local anterior entra por [main.cpp](../../../tools/qwen4/main.cpp) y distribuye desde GGUF. [graph_entry.hpp](../../../tools/qwen4/graph_entry.hpp) requiere sockets y manifiesto. Proponer un modo local explícito en el ejecutable integral, compatible con la imagen BMLX y el índice del banco. Validar versión, identidad del banco, tipo, extensión, propietario, filas y SHA-256 antes de exponer vistas de lectura. El proceso carga todas las particiones necesarias una vez. El índice lógico es capa, experto y proyección. La asignación física se resuelve al abrir.

Separar el número de particiones persistidas del número de hilos. Un hilo por worker de cómputo, sin equipos anidados. Los hilos locales comparten pesos inmutables, escriben en posiciones disjuntas y reducen en orden del router. Presupuestar el pico de memoria del contenedor, archivos mapeados, buffers temporales, caché de estado y memoria efímera. Medir las cuatro rutas de [la matriz comparativa](benchmarks.md). Si falta memoria, terminar con diagnóstico sin pasar a TCP ni reabrir GGUF.

### D3. Calcular solo las salidas solicitadas

Hoy se marcan todas las posiciones para logits. Conservar todas las actualizaciones del estado. En modo selectivo, pedir la última fila de cada prompt y una por secuencia activa al generar. Para bloques sin salida, verificar si el backend acepta cero filas. Si exige una, probar como variante separada una fila auxiliar por bloque. Nunca entregar su ID, ni modificar enmascaramiento, historial ni la fila del siguiente paso.

Con los prompts de 34 y 22 tokens en bloques de ocho hay 56 entradas, ocho bloques y dos elecciones. El objetivo es bajar de 56 filas proyectadas a dos, u ocho en la variante auxiliar. Diferenciar proyección de vocabulario y recorte previo a la última FFN en [dag_lower.inc](../../../tools/qwen4/dag_lower.inc). Para N entradas y F filas efectivamente requeridas por esa FFN, el plan previo a la ejecución exige `39 × 8 × N + 8 × F` evaluaciones si se permite ese recorte. Con N = 56, F = 2 da 17.488. Si solo se recorta la cabeza, F = N y se mantienen 17.920. La cobertura incluye identidades por capa, fila y posición del router. Nunca deducir F de las respuestas observadas. La ruta original y cada ronda de decode conservan 320 por posición.

### D4. Especializar únicamente el trabajo medido

La [receta fijada](../../../tools/qwen4/build.sh) desactiva detección nativa en compilación, OpenMP y reempaquetado de CPU. Verificar las instrucciones efectivas. Comparar el mismo binario portable con variantes AVX2 o AVX-512 admitidas por CPU y sistema operativo, reempaquetado, alineación y reutilización de buffers por forma de lote, una variable a la vez. Medir preparación, RAM y rendimiento de extremo a extremo. Para la cabeza, comparar barrido completo con máximo local por bloques que preserve finitud, ID menor en empates y exclusión de EOG cuando corresponda.

Para generación de código desde Rust, seleccionar subgrafos repetidos a partir del perfil, conservar la versión del IR y las dependencias y comparar especialización contra la misma ejecución GGML. Calcular el umbral de amortización como tiempo extra de compilación dividido por segundos ahorrados por token si el ahorro es positivo. La ejecución simbólica del cambio [native-f32-isa-backends](../native-f32-isa-backends/tasks.md) mantiene dependencias propias.

### D5. Separar preparación y cómputo

El planificador ya conoce el digest del banco. Al entregar la asignación, un único emisor autorizado comunica el digest al worker para anticipar la carga, sin duplicar el saludo ni transferir pesos. El grafo restaura en paralelo sus partes. Publicar disponibilidad solo al coincidir las confirmaciones del mismo despliegue. Si cualquier rama falla, cancelar las demás y descartar archivos parciales.

Probar 1, 2 y 4 lecturas acotadas por etapa en [s3_graph.py](../../../tools/qwen4/s3_graph.py), escribir por desplazamiento, verificar cada parte y conservar la validación del hash completo en la ruta integral. Las 55 y 13 partes descargadas en la pareja tienen 12 en común, 3 GiB. Comparar caché inmutable por digest en el mismo host, publicación atómica y referencias por lector. Los huecos de un archivo parcial nunca acreditan integridad. Medir además agrupación por destino, límites de 64, 128 y 256 MiB, y hash durante escritura con verificación independiente al leer. Una geometría distinta exige un identificador de formato compatible o una versión explícita nueva. Los objetos de pesos y el límite de 24 KiB por trama de activación tienen funciones distintas.

### D6. Preservar la identidad de los trabajos distribuidos

El [plan](../../../tools/qwen4/plan.hpp) agrupa solicitudes y prioriza propietarios con más trabajos. El [worker](../../../tools/qwen4/worker.cpp) aún responde por experto y [cluster.hpp](../../../tools/qwen4/cluster.hpp) lee por destino fijo. Comparar escritura vectorizada conservando las tramas, lotes de 2 y 4 respuestas, vaciado parcial y lectura por disponibilidad. Cuatro vectores FP32 de 8.192 bytes no caben en una trama de 24 KiB. Agrupar escrituras con subtramas válidas o negociar un formato nuevo. Correlacionar antes de dispersar y conservar el orden de suma original. El modo agrupado actual procesa como máximo dos filas por grupo.

En [wire.hpp](../../../tools/qwen4/wire.hpp), gate y up cuantizan x por separado. Reutilizar el resultado por fila, tipo y política de cuantización compatibles. Ensayar enviar Q8_K solo tras demostrar igualdad de bytes. Para ancho 2.048, ocho bloques de 292 bytes dan 2.336 bytes frente a 8.192. Este ahorro afecta a la activación de ida. Devolver resultados FP32. Probar por separado despacho remoto temprano y cálculo concurrente del experto compartido. Unir las ramas antes de combinar el residual.

### D7. Escalar en orden de complejidad

1. Mantener cohortes cerradas como control. Probar admisión por ronda, límite de cola y presupuesto de prefill. Identificar cada cupo por solicitud y generación. Limpiar KV, recurrencia, PLE, posiciones y diagnósticos antes de reutilizarlo.
2. Evaluar prefijos inmutables ligados a modelo, plantilla, tokenizador, IDs exactos, posición, modo y ámbito autorizado. Restaurar todo el estado híbrido en una copia privada. Medir paginación solo si hay presión de memoria.
3. Comparar réplicas completas con afinidad por solicitud y una cola acotada. Comparar 4 y 16 workers a CPU agregada de expertos constante. Ocho y 32 requieren generalizar compilador, formato, validadores y reparto antes de medir. Medir máximos por capa, destinos activos y solicitudes, además de medias.
4. Abrir un segundo lote en vuelo solo si el perfil lo justifica. El [protocolo actual](../../../tools/qwen4/dag_runtime.hpp) tiene turno y cursor globales. Separar canales o multiplexar con identidad de lote, solicitud, generación, etapa, capa, paso y slot. Evitar lectores competidores sobre el mismo flujo. Limitar filas en vuelo, propagar cancelación y rechazar resultados tardíos. Mantener la dependencia del ID anterior de cada texto. Comparar cortes válidos tras 16, 20 y 24 capas por tiempo útil y colas, sin inferir balance del número de capas.

### D8. Aislar investigación y decisiones de adopción

- **EML.** Ajustar predictores de códigos por familia de matrices con capas y expertos de evaluación reservados. Incluir bytes de programa, parámetros, metadatos, tablas, índices y residuos. Permitir bloque original si gana. Comparar con predicción aritmética y rANS en la misma implementación y distinguir archivo, memoria residente y generación.
- **Especulación.** Si domina el costo por solicitud, comparar borrador o MTP compatible de 2 y 4 posiciones. Verificar con el modelo objetivo y restaurar todos los estados ante rechazo, cancelación y EOG. Medir tokens aceptados por segundo incluyendo propuesta, verificación y reversión.
- **Aproximaciones.** FP16 de respuestas, reducción por propietario, caché cuantizada, menos expertos o predictores con pérdida requieren modo separado, umbrales de calidad previos y corpus reservado. Una ejecución aproximada nunca aporta evidencia de paridad exacta.
- **Aceleradores.** Si domina la multiplicación y hay capacidad bajo presupuesto, evaluar un subgrafo contiguo en GPU frente al mismo modelo en CPU. Incluir transferencias, sincronización, preparación y memoria por dispositivo. Si no se cumplen las condiciones, registrar la decisión de aplazar.

## Risks / Trade-offs

| Riesgo | Prevención y reversión |
|---|---|
| Contaminación entre solicitudes o elección distinta | Inhabilitar la variante, conservar el control y reproducir el primer paso divergente. |
| Mejora aparente por diferente CPU o caché | Alternar el orden, separar frío y caliente, registrar CPU real y comparar pares independientes. |
| Presión de memoria por duplicar bancos o buffers | Limitar concurrencia y memoria antes de admitir. Cancelar de forma explícita sin cambiar de ruta. |
| Bloqueo por protocolos mixtos | Negociar capacidades antes de admitir, usar plazos finitos y reintentar solo con sesión nueva. |
| Costos imprevistos | Sumar infraestructura concurrente, limitar duración, retirar temporales propios y registrar inventario inicial y final. |

## Migration Plan

Mantener el control identificable por revisión y configuración. Cada variante se activa por separado, registra qué ruta se seleccionó y se puede retirar sin reescribir los artefactos base. Nuevas publicaciones usan nombres por contenido y manifiesto final. En caso de regresión, drenar solicitudes o cancelarlas con causa explícita, restaurar la última publicación válida y volver a comprobar disponibilidad. No cambiar valores predeterminados como efecto secundario de medir.

## Open Questions

- ¿Dónde aparece el primer desvío con historial fijo y en qué combinaciones de CPU, lote y forma?
- ¿Admite el backend bloques sin salida manteniendo los estados y la contabilidad exacta?
- ¿Qué distribución de llegadas, objetivo de latencia y corpus de calidad representan el servicio final? Hasta definirlos se publican resultados por perfil de laboratorio, sin garantía de producción.
