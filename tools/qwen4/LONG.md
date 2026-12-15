# Generación simultánea de 32.000 tokens por solicitud

Este ensayo mide procesos locales de inferencia, cada uno con un conjunto de CPU disjunto, un contexto privado y una o más secuencias. Los procesos comparten las páginas de solo lectura del banco residente. El número de particiones del banco compilado sigue siendo cuatro. Un worker aquí es un proceso de inferencia. Una petición corresponde a una secuencia. Las tareas Fargate son experimentos separados.

## Reproducción

Usar un directorio vacío por panel y el entorno Linux x86-64 del [ensayo de L1](L1.md). Se requieren AVX2, FMA, F16C, afinidad de CPU y memoria para modelo y contextos. El conjunto de CPU permitido debe contener como mínimo el número de vCPU solicitado. Los comandos no crean infraestructura.

```sh
set -o pipefail
export BMLX_PANEL_CPUS=8
bash bml/tools/qwen4/run_l1.sh --long | tee long.log
python3 bml/tools/qwen4/long_report.py long.log
```

Repetir con `BMLX_PANEL_CPUS=4` en otro directorio. El valor predeterminado es 16. La descarga puede usar peticiones HTTP Range concurrentes antes de validar los mismos SHA-256 de `weights.sha256`. Una vez compilados, el núcleo, el grafo y el banco se validan contra el control de Ohio. La ejecución residente solo consume BMLX y el DAG.

| vCPU | Workers × hilos por worker | Solicitudes simultáneas | Tokens de decode |
|---:|---:|---:|---:|
| 4 | 1 × 4 | 1, 2, 4 | 32.000, 64.000, 128.000 |
| 4 | 2 × 2 | 4 | 128.000 |
| 4 | 4 × 1 | 4 | 128.000 |
| 8 | 2 × 4 | 2, 4, 8 | 64.000, 128.000, 256.000 |
| 8 | 4 × 2 | 8 | 256.000 |
| 8 | 8 × 1 | 8 | 256.000 |

## Protocolo

El padre carga los pesos una vez, inicia cada grupo de procesos y espera a que termine antes del siguiente. El escenario nuevo usa `long CPU PROCESOS SOLICITUDES` en la agenda de réplicas. Los casos normales conservan su límite de 2.048 pasos. Hay hasta cuatro secuencias por proceso. Cada escenario comienza con un contexto nuevo por proceso y la misma lista ordenada de textos en español, truncada al número de solicitudes.

Cada proceso genera en lotes cerrados. El prefill procesa bloques de ocho y emite un primer ID por solicitud. Una barrera posterior al prefill alinea el inicio del decode. Después, cada secuencia realimenta sus propias predicciones durante 32.000 pasos, con selección greedy, máscara de fin de generación, fusión AVX2 con tope cuatro y reducción habitual. No hay reinicios de contexto ni reproducción de tokens grabados. El ID del prefill queda fuera del numerador de rendimiento.

## Interpretación de la traza

- `PROGRESS_LONG` comunica un corte provisional con la profundidad mínima, los tokens observados, los segundos y el rendimiento acumulado. No acredita el cierre del escenario.
- `WORKERS` conserva por proceso las CPU, el desfase de inicio, segundos de prefill, segundos de decode, segundos de CPU, fallos mayores, RSS máxima en KiB, evaluaciones fusionadas y pasadas lógicas por los pesos. Las páginas compartidas pueden contarse en varias RSS.
- `OUTPUTS` conserva por solicitud el índice del prompt, longitud de entrada, finales enmascarados, número de IDs distintos en decode, frecuencia máxima de un ID, primera divergencia frente a la primera ejecución del mismo prompt en el panel y SHA-256 de los 32.001 IDs como enteros u32 little-endian. El índice cero indica el token producido por prefill. La divergencia nula indica una secuencia idéntica.
- `WINDOWS` incluye 32 ventanas de 1.000 × solicitudes tokens, ordenados por tiempo real de entrega. Cada ventana registra duración, latencias p50 y p95 en milisegundos y procesos con entregas. Cada paso emite un ID por solicitud del proceso. Las ventanas representan avance medio y pueden incluir distintas profundidades de contexto entre procesos. No hay barreras intermedias. La latencia incluye el intervalo entre entregas de una misma secuencia. Los percentiles de cada ventana ponderan de igual forma cada paso, pues todos los procesos del grupo tienen el mismo número de secuencias.
- `TOTAL` usa los tokens exactos divididos por el tiempo entre el primer inicio y la última entrega. La tasa agregada dividida entre solicitudes mide el promedio por solicitud durante ese intervalo común. Los cuartos suman tokens y segundos antes de dividir. El tiempo de arranque, la compilación y el prefill quedan fuera.

Un recorrido por configuración permite medir la evolución durante la generación. La posición en la secuencia, el orden de ejecución, la contención y los cambios en los IDs pueden influir en el resultado. Forzar la longitud sirve para medir carga sostenida y puede provocar repeticiones. No se evalúa la calidad lingüística ni la latencia de llegada a un servicio en red.
