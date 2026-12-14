# Etapa 1 · Identidad, reconstrucción y diagnóstico

## 1.1 y 1.2 · Control de Ohio

El [manifiesto de control](ohio-control.json) fija los hashes de los cuatro registros de ejecución, el inventario, la comparación publicada, los prompts y las identidades del modelo, backend, DAG, banco y ejecutables. La intervención histórica incluye el protocolo y la compilación de cada etapa. Se ejecutó primero la variante de IDs. Las tareas Fargate se renovaron entre corridas. El registro original identifica el host por tipo y el tokenizador por la imagen que lo contiene. No registró la ISA efectiva ni las secuencias tokenizadas completas de cada texto.

Ejecutar `python3 tools/qwen4/evidence.py` desde la raíz. El [auditor](../../../../tools/qwen4/evidence.py) verifica ambas etapas de cada [traza histórica](../../qwen4-bmlx-16/ids/). El comparador de identidades informa qué campos difieren del plan. La auditoría se interrumpe ante un archivo cambiado, un par incompatible, coberturas incompletas o contadores contradictorios. Las [pruebas de integridad](../../../../tools/test_qwen4_evidence.py) incluyen alteraciones idénticas en ambos extremos del socket.

| Medida reconstruida | Logits | IDs |
|---|---:|---:|
| Pasos de decode medidos | 384 | 384 |
| Salidas medidas con el primer token de cada solicitud | 390 | 390 |
| Salidas con calentamiento | 408 | 408 |
| Tiempo de decode medido en segundos | 87,621185 | 85,648800 |
| Tokens/s de decode | 4,382502 | 4,483425 |
| Tokens/s con prefill | 3,419231 | 3,476859 |
| Socket local, residuales de ida | 20.447.232 B | 20.447.232 B |
| Cabeceras de ida calculadas | 14.848 B | 14.848 B |
| Socket local, datos de retorno | 619.806.720 B | 1.632 B |
| Socket local, control de retorno | 14.848 B | 14.880 B |
| TCP de expertos, solicitudes de decode medido | 455.499.552 B | 455.499.552 B |
| TCP de expertos, respuestas de decode medido | 1.010.565.120 B | 1.010.565.120 B |
| Carga del grafo en las dos etapas | 17.998.254.080 B | 17.998.254.080 B |
| Carga del banco de expertos | 18.120.378.496 B | 18.120.378.496 B |

El socket local incluye prefill y calentamiento. Hubo 232 intercambios y 624 filas. Cada cabecera ocupa 64 bytes y la variante de IDs sincroniza otros 32 bytes de contadores. Las solicitudes a expertos combinan cabeceras, índices y activaciones. Para las respuestas se deducen 320 evaluaciones por token con 32 bytes de cabecera y 8.192 de datos. Son bytes de aplicación sin saludos ni encapsulado. La carga agrega las descargas de cada destino y puede incluir partes compartidas.

Las tasas reproducen el [resultado previo](../../qwen4-bmlx-16/ids/comparison.json) dividiendo tokens agregados por tiempo acumulado. La diferencia observada del 2,30 % sigue siendo exploratoria. Este recálculo local no añade una repetición al ensayo.

## 1.3 · Historial forzado

La [guía de reproducción](../../../../tools/qwen4/REPLAY.md) contiene los comandos. Las [pruebas](../../../../tools/test_qwen4_replay.py) usan las trazas originales para preparar entradas y un backend sintético para ejecutar la suite en lotes de 1, 2 y 4. Al perturbar el segundo máximo de un empate de 2,00 a 2,01 cambia el ganador pese a respetar la tolerancia. El comparador rechaza la paridad y sigue comprobando los mismos IDs de entrada. También detecta una diferencia de bytes con igual ID y un error numérico excesivo con igual ganador.

## Próximo ensayo de 1.4

La [serie anterior](../../qwen4-bmlx-16/concurrency/suite.txt) permite identificar las primeras elecciones distintas en generación libre. El paso 0 es la primera salida tras el prefill.

| Prompt | Caso individual | Casos con 2 y 4 textos | Primer paso distinto | ID individual | ID en ambos lotes |
|---|---:|---|---:|---:|---:|
| Valparaíso | 8 | 9 y 10 | 7 | 885 | 34704 |
| Estrellas | 5 | 9 y 10 | 3 | 188208 | 198848 |

Estos registros no contienen los vectores intermedios. Falta repetir la prueba con pesos reales, aislar la primera diferencia en las rutas o capas y verificar su causa. Las tareas 1.4 de este cambio y 4.5 del piloto siguen abiertas.
