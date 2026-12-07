# Piloto BMLX: resultados y comparación CPU–GPU a igual coste

**Corte: 7 de diciembre de 2026 · gpt-oss-20b · AWS Ohio (`us-east-2`).**
La proyección CPU reprodujo la referencia independiente. **No hay un ganador
medido en inferencias por dólar:** no se ejecutó la L4 ni se cronometró una
C7i en EC2. A tarifa pública de cómputo, una G6 debe procesar **2,2543 veces**
tantas entradas correctas por segundo como una C7i para igualar su coste por
entrada. Ese es el umbral que debe contrastar el experimento.

## Qué se midió

| Carga y procedencia | Resultado numérico | Tiempo y alcance |
|---|---|---|
| Proyección CPU local, reproducida en este corte: experto 4, 17 filas, 1.530 grupos MXFP4 | Top-4 `[4, 29, 26, 13]`; errores máximos de router y proyección **0** contra la referencia | **3,696 ms** de etapa; **3,048 ms** de despacho y recepción en una tanda de dos bloques. Una observación. |
| Sublayer MoE 0 completa, evidencia CPU local previa, entradas A y B fijadas | Rutas `[4, 9, 21, 26]` y `[13, 6, 1, 29]`; errores absolutos máximos de la salida Rust frente a FP32: **0,0004012** y **0,0003298** | Medianas del ejecutor Python con ambas rutas residentes: **5,998 s** (A), **5,984 s** (B), **5,888 s** (alternando). Diez muestras por secuencia. |
| Misma subcapa en CPU C7i y en GPU L4 de Ohio | Pendiente en ambos hosts | Sin latencias EC2, muestras CUDA, transferencias medidas ni coste facturado. |

La tanda de la proyección transfirió **26.034 bytes**: 26.010 de datos y 24 de
cabecera, sin relleno; el índice ocupa 572 bytes. Pico RSS del proceso: 52.028
KiB. La subcapa completa incluye las dos proyecciones de cada uno de los cuatro
expertos y el residual. Ninguna de estas cargas mide un token de extremo a
extremo. [Reproducción de la proyección](local-stage.md) ·
[Muestras CPU y evidencia de paridad](ec2-local-results.json).

### Misma proyección: despacho por tanda frente a asignación directa

Corrida local ARM64 con dos contenedores Podman persistentes de la misma
imagen, uno por modalidad, sin red y con límite de una CPU cada uno. En ambos
se envió la misma activación y se evaluaron los mismos 17 productos escalares.
El primero despachó los dos bloques en una tanda a un solo hilo de trabajo;
el segundo recibió directamente la petición para el experto 4 y reutilizó
los dos bloques precargados. Cada respuesta, incluidos dos calentamientos
por modalidad, se contrastó con los 17 valores de la referencia NumPy
decodificada de las bandas originales del checkpoint.

| Modalidad | Mediana ida y vuelta | Mediana dentro del worker | Pico RSS del proceso | Pesos + índice leídos al iniciar | Pesos + índice leídos por petición | Error absoluto máximo |
|---|---:|---:|---:|---:|---:|---:|
| Tanda de 2 bloques | 3,244 ms | 2,861 ms | 28.980 KiB | 0 + 0 B | 26.034 + 572 B | 0 |
| Contenedor asignado al experto | 2,526 ms | 2,139 ms | 28.788 KiB | 26.034 + 572 B | 0 + 0 B | 0 |

Diez muestras medidas por modalidad, alternando el orden. La precarga
residente duró 0,155 ms, aparte del arranque del contenedor. La ida y vuelta
incluye el transporte por stdin/stdout de Podman: 27.402 bytes de petición;
400 bytes de respuesta con métricas en tanda y 394 en residente. Los bytes
de pesos son lecturas lógicas de archivo, no lecturas físicas de disco ni
tráfico de red; los pesos residentes se siguen leyendo en memoria. El RSS
incluye el intérprete. La diferencia de tiempo incluye también planificación,
despacho y creación del pool de la ruta por tandas; no aísla la caché.
Esta comparación cubre una proyección local, no Fargate ni un token completo.

[Muestras, referencia, digest de imagen y hash de pesos](container-projection-results.json).
Con el pack fijado en [la receta de proyección](local-stage.md), reproducir con
`OPENBLAS_NUM_THREADS=1 python3 tools/compare_bmlx_containers.py /ruta/al/pack`.

## Qué compra el mismo importe

AWS Price List, `GetProducts` para `AmazonEC2`, consultado el 7 de diciembre.
Precios efectivos el 1 de diciembre de 2026, Linux On-Demand, tenencia
compartida, capacidad usada, sin software adicional. Se eligieron estos dos
tipos como comparadores de precio; las mediciones locales no proceden de ellos.

| Instancia | SKU de AWS | USD por hora de instancia | Tiempo de cómputo por 0,357 USD |
|---|---|---:|---:|
| CPU `c7i.2xlarge` | `72N74AKYBADXSG5S` | 0,3570 | 60,00 min |
| GPU `g6.xlarge` (L4) | `NES344FTJTVN47RU` | 0,8048 | 26,62 min |

Con el mismo presupuesto, para igualar el número de entradas correctas, la
GPU tiene que compensar su menor tiempo disponible:
`0,8048 / 0,3570 = 2,2543`. Por encima de esa razón de rendimiento, gana la
GPU en entradas por dólar de cómputo; por debajo, gana la CPU. Los **0,357 USD
son una unidad de comparación**, no un presupuesto autorizado ni el coste total
del piloto. No se han convertido los tiempos de un host local en una supuesta
factura EC2.

Para comparar el **coste total** de una corrida, usar en ambos hosts las
mismas entradas, el mismo número de repeticiones y los mismos controles de
paridad. Contar sólo salidas correctas; si falla la paridad, descartar la
comparación. Reportar por separado latencia residente, arranque/carga,
transferencias y tiempo facturable hasta terminar la instancia. La métrica
final es `entradas correctas / USD totales`, incluidos EBS, S3, red, endpoints
y logs atribuibles. [Protocolo CPU/L4](ec2-comparison.md).

## Por qué falta la medición GPU

El preflight de AWS MCP devolvió **16 vCPU estándar y 0 vCPU G/VT**; el tramo
L4 exige al menos 4 libres. No había instancias en ejecución, endpoints de VPC
ni una ruta privada verificada para datos y administración. La oferta del tipo
de instancia en una zona no garantiza cuota ni capacidad. No se aprovisionaron
recursos. Faltan también el límite acumulado de gasto del operador y la
conciliación de compromisos antes de reservar la corrida.
