# Formato de Qwen 4 de texto para Windows x64

El compilador de BMLX recibe la [revisión fijada de Qwen4-35B-A3B Q4_K_M](../../qwen4/weights.sha256). Construye un programa para un único modelo. El motor abre únicamente la carpeta compilada. No hay servidor, intérprete de plantillas, conversión de pesos durante el chat ni código generado al recibir un mensaje.

## Inventario

| Componente | Archivos | Bytes en SSD | Cobertura |
|---|---:|---:|---|
| `nucleo-*.bmlx` | 56 | 14.841.708.544 | 762 tensores, 452.933 bloques |
| `w*-*.bmlx` | 80 | 18.149.870.080 | 120 tensores, 573.440 bloques |
| `vocabulario.bmlx` | 1 | 15.324.475 | 248.320 entradas, 247.587 fusiones y plantilla |
| `indice.bmlx` | 1 | 7.455.504 | Grafo, tabla de tensores, plan de expertos, sumas de verificación |
| `sello.bmlx` | 1 | 40 | Longitud e identidad SHA-256 del índice |
| Total | 139 | 33.014.358.643 | 882 tensores, 1.026.373 bloques |

Las tres matrices de cada una de las 40 capas de expertos tienen 256 planos. Por eso 120 tensores cubren 10.240 expertos y 30.720 proyecciones. La carga útil es de 32.886.833.664 bytes. El resto corresponde a cabeceras, alineación, índices y vocabulario. Los datos se conservan en su representación cuantizada original.

## Compilación

1. `source.hpp` valida tamaño y SHA-256 de las tres partes antes de consultar los desplazamientos. `offsets.inc` contiene los comienzos de las matrices en unidades de 32 bytes, en el orden de ranura y capa de `shapes.inc`. El espacio de datos concatena la segunda parte desde el byte 8.768 y la tercera desde el byte 48.032. Los intervalos ordenados deben cubrir todos los bytes sin huecos ni solapamientos. Esta tabla solo se aplica a esos tres archivos exactos.
2. El compilador transforma el vocabulario en secuencias de bytes, un índice directo para los 256 bytes, tablas de búsqueda por palabra y por par y la plantilla de origen. La rama de chat de texto con razonamiento desactivado queda implementada en `tokenizer.hpp`. La tabla de categorías Unicode está incorporada al ejecutable.
3. `arrange` genera las operaciones por capa. El bit 0 selecciona atención completa en las capas 3, 7, …, 39 y el bit 1 inserta PLE en la capa 1, numerando desde cero. Las demás capas de atención ejecutan Gated DeltaNet. El programa contiene las dimensiones de los estados, el enrutamiento, la configuración de RoPE, los multiplicadores y cubetas de PLE y la tabla completa de tensores.
4. Cada bloque del núcleo mide 32.768 bytes y contiene filas completas de un único tensor. Se rellena su cola con ceros. El registro externo de 16 bytes identifica el tensor, la primera fila, la cantidad de filas y el CRC32C. Hay hasta 8.192 bloques por archivo. El índice permite leer directamente una fila, incluso en las tablas grandes de embeddings.
5. Los archivos de expertos conservan la disposición [BMLX v2](../banco/src/layout.hpp). Cada experto tiene 37 pares de proyecciones de entrada y 19 grupos de salida. Son 93 registros en 56 bloques de hasta 32 KiB, incluidas sus cabeceras. La asignación entre 16 particiones es lógica y local. El motor obtiene dirección, tamaño y CRC32C del plan incluido en el índice.
6. `bmlx-pack` escribe en un directorio nuevo, verifica el índice contra el SHA-256 esperado, relee los archivos y publica la carpeta mediante un cambio de nombre en el mismo volumen. Rechaza un destino que ya exista. Si se interrumpe el proceso desde fuera, puede quedar una carpeta temporal con sufijo `.building-PID`.

## Carga y ejecución

El formato usa enteros de ancho fijo y el orden de bytes de x86-64. `Program` ocupa 208.576 bytes y los registros del núcleo van a continuación. El SHA-256 fijado en el ejecutable cubre indirectamente los pesos y el tokenizador mediante sus hashes en el índice. Al abrir se validan el sello, el índice, las dimensiones, la cobertura, el vocabulario, los tamaños y las cabeceras exteriores. Los archivos se abren en modo de solo lectura, sin permitir escritores simultáneos.

La ejecución normal verifica el CRC32C al primer uso de cada bloque del núcleo y de cada experto durante esa apertura. `--verificar` lee todos los archivos y valida además cada SHA-256. Las sumas detectan corrupción. La confianza en la versión procede de la identidad compilada en el ejecutable.

La ventana de trabajo reside en RAM. El resto permanece en el SSD y Windows puede conservar páginas en su caché de archivos. El proceso de chat fija un máximo de 7,5 GiB para su conjunto de trabajo y lo reduce si hay menos memoria disponible. Este límite no mide toda la memoria usada por Windows ni fija las páginas en RAM. Los bloques de 32 KiB son una decisión del algoritmo. La caché L1 de datos de los núcleos de rendimiento del equipo medido tiene 48 KiB.

El evaluador conserva el estado recurrente, las filas de la convolución, las claves y valores de atención y los grupos del indexador. Procesa lotes de hasta 32 tokens y genera de uno en uno. Ejecuta las cuatro corrientes residuales, el experto compartido y ocho de los 256 expertos enrutados de cada capa por fila evaluada. Cuando dos entradas contiguas comparten experto se reutiliza el bloque leído. En la última capa solo hace falta proyectar la última fila del lote después de actualizar todos los estados de atención. El vocabulario de salida contiene 248.320 puntuaciones por predicción.

Los controles de chat se insertan como identificadores reservados. El texto escrito por el usuario solo puede producir tokens ordinarios. Se reutiliza el estado si el historial procesado es prefijo exacto del nuevo mensaje. Al superar el límite se descartan turnos antiguos completos. La cancelación invalida el estado parcial. Liberar RAM cierra los mapas y conserva el texto de la sesión. Cerrar la aplicación descarta la conversación y deja intacto el modelo.
