# Cómo reproducir la comparación

El entorno local es un ThinkPad con Windows 11 Pro, Core Ultra 5 226V y 16 GB. Se usa una sola secuencia de texto, cuatro hilos fijados a los núcleos de rendimiento, sin GPU ni servidor. La comparación evalúa esta adaptación local de [BMLX](https://github.com/SugarFreeDoNoSo/bml/tree/8d282f03c5377d9267905bd442ec897361a29a3f/tools/qwen4) sobre [llama.cpp](https://github.com/ggml-org/llama.cpp/tree/0f8f3d7b93ffb4db5b0ab5b159fe94b13d6593c9). Se mantienen la atención, la tokenización y el resto del grafo de llama.cpp.

## Ejecutar

Cierra las demos para que no queden otros pesos cargados. Desde PowerShell, ve a la carpeta `tools/thinkpad` con los [binarios y modelos preparados](../../README.md). Las pruebas usan los binarios y modelos disponibles y crean una carpeta nueva dentro de `ram/comparacion`. No hace falta privilegio de administrador. El parámetro opcional `-Python` permite indicar la ruta de un Python 3.12.

```powershell
.\ram\comparacion\repetir.ps1 -Prueba rapida
.\ram\comparacion\repetir.ps1 -Prueba ram
.\ram\comparacion\repetir.ps1 -Prueba ssd
.\ram\comparacion\repetir.ps1 -Prueba tarjetas
.\ram\comparacion\repetir.ps1 -Prueba completa
```

Elige una de las cinco líneas. La rápida ejecuta el par AVX2 con 4B. La de RAM añade 9B y 27B. La de SSD se limita a Qwen 4. La de tarjetas usa las preguntas de inicio con 4B y 9B. La completa incluye también las comprobaciones con compilación nativa y guarda tablas CSV y JSON. Las series completas pueden tardar bastantes minutos. La validación descarta los calentamientos del cálculo de las medianas.

## Controles

| Serie | BMLX | llama.cpp | Qué permite comparar |
|---|---|---|---|
| `igual` | Operador local en el binario AVX2 | Grafo estándar en el mismo binario y proceso | Efecto del operador, con las bibliotecas y los pesos de la demo |
| `operador` | Operador local en el binario nativo | Grafo estándar en el mismo binario y proceso | Efecto del operador con GGML nativo y sin reordenar pesos |
| `aplicacion` | Operador local en la compilación AVX2 | Biblioteca limpia de llama.cpp con opciones CPU nativas | Resultado de dos configuraciones completas, que difieren también en compilación y disposición de pesos |
| `ssd` | Expertos Q4_K de BMLX en Qwen 4 | Expertos del grafo estándar en el mismo binario y proceso | Efecto del operador de expertos en un modelo mapeado sobre el SSD |

La biblioteca AVX2 tiene F16C y FMA activos. Se desactivaron GGML_NATIVE, GGML_OPENMP y GGML_CPU_REPACK. La nativa usa las opciones CPU predeterminadas de CMake en modo Release con `-march=native`, OpenMP y reordenación disponibles. En `operador` se desactiva esta última en ejecución para mantener la misma disposición de filas. En `aplicacion` el control nativo usó 168 tensores CPU_REPACK en cada Qwen3.5 y ninguno en Bonsai. La copia de referencia sin modificaciones está en `ram/ref`. El compilador es GCC de w64devkit. Se enlaza la biblioteca de inferencia directamente a un programa idéntico de medición. No intervienen la interfaz ni un servidor HTTP.

Los modelos de texto residentes usan 2048 tokens de contexto, bloques de entrada de 32 tokens, modo de carga completo y carga diferida desactivada. En `igual` y `operador` se calienta cada uno de dos procesos y se invierte el orden de las cuatro mediciones del primero en el segundo. El orden es ABBA y BAAB, con A para llama.cpp y B para BMLX. En `aplicacion` se lanzan cuatro procesos en orden ABBA. Se miden dos turnos de cada proceso tras un turno de calentamiento. Las cargas y calentamientos se conservan con `rep=0`. No hay inferencias simultáneas.

## Qué significa cada cifra

* La pregunta es «Escribe una lista numerada de 60 animales distintos, uno por línea». Incluyendo la plantilla hay 54 tokens de entrada en los tres modelos residentes. Se crea un contexto nuevo en cada turno. La serie de Qwen 4 usa su propia plantilla. El límite de salida es de 48 tokens.
* En primer lugar se genera texto de forma libre y determinista con BMLX. En cada paso de la comparación, ambos motores calculan los logits y eligen su candidato. A continuación se utiliza el mismo identificador de token de la secuencia de referencia como entrada del paso siguiente. Así se compara el coste de la misma continuación. El registro conserva por separado los candidatos calculados (`predicted`) y la secuencia común (`ids`). No se evalúa la calidad de las respuestas. La [prueba sin imponer tokens](../pruebas/resumen.csv) se informa por separado.
* **Tokens/s** se calcula para cada turno con los 47 intervalos desde el primer token al último. La tabla usa medianas de cuatro turnos medidos por variante. En el CSV, `conjunto_s` es el total de intervalos dividido por la suma de sus tiempos. El percentil 95 del paso se calcula sobre los 188 intervalos de cada variante en RAM.
* **Primer token** abarca desde la petición al motor hasta el primer token generado. Incluye el contexto, el procesamiento de la entrada y las comprobaciones de residencia previas a la respuesta. **Total** va desde la petición hasta completar la generación. La auditoría de memoria posterior y el dibujo de la interfaz quedan fuera. La tabla de rendimiento se mide con el modelo ya cargado. En el chat interactivo también se cuenta la carga si la hubo.
* **RAM** corresponde al conjunto de trabajo del motor, medido por Windows. Se enumeran los tensores GGUF y sus páginas de datos en memoria privada. Se llama a [VirtualLock](https://learn.microsoft.com/en-us/windows/win32/api/memoryapi/nf-memoryapi-virtuallock) y se comprueban los bits [Valid y Locked](https://learn.microsoft.com/en-us/windows/win32/api/psapi/ns-psapi-psapi_working_set_ex_block) mediante [QueryWorkingSetEx](https://learn.microsoft.com/en-us/windows/win32/api/psapi/nf-psapi-queryworkingsetex). Se comprueba la carga, el inicio del turno, el final del procesamiento de entrada y el final de la respuesta. Se recogen los contadores de lectura del proceso después de la carga. Cero bytes no implica que todo Windows estuviera inactivo.
* **32 KiB** es el presupuesto de pesos por bloque del operador. La L1 de datos física de cada núcleo de rendimiento de este equipo tiene 48 KiB. Estos tiempos no miden directamente la tasa de aciertos de caché. En Qwen3.5 el operador cubre las proyecciones de compuerta, subida y bajada de las capas densas. Usa el producto AVX2 de BMLX en las 92 matrices Q4_K y GGML para las cuatro Q5_K. La ruta de Bonsai usa GGML para las 192 matrices Q2_0, con el recorrido por bloques de BMLX.
* En **Qwen 4** se conserva el mapeo del modelo de 32,90 GB. Ambos grafos comparten un límite de conjunto de trabajo de hasta 7,5 GiB, con la precarga global desactivada. Se calienta una vez cada variante y se ejecutan cuatro pares alternando qué motor se mide primero. Las páginas de archivo pueden permanecer en la caché del sistema. Las medidas dependen también del patrón de acceso a memoria y al SSD.

## Preguntas del chat

[tarjetas.py](tarjetas.py) lee directamente de la aplicación las preguntas sobre caché L1, palíndromos en Python y un día en Valparaíso. Primero genera una referencia de hasta 128 tokens por pregunta y modelo, libremente con BMLX en la primera y la tercera y con llama.cpp en la segunda. Después, ambos grafos AVX2 procesan esas mismas secuencias dos veces, en orden inverso la segunda vez. Cada motor hace seis turnos medidos por modelo con los pesos cargados y el contexto vacío. La interfaz presenta la velocidad conjunta, la mediana hasta el primer token y el tiempo medio por turno. Cada turno puede tener distinta longitud, siempre igual en ambos motores dentro de cada par. La salida de código se trata como texto y no se ejecuta.

## Archivos

[resumen.py](resumen.py) comprueba la identidad de los tokens de entrada y salida, la cobertura de cada operador, la memoria y las lecturas. En [resumen.json](resumen.json) se guardan las cifras y las huellas SHA-256 de los registros. Cada archivo JSONL conserva una fila por turno. Los archivos [parejas.py](parejas.py) y [qwen4.py](qwen4.py) documentan las secuencias exactas. Para auditar las series originales sin repetir las inferencias, ejecuta `python ram/comparacion/resumen.py` con Python 3.12.

La ventana **Resultados** incorpora un [resumen numérico](../src/mediciones.json) mediante [integrar.py](integrar.py), sin mensajes del chat. Una ejecución posterior de las pruebas deja los datos originales intactos y no cambia esa instantánea.

Si se desea recompilar en el árbol existente y con los ejecutables cerrados, se puede usar la siguiente secuencia. Se conservan las bibliotecas genéricas ya construidas en `build` y la [adaptación original](../../METODO.md). El paso de Qwen 4 crea exclusivamente una copia para las pruebas.

```powershell
.\ram\comparacion\compilar-llama.ps1
python .\ram\comparacion\qwen4.py --preparar
.\ram\comparacion\compilar-pruebas.ps1
.\ram\compilar.ps1
```

## Probar la ventana y los motores

`.\ram\pruebas\verificar.ps1` compila una versión de prueba de la ventana y comprueba sus controles, el panel de resultados, los cambios entre motores, la cancelación de una comparación, el historial, el cambio entre modelos, la fijación de pesos y la liberación de la RAM. Usa los motores de producción y un perfil temporal independiente de WebView2. Deja los registros y capturas en `ram/pruebas`. Con `-SoloVista` revisa el diseño y las cifras guardadas sin cargar ningún modelo.
