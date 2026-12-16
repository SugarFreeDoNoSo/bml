# BMLX en el ThinkPad · Cómo repetir la prueba

Primero [prepara los binarios y los pesos](README.md). Desde PowerShell 7 en esta carpeta, cada comando guarda una nueva serie en un directorio con fecha y hora.

```powershell
.\repetir.ps1 -Prueba qwen
.\repetir.ps1 -Prueba individual
.\repetir.ps1 -Prueba sostenida
.\repetir.ps1 -Prueba bonsai
.\repetir.ps1 -Prueba experts
```

Para repetir las cinco pruebas seguidas, ejecuta `.\repetir.ps1`. La prueba `sostenida` puede dejar menos de 100 MiB disponibles para el resto de las aplicaciones mientras se ejecuta. No requiere servidores, GPU, conexión de red ni privilegios de administrador. El lanzador admite la ruta de Python 3.12 mediante el parámetro -Python. Para ejecutar solo el binario, los archivos `*.cmdline.txt` contienen las líneas originales. Cada proceso deja libres sus asignaciones de memoria al terminar.

## Qué se ejecuta

* El código de partida es [BMLX de SugarFreeDoNoSo](https://github.com/SugarFreeDoNoSo/bml/tree/8d282f03c5377d9267905bd442ec897361a29a3f/tools/qwen4), con [llama.cpp 0f8f3d7](https://github.com/ggml-org/llama.cpp/tree/0f8f3d7b93ffb4db5b0ab5b159fe94b13d6593c9). Los archivos originales de BMLX se leen directamente de la carpeta vecina de Qwen 4.
* `port.py` genera en `port/` la parte local de `wire.hpp` y del operador de `main.cpp` sin el transporte POSIX. Usa el código de `l1.hpp` y `l1_dot.hpp` del repositorio para Qwen4. Instala el operador del proyecto y el adaptador denso en la copia local de llama.cpp. Desactiva la precarga global de los pesos para evitar leer de una vez más memoria de la que tiene el equipo.
* **Qwen4** usa el enrutador original, 40 capas, 256 expertos por capa y 8 expertos seleccionados por token y capa. El adaptador de Windows asocia las matrices de los expertos a las vistas GGUF de solo lectura que ya abrió llama.cpp. Se valida la geometría y se cuentan las evaluaciones y los productos por hilo. Es la ruta local con archivos mapeados. El despliegue integral con banco residente, DAG y procesos de Linux descrito en [L1.md](https://github.com/SugarFreeDoNoSo/bml/blob/8d282f03c5377d9267905bd442ec897361a29a3f/tools/qwen4/L1.md) necesita más memoria.
* **Bonsai** es denso. El adaptador experimental aplica `Matrix::multiply` o `l1::project` a Gate, Up y Down en 64 capas. Mantiene la transformación de Hadamard de Prism y usa el producto GGML Q2_0 × Q8_0. Se amplió la memoria temporal para una fila de 17.408 entradas en una copia separada. El kernel AVX2 específico de BMLX solo acepta Q4_K × Q8_K y se prueba con Qwen4.
* **stock** usa el grafo estándar de llama.cpp con el mismo binario y configuración de memoria. **base** usa BMLX sin bloques. **16-ggml** usa bloques de 16 KiB, emparejamiento y productos GGML. **16-avx2** cambia el producto de las matrices Q4_K por el de BMLX. El control GGML ya incluye instrucciones SIMD. En Qwen4, la ruta por bloques también reutiliza la activación cuantizada entre Gate y Up. La comparación de base y 16-ggml mide el cambio conjunto.
* Se compilaron 16 ranuras de estadísticas para admitir hasta ocho núcleos físicos. El panel medido usa cuatro hilos, con afinidad de proceso a los núcleos lógicos 0–3. Según [la topología de Windows](cores.json), cada uno tiene 48 KiB de L1D. Los núcleos 4–7 tienen 32 KiB. La afinidad solo dura lo que dura el proceso.

## Cómo se comparan las series

Los prompts de texto son «La capital de Chile es» y «Los primeros números primos son 2, 3, 5, 7,». Se ejecuta selección voraz sin plantilla de chat y se suprime el fin de generación para mantener la longitud fija. Cada consulta tiene su propio estado y 512 posiciones de contexto. En `individual` se usa únicamente la primera entrada durante 32 pasos. En las demás series avanzan las dos consultas en paralelo, con 8 pasos en `qwen`, 16 en `bonsai` y 64 en `sostenida`. Para cada variante se crea un contexto nuevo.

Después de un calentamiento excluido se alterna el orden de las variantes. La tasa agregada divide los tokens de ambas consultas por los segundos de generación. El primer token de cada consulta viene del procesamiento inicial y queda fuera de la tasa. Se compara también su identificador. Cada p95 se calcula sobre las rondas de una ejecución mediante el rango entero superior. Con pocas rondas coincide con el máximo. Se informa la mediana de las tasas y de los p95 por variante.

`peak_ws` registra el máximo acumulado de memoria física del proceso en bytes, incluidas las páginas de archivos mapeados. `available` toma la menor de dos lecturas de memoria disponible al comienzo y al cierre de la generación. `faults` incluye fallos de página blandos y duros. Con estos datos no se pueden deducir lecturas físicas de SSD ni aciertos de caché L1.

La prueba de `experts.exe` carga 64 expertos reales de la primera capa de Qwen4, 108 MiB en total, y usa activaciones sintéticas de semilla 226. Se fija al núcleo 0 y compara las salidas bit a bit con el control. Para cada variante se descarta una pasada y se miden siete en orden aleatorio reproducible. Con dos entradas se fuerza que compartan experto. Es un caso favorable al emparejamiento. Los tiempos son por evaluación de experto y no se pueden expresar como tokens por segundo.

## Archivos y comprobaciones

* `bench.cpp`, `experts.cpp` y `port.py` contienen las adaptaciones. `build.ps1` reconstruye ambos binarios y prueba la paridad de los kernels. El script regenera los dos archivos modificados de la copia desechable de llama.cpp desde su commit original. Usa GCC 16.2.0 de w64devkit 2.12.1, CMake 4.5.1 y Ninja 1.13.2 alojados en `tools/`.
* `download.py` y `get_qwen.py` recuperan por rangos las revisiones de [Bonsai 2.5](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF/tree/28a7093cc25bc151cc2b284c5570f12ce343fdcf) y [Qwen4](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/tree/3491e7cd686ae33d406931faf76db98fc6cb9c06). Verifican SHA-256 antes de aceptar cada archivo. Los pesos quedan en `model/`.
* `run.py` conserva tiempos e identificadores en JSONL y el texto en los registros `.err`. `summary.py` comprueba longitud, IDs, cobertura y tasas, y genera los CSV con separador de punto y coma y coma decimal. Solo se incluyen en el informe las series `bonsai`, `qwen`, `individual`, `sostenida` y `experts`.
* El ensayo preliminar `smoke` se descartó por omitir la transformación de Hadamard en el adaptador de Bonsai. La prueba `check` verificó la corrección antes del panel. Ambas quedan fuera de las estadísticas.
