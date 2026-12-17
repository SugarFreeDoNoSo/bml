# BMLX en Windows x64 · ThinkPad de 16 GB

Cuatro aplicaciones de chat local con CPU y un banco de pruebas del operador de [BMLX](../qwen4). Se probaron en Windows 11 Pro con un Intel Core Ultra 5 226V. La rama local de BMLX trabaja en un proceso, con cuatro hilos en los procesadores lógicos 0 a 3 y bloques de pesos de 32 KiB. La caché L1 de datos física de esos núcleos tiene 48 KiB.

- **[Qwen 4 completo en BMLX](completo/LEEME.md)** ejecuta el chat con un único binario nativo de Windows y 139 archivos BMLX en el SSD. Incluye los 882 tensores, el vocabulario y el grafo del modelo de texto. La aplicación funciona sin GGUF, llama.cpp, GGML, Python ni WebView2. [Pruebas y resultados](completo/RESULTADOS.md).
- **[Modelos en RAM](ram/LEEME.md)** permite alternar entre BMLX, el grafo estándar del mismo binario AVX2 y una compilación nativa de llama.cpp. Compara respuestas y muestra las mediciones guardadas. Qwen3.5 4B y 9B usan el producto AVX2 para Q4_K. Bonsai 2.5 27B usa el producto Q2_0 de GGML. El motor fija y comprueba todas las páginas de los pesos.
- **[Qwen 4 con SSD](demo/LEEME.md)** usa las matrices de los expertos del GGUF mapeado. Los pesos suman 32,90 GB. El proceso limita su conjunto de trabajo a un máximo de 7,5 GiB.
- **[Qwen 4 con banco persistente](banco/LEEME.md)** lee los 10.240 expertos desde archivos BMLX v2 preparados una vez. El índice y los bloques de hasta 32 KiB se conservan al liberar RAM. La ventana incluye una [comparación con GGUF y llama.cpp](banco/RESULTADOS.md).

[Resultados frente a llama.cpp](ram/RESULTADOS.md) · [Método y registros](ram/comparacion/METODO.md) · [Prueba de los expertos y bloques L1](RESULTADOS.md)

![Comparación en el ThinkPad](ram/pruebas/Resultados.png)

## Construir Qwen 4 completo

Sigue la [guía de la versión autónoma](completo/LEEME.md). Para construirla basta con PowerShell y las herramientas de C++ de w64devkit. Las tres partes originales solo se leen durante la preparación inicial del modelo y en las pruebas opcionales contra el original.

## Construir las otras tres aplicaciones

Usa PowerShell 7 en Windows x64 con Git, Python 3.12, curl, CMake, Ninja, GCC de w64devkit con OpenMP y el runtime de WebView2. El compilador de la ventana es el de .NET Framework 4 de Windows. Las pruebas originales usaron w64devkit 2.12.1, CMake 4.5.1 y Ninja 1.13.2. Deja los comandos disponibles en PATH. Si Python se encuentra en otra ruta, los scripts que lo invocan admiten `-Python`.

Desde la raíz de bml, prepara las dependencias y compila. El primer paso descarga el commit de llama.cpp fijado en el código y comprueba el paquete NuGet de WebView2 por SHA-256. El directorio local `llama` queda reservado para la compilación. El adaptador regenera `llama-graph.cpp` y `llama-model-loader.cpp` desde ese commit. Evita guardar cambios propios en esa copia.

```powershell
Set-Location tools/thinkpad
$env:PYTHONUTF8 = '1'
.\preparar.ps1
.\build.ps1
.\ram\compilar.ps1
.\demo\compilar.ps1
.\banco\compilar.ps1
```

Los siguientes pasos son opcionales e independientes. Elige los archivos que quieras usar. Los pesos, los ejecutables y las copias auxiliares de repositorios quedan fuera de Git.

| Desde tools/thinkpad | Archivos | Espacio aproximado |
|---|---|---:|
| `python ram/descargar.py` | Qwen3.5 4B y 9B Q4_K_S | 7,98 GB |
| `python download.py` | Ternary Bonsai 2.5 27B Q2_0 | 7,67 GB |
| `python get_qwen.py` | Qwen4-35B-A3B Q4_K_M en tres partes | 32,90 GB |
| `python banco/generar.py` | Banco BMLX local, requiere los tres GGUF de Qwen 4 | 18,15 GB adicionales |

Cada descarga verifica la revisión y el SHA-256. Abre `ram\BMLX - Modelos en RAM.exe`, `demo\Qwen 4 - BMLX.exe` o `banco\Qwen 4 - Banco BMLX.exe`. Selecciona un modelo que hayas descargado. Las vistas **Resultados** y **Comparar** funcionan sin pesos. Para ejecutar la inferencia íntegramente en RAM se requiere el tamaño del GGUF más 2 GiB disponibles. La configuración de afinidad y las etiquetas de hardware son específicas del ThinkPad medido.

## Verificar y repetir

Las tres primeras líneas recalculan los resúmenes a partir de las observaciones publicadas. La última comprueba la interfaz compilada sin cargar modelos. Las capturas y los registros de integración pueden actualizarse al repetir las pruebas de ventana.

```powershell
python ram/comparacion/resumen.py
python ram/comparacion/tarjetas.py --resumir
python ram/comparacion/integrar.py
.\ram\pruebas\verificar.ps1 -SoloVista
```

Para repetir la comparación con inferencia, genera los binarios de medición y elige una [serie](ram/comparacion/METODO.md). La rápida necesita solo el 4B. Las demás pruebas de la ventana se ejecutan con `ram\pruebas\verificar.ps1` sin opciones y requieren los tres modelos residentes.

```powershell
python ram/comparacion/qwen4.py --preparar
.\ram\comparacion\compilar-pruebas.ps1
.\ram\comparacion\repetir.ps1 -Prueba rapida
```

Los datos publicados incluyen preguntas sintéticas, métricas y capturas de la ventana de pruebas. La aplicación normal conserva el chat en memoria hasta que lo borres o cierres la ventana. No se incluye el transporte distribuido de BMLX.
