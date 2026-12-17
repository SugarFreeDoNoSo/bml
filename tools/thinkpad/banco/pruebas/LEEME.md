# Repetir las pruebas del banco

Los dos primeros comandos requieren únicamente Python 3.12. Ejecútalos desde `tools/thinkpad`. El primero usa archivos pequeños temporales. El segundo recalcula las medianas incluidas en la aplicación desde los registros de la prueba real.

```powershell
python banco/pruebas/test_generar.py
python banco/pruebas/test_evidencia.py
```

Para repetir la prueba real, sigue la [preparación](../LEEME.md) con los tres GGUF y el banco instalados. Cierra otras sesiones de inferencia antes de medir. El lanzador de pruebas de interfaz no envía teclas al escritorio. Su ventana queda fuera de pantalla y solo accede al documento del propio programa.

```powershell
.\banco\compilar.ps1 -Pruebas
python banco/generar.py --verificar
.\banco\pruebas\paridad.exe
python banco/pruebas/persistencia.py
$p = Start-Process -FilePath "$PWD\banco\Verificar.exe" -WorkingDirectory "$PWD\banco" -WindowStyle Hidden -Wait -PassThru
if ($p.ExitCode) { throw 'Falló la verificación de la interfaz' }
python banco/pruebas/comparar.py
```

`Verificar.exe --layout` limita la prueba a la ventana y las mediciones históricas. La prueba completa actualiza capturas e `interfaz.log` en la carpeta `pruebas` de la instalación y acorta la espera de descarga automática a seis segundos. El ejecutable normal usa dos minutos. Las pruebas de consola guardan los resultados de nuevas ejecuciones en `banco/series`. La ventana incorpora la serie de referencia cuando se compila. Para actualizarla después de repetir las seis rondas, conserva juntos `serie.jsonl` y `medianas.json` en `banco/pruebas`, valida las cifras y recompila la ventana con `.\banco\compilar.ps1 -SoloInterfaz`.

## Qué comprueba cada programa

- `paridad.exe` abre el banco y las matrices de referencia en un solo proceso de prueba. Compara cada intervalo de filas directamente con su proyección GGUF. Evalúa todos los expertos con una entrada y con dos, usando vectores reproducibles. Compara bit a bit los resultados AVX2 del operador original y del lector de bloques. Las pruebas negativas alteran copias en memoria de los datos, una cabecera, el desplazamiento y una suma de control.
- `persistencia.py` lanza el motor de producción y un segundo ejecutable de ensayo. El segundo usa `PAGE_NOACCESS` solo en su propio mapeo de las páginas completas de expertos enrutados del GGUF. Los bordes que podrían contener otros tensores conservan su protección original. Ambos procesos deben dar las mismas respuestas, reutilizar el prefijo de la segunda pregunta y dejar intactos los identificadores de archivo, tamaños y marcas de tiempo. La prueba de aislamiento no modifica pesos en disco.
- `comparar.py` utiliza el mismo generador de binarios de medición que la [prueba anterior](../../ram/comparacion/qwen4.py). La inyección de tokens de referencia está disponible únicamente en los binarios de prueba. El comparador usa tres procesos sucesivos para la generación libre y dieciocho para las seis rondas. Cada proceso medido realiza dos consultas sin compartir contexto KV. Las tres variantes alternan las seis permutaciones posibles.
- `test_evidencia.py` comprueba las 39 observaciones, los identificadores de entrada y de salida, los contadores de cobertura, el límite común de memoria, la separación de procesos y las estadísticas que muestra la ventana. Las predicciones libres de llama.cpp se guardan separadas de la secuencia común.

Con una instalación independiente en `C:\ruta`, añade `--raiz C:\ruta` a los scripts de inferencia, ejecuta `paridad.exe` con esa carpeta como directorio de trabajo y usa la ruta de su `banco\Verificar.exe`. Las evidencias publicadas contienen solo preguntas de prueba.
