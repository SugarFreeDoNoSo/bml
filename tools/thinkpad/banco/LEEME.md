# Qwen 4 · Banco BMLX

Abre **Qwen 4 - Banco BMLX.exe**. El programa solo necesita abrir los pesos cuando envías una pregunta. El botón **Comparar** muestra mediciones guardadas en el ThinkPad. Puedes consultarlas mientras chateas.

1. Elige **Explica la caché L1** o escribe una pregunta. En el panel lateral, **Expertos leídos** cuenta cuántos expertos distintos ha comprobado el proceso desde que abrió el banco.
2. Abre el icono de información junto a **Rendimiento**. Anota los primeros 12 caracteres del manifiesto y fíjate en dos tiempos distintos. La apertura del banco mide el índice, las comprobaciones iniciales y los mapas de archivo. El primer token incluye además la carga del modelo y el procesamiento del mensaje.
3. Pulsa **Liberar RAM** y pregunta «¿Me das otro ejemplo?». Se conserva la conversación y el proceso nuevo usa el mismo manifiesto. La caché de contexto del proceso anterior se libera. El banco de pesos permanece en el SSD.
4. En **Comparar**, alterna **Proceso nuevo** y **Segunda consulta**. Las cifras de esa vista son las medianas del [ensayo guardado](RESULTADOS.md). El panel de rendimiento muestra tu propia ejecución.

**Enter** envía, **Mayús + Enter** inserta una línea y **Esc** detiene la generación. **Ctrl + N** inicia un chat nuevo tras pedir confirmación. El historial se mantiene en la memoria de la ventana y se descarta al cerrarla. El motor se libera tras dos minutos sin uso.

![Chat con el banco de expertos en el SSD](pruebas/Respuesta.png)

## Qué queda guardado

Los tres GGUF de **Qwen4-35B-A3B Q4_K_M** ocupan 32,90 GB y se conservan para el vocabulario, el enrutador, la atención, los expertos compartidos y el resto del grafo. El nuevo banco duplica únicamente los pesos de los expertos enrutados y añade sus cabeceras e índice. Ocupa **18,15 GB adicionales**, unos **16,90 GiB**. En total se necesitan aproximadamente 51,05 GB de disco para esta variante y sus GGUF.

La aplicación abre los archivos en modo de lectura. Windows trae páginas a la RAM según se accede a ellas. En este equipo de 16 GB se limita el conjunto de trabajo del motor a un máximo de 7,5 GiB y se reserva margen para otras aplicaciones. El modelo completo excede la RAM física. El conjunto de trabajo de un proceso tampoco incluye toda la caché de archivos de Windows.

`model/Qwen4-35B-A3B-BMLX-L1-32/` contiene los siguientes archivos.

| Archivos | Función |
|---|---|
| `w0-0.bmlx` a `w15-4.bmlx` | 80 paquetes BMLX v2 de 128 expertos, con 16 particiones lógicas y 5 paquetes por partición. Todos se leen localmente. |
| `plan.l1` | Índice binario de 165.748 bytes. Guarda la secuencia de filas y, por experto, archivo, desplazamiento, longitud y CRC32C. |
| `manifest.json` | Manifiesto nativo de BMLX con SHA-256 de los tres GGUF y de los 80 paquetes. |
| `bank.json` y `bank.sha256` | Identifican el plan y el manifiesto. Registran tamaños y fechas para detectar sustituciones sin releer todos los pesos. |

Se conserva la cuantización Q4_K de los expertos. El compilador de pesos reordena filas completas e intercala compuerta y entrada. Cada uno de los 10.240 expertos tiene 37 bloques de hasta 14 filas de compuerta y 14 de entrada, seguidos por 19 bloques de hasta 113 filas de salida. Los máximos son 32.320 y 32.576 bytes, incluidas las cabeceras. Los últimos bloques de cada proyección son más pequeños. En total se almacenan 573.440 bloques y 952.320 registros de proyección.

Los **32 KiB** limitan los pesos y las cabeceras por bloque. La L1 de datos física de cada núcleo de rendimiento tiene 48 KiB. El kernel AVX2 está compilado en el ejecutable. El enrutamiento, las activaciones Q8_K y los productos se calculan para cada entrada. Si dos posiciones contiguas eligen el mismo experto, el motor aplica el bloque a ambas antes de avanzar. El contador de visitas registra estos recorridos y puede superar el número de bloques guardados. No mide lecturas físicas del SSD.

## Preparar una instalación desde el repositorio

Sigue primero la [preparación de Windows](../README.md) y ejecuta estos comandos desde `tools/thinkpad` en PowerShell 7 con Python 3.12 y las dependencias ya compiladas. Si tienes los tres GGUF verificados, puedes omitir la descarga. Se comprueba que haya al menos 2 GiB de margen adicional al crear el banco.

```powershell
python get_qwen.py
.\banco\compilar.ps1 -Pruebas
python banco/generar.py
& '.\banco\Qwen 4 - Banco BMLX.exe'
```

Para trabajar con los pesos fuera del repositorio, usa `-Destino C:\ruta\banco` al compilar y `--raiz C:\ruta` al generar o verificar. El motor toma `model` de la carpeta que contiene `banco`. El generador y las pruebas de consola quedan junto al código fuente.

El primer `generar.py` valida los SHA-256 de los GGUF, escribe en un directorio temporal del mismo volumen y solo publica el banco después del sellado. Volver a ejecutarlo con el banco intacto informa `REUSED` y `compiled=0`. El chat no ejecuta el compilador, Python ni un cliente de red. Los archivos originales y los paquetes deben conservar sus nombres, tamaños y fechas de modificación.

## Integridad y diagnóstico

```powershell
python banco/generar.py --verificar
```

La comprobación completa lee los tres GGUF y los 80 paquetes. En el uso diario, el lector comprueba el sello local, el índice y sus límites, los metadatos de origen, las cabeceras externas y las fechas. Valida el CRC32C y las cabeceras de cada experto al acceder a él por primera vez en el proceso. Si falla la validación se interrumpe la generación. El sello local sirve para detectar daños accidentales. Una copia procedente de terceros requiere una referencia de confianza independiente.

Si cambia un archivo o una fecha, cierra la aplicación y revisa el diagnóstico antes de volver a generar. El generador rehúsa sobrescribir una carpeta instalada que no supera la comprobación. Para rehacerla conserva una copia fuera de la ruta de instalación o aparta la carpeta y asegúrate de tener suficiente espacio para el nuevo banco. La [demo desde GGUF](../demo/LEEME.md) sigue disponible de forma independiente.
