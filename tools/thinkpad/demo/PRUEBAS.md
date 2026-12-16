# Verificación de Qwen 4 con BMLX

ThinkPad con Intel Core Ultra 5 226V, 16 GB y Windows 11 Pro. Pruebas locales del 16 de diciembre de 2026. [Abrir la guía de uso](LEEME.md).

## Ejemplos del chat

Cada tarjeta se probó en una conversación nueva, con el motor descargado al comienzo y 128 tokens como máximo. Los tres ejemplos terminaron cuando el modelo emitió el fin de respuesta. Son observaciones individuales. El tiempo depende del mensaje y de las páginas del modelo que conserve Windows en RAM.

| Pregunta | Entrada | Generados | Primer token | Tokens/s | Filas AVX2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Explica la caché L1](pruebas/Respuesta.png) | 74 | 78 | 9,78 s | 4,66 | 147.677.184 |
| [Programa en Python](pruebas/Python.png) | 84 | 104 | 12,75 s | 4,18 | 182.820.864 |
| [Un día en Valparaíso](pruebas/Valparaiso.png) | 92 | 112 | 11,19 s | 6,13 | 198.352.896 |

El contador del [ejemplo de caché](pruebas/Detalles.png) suma 48.072 evaluaciones de expertos con 3072 filas cada una. Incluye 5486 pares de entradas que aprovecharon el mismo experto. La velocidad divide el número de tokens posteriores al primero por el intervalo entre el primer token y el último. Las pruebas del chat incluyen plantilla, historial, límite de memoria y lectura del SSD. Para comparar perfiles con la misma carga, consulta los [ensayos controlados](../RESULTADOS.md).

## Implementación

- Los tres archivos [GGUF de Qwen4-35B-A3B Q4_K_M](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/tree/3491e7cd686ae33d406931faf76db98fc6cb9c06) suman 32.897.838.496 bytes. Sus verificaciones SHA-256 constan en [el registro de descarga](../qdownload.log).
- El [adaptador del motor](src/bmlx_local.hpp) conecta [el operador local de BMLX](../port.py) con el grafo de llama.cpp. Comprueba 40 capas, las dimensiones de las matrices Q4_K y 18.119.393.280 bytes de expertos. El [código de bloques](../../qwen4/l1.hpp) y el [producto AVX2](../../qwen4/l1_dot.hpp) provienen de [BMLX](https://github.com/SugarFreeDoNoSo/bml/tree/8d282f03c5377d9267905bd442ec897361a29a3f/tools/qwen4). El [método de la adaptación](../METODO.md) describe las versiones y los parches.
- Los cuatro hilos de CPU usan los núcleos lógicos 0–3 de este equipo. El perfil queda fijado a AVX2, bloques de 32 KiB y emparejamiento. El motor valida el perfil, las evaluaciones y el número de filas. Interrumpe el turno si algún experto usa la ruta alternativa de GGML. Esta comprobación solo cubre las matrices de los expertos.
- El [chat](src/engine.cpp) emplea la rama de texto de la plantilla del modelo con razonamiento desactivado, selección del token más probable, contexto de 2048 y lotes de hasta 32 tokens. Se reutiliza el estado anterior cuando todos sus tokens coinciden con el comienzo de la nueva entrada.
- La [ventana](src/App.cs) integra HTML, estilos y JavaScript como recursos. Usa WebView2 en modo privado y se comunica con el motor por tuberías locales. La caché de contexto y el texto del chat cumplen funciones distintas. Descargar el motor libera la primera y conserva el segundo en la ventana.
- El límite de memoria física del proceso se fija al menor valor entre 7,5 GiB y la RAM disponible al inicio menos 1,5 GiB. Los pesos son archivos mapeados que Windows puede volver a leer. El motor procesa un turno a la vez.

## Cómo comprobar la instalación

Pasaron las 21 comprobaciones del chat y las 6 de las otras dos tarjetas. Con la espera de producción, la ventana confirmó la descarga del motor a los 121,9 segundos. Se comprobó que conservaba el historial al liberar memoria, recuperaba una pregunta demasiado larga y permitía enviar la siguiente. Al cerrar la ventana durante una generación también terminó el proceso del motor.

El ejecutable normal incluye la interfaz y usa `MotorBMLX.exe` y las tres bibliotecas de WebView2 de esta carpeta. Para usar la demo abre el ejecutable. La compilación y las pruebas solo son necesarias al modificar el código.

Las [pruebas del motor](pruebas/motor.py) usan el ejecutable real y comprueban los recuentos de filas y tokens. Los [resultados](pruebas/motor.json) y el [registro](pruebas/motor.log) identifican los mensajes de prueba. Las [pruebas integradas](pruebas/Interfaz.cs) usan una compilación separada con la misma interfaz y el mismo motor. Comprueban la [ventana normal](pruebas/Inicio.png) y la [compacta](pruebas/Compacta.png) en un control fuera de pantalla. Solo esta compilación guarda las capturas y los textos sintéticos en [interfaz.log](pruebas/interfaz.log) y [ejemplos.log](pruebas/ejemplos.log).

Desde la carpeta del proyecto, con la demo cerrada, PowerShell 7 y las bibliotecas locales de la [compilación anterior](../build.ps1), estos comandos reconstruyen el producto y permiten repetir las pruebas. Cada ejecución de pruebas reemplaza sus propios informes y capturas.

```powershell
.\demo\compilar.ps1
.\demo\compilar.ps1 -SoloInterfaz -Pruebas
$proceso = Start-Process -FilePath .\demo\Verificar.exe -ArgumentList '--tiempo-real' -WindowStyle Hidden -PassThru -Wait
$proceso.ExitCode
$proceso = Start-Process -FilePath .\demo\Verificar.exe -ArgumentList '--ejemplos' -WindowStyle Hidden -PassThru -Wait
$proceso.ExitCode
$python = 'python.exe'
$env:PYTHONUTF8 = '1'
& $python -u .\demo\pruebas\motor.py | Tee-Object -FilePath .\demo\pruebas\motor.log
```

El código de salida esperado es 0. La última prueba utiliza Python 3.12 y termina con `OK`. Para comprobar solo la disposición de la ventana se puede usar `--layout`. El parámetro `--tiempo-real` mantiene los 120 segundos de inactividad. La versión de pruebas sin argumentos acorta esa espera a seis segundos. La aplicación de escritorio siempre usa dos minutos.
