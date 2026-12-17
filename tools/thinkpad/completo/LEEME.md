# Qwen 4 completo en BMLX para el ThinkPad

Abre **bmlx.exe** para conversar con Qwen4-35B-A3B Q4_K_M. La ventana, la consola y el motor comparten el mismo ejecutable. La carpeta portátil contiene ese archivo y el directorio `modelo` con 139 archivos `.bmlx`. Puedes moverlos juntos a otro directorio o a otro SSD.

![Ventana del chat local](pruebas/Chat.png)

**El modelo de texto está compilado por completo en el SSD.** Sus 882 tensores, los 10.240 expertos, el vocabulario y el programa de 40 capas ocupan 30,75 GiB. La inferencia usa únicamente BMLX y las API de Windows. Funciona sin leer archivos GGUF, sin llama.cpp ni GGML y sin instalar Python, un navegador o un servidor.

El ThinkPad tiene 16 GB de RAM. Windows trae del SSD las páginas que requiere la consulta. El proceso de chat usa hasta 7,5 GiB de conjunto de trabajo. Las páginas pueden salir de RAM sin que se pierdan los fragmentos. En el siguiente arranque se abre el mismo índice. Consulta el [formato y la cobertura del modelo](FORMATO.md) y las [mediciones locales](RESULTADOS.md).

## Conversar

- Pulsa un ejemplo para editarlo o escribe una pregunta. **Enter** envía y **Mayús + Enter** inserta una línea.
- El selector inferior fija la longitud máxima de la respuesta. **Detener** o **Esc** cancela la generación en curso. El turno interrumpido queda fuera del contexto.
- **Nuevo chat** o **Ctrl + N** limpia el historial. **Liberar RAM** cierra los archivos mapeados y conserva el texto para el siguiente turno. La ventana libera el modelo automáticamente tras dos minutos sin generar.
- El panel mide los tokens por segundo después de la primera predicción, el tiempo hasta el primer token, la RAM del proceso y los tokens de contexto. Una segunda pregunta puede reutilizar el prefijo de la primera.

La aplicación usa una conversación de texto, generación determinista por máximo y la rama de la plantilla con esfuerzo de razonamiento desactivado. El límite local es 4.096 tokens, incluidos el sistema, el historial y la respuesta. Se retiran turnos antiguos completos si es necesario. Se admiten hasta 1.024 tokens de respuesta por turno. El motor no incluye visión, audio ni entradas de otras cuantizaciones. Los mensajes se mantienen en memoria durante la sesión.

## Usar la consola

Desde la carpeta portátil se puede ejecutar cualquiera de estos comandos en Windows.

```powershell
.\bmlx.exe --info
.\bmlx.exe --verificar
.\bmlx.exe --pregunta "¿Cuál es la capital de Chile? Responde en una frase." --max 24
.\bmlx.exe --chat --contexto 2048 --max 192
.\bmlx.exe --ayuda
```

En consola se admiten `/nuevo`, `/liberar` y `/salir`. Usa `--modelo D:\pesos\qwen4` para abrir un directorio alternativo. `--info` comprueba el índice, el vocabulario y el inventario. `--verificar` lee los 33,01 GB y comprueba los hashes y los CRC de todos los datos. El chat valida los bloques al primer acceso de cada apertura.

Con `--json` se obtiene un registro por respuesta. `first` y `elapsed` están en milisegundos, `ram` y `limit` en bytes y `rate` en tokens/s. `--huella` calcula un SHA-256 sobre los logits de todo el turno, incluida la predicción de fin si se alcanzó. `--tokenizar` devuelve exclusivamente los identificadores del texto de entrada.

## Construir los binarios

Para repetir la construcción se usó Windows 11 Pro x64, PowerShell 7 y GCC 16.2 de w64devkit. Deja `g++.exe` y `windres.exe` en el PATH. La CPU debe admitir AVX2, FMA, F16C y SSE4.2. El proceso usa los cuatro procesadores lógicos 0 a 3. El tamaño objetivo de los bloques de pesos es de 32 KiB.

Desde la raíz del repositorio ejecuta lo siguiente. `-Pruebas` es opcional. `-SoloConsola` permite compilar el motor sin la ventana ni el icono.

```powershell
Set-Location tools\thinkpad\completo
.\compilar.ps1 -Pruebas
```

## Compilar el modelo una vez

Se necesitan las [tres partes originales](../../qwen4/weights.sha256) de la [revisión de ggml-org](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/tree/3491e7cd686ae33d406931faf76db98fc6cb9c06) en un mismo directorio. Los nombres y SHA-256 están fijados. Reserva unos 33 GiB libres para el destino, además del espacio ya ocupado por las entradas. No es necesario generar el banco de expertos anterior.

```powershell
.\bmlx-pack.exe D:\origen\qwen4 .\modelo
.\bmlx.exe --verificar
.\bmlx.exe
```

El destino debe ser nuevo. El compilador deja intactos los originales, verifica el resultado y cambia el nombre de la carpeta de preparación al terminar. Para transportar la aplicación copia únicamente `bmlx.exe` y `modelo\`. El compilador y las pruebas pueden quedarse en el equipo de desarrollo. Los pesos, las copias de trabajo y los binarios se excluyen de Git.

## Pruebas reproducibles

```powershell
.\pruebas\autoprueba.exe
.\pruebas\autoprueba.exe .\modelo --motor
.\pruebas\autoprueba.exe .\modelo --largo
.\pruebas\aislar.ps1 -Bmlx .\bmlx.exe -Modelo .\modelo
.\pruebas\ventana.exe .\modelo "$env:TEMP\bmlx-vista"
```

La prueba rápida no necesita pesos. La del motor verifica las huellas de dos respuestas de control, la cancelación y la reutilización del historial. La prueba larga ejecuta la atención dispersa. La prueba de ventana usa sus propios controles ocultos y guarda las vistas en la carpeta indicada. La de aislamiento usa un directorio vacío y un PATH limitado a Windows. Si se añade `-Origen D:\origen\qwen4`, mantiene abiertos en lectura exclusiva los tres archivos originales durante una pregunta para comprobar la independencia del motor.

El verificador de desarrollo compara los 32.886.833.664 bytes de los tensores con las entradas originales. Solo se necesita para auditar una conversión.

```powershell
.\pruebas\verify.exe D:\origen\qwen4 .\modelo
```
