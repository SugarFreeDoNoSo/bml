# BMLX · Modelos en RAM

Después de [compilar la demo](../README.md), abre **BMLX - Modelos en RAM.exe** en esta carpeta. La demo de Qwen 4 sigue disponible por separado. Conviene tener un solo modelo cargado a la vez.

## Qué elegir

- **Qwen3.5 · 4B** es el modelo inicial. Lo recomiendo para conversar con poca espera y conservar memoria para otras aplicaciones.
- **Qwen3.5 · 9B** es una opción de mayor tamaño para comparar respuestas. La generación tarda más y el modelo sigue cabiendo con margen.
- **Bonsai 2.5 · 27B** tiene más parámetros y pesos ternarios. El kernel especializado de BMLX requiere Q4_K, así que esta versión emplea los productos Q2_0 de GGML con bloques de 32 KiB. Es la opción que deja menos RAM libre.

Los tres son modelos locales de texto. Comprueba los datos importantes que generen, ya que pueden equivocarse.

## Cómo probarlo

1. Deja seleccionado **Qwen3.5 · 4B** y pulsa **Explica la caché L1**. La primera pregunta carga los pesos desde el SSD y los fija en memoria física. Verás **Pesos en RAM · 100 %** cuando Windows lo confirme.
2. Pulsa el icono de información junto a **Rendimiento**. El panel indica el número de páginas fijadas, los bytes leídos después de la carga, el tiempo de carga y el trabajo de cada kernel.
3. Cambia el modelo con el selector superior. El motor anterior se cierra y se conserva el texto. Al enviar el siguiente mensaje se carga el modelo elegido y se vuelve a procesar la parte del historial que quepa en el contexto.
4. Pulsa **Comparar con llama.cpp** debajo de la última respuesta. La aplicación repite tu pregunta con el mismo modelo, historial previo y límite. Puedes comparar los dos textos, el tiempo al primer token, la carga, el tiempo total, los tokens por segundo y la RAM. El chat continúa con la segunda respuesta. Si detienes la comparación, conserva la primera.

## Qué cambia entre motores

**Resultados** abre las mediciones guardadas en este ThinkPad. Elige una serie y cambia entre **Tokens/s**, **Primer token** y **Tiempo total**. Puedes abrir este panel sin cargar ningún modelo. La primera serie mantiene el mismo ejecutable AVX2. La segunda usa las preguntas del chat. Las otras permiten comprobar la compilación nativa y ver por separado Qwen 4 con el SSD. La vista conserva las mediciones del 16 de diciembre de 2026.

**BMLX** activa el operador local para las proyecciones densas de llama.cpp. Usa bloques de pesos de hasta 32 KiB. En los dos Qwen usa AVX2 para Q4_K y GGML para las cuatro matrices Q5_K. En Bonsai usa GGML para Q2_0.

**llama.cpp** usa el grafo estándar dentro del mismo ejecutable AVX2. Es el control más directo para evaluar qué aporta el operador de BMLX. **llama.cpp nativo** usa la biblioteca original compilada para esta CPU, con OpenMP y la reorganización de pesos compatibles. Puedes elegir cualquiera de los tres en la parte superior. Si empiezas con llama.cpp o llama.cpp nativo, el botón de comparación ejecuta BMLX.

Para comparar de forma sencilla, empieza con **Nuevo chat**. Observa si la primera respuesta ya tenía pesos en RAM o pudo reutilizar contexto. El segundo motor carga el modelo de nuevo. El primer token y el total incluyen la carga si la hubo. Los textos pueden diferir en longitud. Para una prueba controlada con el modelo cargado y la misma secuencia de tokens, consulta los [resultados medidos en el ThinkPad](RESULTADOS.md).

## Controles y memoria

**Enter** envía y **Mayús + Enter** inserta un salto de línea. **Esc** detiene la generación y libera la memoria. Puedes pedir que continúe una respuesta interrumpida o que alcanzó el límite. **Ctrl + N** abre la confirmación para borrar el chat.

El selector junto al cuadro de texto permite reservar 64, 128, 256 o 512 tokens de respuesta. El contexto total es de 2048 tokens. El motor omite turnos antiguos si es necesario. Si la pregunta por sí sola excede el espacio disponible, se muestra un aviso para que puedas acortarla.

**Liberar RAM** descarga el modelo y conserva la conversación. La aplicación también libera los pesos tras dos minutos de inactividad o si detecta poca memoria disponible entre turnos. Se requiere el tamaño del archivo más 2 GiB disponibles al iniciar la carga. Si hay otras aplicaciones pesadas abiertas, empieza con 4B.

El chat no abre un servidor ni necesita conexión para responder. Los mensajes de la aplicación permanecen en memoria hasta empezar un chat nuevo o cerrar la ventana. El botón **Copiar** usa el portapapeles de Windows.

Mantén `ram` junto a `model` en la carpeta actual del proyecto. La demo usa los GGUF descargados durante la preparación. La [comparación de rendimiento](RESULTADOS.md) incluye los enlaces de origen y el método de verificación.
