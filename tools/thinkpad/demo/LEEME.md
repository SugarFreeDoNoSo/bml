# Qwen 4 en el ThinkPad

Después de [compilar la demo](../README.md), abre **Qwen 4 - BMLX.exe** desde esta carpeta. La ventana incluye el chat y el panel de rendimiento. El modelo se carga al enviar la primera pregunta.

## Una demostración en tres pasos

1. Pulsa **Explica la caché L1**. Aparecerá el avance de lectura del mensaje y luego verás la respuesta a medida que se genera.
2. Abre el icono de información junto a **Rendimiento**. Comprueba el perfil **L1 32 KiB · AVX2**, los pares que compartieron pesos y las filas procesadas. En ventanas pequeñas, muestra el panel con el botón de la esquina superior derecha.
3. Pregunta «¿Puedes darme otro ejemplo?» y observa los tokens de contexto reutilizados. Prueba **Liberar RAM** y pregunta por lo anterior. El chat se conserva y el motor vuelve a procesar el texto necesario desde el SSD.

También puedes pedirle [código Python](pruebas/Python.png) o [una escena de Valparaíso](pruebas/Valparaiso.png). Las tres tarjetas envían preguntas al mismo modelo local. Qwen puede equivocarse, sobre todo al dar datos concretos.

## Controles

| Acción | Cómo hacerlo |
| --- | --- |
| Enviar | **Enter** o la flecha |
| Insertar una línea | **Mayús + Enter** |
| Detener | **Esc** o **Detener**. Si aún no hay respuesta y el cuadro está vacío, reaparece la pregunta. |
| Pedir más texto | **Continuar** al alcanzar el límite o tras detener una respuesta parcial |
| Cambiar la longitud | Elige un máximo de 64, 128, 256 o 512 tokens antes de enviar |
| Copiar | Usa **Copiar** bajo la respuesta o en un bloque de código |
| Empezar de nuevo | **Ctrl + N** o **Nuevo chat** y confirma el borrado |

La conversación vive en memoria. Al cerrar la ventana o confirmar un chat nuevo se descarta el texto y se cierra el motor. **Liberar RAM** y la descarga tras dos minutos de inactividad conservan el texto visible. La aplicación no abre puertos ni envía mensajes a una API. Al copiar, el texto queda en el portapapeles de Windows.

## Qué estás midiendo

- **Primer token** mide el tiempo de preparación de la respuesta en el motor. Incluye la carga inicial si procede. **Tokens/s** calcula la velocidad media entre el primer token y el último. El gráfico muestra el ritmo reciente.
- **RAM del motor** muestra la memoria física del proceso en la última muestra. Se limita a un máximo de **7,5 GiB**, con un límite inferior cuando hay menos RAM disponible al arrancar. La interfaz y Windows usan memoria por separado.
- **Filas AVX2** suma las filas calculadas en los expertos al procesar tanto la entrada nueva como la generación. El motor verifica 3072 filas por evaluación de experto. **32 KiB** es el presupuesto por bloque de pesos. Cada uno de los cuatro núcleos de rendimiento tiene [48 KiB de caché L1 de datos](../cores.json). El contador registra trabajo realizado con AVX2. Para medir los aciertos de caché harían falta contadores de hardware.
- **Contexto** admite 2048 tokens entre instrucciones, mensajes y respuesta. Se reserva espacio para la longitud elegida. Cuando hace falta, el motor omite los turnos más antiguos y lo indica en el panel. El texto anterior sigue visible.

## Archivos y memoria

El modelo **Qwen4-35B-A3B Q4_K_M** ocupa 32,90 GB en tres archivos GGUF. Esta versión de Windows usa el operador local de BMLX con llama.cpp y lee páginas del SSD bajo demanda. Mantén las carpetas `demo` y `model` juntas, en la misma carpeta del proyecto. La primera respuesta y las preguntas largas pueden demorar más si Windows necesita releer pesos.

Si hay menos de 3 GiB de RAM disponibles al iniciar la inferencia, el motor espera brevemente y lo avisa si sigue sin haber espacio. Puedes cerrar aplicaciones pesadas y reenviar el mensaje. Evita ejecutar los benchmarks al mismo tiempo que la demo.

[Inicio](pruebas/Inicio.png) · [Ejemplo de respuesta](pruebas/Respuesta.png) · [Detalles del motor](pruebas/Detalles.png) · [Verificación y código](PRUEBAS.md)
