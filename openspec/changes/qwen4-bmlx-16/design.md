## Context
El piloto anterior usaba MXFP4 y expertos de GPT-OSS. La revisión de Qwen4 usa un conjunto de tipos GGML y un estado recurrente diferente. Se reutiliza la API GGUF del backend. No se amplían los códecs Rust de bml-gguf en este experimento.

## Decisions
El coordinador ejecuta el grafo de llama.cpp sobre CPU con el router original y solicita al operador BMLX las salidas de ocho expertos en cada una de 40 capas. El experto compartido, la mezcla, PLE, atención y estados permanecen en el coordinador. Una conexión por tarea con pesos residentes. Sin sustitución local en caso de fallo. El modo de referencia conserva las operaciones originales del grafo. Comparte la cuantización y los kernels del motor y no es un oráculo FP32 independiente.

Para cada uno de los 16 workers, 16 expertos en cada capa por módulo del índice. Los mensajes de pesos BMLX v2 preservan filas cuantizadas completas. El piloto inicial limitaba cada registro a 24 KiB con cabecera. El adaptador actual admite registros de pesos de hasta 1 MiB y conserva 24 KiB para activaciones y muestras. No se promete residencia en L1. La conexión se limita al grupo de seguridad de la prueba, en una sola zona de disponibilidad.

## Verification
Prompt literal `The capital of Chile is`, sin plantilla ni tokens especiales. Una secuencia, lote de un token, greedy, contexto de 512. Comparar todos los logits durante nueve posiciones de calentamiento con la referencia local del GGUF. Exigir finitud, mismo argmax y error por elemento de hasta 0,001 + 0,01 × |referencia|. Tres repeticiones con estado nuevo y pesos residentes. Cada paso de decode procesa el token anterior, consulta logits y obtiene el nuevo argmax. Excluir el primero que se obtiene al terminar el prompt. Comprobar 320 respuestas por posición, actividad de los 16 workers y ausencia de EOG prematuro.

## Risks
La red y el reparto de CPU pueden variar entre ejecuciones. El tiempo de espera de una ronda incluye el cómputo remoto. Los datos solo caracterizan texto en contexto corto. El coordinador tiene un plazo de apagado con eliminación del disco, y cada tarea tiene un límite de tiempo. Al terminar se comprueban las tareas y la eliminación de los recursos del despliegue.

## Extensión a 64 pasos

Después de la prueba breve se repitió el despliegue con otro lote de 16 tareas y el prompt `Los primeros cien números primos son 2, 3, 5, 7, 11,`. La segunda versión del ejecutable hace un calentamiento con los mismos controles y luego un único ensayo de 64 pasos. El prefijo de nueve posiciones se contrasta con la referencia y el resto se valida por secuencia de respuestas, finitud, recuento y rango de tokens. No se extiende la conclusión de paridad numérica a las posiciones sin referencia.

## Comparación con un proceso monohilo por vCPU

Se conserva el coordinador m7i-flex.large y el presupuesto total de 4 vCPU y 32 GiB para expertos. Cuatro tareas de 1 vCPU y 8 GiB reciben 2.560 expertos cada una. Se usa el mismo GGUF, prompt de 23 tokens, selección greedy, calentamiento con referencia y tres repeticiones de 64 pasos. Se comparan los IDs completos con el ensayo histórico. La comparación usa despliegues sucesivos, por lo que pueden influir el host y las condiciones de red. El reparto cambia el número de respuestas por proceso y conserva los ocho despachos por capa.

## Carga de trabajo concurrente y compresión

La prueba de generación usa cohortes fijas. Cada secuencia conserva su propio ID desde el prompt hasta el último paso del lote, incluso si otra termina antes. El callback de GGML usa los strides de los tensores de entrada y de los índices del router. El coordinador envía y recibe por fila para limitar a ocho el número de solicitudes en vuelo, incluso durante el prefill. Se pueden compartir activaciones solo entre expertos de una misma fila y capa. Los pesos se mantienen cuantizados y residentes entre casos.

El estudio EML conserva el formato de los bloques GGML. Usa dos índices de cuatro bits por byte sobre un DAG de 16 raíces, con redondeo a los enteros 0 a 15. Compara este esquema con rANS por fragmento, con una tabla de frecuencias independiente para cada fragmento y el mismo alfabeto. El límite superior implícito de una reconstrucción aceptable es cero bytes diferentes. La representación de valores mediante un programa simbólico nuevo que aproveche correlación entre pesos queda fuera de este experimento.

## Solicitudes agrupadas

Se mantiene el transporte individual como control. En modo agrupado cada worker recibe los índices del router que le corresponden en una o dos filas, sin más de una copia de cada activación. El worker termina de consumir el cuerpo antes de emitir respuestas. Solo se mantiene una ronda pendiente por conexión. Así se evita depender de que los buffers TCP admitan todas las respuestas mientras el coordinador aún envía la misma ronda.

La prueba de contexto largo permite bloquear los tokens de fin de generación. Cada bloqueo se registra porque modifica el muestreo y puede alargar artificialmente textos terminados. Las medidas por ventana permiten detectar cambios de velocidad dentro de la misma corrida. Una prueba de control con el mismo número de secuencias evita confundir los efectos del protocolo y del tamaño del lote.

## Predicción en Q4_K

El archivo experimental comparte un programa One/Magma con cuatro entradas de metadatos y la constante One. Predice el código de cero de cada grupo de 32 valores. Las diferencias de cuatro bits se codifican módulo 16 con rANS. La comparación incluye una ruta de división directa que permite separar el efecto del predictor del efecto de expresarlo con EML. Los pesos se reconstruyen fuera del generador de texto para analizar compresión y exactitud sin mezclar sus tiempos con los de inferencia.

## Coordinación local y TCP

El plan agrupado conserva los destinos de cada posición, ordena los envíos por trabajo pendiente y deja el cálculo en los workers. La ejecución compartida asigna las posiciones del router directamente a los hilos del grafo y comparte las matrices de solo lectura. Esta opción requiere que todos los expertos quepan en el mismo proceso y elimina las solicitudes de red entre capas. Ambos modos mantienen las mismas operaciones cuantizadas. La comparación usa una cohorte fija, con mediciones separadas para carga, prefill y decode.

## Compilación del modelo de texto

Separamos la identidad del despliegue y la planificación del cálculo. El plan especifica la topología y el hash del banco. El planificador entrega las conexiones al worker de grafo en el mismo host y sale del camino de datos. El worker de grafo conserva los estados por solicitud y calcula el router. Los workers de expertos siguen descargando exclusivamente su propia partición. El [formato y los límites](../../../tools/qwen4/FULL.md) se fijan a la revisión de CPU probada. El control histórico permite medir si la separación afecta los tokens, la carga y el rendimiento.

## Grafo de operaciones y particiones

El compilador Rust genera el programa lógico a partir del índice BMLX. Define la topología por capa y conserva una arista residual entre etapas, con una frontera configurable. Los pesos del grafo se publican en fragmentos direccionados por el SHA-256 de la imagen y su posición. El manifiesto de la publicación liga el programa al banco de expertos y permite asignar fragmentos completos a una o ambas etapas. Ver [formato, comandos y límites](../../../tools/qwen4/DAG.md).

Cada proceso de grafo se responsabiliza de sus capas, transfiere datos directamente con el otro y comparte por turnos las conexiones de expertos. Un único lote está en vuelo. El paso de turno transmite también el contador de secuencias y la contabilidad de RPC. Las tres configuraciones comparan por separado el efecto del programa y el de la partición. Se comprueban las secuencias de salida antes de interpretar tasas.

El protocolo 2 deja la selección greedy en la última etapa. Se separa el acuse de cada sublote de la entrega de IDs en orden lógico tras finalizar el lote. Así, los cambios internos de orden o partición del backend no determinan qué solicitud recibe cada ID. La primera etapa consume cuatro bytes por elección y valida el rango del ID. El acuse conserva los contadores y el turno. El modo fijo sincroniza el recuento de EOG excluidos al cerrar cada caso.
