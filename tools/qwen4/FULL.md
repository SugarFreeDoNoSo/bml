# Qwen4 de texto desde BMLX

`build.sh` produce dos compiladores, el worker de expertos, el worker de grafo y el control histórico `coord`. Ejecutar en el directorio de compilación con la misma cantidad de workers en todos los pasos. Ver [requisitos de compilación](README.md#compilación-reproducible). La prueba de referencia se conserva para comparar cambios.

## Preparación fuera de la inferencia

```sh
export BMLX_WORKERS=4
bash "$src/compile_full.sh" "$GGUF_DIRECTORY" deployment
python3 "$src/s3_artifacts.py" publish deployment/experts --workers 4 --bucket "$BUCKET" --region us-east-2
```

Se comprueban los tres hashes de entrada. El compilador de expertos genera el banco de proyecciones y el segundo compilador convierte la configuración, el vocabulario y los tensores restantes a una imagen propia. La identidad del banco queda en la cabecera de la imagen y en el plan. El último archivo producido es `plan.json`. Descartar compilaciones incompletas. El límite de 256 MiB corresponde a los objetos de expertos. El grafo usa un archivo único mapeado en el host que ejecuta ese worker.

## Arranque

Entregar `plan.json` por un canal confiable al planificador. Instalar en el host del grafo el binario `bmlx-graph`, la imagen y el checksum de confianza. Verificar la imagen **antes** de ponerla en servicio y mantenerla de solo lectura. El lector comprueba la estructura y el vínculo al banco en cada apertura. No vuelve a calcular el SHA-256 de los pesos. Los GET de los workers requieren acceso de lectura al prefijo publicado. Cada uno usa `worker`, el cargador de S3, el inventario `weights.sha256` de tres hashes y boto3.

```sh
(cd deployment && sha256sum -c core.sha256)
chmod 0444 deployment/core.bmlx
unset BMLX_S3_MANIFEST_SHA256 BMLX_BUNDLE_MIB BMLX_WEIGHT_KIB BMLX_LOCAL
export BMLX_FIXED=1
export BMLX_CASES='1 2 8 8 1 2 1;1 2 64 8 1 2 1;1 2 64 8 1 2 1;1 2 64 8 1 2 1'
timeout 870 python3 "$src/planner.py" deployment/plan.json ./bmlx-graph deployment/core.bmlx >suite.txt 2>suite.err
```

Después de LISTEN, ejecutar en cada tarea de expertos el siguiente comando.

```sh
timeout 1000 python3 "$src/s3_artifacts.py" run ./worker "$PLANNER_IP" --bucket "$BUCKET" --region us-east-2
```

Analizar al terminar con `python3 "$src/suite_report.py" suite.txt`. Para comprobar solo la apertura y el tokenizador, definir `BMLX_S3_MANIFEST_SHA256` con el campo `manifest` del plan y ejecutar `./bmlx-graph deployment/core.bmlx --check`.

Cada grupo de siete enteros configura el primer prompt de la lista fija, solicitudes simultáneas, pasos de decode, bloque de prefill, reutilización, hilos del grafo y agrupación. El planificador valida los grupos, asigna los sockets por orden de llegada y los transfiere al proceso hijo por herencia de descriptores en Linux. Cierra sus copias y espera la salida. Solo el worker de grafo realiza el enrutamiento numérico, las solicitudes a expertos y la generación. Ambos procesos residen en el mismo host. La red TCP debe estar aislada de clientes no confiables. La prueba usa lotes cerrados, sin admisión de consultas durante decode.

## Formato y alcance

`BMLXQ4G1` usa little endian y los tipos escalares y de cuantización del backend fijado. La cabecera de 96 bytes registra firma, cantidades, inicio de datos, longitud total y SHA-256 hexadecimal del manifiesto. Las cadenas llevan longitud de 32 bits. Cada campo registra clave, código de elemento, bandera de arreglo en el bit 8, cantidad y contenido. Cada tensor registra nombre, tipo, cuatro dimensiones de 64 bits, desplazamiento relativo y bytes. El índice y los tensores se alinean a 4096 bytes.

`native_patch.py` especializa el constructor Qwen4Exp y retira la carga de las matrices enrutadas. `build_graph.sh` excluye `gguf.cpp.o` de la biblioteca enlazada y comprueba los símbolos. `core_runtime.cpp` implementa los accesores de metadatos que espera el backend con los nombres de su ABI, incluidos `gguf_get_*`. La entrada válida es exclusivamente BMLX. El binario sigue usando el constructor de grafo de llama.cpp y los kernels GGML. El compilador preserva los bloques cuantizados. No genera código máquina por tensor ni serializa el grafo de cómputo dinámico. Alcance de texto y revisión del modelo según el [piloto](README.md).
