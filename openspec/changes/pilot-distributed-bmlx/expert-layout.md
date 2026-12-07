# Rangos locales por tanda y por experto

El fixture corresponde a la revisión fija 6cee5e81ee83917806bbde320786a8fb61efebee de gpt-oss-20b. El preparador recupera únicamente RMSNorm, router y los ocho expertos de la unión de las dos rutas. La adquisición y el empaquetado se hacen una vez, fuera de los tiempos de inicialización y de inferencia.

Cada experto ocupa una región contigua con sus registros gate/up, sesgo gate/up BF16, registros down y sesgo down BF16. Se copian los registros BMLX originales sin modificar su cabecera ni sus grupos MXFP4. El índice compartido describe offsets y límites de cada proyección. Los dos lectores usan la misma imagen física: la diferencia experimental es dónde termina cada lectura. El lector por tandas lee hasta ocho registros de una proyección e incluye el sesgo en su última tanda. Verifica el límite de 192 KiB por tanda. El lector por experto lee ambas proyecciones y ambos sesgos en una sola llamada. Cada lector verifica el SHA-256 contra los registros y sesgos antes de concatenarlos. Ambos conservan vistas a los buffers leídos y reducen en orden experto, proyección, bloque y fila.

## Reproducción

Desde la raíz del repositorio:

```sh
export OPENBLAS_NUM_THREADS=1
python3 tools/prepare_bmlx_20b_layer.py target/expert-layout-fixture
python3 tools/compare_bmlx_expert_layout.py target/expert-layout-fixture prepare
python3 tools/compare_bmlx_expert_layout.py target/expert-layout-fixture batch --input 0
python3 tools/compare_bmlx_expert_layout.py target/expert-layout-fixture expert --input 0
python3 tools/compare_bmlx_expert_layout.py target/expert-layout-fixture expert --input 1
python3 tools/compare_bmlx_expert_layout.py target/expert-layout-fixture batch --input 1
python3 -m unittest discover -s tools -p 'test_bmlx*.py'
```

Una vez creado el fixture y su layout, empezar por las cuatro comparaciones para reutilizarlos. Cada proceso carga únicamente su ruta y ejecuta dos inferencias completas de la subcapa con los archivos de pesos cerrados. Cada resultado F64 debe reproducir exactamente el hash registrado en layer-results.json, donde la misma salida se contrastó con la referencia FP32 independiente. El comparador incluye la normalización, el router, los sesgos, la activación y el residual.

## Contabilidad

Los contadores instrumentan bytes entregados por pread desde archivos locales y solicitudes lógicas. El sistema operativo puede servirlos desde caché; el ensayo no mide transferencias del dispositivo físico. Los bytes útiles son los pesos codificados, sus escalas y los sesgos. Las cabeceras se declaran por separado. Sobrelectura significa bytes recibidos fuera de esas regiones útiles y sus cabeceras necesarias.

La inicialización lee por separado el prefijo y cabecera Safetensors, la escala de RMSNorm, los pesos y el sesgo del router, y el índice del layout. Las entradas representan el residual posterior a atención; aquí no se leen ni se computan pesos de atención. En un token de modelo completo intervendrían además atención, otras normalizaciones, embeddings, salida e índices según su disposición y residencia.

La mayor lectura es también el mayor buffer de datos que devuelve una llamada. Las vistas de bloque apuntan a esos buffers residentes. Aparte del peso empaquetado se necesitan sesgos y parámetros compartidos convertidos a F64, activaciones, la salida parcial por fila, estructuras de índice y cabeceras Python. Las ventanas de la conversión original y el empaquetado son temporales de preparación. La RSS máxima incluye intérprete, NumPy, datos residentes y temporales; las diferencias de RSS máxima no son una atribución exacta al kernel ni prueban residencia L1.

**Escenario extrapolado.** Con batch de un token y cuatro expertos por capa, si cada una de las 24 capas cargara cada experto con una lectura contigua sin aciertos previos, serían 96 GET lógicos de expertos. No se midieron GET de red ni las otras 23 capas. Los 96 excluyen router, atención, índices y el resto del modelo. La reutilización entre tokens depende de la ruta y de la política de residencia.
