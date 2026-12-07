# BMLX en CPU: gpt-oss-20b en Ohio

### Modelo completo: CPU local AArch64

Con `Hello` (ID 13225), BMLX recorrió las 24 capas y generó los IDs 11 y 5922, los mismos que el oráculo FP32 independiente. Se compararon los 201 088 logits en ambas posiciones; los errores absolutos máximos fueron 0,00004864 y 0,00004387.

| Fase | Tokens por repetición | Tiempos de tres repeticiones (s) | Tokens/s agregados |
|---|---:|---|---:|
| Prefill | 1 | 10,358; 9,761; 14,067 | 0,0878 |
| Decode | 2 | 25,316; 20,150; 18,760 | 0,0934 |

Una ejecución de calentamiento antes de medir; cada token de decode incluye un avance completo con KV. Son muestras de contexto corto en la máquina local, no en Ohio. [Muestras y huellas de logits](local-full-cpu.json).

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 target/gptoss-refenv/bin/python \
  tools/measure_gptoss_bmlx_cpu.py target/gptoss-weights target/oracle-src target/full-cpu.json
```

### Subcapa MoE 0: AWS Ohio

En la subcapa MoE 0, agrupar los pesos por experto redujo de 272 a 4 las lecturas para cada entrada, con los mismos 52 971 840 bytes. Las salidas fueron idénticas entre modalidades. No se observa una ventaja consistente en el tiempo de cálculo una vez cargados los pesos.

| Entrada | Carga | Lecturas | Tiempo residente (s), dos muestras | RSS máximo (KiB) |
|---|---|---:|---|---:|
| 0 | Por lotes | 272 | 7,477; 7,442 | 91 832 |
| 0 | Por experto | 4 | 7,442; 7,331 | 91 904 |
| 1 | Por lotes | 272 | 7,328; 7,485 | 92 020 |
| 1 | Por experto | 4 | 7,498; 7,535 | 91 924 |

Frente al oráculo FP32, el error absoluto máximo fue 0,0004012 para la entrada 0 y 0,0003299 para la entrada 1. Ambas pasaron la tolerancia por elemento. [Evidencia y configuración AWS](ohio-moe0.json). El proyecto, rol y grupo de logs se eliminaron y se verificó su ausencia. El coste facturado está pendiente; los USD 2 reservados para esta ejecución no son una factura. No se midió GPU.

### Reproducción de la subcapa

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 tools/prepare_bmlx_20b_layer.py fixture
python3 tools/check_bmlx_20b_layer.py fixture
python3 tools/compare_bmlx_expert_layout.py fixture prepare
for i in 0 1; do
  for mode in batch expert; do
    python3 tools/compare_bmlx_expert_layout.py fixture "$mode" --input "$i"
  done
done
```
