# BMLX en CPU: gpt-oss-20b en Ohio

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
