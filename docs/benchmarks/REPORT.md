# BML vs llama.cpp — Reporte de Benchmark

> Registro histórico: las cifras de BML de este documento se extrapolaron de
> operaciones sintéticas. Los ratios y las afirmaciones de compresión no
> acreditan inferencia equivalente ni el rendimiento de la versión actual.
> La nueva ruta y su evidencia se describen en [BML 1.0](../BML_1_0.md).

El target `final_benchmark` ahora mide exclusivamente instrucciones RPN por
segundo sobre una recurrencia finita, con el resultado validado antes de medir.
Ya no genera las extrapolaciones de tokens/s, precios cloud ni ratios contra
llama.cpp que aparecen en este registro histórico. Su unidad incluye todas las
instrucciones ejecutadas (`One`, `Swap` y `Bml`), no solo operaciones `Bml`.

El target histórico `fma_vs_bml` compara ahora la misma recurrencia BML finita
en escalar directo, RPN con constantes deduplicadas y RPN sin compartirlas.
Las tres variantes reciben entradas dinámicas 1 y 2; un oráculo de paridad
comprueba el resultado antes de medir, y cada programa conserva su pool de
constantes. Las unidades son pasos BML por segundo. El nombre del target se
mantiene por compatibilidad, pero las operaciones exp2/log2 no son FMA.
Construcción y compilación quedan fuera del tiempo medido; la evaluación RPN
incluye la gestión de su pila. Esta comparación de trabajo igual no acredita

velocidad de  inferencia, ventajas asintóticas ni ausencia de asignaciones; el
escalado sublineal por repetición estructural se mide en la campaña separada
`hash_cons_scaling` documentada más abajo.

Para medir reservas, ejecutar `python3 tools/measure_recurrence.py --output
quality/evidence/equal-work-rpn-memory.json` con el toolchain fijado. El ejemplo
comparte el constructor y el cálculo escalar con el benchmark, comprueba el
contador mediante una reserva conocida y registra siete muestras de diez
evaluaciones por caso. Preparación, verificación y escritura JSON quedan fuera
de la región observada. Reporta error absoluto, payload de bytecode y constantes,
capacidad reservada del programa, llamadas al allocator, bytes solicitados y pico
adicional de heap vivo. Estos bytes son datos y reservas solicitadas; no son RSS,
overhead del allocator ni tamaño de código máquina. Los tiempos de esta campaña
incluyen la instrumentación del allocator.

**Fecha:** 2026-07-09
**Hardware:** Intel Xeon (Cascadelake), 4 vCPU, 7.8 GB RAM, Debian 13
**Modelo:** TinyLlama-1.1B Q4_0 (606 MB, 1.1B parámetros)

## Campaña posterior con inferencia completa (snapshot 2026-11-02)

La siguiente figura corresponde a Stories15M F32, no a las extrapolaciones
TinyLlama del resto de este documento. Compara los binarios identificados por
SHA-256 en [el reporte crudo](inference-2026-11-02.json), con igualdad de tokens y
texto comprobada en cada par. No mide las modificaciones posteriores del árbol
de trabajo. Las verificaciones de logits están en la evidencia de BML 1.0.

![Prefill, decode, tiempo total y RSS de dos motores sobre Stories15M](inference-comparison.svg)

Tres muestras por prompt y motor; barras con media y desviación poblacional,
puntos individuales, warmups excluidos. Un hilo CPU, contexto 128, greedy y
16 tokens solicitados. RSS es máximo por proceso, no bytes asignados. El tiempo
total incluye arranque, carga y comprobaciones de integridad; los tiempos internos
de prefill/decode no. La caché del SO no se vació: no son ejecuciones en frío.
En esta campaña llama.cpp tuvo menores tiempos y BML un RSS algo menor; no se
generaliza a otros modelos, equipos, revisiones o concurrencia.

Reproducción del gráfico: instalar `tools/plot-requirements.txt` en un entorno
Python y ejecutar `python tools/plot_inference_benchmark.py
docs/benchmarks/inference-2026-11-02.json --output
docs/benchmarks/inference-comparison`. También hay [PNG](inference-comparison.png)
y [manifiesto con hashes](inference-comparison.json). El generador rechaza campañas
fallidas o pares con salidas distintas; calcula las estadísticas desde las
muestras y no mezcla warmups con mediciones.

## Escalado sublineal por Hash Consing en repetición estructural (`O(n^k)` con `k < 1`)

Esta campaña demuestra y cuantifica el requisito `2.8` de
`openspec/changes/bml-implementation-plan/tasks.md` sobre expresiones BML puras
con entrada dinámica `Var(0)` y **cero constant folding** (`const_pool_len = 0`
verificado en todos los casos). Evidencia archivada con hashes SHA-256 de fuentes
y toolchain: [quality/evidence/hash-cons-sublinear-scaling.json](../../quality/evidence/hash-cons-sublinear-scaling.json).

### Definición de `n` y familias con trabajo comparable

- **Definición de `n`**: `n = logical_bml_ops`, el número exacto de aplicaciones
  del operador `BML` en el árbol de expresión sin compartir. Las tres variantes
  (`direct_unshared`, `rpn_unshared`, `rpn_hash_cons`) computan la misma función
  matemática y verifican paridad exacta bit a bit contra un oráculo cerrado para
  dos entradas dinámicas distintas `x ∈ {1.0, 2.0}` antes de cronometrar.
- **Familia 1 — `square_repeated_chain(s)`** ($s \in \{4, 8, 16, 32, 64, 128\}$):
  construye $s$ copias independientes de una cadena dinámica de $s$ pasos
  $C_s(x) = B(1, \dots B(1, x))$ y las pliega con $G(u, v) = B(u, B(v, 1)) = 2^u - v$.
  El trabajo lógico es $n = s^2 + 2(s - 1) \in [22, 16\,638]$. Gracias a la
  deduplicación estructural de `HashConsRegistry` (incluyendo la clave canónica
  `ConsKey::Var`) y reutilización en pila `RpnOp::Pick` de `linearize`, el DAG
  deduplicado contiene exactamente $2s = \Theta(\sqrt{n})$ nodos BML únicos y
  $10s + 4$ instrucciones RPN (exponente teórico $k = 0.5 < 1$).
- **Familia 2 — `binary_repeated_tree(d)`** ($d \in \{2, 4, 6, 8, 10, 12\}$):
  árbol binario recursivo sin memoización del llamador con combinador
  $F(u, v) = B(1, B(u, B(v, 1))) = 2 - \log_2(2^u - v)$ (ciclo exacto
  $1.0 \leftrightarrow 2.0$). El trabajo lógico es $n = 3(2^d - 1) \in [9, 12\,285]$.
  Con Hash Consing se reduce a exactamente $3d = \Theta(\log n)$ nodos BML únicos
  y $15d + 4$ instrucciones RPN (asintóticamente $o(n^\varepsilon)$ para todo
  $\varepsilon > 0$).

### Ajuste empírico de ley de potencias (`ln T = a + k ln n`)

Medición en un hilo sobre Apple M4 Pro (`arm64`, macOS, `rustc 1.98.1`, perfil
`release` con `--locked`), 11 muestras calibradas ($\ge 12\text{ ms}$ por muestra,
alternando $x \in \{1.0, 2.0\}$). Regresión OLS log-log sobre las medianas con
intervalo de confianza al 95 % (Student-$t$) para el exponente $k$:

| Familia | Variante | $k$ (todos los puntos) | IC 95 % ($k$) | $R^2$ | $k$ ($n \ge 100$) | IC 95 % ($n \ge 100$) |
|---|---|---:|---|---:|---:|---|
| `square_repeated_chain` | `direct_unshared` (control) | 1.1468 | [1.1031, 1.1906] | 0.9992 | 1.1102 | [0.9971, 1.2233] |
| `square_repeated_chain` | `rpn_unshared` (control) | 1.0256 | [0.9932, 1.0581] | 0.9995 | 1.0391 | [0.9255, 1.1527] |
| `square_repeated_chain` | **`rpn_hash_cons`** | **0.5010** | **[0.4911, 0.5109]** | **0.9998** | **0.4942** | **[0.4743, 0.5141]** |
| `binary_repeated_tree` | `direct_unshared` (control) | 1.0757 | [1.0040, 1.1475] | 0.9977 | 1.0102 | [0.9964, 1.0240] |
| `binary_repeated_tree` | `rpn_unshared` (control) | 0.9767 | [0.9445, 1.0090] | 0.9994 | 1.0084 | [0.9861, 1.0307] |
| `binary_repeated_tree` | **`rpn_hash_cons`** | **0.2290** | **[0.1509, 0.3070]** | **0.9432** | **0.1574** | **[0.0886, 0.2263]** |

Los controles sin compartir (`direct_unshared` y `rpn_unshared`) permanecen
lineales ($k \approx 1.0$–$1.1$), mientras `rpn_hash_cons` alcanza
$k = 0.5010 \pm 0.0099$ ($R^2 = 0.9998$) en la familia cuadrática (coincidiendo
con $\Theta(\sqrt{n})$) y $k = 0.1574$ ($n \ge 100$) en el árbol binario
(exponente local decreciente coherente con $\Theta(\log n)$).

### Mediciones por tamaño y separación de tiempo de construcción

#### `square_repeated_chain(s)`

| $s$ | $n$ (`logical_bml_ops`) | Nodos BML (`hash_cons`) | Ops RPN (`hash_cons`) | `direct_unshared` (ns) | `rpn_unshared` (ns) | `rpn_hash_cons` (ns) | Speedup vs `rpn_unshared` | Speedup vs `direct_unshared` | `build_ns` (`hash_cons`) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 22 | 8 | 44 | 123.0 | 622.4 | 248.7 | 2.50x | 0.49x | 40,541 |
| 8 | 78 | 16 | 84 | 520.3 | 2,138.8 | 486.7 | 4.39x | 1.07x | 10,875 |
| 16 | 286 | 32 | 164 | 2,510.2 | 7,742.0 | 945.6 | 8.19x | 2.65x | 25,375 |
| 32 | 1,086 | 64 | 324 | 12,541.9 | 34,909.0 | 1,783.8 | 19.57x | 7.03x | 59,417 |
| 64 | 4,222 | 128 | 644 | 55,305.2 | 123,269.7 | 3,521.2 | 35.01x | 15.71x | 146,917 |
| 128 | 16,638 | 256 | 1,284 | 230,546.4 | 555,084.6 | 7,022.6 | 79.04x | 32.83x | 535,833 |

#### `binary_repeated_tree(d)`

| $d$ | $n$ (`logical_bml_ops`) | Nodos BML (`hash_cons`) | Ops RPN (`hash_cons`) | `direct_unshared` (ns) | `rpn_unshared` (ns) | `rpn_hash_cons` (ns) | Speedup vs `rpn_unshared` | Speedup vs `direct_unshared` | `build_ns` (`hash_cons`) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 9 | 6 | 34 | 57.8 | 298.1 | 185.0 | 1.61x | 0.31x | 8,334 |
| 4 | 45 | 12 | 64 | 445.5 | 1,271.0 | 368.6 | 3.45x | 1.21x | 9,250 |
| 6 | 189 | 18 | 94 | 2,173.7 | 4,892.5 | 525.8 | 9.30x | 4.13x | 17,041 |
| 8 | 765 | 24 | 124 | 9,036.5 | 20,635.4 | 720.0 | 28.66x | 12.55x | 35,709 |
| 10 | 3,069 | 30 | 154 | 36,851.7 | 82,642.8 | 846.0 | 97.69x | 43.56x | 112,667 |
| 12 | 12,285 | 36 | 184 | 147,308.1 | 330,831.4 | 1,033.8 | 320.00x | 142.49x | 413,666 |

### Alcance, límites y reproducción

- **Construcción separada**: `build_ns` mide construcción del DAG más
  linealización RPN una sola vez; crece linealmente $O(n)$ con el recorrido del
  constructor sin compartir. El tiempo sublineal $O(n^k)$ aplica a la evaluación
  repetida del programa RPN compilado (en `s = 128` y `d = 12`, el costo de
  construcción se amortiza tras $\le 3$ evaluaciones frente a ambos baselines).
- **Condición estructural**: la ganancia sublineal requiere subárboles repetidos;
  sobre expresiones sin repetición estructural el tiempo de evaluación sigue
  siendo $\Theta(n)$ (como en `fma_vs_bml`).
- **No extrapolable**: estos microbenchmarks sintéticos no acreditan tokens/s de
  inferencia LLM ni contadores PMU de caché L1/L2.
- **Reproducción**:
  - Evidencia y verificación estadística: `python3 tools/measure_hash_cons_scaling.py --output quality/evidence/hash-cons-sublinear-scaling.json`
  - Contratos estructurales y paridad bit a bit: `cargo test -p bml-compiler --test hash_cons_scaling_contracts --locked`
  - Benchmark Criterion: `cargo bench -p bml-compiler --bench hash_cons_scaling --locked`

---

## 1. Resultados de llama.cpp (baseline)

| Test | avg_ts | stddev_ts |
|---|---|---|
| Prompt processing (pp=512) | **117.50** tok/seg | 3.42 |
| Generation (tg=128) | **14.42** tok/seg | 1.03 |

---

## 2. Resultados de BML

### 2.1 Hot loop (raw, single-thread)

| Métrica | Valor |
|---|---|
| Ops/seg | 593,941,345 ± 40,903,199 |
| Tiempo/op | 1.684 ns |
| dispatch_ops (asm) | 429 líneas |

### 2.2 Tokens/seg extrapolados (TinyLlama-1.1B)

| Test | avg_ts | stddev_ts |
|---|---|---|
| Prompt processing (pp=512) | **0.581** tok/seg | 0.016 |
| Generation (tg=128) | **0.564** tok/seg | 0.016 |

### 2.3 Multicore scaling

| Threads | Ops/seg | Tokens/seg (extrapolado) | Speedup | Eficiencia |
|---|---|---|---|---|
| 1 | 584M | 0.531 | 1.00x | 100% |
| 2 | 989M | 0.899 | 1.69x | 85% |
| 4 | 1,957M | 1.779 | 3.35x | 84% |

---

## 3. Comparación directa

| Métrica | llama.cpp | BML (1 thread) | BML (4 threads) | Ratio (4t) |
|---|---|---|---|---|
| pp tokens/seg | 117.50 | 0.581 | 2.32 | 0.020x |
| tg tokens/seg | 14.42 | 0.564 | 2.24 | 0.155x |

BML con 4 threads está a **0.155x de llama.cpp** en generation (6.5x más cerca que en la primera medición).

---

## 4. Optimizaciones aplicadas en esta versión

| Optimización | Descripción |
|---|---|
| Hot loop refactor | dispatch_ops único, 429 líneas asm (63% menos) |
| Sub-fragmentación L1i | SubFragment <30 KB, cambio de hot loop O(1) |
| Pesos BML nativos | BmlWeightPool: 8x compresión vs f32 (500MB vs 3.9GB) |
| Scheduler de waves | DAG con dependencias, ejecución paralela con barreras |
| Building blocks BML | bml_matmul, bml_rmsnorm, bml_rope, bml_swiglu como RPN con Loop |
| VectorFragment | Distribución de columnas de matmul via TCP |
| Worker daemon | Ejecuta VectorFragments remotamente via TCP |
| RoPE BML puro | neg via bml(log2(0), exp2(y)) = 0 - y, sin FMul |

---

## 5. Evolución de performance

| Métrica | 2026-07-07 (inicial) | 2026-07-08 | 2026-07-09 (actual) |
|---|---|---|---|
| Ops/seg (1 thread) | 511M | 622M | 594M |
| Ops/seg (4 threads) | 2,164M | 2,172M | 1,957M |
| Speedup 4 threads | 3.55x | 3.99x | 3.35x |
| Hot loop asm | 1,172 líneas | 429 líneas | 429 líneas |
| Compresión pesos | 1x (f32) | 8x (BML) | 8x (BML) |
| Ratio vs llama.cpp (tg, 4t) | 0.034x | 0.153x | 0.155x |
| Building blocks BML | No | No | Sí (bml_matmul, etc.) |
| VectorFragment | No | No | Sí |
| Worker daemon | No | No | Sí |

---

## 6. Conclusiones

1. **BML con 4 threads logra 0.155x de llama.cpp** en generation (15.5% del rendimiento).
2. **Escalado multicore**: 3.35x con 4 threads (84% eficiencia).
3. **Compresión de pesos 8x** con BmlWeightPool para Q4_0.
4. **Hot loop compacto**: 429 líneas asm, bien bajo 32 KB L1i.
5. **Building blocks BML integrados**: matmul, rmsnorm, rope, swiglu como RPN con Loop.
6. **VectorFragment + Worker**: distribución de columnas de matmul via TCP.
7. **RoPE BML puro**: negación sin FMul, usando solo Bml + One + Zero.

### Próximos pasos

- SIMD para exp2/log2 (4x f64 por op)
- Hot loop nativo sin Vec (eliminando bounds check)
- Pipeline autoregresivo distribuido completo
- Lazy loading mmap de pesos
- Benchmark multi-nodo con scheduler de waves
