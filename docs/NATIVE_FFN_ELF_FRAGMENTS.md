# ELF nativos para FFN down y cabeza

Este documento conserva el control local v1. La extensión optativa posterior
de rutas mixtas y bridge mTLS se describe en [NATIVE_FFN_MTLS.md](NATIVE_FFN_MTLS.md);
no cambia los resultados históricos ni cierra sus gates pendientes.

Incremento local de `bml-1-0-release/4.6`, sobre `33bce57`. La casilla y la
parte uno permanecen abiertas: el control sintético de este documento no
sustituye Stories15M real ni la validación entre hosts distintos. C116 conserva
su parche independiente; C117 identifica el contrato causal de este incremento.

## Ruta y límites

`bml-model compile-fragments --scope head-ffn-down` selecciona la cabeza y
`blk.N.ffn_down.weight` de **todos** los bloques Llama. Omitir `--scope`, o usar
`--scope head`, conserva el plan de cabeza anterior. Cada ELF de worker contiene
solamente sus filas F32 y descriptor; el coordinador sigue incorporando **todo**
el modelo normalizado, incluidas copias de esas matrices. No es una partición
completa de memoria ni un recorrido BMLX simbólico.

La activación enviada a FFN down es el SwiGLU F32 original. Cada fila usa la
proyección escalar compartida de BML, con reducción F64 en el mismo orden y cast
final F32. Los resultados se colocan por rango de filas antes del residual
original. No se subdivide ni reasocia una reducción y no se selecciona AVX/FMA.

Las matrices seleccionadas juntas deben caber en 64 MiB de pesos y 32 Mi
productos por token; siguen vigentes las cotas por matriz, frame de 256 KiB y
contexto máximo 256. Hay como máximo 32 grupos y ocho workers simultáneos.
El modo local ampliado inicia y retira un grupo por proyección: limita procesos,
pero añade creación de procesos y verificación de ELF por token. No es una
optimización de rendimiento. La ruta de cabeza mantiene sus workers persistentes.

El incremento inicial ampliado admite procesos locales por stdio; `tcp-test`
continúa disponible para cabeza y se rechaza para ese plan. La ruta posterior
`ffn-tcp-test` se documenta por separado. El perfil local inicial no introduce
puertos ni servicios. Los fallos de identidad, cobertura, tamaño, respuesta o
worker ausente abortan; no se reemplaza un fragmento por una proyección local.
Los contadores de delegación se incrementan después de respuestas verificadas.
El control `--mode monolithic` utiliza el mismo recurso y orden de operaciones.

## Reproducción local sin descargas

Requiere Linux x86-64 GNU, Rust 1.98.1 fijado y dependencias Cargo ya disponibles.
Usar un checkout con el parche aplicado y directorios nuevos. El sub-build usa
offline, `--locked`, CPU x86-64 genérica y FMA deshabilitada.

```sh
run_root=/ruta/absoluta/nueva
mkdir -p "$run_root"
python3 tools/elf_fragment_fixture.py --profile small --blocks 2 \
  --output "$run_root/small.gguf" > "$run_root/fixture.json"
cargo build -p bml-inference --bin bml-model --locked
model_cli="${CARGO_TARGET_DIR:-target}/debug/bml-model"
"$model_cli" compile-fragments --model "$run_root/small.gguf" \
  --output "$run_root/bundle" --target "$run_root/build-cache" \
  --workers 2 --scope head-ffn-down > "$run_root/compile.json"
cat > "$run_root/cases.json" <<'JSON'
[
  {"name":"hi","prompt":"Hi","predict":2,"context":8},
  {"name":"ids","tokens":[1,76,109],"predict":2,"context":8}
]
JSON
python3 tools/validate_fragment_elf.py prepare-reference \
  --bml-model "$model_cli" --bml-model-sha256 "$(sha256sum "$model_cli" | cut -d' ' -f1)" \
  --model "$run_root/small.gguf" --model-sha256 "$(sha256sum "$run_root/small.gguf" | cut -d' ' -f1)" \
  --cases "$run_root/cases.json" --output "$run_root/reference.json"
python3 tools/validate_fragment_elf.py validate \
  --trusted-generated-artifacts \
  --bundle "$run_root/bundle" \
  --build-report-sha256 "$(sha256sum "$run_root/bundle/build-report.json" | cut -d' ' -f1)" \
  --reference-json "$run_root/reference.json" \
  --reference-sha256 "$(sha256sum "$run_root/reference.json" | cut -d' ' -f1)" \
  --output "$run_root/validation"
```

El verificador copia sólo los ELF a un staging de ejecución y compara todos
los bits de logits de prefill/decode, IDs y contadores por capa. Incluye rechazo
de un ELF FFN ausente. Esto verifica ejecución sin argumento GGUF ni archivos
sueltos de pesos en el staging; **no** demuestra aislamiento del filesystem.
Conservar hashes de todos los ELF, `readelf -h`, reportes, comandos y resultados.
No ejecutar `ldd` sobre archivos de procedencia desconocida.

## Gate y aceptación pendiente

```sh
cargo test -p bml-inference --test model_contracts --test cli_contracts --locked
python3 -m unittest discover -s tools -p 'test_elf_fragment_fixture.py'
python3 -m unittest discover -s tools -p 'test_validate_fragment_elf.py'
./scripts/check.sh 33bce57a1647521c5091b87da7f3f70646b36bdb
openspec validate --all --strict
```

El criterio de este control es igualdad bit a bit, fijada antes de ejecutar.
No acredita entrenamiento, comparación llama.cpp, aislamiento Docker, rendimiento
ni ejecución en dos hosts. Stories15M F32 exacto y esas etapas conservan sus
requisitos previos; no hay cierre de 4.6 por aprobar este control.

## Resultado del control local

En la base `33bce57` más este parche, el fixture sintético de dos bloques
(32 de embedding, 48 FFN, vocabulario 260) produjo seis workers ELF y un
coordinador AMD64. Los casos `Hi` (BOS/prefijo/IDs `[1,3,76,109]`) e IDs
`[1,76,109]` generaron `[13,13]`. Los 2.860 logits de las once posiciones
coincidieron bit a bit: 22 proyecciones FFN, once de cabeza y 66 respuestas de
workers. Faltante o alteración de un worker FFN abortó sin JSON de éxito.
El plan predeterminado de sólo cabeza pasó los mismos casos.

La base limpia pasó 1.076 Rust/360 Python y el candidato 1.083 Rust/367 Python,
con 28 pruebas Rust previamente ignoradas en ambos, cero discrepancias de
contratos y cero diagnósticos nuevos de Clippy. Trazabilidad: 115/115 a 116/116;
C116 sigue fuera de este parche y C117 identifica el nuevo contrato.
OpenSpec estricto: 17/17; tablero sin cambios de casilla: 184 completas,
27 pendientes y dos diferidas. Las identidades y límites están en
[`native-ffn-fragments-local.json`](../quality/evidence/native-ffn-fragments-local.json).
