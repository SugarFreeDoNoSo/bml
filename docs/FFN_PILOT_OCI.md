# Preparación offline del piloto FFN por ELF

Esta receta corresponde al incremento de OpenSpec `bml-1-0-release` 4.6.
Mantiene la tarea y la parte uno abiertas. El supervisor deriva las capas y los
workers del manifiesto validado: el control sintético tiene seis bloques; el
plan mixto propuesto deja FFN 0, 2, 3, 5 y la cabeza en el coordinador y delega
FFN 1 y 4. No modifica la ruta por defecto, cuotas, aritmética ni tolerancias.

La preparación, el plan y la receta OCI son tres objetos distintos:

- `tools/prepare_ffn_pilot.py`: verifica el único GGUF permitido antes de
  compilar y prepara exclusivamente manifiesto + ELF para runtime.
- `tools/plan_ffn_pilot.py`: autentica los archivos existentes y produce una
  asignación offline de tareas, identidades, puertos y rondas. No ejecuta roles,
  abre sockets, reserva puertos ni crea recursos.
- `docker/elf-fragments/Pilot.Dockerfile`: imagen genérica de herramientas,
  fijada por digest y sin compilador, GGUF, pesos externos ni claves. El paquete
  de ejecución necesita además el bundle ELF verificado montado sólo lectura.
  La imagen por sí sola no es una imagen autocontenida del modelo.

## 1. Guardia de identidad antes de compilar

El único insumo de la preparación real es Stories15M F32 de **98.357.920 bytes**,
SHA-256 **`61b50d457809a5194818fd22e6724b456cd7bb9a6264c52c8110684c53f3704a`**.
No hay flag para aceptar otro tamaño, hash, modelo o fixture. No hay descarga.
Los controles positivos de la herramienta usan mocks expresamente sintéticos;
no acreditan que este insumo esté disponible aquí ni que se haya compilado.

Se requiere Linux AMD64, `/proc/self/fd`, el compilador BML de este candidato
verificado y Rust 1.98.1 con sus dependencias ya presentes para el build
`--offline --locked` de `compile-fragments`. El compilador contiene el path de
sus fuentes: éstas y el caché deben continuar disponibles durante el build.
Para usar el runtime Bookworm fijado abajo, compilar con el stage `compiler`
Bookworm de la receta existente, o acreditar por separado que los ELF del host
son compatibles con sus bibliotecas. Ser AMD64 por sí solo no prueba
compatibilidad glibc. No se ejecuta `ldd` sobre artefactos no confiables.
Los resultados, runtime, logs y target deben ser árboles diferentes; las tres
primeras salidas deben ser nuevas. No usar un árbol compartido con otra corrida.

Desde la raíz del checkout, con rutas absolutas elegidas por el operador:

```sh
# Valores de entrada: un archivo ya disponible, compilador de esta revisión y
# su SHA verificado; no descargan ni localizan automáticamente otros insumos.
python3 tools/prepare_ffn_pilot.py verify --model "$model"
python3 tools/prepare_ffn_pilot.py compile \
  --model "$model" --bml-model "$bml_model" --bml-model-sha256 "$bml_sha" \
  --output "$run_root/build-bundle" --runtime-output "$run_root/runtime-bundle" \
  --log-dir "$run_root/preparation" --target "$run_root/cargo-target" \
  --workers 2 --timeout 600
```

La herramienta rechaza enlaces simbólicos y archivos no regulares, calcula
SHA-256 en bloques de como máximo 1 MiB y sólo entonces permite crear salidas o
iniciar el compilador. Le pasa el descriptor retenido mediante
`/proc/self/fd/N`, no un nombre de archivo que pueda ser sustituido. Comprueba
de nuevo hash y metadatos del descriptor al terminar, además del hash del
compilador y los campos `source_bytes`, `source_sha256`,
`normalized_source_sha256`, scope y workers del informe. Se requiere que el
propietario mantenga insumo, compilador, fuentes y destino sin cambios durante
la operación; la posverificación rechaza modificaciones in situ detectadas.

Un error conserva logs/salidas parciales y no produce recibo de éxito. El plazo
termina únicamente el grupo de procesos creado por esta invocación. El recibo
`preparation/preparation.json` contiene hashes por ELF y dice
`execution: not-run`: autentica preparación, no paridad.
Los logs van directamente a disco y no se capturan en memoria; el plazo no es
una cuota de almacenamiento. Antes del build real se debe verificar el espacio
y la cuota del volumen para logs, caché y ELF. Esta herramienta no aprovisiona
almacenamiento ni elimina artefactos para obtener espacio.

El staging sólo copia `build-report.json` y los ELF de `run/` admitidos por el
manifiesto. Verifica el hash y ELF AMD64 de cada copia. **Nunca montar `build/`**,
que contiene el modelo normalizado, ni el GGUF, fuentes, caché, logs o un
directorio completo de identidades. El coordinador aún lleva el modelo
normalizado completo embebido; los workers sólo llevan su rango de pesos.
No se acredita partición completa de memoria del modelo.

## 2. Referencia y ensayo local, antes del piloto entre tareas

La referencia CLI se genera durante la fase que sí dispone del modelo exacto,
con casos explícitos y acotados (IDs de entrada, BOS/plantilla, contexto y número
de tokens nuevos registrados). Se conserva su hash y se compara cada logit
F32 y los IDs con monolito y fragmentos. No sustituir el GGUF ni inferir paridad
de una simple salida exitosa. La entrada existente es:

```sh
python3 tools/validate_fragment_elf.py prepare-reference \
  --bml-model "$bml_model" --bml-model-sha256 "$bml_sha" \
  --model "$model" \
  --model-sha256 61b50d457809a5194818fd22e6724b456cd7bb9a6264c52c8110684c53f3704a \
  --cases "$cases_json" --output "$run_root/reference.json"
```

Después, el runtime no recibe GGUF. El primer gate es la misma comparación
local con `validate_fragment_elf.py validate`, ejecutando todos los grupos y
los controles de fragmentos ausentes. El supervisor mTLS existente agrega el
plan local y mixto y el remoto no disponible, con identidades efímeras distintas
por capa seleccionada:

```sh
python3 tools/validate_ffn_fragment_private.py \
  --bundle "$run_root/runtime-bundle" --build-report-sha256 "$build_sha" \
  --reference-json "$run_root/reference.json" --reference-sha256 "$reference_sha" \
  --credentials-root "$credential_root" --remote-layers 1,4 \
  --worker-ip "$worker_ip" --driver-ip "$driver_ip" \
  --output "$run_root/mixed-validation" --timeout 240 \
  --trusted-generated-artifacts --test-ephemeral-ports
```

Este supervisor lanza procesos locales en interfaces ya disponibles y sus
puertos efímeros son de diagnóstico. No es un orquestador de dos hosts. En esta
ronda no se iniciaron listeners nuevos mediante la preparación ni el planner.
La prueba con modelo real y las rutas mTLS adicionales requieren sus insumos y
la autorización de ejecución correspondiente; esta receta no las declara pasadas.

## 3. Plan offline manifiesto → tarea → identidad → listener

Las identidades deben haber sido emitidas offline por el flujo existente, una
corrida/emisor independiente para cada capa remota. El planner no las emite.
Se pasan SHA-256 previamente registrados de cada `manifest.json` además del
hash del build. Verifica archivos por rol, permisos, certificados, partición,
ELF y descriptores; un manifiesto o certificado mezclado falla. El JSON no
incluye bytes de claves, ni una clave del emisor.
`plan_sha256` es SHA-256 del JSON anterior a agregar ese campo, con claves
ordenadas, separadores `,` y `:`, sin NaN, codificado UTF-8. Fija el plan completo.
El modo real acredita el manifiesto de build con el origen Stories15M fijado;
no vuelve a adquirir o verificar un GGUF en runtime.

```sh
python3 tools/plan_ffn_pilot.py \
  --bundle "$run_root/runtime-bundle" --build-report-sha256 "$build_sha" \
  --credentials "$credential_root" \
  --credential-manifest-sha256 "1:$layer1_credential_sha" \
  --credential-manifest-sha256 "4:$layer4_credential_sha" \
  --remote-layers 1,4 --topology two-tasks \
  --driver-ip "$driver_ip" --worker-ip "$worker_ip" \
  --worker-port-base 44761 --proxy-port-base 45761 > "$run_root/pilot-plan.json"
```

Las IP privadas literales deben provenir del entorno autorizado, nunca de
descubrimiento del script; no acepta públicas, wildcard o loopback para el lado
privado. `single-task` exige la misma IP privada; `two-tasks` exige dos distintas
y deja AZ/hosts como **no verificados**. Para un fixture se necesita además
`--synthetic-fixture`, que etiqueta el resultado como control sintético y no
omitiría la guardia de la preparación real.

Para seis bloques, dos workers y capas remotas 1,4:

| Capa / worker | Listener privado en tarea workers | Proxy loopback en tarea driver |
|---|---|---|
| 1 / 0 | `$worker_ip:44761` | `127.0.0.1:45761` |
| 1 / 1 | `$worker_ip:44762` | `127.0.0.1:45762` |
| 4 / 0 | `$worker_ip:44763` | `127.0.0.1:45763` |
| 4 / 1 | `$worker_ip:44764` | `127.0.0.1:45764` |

No se asume que un único puerto 44761 multiplexa grupos. Cada par posee proceso,
descriptor, SHA de ELF, corrida TLS y certificado de peer fijados. Se rechazan
rangos solapados/desbordados. Las configuraciones JSON internas del plan pasan
por el mismo validador de transporte. Deben materializarse y revisarse sin
modificarlas antes de usar las entradas `worker_entrypoint` / `client_entrypoint`.
El planner no las ejecuta, no comprueba disponibilidad real de puertos y no
constituye un supervisor de bootstrap entre hosts.

El coordinador recibe:

```text
--mode ffn-tcp-test --ffn-endpoints local;127.0.0.1:45761,127.0.0.1:45762;local;local;127.0.0.1:45763,127.0.0.1:45764;local
```

Al invocarlo en shell, el valor completo de `--ffn-endpoints` debe ir entre
comillas. A ese prefijo se agregan los argumentos del caso (`--tokens`,
`--predict`, `--context`) ya validados. Por cada posición realmente procesada
hay **siete rondas de proyección**, seis FFN down en orden de capa y luego la
cabeza: 14 solicitudes de worker, de ellas cuatro remotas. Cada grupo tiene dos
workers que pueden trabajar concurrentemente y una barrera antes del siguiente;
no se afirma que las siete rondas sean simultáneas. Atención, normalización,
FFN gate/up, embedding y residual siguen locales y no se cuentan en esas siete
rondas. No son siete FLOPs ni una medida de tokens/s.

Hay cuatro ELF remotos persistentes más, como máximo, dos ELF locales del grupo
actual: cota de seis bajo el límite existente de ocho. Los procesos puente TLS
son adicionales y deben incluirse en el presupuesto del contenedor. El protocolo
retiene frames ≤256 KiB, ≤256 requests por conexión y sesión de 120 s, con
startup ≤120 s. Reutiliza puentes y workers sólo durante un caso de generación;
el siguiente caso necesita procesos frescos. No hay pool o multiplexor añadido.

## 4. OCI fuente-only y montajes de runtime

`Pilot.Dockerfile.dockerignore` excluye todo salvo cinco scripts y la receta;
no admite recursivamente `tools/`, `crates/` o `tests/`. No usa `COPY .`, `ADD`,
instalaciones o fuentes del modelo. El runtime Python está fijado por digest,
es no-root y usa un entrypoint explícito. La receta original del compilador se
conserva; no se cambia para descargar/aceptar otros insumos.

La validación de este incremento es estática: Docker 28.4.0 estaba disponible
pero no había imágenes locales. **No se hizo build, pull, ejecución OCI ni
inspección de una imagen final.** El tamaño, dependencias dinámicas y digest de
la imagen resultante quedan pendientes. Los siguientes comandos son receta
para un entorno autorizado con imagen base/frontend ya disponibles, no evidencia
de ejecución en esta ronda:

```sh
docker build --platform=linux/amd64 --pull=false --network=none \
  -f docker/elf-fragments/Pilot.Dockerfile \
  --build-arg SOURCE_COMMIT="$verified_commit" -t bml-ffn-pilot:local .

# Ensayo all-local sin GGUF y sin red; requiere propietario no-root.
test "$(id -u)" -ne 0
# Outputs nuevos y escribibles por ese UID.
docker run --rm --network=none --read-only \
  --memory=4g --memory-swap=4g --cpus=2 --pids-limit=128 \
  --cap-drop=ALL --security-opt=no-new-privileges \
  --user "$(id -u):$(id -g)" --tmpfs /tmp:rw,nosuid,nodev,size=1g \
  --mount "type=bind,src=$run_root/runtime-bundle,dst=/bundle,readonly" \
  --mount "type=bind,src=$run_root/reference.json,dst=/inputs/reference.json,readonly" \
  --mount "type=bind,src=$run_root/oci-results,dst=/results" \
  --entrypoint python bml-ffn-pilot:local /opt/bml/validate_fragment_elf.py validate \
  --bundle /bundle --build-report-sha256 "$build_sha" \
  --reference-json /inputs/reference.json --reference-sha256 "$reference_sha" \
  --output /results/local --trusted-generated-artifacts
```

`--network=none` demuestra sólo la ruta stdio local; no permite el lado RFC1918
del puente mTLS. Obtener las bases o publicar la imagen requiere permiso aparte
si no están ya disponibles. `--network=none` del build no impide por sí solo que
Docker intente obtener una base ausente: no ejecutar el comando en ese estado.

Para cada rol del piloto privado, montar sólo sus ELF asignados bajo
`/artifacts/run` y su JSON bajo `/run/plan`, todos sólo lectura. Montar separadamente
`ca.crt`, `cert.crt`, `key.key` de **ese rol** bajo
`/run/identities/ffn_down_N/ROL/`, sin `issuer/`, otros roles ni credenciales IAM.
El coordinador monta cabeza, grupos locales y su certificado cliente por capa
remota; no necesita los ELF de esas capas remotas. Los workers sólo reciben su
ELF y su identidad. La imagen no incluye identidades ni se reconstruye para
inyectarlas. El UID del contenedor debe ser distinto de cero y coincidir con el propietario autorizado
de staging y claves 0600 (la receta local usa `--user`); no resolver permisos
ampliando el acceso a las claves. No publicar puertos en Internet ni usar binds
wildcard. La ruta privada requiere únicamente los cuatro puertos exactos del
plan y sus peers fijados; no se crean reglas de red aquí.

## 5. Gates y permisos que aún faltan

1. Tener el GGUF original fijado y ejecutar guardia, compilación/staging,
   referencia y paridad real completa con IDs y todos los logits. Los fixtures
   no cierran ese gate.
2. Construir e inspeccionar la imagen en un entorno autorizado: digest,
   arquitectura AMD64, dependencias ELF y ausencia de GGUF/claves en **todas**
   las capas, más ejecución all-local sin red y sin montar el GGUF.
3. Ejecutar primero una tarea privada con todos los roles y el mismo presupuesto;
   verificar fallos/timeout sin fallback y toda la paridad real.
4. Sólo después, con autorización específica, dos tareas en **AZ distintas**,
   IP privada, identidades efímeras por rol y red acotada. Registrar AZ/hosts
   efectivos, hashes, rutas delegadas, solicitudes y logits; una IP distinta en
   este mismo host no cuenta. Sigue pendiente el supervisor de ciclo de vida
   entre tareas que materialice este plan, espere readiness y cierre procesos.

Publicación de imagen, ejecución/coste de tareas, aprovisionamiento de red y
entrega de identidades necesitan autorización separada. Este incremento no
escribe AWS, configura IAM, crea secretos externos, cambia puertos del protocolo
por defecto ni declara cierre distribuido o capacidad Lambda.

## Comprobación local de esta receta

```sh
python3 -m unittest discover -s tools -p test_prepare_ffn_pilot.py -v
python3 -m unittest discover -s tools -p test_plan_ffn_pilot.py -v
```

Los controles de preparación cubren tamaño/hash fijos, enlaces/FIFO, lectura
acotada, descriptor retenido, identidad del compilador, reporte de origen,
mutación durante el build, fallo/timeout propio y allowlist de staging/contexto
OCI. El planner prueba seis bloques, puertos/identidades exactos, topologías,
rechazo de mezcla y prohibición de sockets/subprocesos durante el plan.
Son pruebas ordinarias y deterministas; no son ejecución Docker, GGUF real ni
campaña global. La ejecución del gate canónico y la evidencia del supervisor se
registran por separado para la revisión completa del candidato.
