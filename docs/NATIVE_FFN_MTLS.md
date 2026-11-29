# FFN down por rutas locales y bridge mTLS

Incremento optativo de `bml-1-0-release/4.6`, posterior al
[control FFN local](NATIVE_FFN_ELF_FRAGMENTS.md). No cierra la tarea ni la parte
uno. El perfil predeterminado sigue usando stdio local. No modifica los kernels
F32, el protocolo wire v1, el bridge TLS ni las cuotas. El supervisor actual deriva
capas/workers del manifiesto; el emisor permite un número explícito de workers
(1–8), conservando dos por defecto y el mismo contrato TLS.

## Contrato de rutas

El coordinador generado con `compile-fragments --scope head-ffn-down` admite:

```sh
./coordinator --mode ffn-tcp-test \
  --ffn-endpoints 'local;127.0.0.1:PUERTO_0,127.0.0.1:PUERTO_1' \
  --tokens 1,76,109 --predict 2 --context 8 --logits
```

Hay exactamente una entrada separada por `;` por cada capa. `local` usa sus ELF
propios por stdio; una lista de endpoints usa todos los fragmentos de esa capa
por los proxies loopback. La cabeza permanece local. Requiere al menos una capa
remota, endpoints literales sin duplicados globales y exactamente un endpoint
por rango. Nunca conecta directamente una IP privada desde Rust.

Los grupos remotos persisten durante la sesión; los grupos locales se crean y
retiran secuencialmente. La suma de workers ELF remotos más un grupo local debe
ser como máximo ocho. Ese límite no incluye al coordinador ni a los procesos
Python de bridge. Se mantienen 32 grupos seleccionados, 64 MiB de pesos,
32 Mi productos seleccionados por forward, contexto 256 y frames de 256 KiB.
Se validan rutas, recursos, entradas, presupuesto de logits y KV antes de
conectar. Un remoto fallido aborta, sin ejecución local sustitutiva ni reconexión.

La identidad de cada fila y sus bits siguen ligados al descriptor compilado.
TLS **no** reside en el ELF: `fragment_private_transport.py` usa el `ssl` estándar
con TLS 1.3 obligatorio, certificado mutuo, propósito/SAN de rol y ejecución,
pin DER, ALPN y allowlist de IP privada. No se alteró ese código. Su ALPN histórico
`bml-native-head-v1` conserva el mismo wire genérico de filas; no implica un nuevo
protocolo FFN. El salto coordinador → proxy en `127.0.0.1` conserva su frontera
local de confianza; el framing Rust por sí solo no autentica criptográficamente.

## Reproducción sintética

Requiere el toolchain fijado, dependencias Cargo locales, Python/OpenSSL 3 ya
instalados y dos direcciones RFC1918 existentes del mismo executor autorizado.
No crea interfaces, namespaces ni reglas de red. No conecta a hosts ajenos.
Los valores de IP siguientes son marcadores que hay que sustituir por esas
direcciones; el validador rechaza IP pública, wildcard o DNS.

```sh
run_root=/ruta/absoluta/nueva
mkdir -m 700 "$run_root"
mkdir -m 700 "$run_root/identities"
python3 tools/elf_fragment_fixture.py --profile small --blocks 2 \
  --output "$run_root/control.gguf" > "$run_root/fixture.json"
cargo build -p bml-inference --bin bml-model --locked
model_cli="${CARGO_TARGET_DIR:-target}/debug/bml-model"
"$model_cli" compile-fragments --model "$run_root/control.gguf" \
  --workers 2 --scope head-ffn-down --output "$run_root/bundle" \
  --target "$run_root/build-cache" > "$run_root/compile.json"
python3 tools/fragment_run_credentials.py \
  --output "$run_root/identities/ffn_down_0" > "$run_root/identity-0.json"
python3 tools/fragment_run_credentials.py \
  --output "$run_root/identities/ffn_down_1" > "$run_root/identity-1.json"
cat > "$run_root/cases.json" <<'JSON'
[
  {"name":"hi","prompt":"Hi","predict":2,"context":8},
  {"name":"ids","tokens":[1,76,109],"predict":2,"context":8}
]
JSON
python3 tools/validate_fragment_elf.py prepare-reference \
  --bml-model "$model_cli" --bml-model-sha256 "$(sha256sum "$model_cli" | cut -d' ' -f1)" \
  --model "$run_root/control.gguf" --model-sha256 "$(sha256sum "$run_root/control.gguf" | cut -d' ' -f1)" \
  --cases "$run_root/cases.json" --output "$run_root/reference.json"
worker_ip=IP_RFC1918_EXISTENTE_DEL_WORKER
driver_ip=IP_RFC1918_EXISTENTE_DEL_DRIVER
python3 tools/validate_ffn_fragment_private.py \
  --bundle "$run_root/bundle" \
  --build-report-sha256 "$(sha256sum "$run_root/bundle/build-report.json" | cut -d' ' -f1)" \
  --reference-json "$run_root/reference.json" \
  --reference-sha256 "$(sha256sum "$run_root/reference.json" | cut -d' ' -f1)" \
  --credentials-root "$run_root/identities" \
  --worker-ip "$worker_ip" --driver-ip "$driver_ip" \
  --remote-layers 1 --output "$run_root/validation" --timeout 240 \
  --trusted-generated-artifacts --test-ephemeral-ports
```

No versionar ni transferir los directorios de claves. Cada capa usa un issuer,
run ID y certificados de rol distintos. Sólo los archivos de su rol entran al
staging; la clave emisora permanece fuera. Los workers remotos conservan sólo
su ELF y credenciales. El driver carece de los ELF de las capas remotas, aunque
su coordinador conserva el modelo normalizado completo. No hay GGUF suelto en
staging ni argumento GGUF durante generación; esto no prueba aislamiento del
filesystem del host.

El validador actual compara dos entradas en dos planes: `local`, todas las
capas FFN locales; `mixed`, las capas seleccionadas por `--remote-layers`
remotas y el resto locales. La receta anterior selecciona sólo la capa uno.
La evidencia histórica v2 de abajo corresponde a sus planes anteriores: ambas
capas remotas y capa cero local/capa uno remota. Exige todos los logits F32 bit a bit,
IDs iguales, contadores por ruta y cierre limpio de los procesos positivos.
El negativo reserva un puerto **propio sin escuchar**, mantiene la reserva y
exige rechazo antes de 30 segundos, stdout vacío y fallo de conexión del bridge.
No busca endpoints ni servidores externos. Una conexión rechazada rápidamente
no acredita haber observado el timeout de 20 segundos.

## Frontera y siguiente gate

La evidencia recogida usa dos IP de interfaces existentes del mismo host; la
ruta del kernel es local por `lo`. No acredita dos hosts, namespaces, Docker,
Fargate, Lambda, velocidad ni BMLX. TLS y el intercambio entre procesos sí se
ejecutan; la condición de un host se conserva en el informe.

La preparación y el mapa offline actuales están en
[FFN_PILOT_OCI.md](FFN_PILOT_OCI.md). Derivan grupos y tamaños del manifiesto
validado y separan la imagen de herramientas, ELF por rol e identidades efímeras.
No se ha construido ni ejecutado esa imagen. El control actual de seis bloques
locales se documenta en la evidencia `native-ffn-pilot-local.json`; el control
mixto de seis bloques sigue pendiente de ejecución autorizada.

Para Stories15M falta el F32 exacto (98.357.920 bytes, SHA-256
`61b50d457809a5194818fd22e6724b456cd7bb9a6264c52c8110684c53f3704a`). El
supervisor actual admite 1–31 bloques y 1–8 workers por grupo, con
`remotos + grupo local ≤ 8` workers ELF. Con dos workers por capa no caben las
seis capas simultáneamente remotas bajo esa cota; no elevarla para dar verde.
El plan de seis bloques con capas 1 y 4 remotas ocupa cuatro workers ELF
persistentes y hasta dos locales transitorios. Después quedan la validación
real y la repetición en hosts distintos con procedencia y el criterio completo
de 4.6, manteniendo su casilla abierta.

## Evidencia histórica congelada v2 (dos bloques)

El control sintético fijado de 144.800 bytes, dos bloques, ancho 32/FFN 48 y
vocabulario 260 pasó cuatro casos (dos entradas por plan). Los IDs `[13,13]`
y los 5.720 logits de prefill/decode coincidieron bit a bit. Se observaron
33 proyecciones FFN remotas, once locales y 132 respuestas totales de workers,
incluida la cabeza. Los 24 procesos positivos de bridge terminaron limpios.
La reserva sin listener rechazó la petición en aproximadamente 10 ms, sin
stdout válido ni ELF remoto en el driver; el proxy no consumido se retiró
como parte del cleanup del negativo. No se midió el timeout de 20 segundos.

El control local previo también pasó y sus 2.860 logits monolíticos permanecen
idénticos a v1. El gate del candidato pasó 1.086 Rust/373 Python, 28 Rust
previamente ignoradas, trazabilidad 116/116, auditoría sin discrepancias y
Clippy con 50 diagnósticos existentes/cero nuevos. Se contrastó con el gate
conservado de v1 (1.083/367), verificando sus archivos y repitiendo las pruebas
focalizadas bajo las mismas condiciones. OpenSpec estricto 17/17; tablero sin
cierre de casillas: 184 completas, 27 pendientes y dos diferidas.
La evidencia sanitizada está en
[`native-ffn-mtls-local.json`](../quality/evidence/native-ffn-mtls-local.json).
