# Private range microprobe

## Offline reproduction


Desde la raíz del clon, con Rust 1.98.1, cargo-zigbuild 0.24.1, Zig 0.14.1, CMake, Python 3 y cfn-lint disponibles:

```sh
cd tools/bmlx-microprobe
cargo zigbuild --release --locked --target x86_64-unknown-linux-gnu.2.34
python3 offline.py /tmp/bmlx-verified-zip --binary target/x86_64-unknown-linux-gnu/release/bmlx-microprobe
cfn-lint --regions us-east-2 --template template.json
python3 campaign.py
python3 -m unittest test_campaign.py
```

Con CARGO_TARGET_DIR configurado, ajustar la ruta del binario. El ZIP contiene un ELF ejecutable llamado bootstrap en su raíz. El empaquetador comprueba arquitectura y símbolos de glibc. La prueba extrae y ejecuta ese mismo binario frente a un Runtime API y S3 en loopback, con identidad sintética y entorno aislado. La ruta de producción usa el SDK de S3 y la identidad temporal del rol Lambda. [ABI de Amazon Linux 2023](https://docs.aws.amazon.com/linux/al2023/ug/glibc-gcc-and-binutils.html)


Use campaign.py without arguments for an offline plan. Each invocation reads one fresh contiguous range of one or eight records. The private admission record must include positive integer ceiling_cents and required_hold_cents from the authorized private ledger, along with the matching reservation, amounts, function and deadline. Check permissions, privacy, cost bounds and teardown before any separate live run. An ambiguous attempt consumes its slot. Remove only run-owned objects and resources and verify their absence.

Initialize one private local ledger for the entire pilot (all runs share the
same path) using `python3 budget.py LEDGER --ceiling-cents CAP --billed-cents
BILLED --outstanding-cents OUTSTANDING`. Include existing external commitments
in the initial balance. Before provisioning, run `python3 campaign.py --reserve
RECORD --budget-ledger LEDGER`. Supply integer `upper_bound_cents` entries for
`compute`, `invocations`, `requests`, `storage`, `network`, `logs`, and a
positive `cleanup_margin`; their sum must equal `required_hold_cents`.
The live entry point `--authorized-record RECORD --budget-ledger LEDGER`
claims that hold once. A failed or interrupted run retains the full hold;
the ledger does not reconcile billing automatically. After deleting the
deployed stack, run `python3 teardown.py ORIGINAL_STACK_ARN` and retain its JSON.
It checks the owning account, deletion of all five expected logical resources,
and live Lambda, S3, IAM and Logs inventories. Missing read permissions or an
incomplete inventory prevent verification. This does not verify EC2 or ECS runs.
