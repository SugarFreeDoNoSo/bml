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
the ledger does not fetch or attribute AWS bills. Use the following sequence:

1. While the run's stack exists, pin its original immutable ID using
   `python3 campaign.py --budget-ledger LEDGER --bind-stack ID ORIGINAL_STACK_ARN`.
   This also works for an existing ledger. The reservation's Lambda ARN must
   match the stack; a stack can belong to only one reservation.
2. After stopping dispatch, draining outstanding work and deleting the stack,
   run `python3 campaign.py --budget-ledger LEDGER --verify-cleanup ID`. This
   checks the owning account, deletion of all five logical resources, and live
   Lambda, S3, IAM and Logs inventories. Errors leave the hold intact. The
   ledger retains verified inventory for later billing and disables new claims.
   **The entire estimate is still reserved.**
3. Once the operator verifies the final attributable charges (including any
   residual costs), run `python3 campaign.py --budget-ledger LEDGER --reconcile BILL.json`.
   Example statement (amount in whole USD cents, round fractional cents up):

   ```json
   {"reservation_id":"run-1","stack_id":"ORIGINAL_STACK_ARN","currency":"USD",
    "final":true,"actual_cents":2,"billing_reference":"invoice-and-attribution-report-reference"}
   ```

   Settlement atomically replaces the estimate with the actual charge. A
   positive `difference_cents` becomes available; a negative difference records
   the overrun, including when it exceeds the ceiling. Identical retries do
   not debit twice; conflicting statements fail. An estimate or an incomplete
   bill is not a final charge. If the stack was never bound or its cleanup
   cannot be verified, the money stays reserved. This covers only the Lambda
   microprobe, not EC2 or ECS runs.
