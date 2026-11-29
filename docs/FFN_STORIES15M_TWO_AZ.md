# Stories15M F32: fragmentos ELF en dos zonas

Evidencia de `bml-1-0-release/4.6`, 2026-11-29 UTC. Las pruebas usaron
el código base `33bce57a1647521c5091b87da7f3f70646b36bdb` más el parche
fijado en el [recibo redactado](../quality/evidence/stories15m-ffn-two-az-2026-11-29.json).
El compilador produjo ocho ELF Linux AMD64: coordinador, cabeza y seis
fragmentos FFN down. El worker remoto ejecutó sólo FFN down de la capa 1.
El coordinador no representa una partición completa de la memoria del
modelo. Los pesos externos GGUF se usaron para compilar y preparar la
referencia monolítica, no se copiaron ni montaron al ejecutar los ELF.

La política fijada antes de medir exige igualdad exacta de los bits F32
de logits de prefill/decode, IDs de salida y conteo esperado por capa. La
referencia fija los prompts literales, BOS 1, sin plantilla de chat, contexto
8 y dos tokens nuevos. El hash del archivo fija la identidad del modelo y el
de la referencia vincula los casos y sus IDs de entrada.

| Caso | IDs generados | Ryzen, roles separados | Fargate, dos zonas |
| --- | --- | --- | --- |
| `Hi` | `[23717, 471]` | 128.000 logits iguales | 128.000 logits iguales |
| `Once` | `[2501, 263]` | 128.000 logits iguales | No ejecutado en dos zonas |

Las dos tareas Linux AMD64, de 1 vCPU y 2 GiB cada una, tuvieron ENI y
subred distintas en Ohio (`us-east-2a` y `us-east-2b`). La preparación
de identidad salió con código 0 en ambas; el worker autenticó mediante
mTLS la IP privada de la ENI del coordinador. El único caso ejecutado en
dos zonas hizo exactamente cuatro RPC a FFN down de la capa 1. Ambos roles
salieron naturalmente con código 0 y las tareas quedaron en `STOPPED`
a los 80,399 s desde el inicio del flujo. Ese tiempo incluye ejecución y
ciclo de vida; no es una medición de rendimiento ni ejercitó `StopTask`.

El caso faltante no se extrapola de la primera prueba Fargate en una sola
zona ni de la prueba local. El registro no declara cerrado 4.6 ni acredita
ejecución Lambda, el contrato BMLX, AVX2 o paridad con llama.cpp. No
contiene valores de secretos, direcciones privadas, ARNs ni pesos.
