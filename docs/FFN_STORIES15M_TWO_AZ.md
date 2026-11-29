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
| `Once` | `[2501, 263]` | 128.000 logits iguales | 128.000 logits iguales |

Las dos tareas Linux AMD64, de 1 vCPU y 2 GiB cada una, tuvieron ENI y
subred distintas en Ohio (`us-east-2a` y `us-east-2b`). La preparación
de identidad salió con código 0 en ambas; el worker autenticó mediante
mTLS la IP privada de la ENI del coordinador. Cada ejecución delegó cuatro
RPC a FFN down de la capa 1. Ambas terminaron naturalmente con código 0:
las tareas llegaron a `STOPPED` a los 80,399 s para `Hi` y a los 76,410 s
para `Once`, medidos desde el inicio de su flujo. Esos tiempos incluyen
el ciclo de vida; no son medidas de rendimiento ni ejercitaron `StopTask`.

Queda cerrada la matriz de 4.6: 256.000 logits en total al repetir ambos
casos en las dos zonas con los mismos artefactos. Se retiraron los permisos,
la red y los flujos temporales, y se programó el borrado de sus secretos.
Esto no acredita Lambda, BMLX, AVX2 ni paridad con llama.cpp. El recibo no
publica valores de secretos, direcciones privadas, ARNs ni pesos.
