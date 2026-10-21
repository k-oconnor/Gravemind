# Atomic block pilot

Exploratory, one seed. Equal training exposure, approximately matched total parameters; active compute differs. Fixed routing freezes router parameters. Lexical addresses are explicit; workspace semantics are latent. Ablations measure dependence in coadapted models, not an independently retrained advantage.

| Arm | Parameters | Trainable | Tokens | Validation NLL | Test NLL |
|---|---:|---:|---:|---:|---:|
| routed | 2485672 | 2485672 | 1048576 | 6.2229 | 6.4050 |
| one_pass | 2485672 | 2485672 | 1048576 | 6.1912 | 6.3899 |
| fixed | 2485672 | 2312328 | 1048576 | 6.4931 | 6.6402 |
| dense | 2485688 | 2485688 | 1048576 | 5.6762 | 5.9236 |
