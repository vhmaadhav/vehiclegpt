| model                          |       size |     params | backend    | threads |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | ------: | --------------: | -------------------: |
| llama ?B IQ4_NL - 4.5 bpw      | 632.91 MiB |     1.08 B | CPU        |       2 |            pp64 |         64.35 ± 0.15 |
| llama ?B IQ4_NL - 4.5 bpw      | 632.91 MiB |     1.08 B | CPU        |       2 |           pp128 |         63.67 ± 0.23 |
| llama ?B IQ4_NL - 4.5 bpw      | 632.91 MiB |     1.08 B | CPU        |       2 |           pp512 |         59.48 ± 0.33 |
| llama ?B IQ4_NL - 4.5 bpw      | 632.91 MiB |     1.08 B | CPU        |       2 |            tg16 |         20.10 ± 0.06 |

build: 1848628 (1)
