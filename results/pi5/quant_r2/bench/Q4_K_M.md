| model                          |       size |     params | backend    | threads |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | ------: | --------------: | -------------------: |
| llama ?B Q4_K - Medium         | 651.29 MiB |     1.08 B | CPU        |       2 |            pp64 |         63.07 ± 0.02 |
| llama ?B Q4_K - Medium         | 651.29 MiB |     1.08 B | CPU        |       2 |           pp128 |         62.44 ± 0.48 |
| llama ?B Q4_K - Medium         | 651.29 MiB |     1.08 B | CPU        |       2 |           pp512 |         53.94 ± 2.67 |
| llama ?B Q4_K - Medium         | 651.29 MiB |     1.08 B | CPU        |       2 |            tg16 |         18.71 ± 0.37 |

build: 1848628 (1)
