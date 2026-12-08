# P2 CPU row-share probe · M1 Max · 2026-12-08

The production CPU projection passed the half-rounded fp64 weight oracle and Apple7 MMA comparison. The 1,027-row split computed 128 tail rows on the CPU and 899 prefix rows on the GPU. A following GPU copy observed the joined output, including untouched padding, bit-for-bit equal to the all-GPU basis-input reference. The sustained synthetic probe gave a negative predicted saving for both production prompt lengths.

The table gives milliseconds from the scheduled wake to the last BF16 store. Every row had 30 measured trials after 3 warm-ups. GPU coverage is the count of bursts fully covered by an actual GPU command. Median coverage was 100% in each row.

| Projection | CPU rows | Median ms | P90 ms | Fully GPU-covered | GPU command slowdown |
| --- | ---: | ---: | ---: | ---: | ---: |
| GDN | 192 | 27.34 | 31.59 | 27/30 | 1.000× |
| GDN | 256 | 24.54 | 26.16 | 28/30 | 1.000× |
| GDN | 320 | 25.48 | 26.22 | 28/30 | 1.000× |
| Attention | 192 | 16.67 | 19.14 | 29/30 | 0.999× |
| Attention | 256 | 26.84 | 29.80 | 27/30 | 1.000× |
| Attention | 320 | 17.37 | 20.10 | 30/30 | 1.000× |

Using the R6 GPU time budget, fixed production split and median CPU times, predicted savings were −1,130.72 ms at 3,763 tokens and −2,168.33 ms at 8,008. The predeclared model required positive measured savings in both cases. Scheduled-wake latency was about 10.04 ms and included macOS timer coalescing. The production worker receives an event. Substituting the R6 event pickup of 0.45 ms for the scheduled-wake delay on every measured burst still predicted −363.52 and −637.56 ms at the two lengths. Full service outcomes require a separate test.

中文摘要：生产算子的 CPU、全 GPU、fp64 对照通过，1027 行中 GPU 计算前 899 行，CPU 计算后 128 行，拼接、填充区和随后的 GPU 读取均正确。180 次竞争样本中 169 次完全处在 Metal 的实际执行区间。原定探针对 3763 和 8008 token 均预测变慢，采用旧报告实测的事件唤醒延迟代入后，预测仍为负。探针使用合成矩阵，服务侧 PPS、TTFT 和生成速度由独立对照给出。

[Probe source and reproduction](../../../p2_cpu_inputs/README.md) · [Statistics and run hashes](result.json) · [Every burst, GPU interval and numeric test log](trials.tar.gz) · [Raw and numeric artifact hashes](manifest.json)
