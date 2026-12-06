| Quantity | run_5_5_8s.log | run_5_5_60s.log |
|---|---|---|
| Record length | 8.0 s (1,600 samples) | 60.0 s (12,000 samples) |
| Beats detected / classified | 10 / 8 | 100 / 98 |
| CNN batches (≤ 64 beats) | 1 | 2 |
| Pan-Tompkins (HW) cycles | 1,647 | 12,051 |
| Descriptor set-up (CPU) cycles | 7,426 | 230,146 |
| CNN (HW) cycles | 1,177,918 | 14,429,138 |
| CNN cycles per beat | 147,235 | 147,235 |
| **Total cycles (step 5)** | **1,186,991** | **14,671,335** |
| **Total time @ 50 MHz** | **23.74 ms** | **293.43 ms** |
| Faster than real time | 337 x | 204 x |
| Step 2 (HW PT + SW CNN), est. | 86,659,913 (1,733.20 ms) | 1,061,714,987 (21,234.30 ms) |
| All software, est. | 87,450,312 (1,749.01 ms) | 1,067,760,669 (21,355.21 ms) |
| **Speed-up vs step 2** | **73.0 x** | **72.4 x** |
| **Speed-up vs all software** | **73.7 x** | **72.8 x** |
| Shared-memory reads PT / CNN | 800 / 555 | 6,000 / 6,817 |
| Shared-memory writes PT / CNN | 10 / 24 | 100 / 294 |
| Transfers per beat (CNN) | 72.4 | 72.6 |
| Weight load (once, at boot) | 5,154 reads | 5,154 reads |
| HW == SW (Pan-Tompkins / CNN) | YES / PASS (1/1 checked) | YES / PASS (1/1 checked) |
