| Quantity | run_4_5_P1.log | run_4_5_P2.log | run_4_5_P4.log | run_4_5_P8.log | run_4_5_P16.log |
|---|---|---|---|---|---|
| Record length | 60.0 s (12,000 samples) | 60.0 s (12,000 samples) | 60.0 s (12,000 samples) | 60.0 s (12,000 samples) | 60.0 s (12,000 samples) |
| Beats detected / classified | 100 / 98 | 100 / 98 | 100 / 98 | 100 / 98 | 100 / 98 |
| CNN batches (≤ 64 beats) | 2 | 2 | 2 | 2 | 2 |
| Pan-Tompkins (HW) cycles | 12,051 | 12,051 | 12,051 | 12,051 | 12,051 |
| Descriptor set-up (CPU) cycles | 65,510 | 65,510 | 65,510 | 65,510 | 65,510 |
| CNN (HW) cycles | 14,438,948 | 7,241,648 | 3,645,230 | 1,860,638 | 1,007,744 |
| CNN cycles per beat | 147,335 | 73,893 | 37,195 | 18,985 | 10,282 |
| **Total cycles (step 5)** | **14,516,509** | **7,319,209** | **3,722,791** | **1,938,199** | **1,085,305** |
| **Total time @ 50 MHz** | **290.33 ms** | **146.38 ms** | **74.46 ms** | **38.76 ms** | **21.71 ms** |
| Faster than real time | 207 x | 410 x | 806 x | 1,548 x | 2,764 x |
| Step 2 (HW PT + SW CNN), est. | 1,061,594,941 (21,231.90 ms) | 1,061,594,941 (21,231.90 ms) | 1,061,594,941 (21,231.90 ms) | 1,061,594,941 (21,231.90 ms) | 1,061,594,941 (21,231.90 ms) |
| All software, est. | 1,067,640,626 (21,352.81 ms) | 1,067,640,626 (21,352.81 ms) | 1,067,640,626 (21,352.81 ms) | 1,067,640,626 (21,352.81 ms) | 1,067,640,626 (21,352.81 ms) |
| **Speed-up vs step 2** | **73.1 x** | **145.0 x** | **285.2 x** | **547.7 x** | **978.2 x** |
| **Speed-up vs all software** | **73.5 x** | **145.9 x** | **286.8 x** | **550.8 x** | **983.7 x** |
| Shared-memory reads PT / CNN | 6,000 / 6,817 | 6,000 / 6,817 | 6,000 / 6,817 | 6,000 / 6,817 | 6,000 / 6,817 |
| Shared-memory writes PT / CNN | 100 / 294 | 100 / 294 | 100 / 294 | 100 / 294 | 100 / 294 |
| Transfers per beat (CNN) | 72.6 | 72.6 | 72.6 | 72.6 | 72.6 |
| Weight load (once, at boot) | 5,154 reads | 5,154 reads | 5,154 reads | 5,154 reads | 5,154 reads |
| HW == SW (Pan-Tompkins / CNN) | YES / PASS (0/0 checked) | YES / PASS (0/0 checked) | YES / PASS (0/0 checked) | YES / PASS (0/0 checked) | YES / PASS (0/0 checked) |
