# CNN Accelerator: Shared-Memory Interface Specification (step 3.0)

Requirements: **one memory shared by the CPU and the FPGA accelerators**, **minimal memory
transfers**, evaluated on **systems performance**.
Single source of truth for the constants: `cnn/tools/shm_layout.py`.

## 1. Single shared memory (128 KB, dual port)

* **Port A**: PicoRV32 CPU (instructions, data, descriptors, results)
* **Port B**: accelerators (Pan-Tompkins and CNN, through an arbiter)

| Byte address | Word address | Size | Region | Written by | Read by |
|---|---|---|---|---|---|
| `0x0_0000–0x0_BFFF` | `0x0000` | 48 KB | Program, data, stack | FPGA image / CPU | CPU |
| `0x0_C000–0x1_17FF` | `0x3000` | 22 KB | **CNN weight block** (master copy) | FPGA image / CPU | CNN accel, **once** |
| `0x1_1800–0x1_1FFF` | `0x4600` | 2 KB | **Beat descriptors** (64 × 8 words) | CPU, then CNN (results) | CNN, then CPU |
| `0x1_2000–0x1_27FF` | `0x4800` | 2 KB | R-peak list | Pan-Tompkins | CPU |
| `0x1_2800–0x1_7FFF` | `0x4A00` | 22 KB | Spare | n/a | n/a |
| `0x1_8000–0x1_FFFF` | `0x6000` | 32 KB | **ECG ring buffer** (16,384 samples ≈ 82 s) | FPGA image / CPU / stream | Pan-Tompkins, CNN |

The program/ECG memory merge into this map happens in step 5. Step 3 uses a model of port B.

## 2. ECG ring buffer

Global sample number `n` (32-bit, never reset). Two signed 16-bit samples per word:

```
word address = RING_BASE + ((n >> 1) & RING_MASK)      RING_MASK = 0x1FFF
half         = n & 1        (0 -> bits [15:0], 1 -> bits [31:16])
```
* Recorded mode: the record (≤ 16,384 samples) fits, so there is no wrap.
* Streaming mode: writes wrap around and overwrite processed samples. The same addressing applies.
* A beat window is samples `n_R−48 … n_R+79` (128 samples), which is **64 words** (even start) or **65 words** (odd start).
  Each word is read once.

## 3. Beat descriptor (8 words, in shared memory)

| Word | Content | Written by |
|---|---|---|
| 0 | `n_R`: global sample number of the R-peak | CPU |
| 1–4 | RR features `rr0..rr3` (int32): `pre·256/avg8`, `post·256/avg8`, `pre·256/post`, `pre·256/avg32` | CPU |
| 5 | `logit0[15:0] \| logit1[31:16]` (int16 each) | accelerator |
| 6 | accelerator cycles for this beat | accelerator |
| 7 | status: bit 31 = DONE, bit 0 = class (1 = ABN). **Written last** | accelerator |

## 4. Weight block (master copy in shared memory, loaded once)

| Word | Content |
|---|---|
| 0 | magic `0x314E4E43` ("CNN1") |
| 1 | version (1) |
| 2 | total words (5,154 for the current model) |
| 3 | `in_M[15:0] \| in_sh[31:16]` |
| 4–7 | `rr_mu[0..3]` (int32) |
| 8–11 | `rr_M[i][15:0] \| rr_sh[i][31:16]` |
| 12–15 | reserved |
| 16… | for conv1, conv2, conv3, fc1, fc2 in order: **params** (per output channel: `B` int32, then `M[15:0] \| sh[31:16]`), then **weights** int8 `[out][in][k]`, 4 per word, little-endian |

Size: 16 header + 180 param + 4,958 weight words = **5,154 words (20,616 bytes)**.

## 5. Accelerator registers (CPU bus, base `0x4000_0000`, control only, no data)

| Offset | Name | Access | Description |
|---|---|---|---|
| 0x00 | CTRL | W | bit 0 `LOAD_WEIGHTS`, bit 1 `RUN_BATCH` (self-clearing) |
| 0x04 | STATUS | R | bit 0 BUSY, bit 1 DONE, bit 2 WEIGHTS_VALID, bit 3 ERROR (bad magic) |
| 0x08 | WBLK_ADDR | RW | word address of the weight block |
| 0x0C | DESC_ADDR | RW | word address of the first descriptor |
| 0x10 | DESC_COUNT | RW | number of descriptors in the batch |
| 0x14 | RING_BASE | RW | word address of the ring buffer |
| 0x18 | RING_MASK | RW | ring size in words − 1 (power of two) |
| 0x20 | CYCLES | R | clock cycles of the last command |
| 0x24 | SHM_READS | R | shared-memory reads of the last command |
| 0x28 | SHM_WRITES | R | shared-memory writes of the last command |
| 0x2C | MACS | R | multiply-accumulates of the last command |
| 0x30 | STALLS | R | cycles spent waiting for a port-B grant |

Firmware sequence:
```
once:      WBLK_ADDR = 0x3000; RING_BASE = 0x6000; RING_MASK = 0x1FFF; CTRL = LOAD_WEIGHTS; wait !BUSY
per batch: write descriptors (n_R, RR); DESC_ADDR, DESC_COUNT; CTRL = RUN_BATCH;
           (CPU free) ... wait DONE (or poll descriptor status words); read results from the descriptors
```

## 6. Port-B protocol (accelerator = master)

| Signal | Dir | Meaning |
|---|---|---|
| `m_req` | out | request this cycle |
| `m_we` | out | 1 = write, 0 = read |
| `m_addr[14:0]` | out | word address |
| `m_wdata[31:0]` | out | write data |
| `m_gnt` | in | request accepted this cycle (may be low: arbiter busy) |
| `m_rdata[31:0]`, `m_rvalid` | in | read data, valid 1 cycle after a granted read |

A transfer happens in a cycle where `m_req && m_gnt`. The master holds its request until it is granted.

## 7. Expected shared-memory transfers (golden model, current model)

| Command | Reads | Writes |
|---|---|---|
| LOAD_WEIGHTS (once) | 5,154 | 0 |
| RUN_BATCH, per beat | 69.5 (5 descriptor + 64.5 window) | 3 (results) |

For comparison: streaming the weights for every beat would add 5,154 reads per beat (≈ 74× the per-beat traffic).

## 8. Verification files (`make_shm_image.py`)

| File | Content |
|---|---|
| `shm.hex` | shared-memory image: weight block, ring buffer with test beats (crosses the wrap point, alternating even/odd window starts), descriptors |
| `cfg.hex` | n_desc, WBLK_ADDR, DESC_ADDR, RING_BASE, RING_MASK |
| `expected.csv` | class and logits per descriptor |
| `expected_shm.hex` | memory image after the batch (all descriptors with results) |
| `window_check.hex` | the placed windows (16-bit), for the layout check |
