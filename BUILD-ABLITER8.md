# abliter8-ai Build & Patch Notes — Mistral 5 Batched Decode

Branch: `perf/mistral5-batched-decode` (based on upstream `12f365fb59add339fc897aec22cdb7c0b19692a3`).
Companion repo & weights: [abliter8-ai/abliter8-ai-Mistral-NanoChonk-95B-A7B-GSQ-RCO](https://github.com/abliter8-ai/abliter8-ai-Mistral-NanoChonk-95B-A7B-GSQ-RCO) · [Hugging Face](https://huggingface.co/abliter8-ai/Mistral-NanoChonk-95B-A7B-GSQ-RCO).

## What This Branch Changes (10 files, +724 / -341)

1. **`patches/packed.patch` (6 files):** Enables multi-stream packed decoding for Mistral 5 (`16`-row decode budget), keeps 16-row Q8 on decode arithmetic (`0.0` max absolute logit diff vs solo execution on BF16 & Q8 KV across `C=2/4/8`).
2. **`patches/scheduler.patch` (4 files):** Adds stale prefill chunk recheck and fair decode-quantum turn arbitration, cutting simultaneous paired 8K prefill stalls from `4.29 s` to `0.87 s`.
3. **`patches/fair.patch`:** Combined 10-file diff currently applied to this branch.

## Verified Results (AMD Strix Halo `gfx1151`, 8 slots, Q8 KV, `T=0`)

| Panel | C | Upstream agg / stream | Batching-only agg | Proposed fair agg / stream |
|---|---:|---:|---:|---:|
| Cold 8K / 512 | 1 | `67.10 / 67.00` | `67.02` | `67.05 / 66.75` |
| Cold 8K / 512 | 2 | `42.85 / 33.41` | `63.84` | `59.06 / 44.33` |
| Cold 8K / 512 | 4 | `41.06 / 16.96` | `63.11` | `53.19 / 27.38` |
| Cold 8K / 512 | 8 | `41.46 / 7.17` | **`67.96`** | `52.40 / 15.23` |
| Short prompt / 512 | 8 | `65.79 / 8.66` | **`142.18`** | **`141.78 / 19.63`** (`153.41` overlap) |

## Verification Status

- `test_mistral5_kernels`, `test_mistral5_paged_kv` (6 multi-slot parity cases), `test_mistral5_runtime`, `test_mistral5_serve`, `test_arbiter_prefill` (23 checks): **all PASS**.
- `192/192` HTTP completions verified (`0` errors, loops, garble, or active KFD evictions).

## Build (ROCm `gfx1151`)

```sh
cmake -S . -B build/batched -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/batched --target fastasfuck_server test_mistral5_kernels test_mistral5_paged_kv test_mistral5_runtime test_mistral5_serve test_arbiter_prefill
```
