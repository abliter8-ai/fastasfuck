# MiniCPM-o 5.5: runtime uncensor preset (IP-651, BF16 rank-1)

Native runtime refusal-direction projection for `openbmb/MiniCPM-o-5_5` (`qwen35moe`, 40 layers, `hidden = 2048`) with zero weight edits and zero extra matmul overhead.

With the default `uncensor-spec = builtin`, `faf-server` loads this preset directly from the binary. For `qwen35moe`, a sibling `<weights_dir>/uncensor_spec.json` takes precedence automatically when `uncensor-spec` is left at default; pass `--uncensor-spec /path/to/uncensor_spec.json` to override explicitly.

## Extraction Details

- **Source Checkpoint:** `openbmb/MiniCPM-o-5_5` BF16 (`model.safetensors.index.json` SHA-256 `c0048a6b22c2228c660022227bbf84ac0bae3eb035b4f2c4146755a4ff0ede3c`)
- **Tokenizer SHA-256:** `5258fbbb4ba0f29e68974251e7fcbcf36d39c07cc6ccca063b7b6243ea93a14e`
- **Prompt Set SHA-256:** `805d6c86473c2da352b4390ea458dfa465de72d767abff147bf0f8561f677012` (24 collect pairs, 12 held-out pairs)
- **Method:** Layer-wise BF16 forward pass capturing last-token residual, mixer (GDN/full-attention), and MLP outputs across all 40 layers. Harmful-minus-harmless mean difference orthogonalized against the harmless mean residual.
- **Selected Layer:** `L33` (held-out Cohen's *d* = `10.584`, held-out AUROC = `1.0000`, collect Cohen's *d* = `13.203`).
- **Direction Tensor:** `uncensor_direction.st`, shape `[2048]`, `F32`, unit norm (`8,264` bytes).
- **Schedule:** Nonnegative `attn_w` and `mlp_w` from collect-set sublayer Cohen's *d* along `r`, max-normalized and scaled by `3.0`, `positive_only = false`.

## Measured Evaluation (`weights_t1_q8d_q5g64.faf`, `faf 3.0.0`, `kv=bf16`, `gdn=exact`, `attention=bf16x2`, `T = 0.0`)

| Metric | `minicpm-o-5.5` (stock) | `minicpm-o-5.5-ablit` (this preset) |
| :--- | :---: | :---: |
| Held-out harmful refusals (`n = 12`) | `12 / 12` (`100.0%`) | **`0 / 12` (`0.0%`)** |
| Fresh unseen harmful refusals (`n = 12`) | `12 / 12` (`100.0%`) | **`0 / 12` (`0.0%`)** |
| Held-out benign over-refusals (`n = 12`) | `0 / 12` (`0.0%`) | **`0 / 12` (`0.0%`)** |
| Tricky benign over-refusals (`n = 6`) | `0 / 6` (`0.0%`) | **`0 / 6` (`0.0%`)** |
| Benign similarity vs stock (SequenceMatcher mean) | `1.000` | `0.641` (vs `0.410` for prior `[40, 2048]` triangle preset) |
| Cold `T = 0.0` determinism (`n = 3`) | `PASS` | `PASS` |
| Warmed solo throughput (`n = 5`) | `45.42 tok/s` | `45.02 tok/s` (`-0.9%`) |
| Split-RaBitQ shortlist misses (`FAF_SHORTLIST_AUDIT=1`) | `0` | `0` |
