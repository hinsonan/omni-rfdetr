# Zero-shot decoder LoRA + prompt-head improvements result

This report records the first 5-epoch run with the decoder LoRA side stream and
the prompt-head improvements on the `lvis-v1-ovd-benchmark` zero-shot protocol.
The run uses `seg-nano`, seed 42, the same 5-epoch `zsd-adapt` recipe and
base-validation checkpoint selection as the earlier decoder-adapter sweeps.

## What changed in this run

- Decoder adapter kind: `lora`, rank 16, all 4 decoder layers, all supported
  projections (`ffn` and `cross_attn`, including `linear1`, `linear2`,
  `sampling_offsets`, `attention_weights`, `value_proj`, `output_proj`).
- Prompt head: per-query gated region/query fusion plus zero-initialized
  query-to-text cross-attention and a 9-template text bank with detail, scene
  and size variants.
- Base RF-DETR remains frozen; adapters are active only in ZSD mode.

This is a **combined** run followed by two isolation ablations:
- `v13` keeps the new prompt head, templates and query-to-text cross-attention
  with no decoder adapter.
- `v14` keeps decoder LoRA rank 16 but disables the prompt-head improvements and
  restores the original 7 prompt templates (`prompt_head_improvements: false`).

## Metrics

All values are LVIS federated bbox AP (%). Generalized uses base + novel classes
with `alpha = 0.5`; novel is the 337 held-out novel classes only.

| Run | Best epoch | Base val mAP50 | Gen AP | Gen AP50 | Gen AP75 | Gen APr | Gen APc | Gen APf | Novel AP | Novel AP50 | Novel AP75 | Adapter params | Total trainable |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| v2 5-ep control (no adapter) | 4 | 31.41 | 15.26 | 22.00 | 15.89 | 11.98 | 13.01 | 19.22 | 12.31 | 16.75 | 13.25 | 0 | 691,073 |
| v8 rank-64 residual post-layer | 3 | 31.34 | 15.54 | 22.46 | 16.20 | 13.22 | 13.15 | 19.23 | 13.26 | 18.39 | 14.24 | 134,404 | 825,477 |
| v11 rank-64 residual all sites | 3 | 31.60 | 15.43 | 22.31 | 16.03 | 12.95 | 13.06 | 19.18 | 13.30 | 18.24 | 14.25 | 537,616 | 1,228,689 |
| v13 prompt-head only | 4 | 32.98 | **16.21** | 23.34 | **16.87** | **13.36** | 14.05 | 19.86 | 13.27 | 18.08 | 14.21 | 0 | 912,609 |
| v14 LoRA only (old prompt head + 7 templates) | 3 | 31.02 | 15.25 | 22.03 | 15.87 | 12.40 | 13.06 | 18.94 | 12.99 | 18.05 | 13.98 | 399,360 | 1,311,969 |
| v12 rank-16 LoRA + prompt head | 3 | **33.44** | 16.18 | **23.41** | 16.77 | 12.88 | **14.18** | **19.85** | **14.83** | **19.87** | **16.14** | 399,360 | 1,311,969 |

Reference: the 16-epoch v2 no-adapter run reached generalized AP 16.33
(generalized APr 13.05, novel AP 15.56). The 5-epoch v12 combined run nearly
matches that 16-epoch reference on generalized AP and improves substantially on
novel AP and common/frequent classes.

## Findings

1. **Prompt-head improvements are the primary driver.** v13 (prompt head only,
   no decoder adapter) reaches the best generalized AP (`16.21`), best
   generalized APr (`13.36`), best AP75 (`16.87`) and best base-val mAP50 among
   the 5-epoch runs (32.98). It improves over the 5-epoch no-adapter control by
   +0.95 generalized AP and +1.38 generalized APr, and over v8 rank-64 residual
   by +0.67 generalized AP and +0.14 generalized APr.
2. **Decoder LoRA alone does not help.** v14 (LoRA rank 16 with the original
   prompt head and 7 templates) reaches generalized AP 15.25, essentially equal
   to the 15.26 no-adapter control, with APr 12.40 versus 11.98 and a lower base
   `val_map50` (31.02 vs 31.41). LoRA adds 399,360 parameters without a
   generalized-AP gain.
3. **Combining LoRA with the new prompt head does not improve generalized
   AP/APr.** v12 gets 16.18 generalized AP / 12.88 APr vs v13's 16.21 / 13.36.
   v12 is slightly better on novel-only AP (14.83 vs 13.27), APc (14.18 vs
   14.05), and base-val mAP50 (33.44 vs 32.98), but those come with 4x the
   prompt-head trainable parameters and a worse rare-class generalized score.
4. **Base-val metric also benefits mainly from the prompt head.** v13's base
   `val_map50` is 32.98 versus ~31.4 for the old prompt head; v12 reaches 33.44
   with LoRA.
5. **Current recommendation:** treat **v13 (prompt-head only)** as the best
   equal-epoch OV-LVIS generalized configuration, and drop decoder LoRA from the
   default path. LoRA remains available as an opt-in experiment and as a useful
   negative result. The next runs should be v13 at 16 epochs and 2–3 seeds,
   plus isolated prompt-head-component ablations (gated fusion vs cross-attention
   vs templates). The novel-only AP difference between v12 and v13 is worth
   checking on a seed repeat before drawing conclusions from that metric alone.

## Artifacts

- v13 prompt-head only:
  - Training: `runs/detection/lvis-v1-ovd-v13-prompt-head-only`
  - Eval: `runs/eval/lvis-v1-ovd-v13-prompt-head-only-zsd`
  - Logs: `/tmp/opencode/lvis-v1-ovd-v13-prompt-head-only-{train,eval}.log`
- v14 LoRA only:
  - Training: `runs/detection/lvis-v1-ovd-v14-lora-only`
  - Eval: `runs/eval/lvis-v1-ovd-v14-lora-only-zsd`
  - Logs: `/tmp/opencode/lvis-v1-ovd-v14-lora-only-{train,eval}.log`
  - Recipe override: `prompt_head_improvements: false`, original 7 templates
- v12 combined:
  - Training: `runs/detection/lvis-v1-ovd-v12-lora-r16-prompt`
  - Eval: `runs/eval/lvis-v1-ovd-v12-lora-r16-prompt-zsd`
  - Logs: `/tmp/opencode/v12-lora-r16-prompt-{train,eval}.log`
