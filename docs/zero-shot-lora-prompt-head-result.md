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

This is a **combined** run: it tests LoRA and prompt-head improvements together,
so the individual contribution of each change is not isolated. Separate
LoRA-only and prompt-head-only ablations are needed before attributing the gain.

## Metrics

All values are LVIS federated bbox AP (%). Generalized uses base + novel classes
with `alpha = 0.5`; novel is the 337 held-out novel classes only.

| Run | Best epoch | Base val mAP50 | Gen AP | Gen AP50 | Gen AP75 | Gen APr | Gen APc | Gen APf | Novel AP | Novel AP50 | Novel AP75 | Adapter params | Total trainable |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| v2 5-ep control (no adapter) | 4 | 31.41 | 15.26 | 22.00 | 15.89 | 11.98 | 13.01 | 19.22 | 12.31 | 16.75 | 13.25 | 0 | 691,073 |
| v8 rank-64 residual post-layer | 3 | 31.34 | 15.54 | 22.46 | 16.20 | **13.22** | 13.15 | 19.23 | 13.26 | 18.39 | 14.24 | 134,404 | 825,477 |
| v11 rank-64 residual all sites | 3 | 31.60 | 15.43 | 22.31 | 16.03 | 12.95 | 13.06 | 19.18 | 13.30 | 18.24 | 14.25 | 537,616 | 1,228,689 |
| **v12 rank-16 LoRA + prompt head** | **3** | **33.44** | **16.18** | **23.41** | **16.77** | 12.88 | **14.18** | **19.85** | **14.83** | **19.87** | **16.14** | 399,360 | 1,311,969 |

Reference: the 16-epoch v2 no-adapter run reached generalized AP 16.33
(generalized APr 13.05, novel AP 15.56). The 5-epoch v12 combined run nearly
matches that 16-epoch reference on generalized AP and improves substantially on
novel AP and common/frequent classes.

## Findings

1. **Large novel-only gain at 5 epochs.** Novel AP rises from 13.26 (rank-64
   residual) to 14.83 (+1.57), and from 12.31 (no-adapter control) to 14.83
   (+2.52).
2. **Generalized AP improves as well.** Generalized AP rises from 15.54 to
   16.18 (+0.64) over rank-64 residual, with AP50 23.41 (+0.95), APc 14.18
   (+1.03) and APf 19.85 (+0.62). Rare-class generalized AP is 12.88, slightly
   below v8's 13.22 but above the no-adapter control 11.98.
3. **Base-val selection metric also improves strongly.** Base `val_map50` is
   33.44 versus ~31.4 before; this is the training-split selection metric, not
   the held-out benchmark.
4. **The combined configuration is still modest in size.** LoRA contributes
   399,360 parameters (`6.56%` of the base decoder) and the prompt head excluding
   LoRA is 912,609 parameters; total trainable is 1,311,969 (`3.91%` of base).
5. **Interpretation must stay cautious.** Since LoRA and prompt-head changes were
   introduced together, this is an upper-bound combined result. The next two
   runs should isolate:
   - prompt-head improvements with the old rank-64 residual adapter (or no
     decoder adapter);
   - LoRA with the original prompt head.

## Artifacts

- Training: `runs/detection/lvis-v1-ovd-v12-lora-r16-prompt`
- Eval: `runs/eval/lvis-v1-ovd-v12-lora-r16-prompt-zsd`
- Train log: `/tmp/opencode/v12-lora-r16-prompt-train.log`
- Eval log: `/tmp/opencode/v12-lora-r16-prompt-eval.log`
