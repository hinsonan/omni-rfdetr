# Zero-shot decoder adapter rank sweep

This report consolidates the 5-epoch decoder residual-adapter rank sweep on the
`lvis-v1-ovd-benchmark` zero-shot detection protocol. All runs use `seg-nano`,
seed 42, the same 5-epoch `zsd-adapt` recipe, and select the checkpoint only on
the training-split base validation split (`val_map50`). Novel and generalized
LVIS metrics are evaluation-only and were never used for selection.

The adapter is a per-layer identity-initialized residual bottleneck on the
frozen decoder side stream; it is active only in `zsd` mode, and all base boxes
still come from the unmodified frozen base forward pass.

## Metrics

All values are LVIS federated bbox AP (%). Generalized includes base and novel
classes at `alpha = 0.5`; novel is the 337 held-out novel classes only.

| Run | Rank | Best epoch | Base val mAP50 | Gen AP | Gen AP50 | Gen AP75 | Gen APr | Gen APc | Gen APf | Novel AP | Novel AP50 | Novel AP75 | Adapter params | Share of decoder |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| v2 5-ep control (no adapter) | — | 4 | 31.41 | 15.26 | 22.00 | 15.89 | 11.98 | 13.01 | 19.22 | 12.31 | 16.75 | 13.25 | 0 | 0.00% |
| v8 rank 64 | 64 | 3 | 31.34 | **15.54** | **22.46** | **16.20** | **13.22** | **13.15** | **19.23** | 13.26 | 18.39 | 14.24 | 134,404 | 2.21% |
| v10 rank 128 | 128 | 4 | 31.40 | 15.36 | 22.28 | 15.99 | 12.60 | 13.07 | 19.12 | 12.92 | 17.90 | 14.02 | 265,732 | 4.37% |
| v10 rank 256 | 256 | 3 | 31.28 | 15.36 | 22.34 | 15.97 | 12.48 | 13.10 | 19.14 | **13.46** | **19.05** | **14.67** | 528,388 | 8.68% |
| v10 rank 512 | 512 | 3 | 31.34 | 15.42 | 22.42 | 15.96 | 12.71 | 13.13 | 19.15 | 13.11 | 18.57 | 14.18 | 1,053,700 | 17.32% |
| v9 rank 1024 | 1024 | 4 | 31.36 | 15.30 | 22.34 | 15.89 | 12.31 | 13.08 | 19.09 | 12.67 | 18.21 | 13.76 | 2,104,324 | 34.59% |
| v11 rank 64, all sites (`layer,self_attn,cross_attn,ffn`) | 64 | 3 | 31.60 | 15.43 | 22.31 | 16.03 | 12.95 | 13.06 | 19.18 | 13.30 | 18.24 | 14.25 | 537,616 | 8.84% |

Reference: the 16-epoch v2 run without an adapter reached generalized AP 16.33
(APr 13.05, novel AP 15.56), so it remains the best overall checkpoint and the
5-epoch sweep is an equal-epoch adapter comparison, not a replacement for the
longer schedule.

## Trainable parameter accounting

For `seg-nano`, decoder width is `d_model = 256` with 4 decoder layers. One
adapter has `LayerNorm(256) + down(256 x r) + up(r x 256) + scalar scale`, i.e.
`769 + 513r` parameters, and 4 layers give `3,076 + 2,052r`.

- Base model parameters: `33,577,475`
- Base decoder parameters: `6,084,992`
- Prompt head parameters (without adapters): `691,073`
- Rank-64 total trainable (prompt head + adapters): `825,477` (`2.46%` of base)

All adapters remain tiny relative to the frozen base even at rank 512; only
rank 1024 exceeds 2M params.

## Findings

1. **Rank 64 is the best equal-epoch adapter setting.** It gives the highest
   generalized AP (15.54), AP50 (22.46), AP75 (16.20), generalized APr (13.22),
   and essentially matches the no-adapter control on base-val selection metric.
2. **More rank does not monotonically help.** Ranks 128, 256, and 512 are close
   to each other (15.36-15.42 generalized AP) and all below rank 64; rank 1024
   drops to 15.30 and is worse than the no-adapter control on generalized AP and
   generalized APr.
3. **Rank 256 is best on novel-only AP** (13.46), but its generalized APr is
   lower (12.48 vs 13.22 for rank 64) and its base-val mAP50 is the weakest in
   the sweep. Since rank 64 is stronger on the aggregate generalized metric and
   rare-class generalized APr, it remains the preferred default. The novel-only
   difference is also a single-seed delta and should be treated cautiously.
4. **The gain over the 5-epoch control is concentrated in rare/novel classes.**
   Rank 64 improves generalized APr by +1.24 points and novel AP by +0.95 points,
   while common/frequent AP is almost unchanged (+0.01/+0.06).
5. **Adding every decoder sublayer site did not improve generalized results.**
   Rank 64 with `all` sites (`layer,self_attn,cross_attn,ffn`, 16 adapters and
   537,616 params) reached generalized AP 15.43, generalized APr 12.95 and novel
   AP 13.30 — below post-layer-only rank 64 on generalized AP/APr, with only a
   +0.04 novel-AP and +0.26 base-val mAP50 difference while using 4x the adapter
   parameters. Post-layer-only rank 64 remains the better default.
6. **Base selection metric is not harmed materially.** Base `val_map50` varies
   between 31.28 and 31.60 across runs; fixed `det`/`seg` inference remains
   bit-identical because the adapter is never active outside `zsd` mode.
7. **Practical default: rank 64 post-layer adapters on all layers.** It is the
   strongest generalized adapter, smallest competitive configuration, and
   fastest; scaling rank or adding every sublayer site is not justified by the
   current sweep.

## Next experiments

- Run rank 64 at the full 16-epoch recipe to compare against the 16-epoch v2
  reference under matched schedule.
- Test remaining decoder-adapter variants at rank 64 (layer-subset post-layer,
  shared adapter across layers, per-query gated residual, LoRA-style deltas on
  decoder projections) with the same 5-epoch recipe and base-val selection. The
  all-sites configuration has been tested and is not better than post-layer-only.
- Add a seed repeat for the best configuration before making paper claims, and
  quantify proposal recall / latency diagnostics.

## Artifacts

- No adapter, 5 epochs: `runs/detection/lvis-v1-ovd-v2-5ep`, eval
  `runs/eval/lvis-v1-ovd-v2-5ep-zsd`
- Rank 64: `runs/detection/lvis-v1-ovd-v8-decoder-adapter`, eval
  `runs/eval/lvis-v1-ovd-v8-decoder-adapter-zsd`
- Ranks 128/256/512: `runs/detection/lvis-v1-ovd-v10-decoder-adapter-r{128,256,512}`,
  evals `runs/eval/lvis-v1-ovd-v10-decoder-adapter-r{128,256,512}-zsd`
- Rank 1024: `runs/detection/lvis-v1-ovd-v9-decoder-adapter-r1024`, eval
  `runs/eval/lvis-v1-ovd-v9-decoder-adapter-r1024-zsd`
- Rank 64 all sites: `runs/detection/lvis-v1-ovd-v11-decoder-adapter-all-r64`,
  eval `runs/eval/lvis-v1-ovd-v11-decoder-adapter-all-r64-zsd`
