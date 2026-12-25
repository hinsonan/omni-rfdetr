# Zero-shot decoder adapter placement plan

Keep rank 64 as the decoder-adapter bottleneck width. The rank sweep showed that
rank 64 is the best equal-epoch setting and that widening the same post-layer
adapter to ranks 128-1024 does not improve generalized LVIS AP. The next question
is **where** adapters act, not how wide they are.

## Current state

`DecoderAdapterSideStream` registers one temporary forward hook on each frozen
`transformer.decoder.layers[i]` output. Each layer gets an independent
`DecoderResidualAdapter` (rank 64):

```text
adapted_layer_output = layer_output + scale * up(GELU(down(LayerNorm(layer_output))))
```

This is already one adapter at every decoder layer (4 of 4 for `seg-nano`), but
only at the **whole-layer output**, after the layer's final `norm3`. The final
adapted query vector feeds the ZSD prompt head; all base boxes still come from the
separate frozen base forward pass.

Keeping rank 64, the next experiments add adapters at **more sites inside each
decoder layer** and optionally **only a subset of layers**.

## Decoder layer hook points

Verified on `seg-nano` (`TransformerDecoderLayer.forward_post`, 4 layers,
`d_model = 256`):

| Site key | Module to hook | Tensor adapted | Where it acts |
|---|---|---|---|
| `layer` (existing) | `decoder.layers[i]` | layer output | after `norm3` |
| `self_attn` | `decoder.layers[i].self_attn` | first tuple element (attention output) | before residual1 + `norm1` |
| `cross_attn` | `decoder.layers[i].cross_attn` | deformable cross-attention output | before residual2 + `norm2` |
| `ffn` | `decoder.layers[i].linear2` | FFN output | before residual3 + `norm3` |

All four tensors have the decoder width (`256` for nano), so the same rank-64
residual adapter can be reused at every site. Hooking the branch module outputs
rather than copying `forward_post` avoids forking upstream RF-DETR logic and
keeps the side stream variant-agnostic. Hook the whole `self_attn` module rather
than its `out_proj` child because PyTorch's multi-head attention fast path does
not always call `out_proj` as a module. The hook accepts the
`(attention_output, weights)` tuple and adapts only the first tensor. Site module
names are resolved and validated against the actual decoder at attach time; if
a variant lacks a name, fail with a clear configuration error instead of
silently skipping the site.

Optional later site (not in the first sweep): adapt the side-stream decoder
memory / `srcs` before cross-attention. Keep the frozen `pooled` ROI features and
frozen boxes unchanged.

## Configuration surface

Add two recipe/CLI options while leaving current defaults unchanged:

```text
decoder_adapter_sites   layer | self_attn | cross_attn | ffn | all
                        (default: layer; allow comma-separated combinations)
decoder_adapter_layers  all | first2 | last2 | 0,1,...
                        (default: all)
```

Suggested meanings:

- `layer` — current `v8` behavior, one post-layer adapter per selected layer.
- `all` — every selected layer gets `self_attn`, `cross_attn`, `ffn`, and
  `layer` adapters (`all_sublayers` plus the existing output adapter).
- Could also expose `sublayers` as shorthand for `self_attn,cross_attn,ffn`
  without the post-layer output adapter, so the current baseline remains an
  explicit ablation arm.

Keep `decoder_adapter_rank = 64` fixed for all placement runs. Each new adapter
uses the same identity-initialized scalar gate (`scale = 0`) so every
configuration starts with bit-identical frozen behavior.

### Parameter counts at rank 64

One adapter at width 256 and rank 64 has `33,601` parameters.

| Configuration | Adapters (nano) | Adapter params | Share of base decoder |
|---|---:|---:|---:|
| Current post-layer, all 4 layers | 4 | 134,404 | 2.21% |
| Post-layer, last/first 2 layers | 2 | 67,202 | 1.10% |
| Shared post-layer adapter across 4 layers | 1 shared | 33,601 | 0.55% |
| `self_attn`, `cross_attn`, `ffn` all 4 layers | 12 | 403,212 | 6.63% |
| All sites incl. post-layer, all 4 layers | 16 | 537,616 | 8.84% |

All remain small relative to the frozen base; 537k is still under 1.6% of the
base model.

## Backward compatibility and checkpoint layout

Existing rank-64 checkpoints must keep loading and producing identical ZSD
outputs.

- Keep the post-layer adapters on the existing `decoder_adapter.adapters.{i}`
  module path exactly as today, so current keys such as
  `decoder_adapter.adapters.0.down.weight` remain valid.
- Add new sublayer adapters under a separate path, e.g.
  `decoder_adapter.site_adapters.{layer}.{site}.down.weight`, so old state dicts
  need no remapping.
- Persist placement choices (`sites`, `layers`, and any future kind/shared flag)
  in the training recipe and checkpoint metadata/provenance.
- Update checkpoint loading to infer attachment configuration from the recipe
  metadata and state-dict keys, then validate that the requested sites exist on
  the model's decoder. Legacy checkpoints without site metadata default to
  `sites = ("layer",)`, `layers = all`.
- Keep adapter activation `zsd`-only. `standard`, `fsod`, fixed `det`, `seg`,
  and depth paths must never invoke hooks or adapters.

## Implementation steps

1. **Generalize `DecoderAdapterSideStream`**
   - Accept `sites: tuple[str, ...]`, `layer_ids: tuple[int, ...] | None`,
     `shared: bool = False` (shared can be a later step).
   - Resolve hook targets for selected sites and layers from the frozen
     transformer; validate tensor output shape and dtype at runtime.
   - Register all hooks for the side-stream call, remove every handle in
     `finally`, and keep hooks temporary so base forward is untouched.
   - Adapt hook wrapper for projected outputs; handle tuple outputs defensively
     and reject unexpected non-tensor module output.
2. **Thread config through prompt head, model, recipe, CLI and checkpoint**
   - `PromptHead.enable_decoder_adapter` accepts placement config and validates
     re-attachment against it.
   - `OmniRFDETR.enable_decoder_adapter` passes the config through.
   - Recipe/CLI expose `--decoder-adapter-sites` and
     `--decoder-adapter-layers`; defaults preserve the current `layer`/`all`
     behavior.
   - Checkpoint save records the config; load attaches matching modules and
     restores legacy behavior.
3. **Tests before any training run**
   - Identity at initialization for every site combination: adapted model output
     equals frozen output when all scales are zero.
   - Only adapter parameters receive gradients; all base/decoder parameters keep
     `requires_grad == False` and no gradients.
   - Hooks are removed after normal calls and exceptions; repeated calls do not
     accumulate hooks.
   - Fixed `det`/`seg` outputs remain bit-identical with adapters attached, and
     only ZSD activates them.
   - Legacy rank-64 checkpoint round-trip and activation behavior unchanged.
   - Mismatched layer count, missing module site and invalid site names raise
     clear errors.
   - Real `seg-nano` CPU forward smoke for `layer`, `sublayers`, and `all`.
4. **Run one 5-epoch experiment at a time**
   - Use the same `lvis-v1-ovd-benchmark` recipe, seed 42, base-valid `val_map50`
     selection, and generalized ZSD evaluation as the rank sweep.
   - Never run multiple training jobs concurrently on the current machine.
   - Compare every run to the rank-64 post-layer baseline (generalized AP 15.54,
     generalized APr 13.22, novel AP 13.26 at 5 epochs).

## Results so far

- `all` sites (`layer,self_attn,cross_attn,ffn`) on all 4 layers at rank 64
  (16 adapters, 537,616 params) reached generalized AP 15.43, generalized APr
  12.95 and novel AP 13.30, versus 15.54 / 13.22 / 13.26 for post-layer-only
  rank 64. The extra sublayer sites did not improve generalized results, so
  post-layer-only rank 64 remains the default.
- Full metrics and artifacts: `docs/zero-shot-decoder-adapter-rank-sweep.md`.

## Planned experiment order

1. **`last2` post-layer adapters (layers 2-3 only)** — tests whether all four
   decoder layers need post-layer adaptation. Cheap and cuts adapter params in
   half. Optionally compare `first2` only if `last2` is informative.
2. **Shared post-layer adapter across all 4 layers** — one rank-64 adapter reused
   at every layer output, strongly regularized; later variant if placement sweep
   stabilizes.
3. **Sublayer adapters only (`self_attn,cross_attn,ffn`, all 4 layers)** — adds
   fine-grained adaptation at every attention and FFN residual branch, 12
   adapters (403k params), without post-layer output adapters.
4. **Full placement (`all` sites, all 4 layers)** — combines sublayer sites with
   the existing post-layer adapters, 16 adapters (538k params). Run only if
   sublayer-only is competitive, to check complementarity.
5. **Attribution runs if needed** — `self_attn` only, `cross_attn` only, or `ffn`
   only across all layers to identify which site carries any gain.
6. **Per-query gated residual adapter** — separate adapter-shape experiment at
   rank 64: replace scalar `scale` with a tiny query-conditioned gate MLP,
   initialized so the residual still starts at zero. Keep same sites/rank once
   placement baseline is chosen.

Do not combine gated/shared/LoRA changes in the same run as the first placement
change; keep one variable per run so any delta can be attributed. Only after a
placement winner appears should it be tested at the full 16-epoch recipe and with
a seed repeat.

## Later extension (not part of first sweep)

LoRA-style deltas on frozen decoder projections in the ZSD side stream, e.g.
`y = frozen_linear(x) + B(A(x))` with rank 8-16 and zero-initialized `B`, applied
to decoder FFN/attention/cross-attention projections. This adapts decoder
computation rather than adding residual branches and is a larger implementation
step; defer until placement results show whether sublayer residual adapters are
worth pursuing.
