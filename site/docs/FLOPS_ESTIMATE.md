# Training FLOPs estimator

The estimator sums the operations specified in each layer. Parameter count is **not an input to the calculation**. A model name, active-parameter count or dataset size alone cannot produce an estimate.

Run the examples from `site/`.

- Implementation: [flops_estimate.py](../flops_estimate.py) (Python 3.9+, standard library).
- Reviewed model inputs: [model_flops_configs.json](../assets/data/model_flops_configs.json).
- Generated chart inputs: [model_flops_data.json](../assets/data/model_flops_data.json) and [model_flops_data.js](../assets/js/model_flops_data.js).
- Independent reported-compute comparisons: [model_flops_validation.json](../assets/data/model_flops_validation.json).
- Rebuild: `python3 build_model_flops.py`.
- Check for stale generated results: `python3 build_model_flops.py --check`.

## Counting contract

One multiply-add is **two FLOPs**. For a matrix product `(m × k) @ (k × n)`, the forward budget is `2mkn`; the two matrix gradients normally contribute another `4mkn`. Forward and backward are recorded separately. This is the usual leading-term contraction convention, not a count of individual machine instructions.

Included: learned Q/K/V/O and low-rank projections, dense FFNs, active routed experts, all shared experts, learned routers, gate projections, short-convolution contractions, attention/state contractions, and explicitly configured MTP modules. Convolutions use their equivalent multiply-accumulate count; boundary padding is retained.

Excluded: token/position embedding, **unembedding / every LM head**, norm (including low-rank RMSNorm), bias, residual adds, RoPE arithmetic, activations, softmax, elementwise gates, top-k/sorting, auxiliary-loss arithmetic, optimizer updates, communication and activation recomputation. FP8/BF16 and GPU count do not change this operation budget. GPU hours without achieved throughput and a matching FLOPs definition are not a compute ground truth.

MoE capacity padding, dropped expert assignments and special backward graphs cannot be recovered from a checkpoint's parameter count. `routed_fraction` can encode a known surviving fraction of routed assignments. DSA's detached-input indexer has an explicit forward/wgrad/score-gradient budget instead of an unconditional ×3.

## Modules

| Function | Scope |
|---|---|
| `attn_flops()` | MHA, GQA, MQA; global, sliding-window and selected sparse pairs; optional learned output gate |
| `cross_attn_flops()` | Different encoder/decoder lengths and hidden widths; encoder blocks are estimated separately |
| `mlp_flops()` | Two-projection GELU/ReLU or three-projection SwiGLU/GeGLU |
| `moe_flops()` | Top-k routed + shared experts, router, dense/latent input spaces and one latent down/up adapter |
| `mla_flops()` | Unabsorbed **training** MLA with optional Q compression and independent content/positional/value dimensions |
| `dsa_indexer_flops()` | Detached indexer, with no loss, dense loss or sparse score gradients |
| `msa_flops()` | MiniMax-M3 block selection, causal current prefix, dense index scoring and selected-only KL gradients |
| `lightning_attn_flops()` | Explicit recurrent or chunked Lightning contractions; full Q/K/V heads, not inherited GQA |
| `delta_attn_flops()` | Recurrent delta-rule or KDA chunk formula, scalar/channel decay, learned gates, short convolutions |
| `gated_deltanet_flops()` | Qwen3-Next grouped Q/K projections, repeated value-head states, scalar gates, ShortConv and explicit chunk/WY reference contractions |
| `kimi_linear_flops()` | Kimi KDA with two low-rank gates, beta projection, Q/K/V convolutions and chunk-64 default |
| `mamba2_flops()` | Mamba-2/SSD projections, depthwise convolution and recurrent/chunked state contractions |
| `custom_matmuls_flops()` | Explicit, sourced `(m,n,k)` operations for MTP or an unsupported variant; no automatic fallback |
| `compressed_attn_flops()` | DeepSeek-V4 SWA + HCA/CSA, compressors, grouped low-rank output and indexer |
| `mhc_flops()` | mHC gate projection, residual mixing and stack readout |
| `attention_residual_flops()` | Kimi K3 depth-attention scores and residual aggregation |
| `flops_estimate()` | Layer/module aggregation across actual training workloads; component, module and phase breakdowns |

Arbitrary new attention variants are **not automatically understood**. DeepSeek-V4 compressed attention and mHC now have explicit modules, checked against its released code and Megatron helper. Unsupported kinds or missing dimensions fail rather than silently using dense attention or active parameters. Mamba-2's result excludes elementwise scan/discretization arithmetic under this contract; it is not a kernel-level scan FLOPs measurement.

## Attention and sequence lengths

For `P` query/key pairs per head, query/key width `dq`, value width `dv` and `Hq` query heads, the core training budget is:

```text
QK + AV = 6 × P × Hq × (dq + dv)
```

The default causal leading-term count is `P = sequences × S²/2`. When `dq = dv`, this gives **`6 × sequences × S² × Hq × dq`**, not coefficient 12. The causal discount applies to QK/AV, not the projections. GQA reduces K/V projection widths; every query head still computes attention.

`exact=True` uses `S(S+1)/2` valid pairs, including the diagonal. For a causal window of `w` tokens including the current token, the exact pair count per sequence is `w(w+1)/2 + (S-w)w` when `S >= w`. The leading term is `Sw-w²/2`, **not `Sw/2`**. Sparse top-k has the same capped row-count formula; its indexer is a separate module. Arbitrary masks can supply an explicit `pairs_per_token`.

Use **processed training tokens** and actual training lengths, not unique corpus size or a checkpoint's maximum supported context. Different context stages are separate phases. Packed sequences with cross-document attention disabled need the document-length histogram: projection work depends on `sum(length)`, attention on `sum(length²)`. A maximum-length proxy can overestimate attention work.

`sequence_histogram` is a list of `[length, relative_sequence_count]`, not token fractions. The supplied distribution is scaled to the phase's processed token count. Rounded budgets can therefore represent fractional expected final batches. Global batch size affects compute per step and the conversion from steps to tokens, but does not independently multiply a budget already expressed in processed tokens.

## Audit of training phases and operator scope · 2026-12-13

A chart point may cover only the main run. Open its separate calculations for additional phases, alternative algorithms or another family member. Each calculation is standalone. Do not sum the alternatives. The exact inputs live in `audit_cases` in the model JSON. In Python, call `audit_cases(entry)` from `build_model_flops.py`. An independent row-wise replay checks all module totals and training phases against the published JSON without importing the estimator. The same dimensions and workload assumptions are inputs to both calculations.

### Mamba-2

Use D for model width, I for expanded width, N for state size, H for value heads, G for B/C groups, K for convolution width and C for chunk size. Below are forward FLOPs per token for complete chunks. Each ordinary contraction receives two further gradient products.

| Operation | Forward FLOPs per token |
|---|---:|
| Input projection to z, x, B, C and dt | `2D(2I + 2GN + H)` |
| Depthwise convolution on x, B, C | `2K(I + 2GN)` |
| State write + read | `4IN` |
| Local CBᵀ, triangular | `CGN` |
| Local mixing of X, triangular | `CI` |
| Output projection | `2ID` |

[The module](https://github.com/state-spaces/mamba/blob/main/mamba_ssm/modules/mamba2.py#L91-L104) projects grouped B and C. [The SSD implementation](https://github.com/state-spaces/mamba/blob/main/mamba_ssm/ops/triton/ssd_combined.py#L2746-L2825) forms CBᵀ before applying head-specific weights. The previous version charged H products per position pair instead of G. For a full-square CBᵀ tile and triangular value mixing, use `chunk_mask="dense_cb"`. The full-square cost for both uses `"dense"`. The recurrent path has no local chunk terms. These scenarios omit scan/discretization arithmetic, tile utilization and backward recomputation.

- [Nemotron-H](https://arxiv.org/pdf/2504.03624#page=10) uses 8K contexts for both runs. The chart shows 56B at 20T (6.6434e24). The 8B model in the diagram uses 15T (6.5026e23).
- [Super](https://arxiv.org/pdf/2604.12374#page=16) changes from 1.912661–1.917024 to 1.906750–1.911114 × 10²⁴. At 40 SSD layers, H = 128, G = 8 and C = N = 128, the correction is `3 × 40 × 25.051e12 × 128 × (128−8) × 128` FLOPs. The allocation of the final 17B tokens between 4K and 1M stays unknown.
- [Ultra §§2.4–2.5](https://research.nvidia.com/labs/nemotron/files/NVIDIA-Nemotron-3-Ultra-Technical-Report.pdf#page=9) references Super for other hyperparameters. Assume the same 8K primary length for 20T and add 33B context-extension tokens at a constant token batch, 92% at 1M and 8% at 4K. With two executions of the shared MTP, the total is 6.8709e24. The 8K inheritance and MTP use during extension remain assumptions.

### Sparse attention

[MiniMax-M3](https://arxiv.org/pdf/2606.13392#page=6) uses group-specific block selection. At zero-based query i, block size B and K retained blocks including the current block, exactly `B × min(floor(i/B), K−1) + (i mod B) + 1` keys are visible for full past blocks. The selector scores every causal candidate. Its input is detached so its two projections each incur one weight gradient. Only selected pairs incur the two score gradients. The calculator uses the released 3 global + 57 MSA text layers, 16 blocks of 128, and includes the diagonal throughout this model. No production token count is inferred from the research model. Vision and MTP are excluded.

[GLM-5 §2](https://arxiv.org/pdf/2602.15763#page=6) converts after 28.55T nominal full-MLA tokens. The separate conversion scenario runs the frozen dense teacher forward on 2.838528B tokens. It trains the indexer on dense targets there, then prices full backbone gradients and top-2,048 selection over 20B tokens. The 202,752 length is explicit for warm-up and assumed for adaptation. The calculation omits MTP in these two stages and follows [DeepSeek-V3.2 Eqs. 3–4](https://arxiv.org/pdf/2512.02556#page=4) for detachment and score gradients. The result is 8.9821e21 extra, outside the chart point.

[DeepSeek-V4 Pro](https://arxiv.org/pdf/2606.19348#page=26) uses a local window plus compressed entries. With ratio r and top-k compressed entries, leading main-branch pairs are `P(S, min(S, rk))/r` in addition to the local pairs. The selector scores `S²/(2r)` candidates. HCA has no top-k indexer. At 33T tokens all packed at 1M, the dense-gradient indexer convention gives 2.0370e25. A detached, selected-gradient sensitivity using the same 1M forward graph gives 1.6118e25. Neither is a reconstruction of the private schedule. Both ignore incomplete compression groups and retain the same projection counts.

### Other stage comparisons

| Model | Main chart FLOPs | Extended text scenario | Difference in coverage |
|---|---:|---:|---|
| [DeepSeek-V2](https://arxiv.org/pdf/2405.04434#page=13) | 1.2325e24 | 1.2393e24 | 1,000 steps × 576 × 32,768, before token drops |
| [DeepSeek-V3](https://arxiv.org/pdf/2412.19437#page=23) | 3.6929e24 | 3.7989e24 | Two 62.91456B phases at 32K and 128K with one MTP |
| [MiniMax-01](https://arxiv.org/pdf/2501.08313#page=25) | 3.2085e24 | 3.3488e24 | Table 6 lengths as full packed contexts, no VL |
| [Kimi K2](https://arxiv.org/pdf/2507.20534#page=9) | 3.0755e24 | 3.1732e24 | Treat 400B annealing and 60B activation as additional |

A [LaMDA §10](https://arxiv.org/pdf/2201.08239#page=18) check gives 3.5477e23 from chip time and utilization, consistent with the rounded 3.55e23. A rough 6ND calculation with Table 27’s nominal 137B and decimal 768B gives 6.31e23. The mismatch is unresolved. The chart retains the published total.

## Lightning and Kimi Linear

Lightning's recurrent core has two contractions per token, the state update and state read, giving forward `4 × T × H × dk × dv`. Chunked execution adds intra-chunk QK/AV work. The module accounts for both, with explicit `chunk_size`, triangular versus full-square chunk accounting, and optional padded tail chunks. It retains initial/final state contractions; it is a reference-algorithm budget, not a profiler result.

The released MiniMax-Text-01 has **70 Lightning + 10 softmax layers**. Lightning projects 64 full Q/K/V heads of width 128, plus an output gate; softmax uses **64 Q / 8 KV heads**. Hidden size is 6,144, but attention width is 8,192. All 80 MoEs select 2 of 32 SwiGLU experts of width 9,216. The config uses 11.4T initial-stage tokens at 8,192; the later 358B context-extension tokens and VL training are outside that point. Chunk 256 comes from the released reference code; the chart uses a causal-discounted estimate. Full-square reference matmuls can be requested with `chunk_mask='dense'`. Training kernel tiles and token dropping remain implementation-dependent.

Kimi Linear §6.3 Eq.13 supplies the equal-head-width core:

```text
forward core / head = 6 T d² + 3 T C d + T C²
```

Although the paragraph is titled “Training flops”, its reference full-attention Eq.14, `2T²d`, is forward causal attention under FMA=2. We use Eq.13 as the forward leading-term budget and add two matrix-gradient budgets. This is not a measurement of the fused backward kernel or a literal count of the unoptimized Appendix C pseudocode. Recurrent mode omits the chunk terms and is labeled accordingly.


## Qwen3-Next: disclosed tokens, conditional sequence lengths

The [official announcement](https://qwen.ai/blog?id=qwen3-next) establishes 15T processed pre-training tokens. It does **not** specify the principal training sequence length or its token allocation. The released 262,144 context limit is not a substitute. The Qwen3 report, NVIDIA benchmark recipes and SlimQwen's later compression experiments do not establish the original Qwen3-Next workload either.

The chart therefore adds an explicitly **conditional** 4K / 32K backbone scenario, not a reconstructed run or a statistical interval. These lengths are illustrative inputs; the real result can lie outside them. Production DeltaNet kernels, chunk settings and the MTP workload remain unknown. Auxiliary MTP is excluded from this point.

`gated_deltanet_flops()` follows [Transformers v4.57.1's reference](https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/models/qwen3_next/modeling_qwen3_next.py#L442). Q/K project 16 heads of width 128; V/z project 32 heads of width 128. ShortConv operates before Q/K repetition. Recurrence and chunk operations run across 32 value heads. The b/a scalar projections, output gate and output projection are counted separately.

For each head and chunk of length `c`, the reference has five masked dense products: KK, WY-V, WY-K, QK and AV; their forward budget is `2*c*c*(3*dk + 2*dv)`. Three state products add `6*c*dk*dv`. The row-wise WY solve adds `2*sum(i*i for i in range(1,c))`. Two gradient budgets are included. This counts the **explicit reference algorithm**, including masked chunk work; it is not Kimi KDA's optimized formula or a measurement of the production fused kernel. Global GQA separately uses the causal coefficient **6** as elsewhere in this atlas. Normalization, elementwise nonlinearities, embedding/head, recomputation and RL are excluded.

For the 15T-token scenarios, 36 DeltaNet layers cost `1.1873e23`, and 48 top-10/512 + shared-expert MoEs cost `1.5402e23` FLOPs. Twelve gated global-attention layers cost `4.7563e22` at 4K or `1.7440e23` at 32K. Totals are `3.2032e23` and `4.4715e23`; only global attention changes at fixed chunk size and token count. Router and shared-expert gate projections are included. Exact projection and expert widths come from the [pinned checkpoint config](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct/blob/9c7f2fbe84465e40164a94cc16cd30b6999b0cc7/config.json).

## GLM: major checkpoints and stage boundaries

- **GLM-130B:** `3.0441e23–3.1286e23` FLOPs for 400B tokens. The [report](https://arxiv.org/html/2210.02414v2#S2) and official configuration give 70 blocks, width 12,288, 96 MHA heads and GeGLU width 32,768. Blank infilling mixes bidirectional context with causal targets; some 512-token examples are packed into 2,048. The interval holds all projections fixed and bounds attention between zero pairs and a full 2,048-square mask. The zero-pair endpoint is a limiting floor, not a claimed training mask or realized compute. A blanket causal discount would be inappropriate.
- **GLM-4.5:** `5.4341e24` FLOPs. [Figure 3](https://arxiv.org/pdf/2508.06471v1#page=4), visually inspected, gives 15T + 7T tokens at 4K, 500B + 500B at 32K and 100B at 128K: 23.1T nominal tokens. Table 1 / released config specify 3 dense + 89 MoE blocks, GQA with 96 Q / 8 KV heads, and one MTP decoder. Its `2d -> d` fusion projection is checked in the released vLLM implementation. Routed and shared experts are counted separately. The paper's 355B/32B labels include MTP and exclude vocabulary weights.
- **GLM-5:** `8.7494e24` FLOPs for **main + mid-training only**. The [report](https://arxiv.org/html/2602.15763v1#S2) gives 27T at 4K, then 1T at 32K, 500B at 128K and 50B at 200K. The last stage uses 202,752 as the concrete context proxy. All these phases use full MLA; DSA conversion follows them. Three executions of the shared MTP decoder are counted, including three fusion projections. The explicit released configuration has 78 backbone layers; the report's prose says 80, and that discrepancy is retained in the chart details. The chart excludes the later conversion. A separate scenario below prices indexer warm-up and sparse adaptation with explicit assumptions. SFT/RL are also excluded.

For GLM-4.5/5, stage context limits stand in for full causal sequences; an unpublished document-length histogram could reduce attention work. These are operator estimates, not reported training totals. Pinned official configuration and released implementation references are in each `compute_inputs/glm*.json`; inference code establishes matrix shapes, while reports establish training workloads and MTP execution counts.

The closed **GLM-4 flagship** lacks a complete published configuration; GLM-4-9B is not substituted. **GLM-5.4** continues from GLM-5, but its additional training budget is undisclosed; pricing every earlier token with its final looped architecture would be incorrect. Minor releases are not additional from-scratch points in this major-checkpoint series.

## Reference audit

All five requested references were reviewed; the relevant PDF formulas were rendered and visually checked. Formula scopes differ, so they are not copied into one undifferentiated multiplier.

1. [Reducing Activation Recomputation, Appendix A](https://arxiv.org/pdf/2205.05198#page=15): matrix-product derivation, input/weight gradients, and model versus hardware FLOPs. Eq.7 includes full-square attention and a vocabulary projection. We remove the latter and discount causal pairs. Eq.8's printed coefficient does not follow directly from the extra forward attention products stated immediately above it; no recomputation formula from that equation is used here.
2. [Ling scaling laws, v4 Appendix C](https://arxiv.org/pdf/2507.17702v4#page=28): routed/shared expert widths and per-layer dense/MoE aggregation. Its Eq.14 prints a projection coefficient `2 + 2/(Hq/Hkv)`, which is half the standard FMA=2 Q/K/V/O projection budget `4 + 4/(Hq/Hkv)`. This discrepancy is visible in the original PDF, not an HTML extraction issue. Eq.16 includes the output head. We use the actual four projection shapes, not the printed projection coefficient. The paper's theoretical-compute limitation also applies here.
3. [MiniMax-01, §2.2 / Algorithm 1 / Table 1](https://arxiv.org/pdf/2501.08313#page=8): recurrent versus intra/inter-chunk Lightning work and hybrid layers. Table 1's small-model scaling setup is not substituted for the released 456B configuration. Its softmax formula uses full-square attention and includes a small non-matmul term that this contract excludes. [Released implementation](https://huggingface.co/MiniMaxAI/MiniMax-Text-01/blob/a7351bf2bee0e1253919d349f1ad304e6dac13e9/modeling_minimax_text_01.py#L210-L337) establishes actual projection widths, output gate and reference chunk operations.
4. [User gist, pinned revision](https://gist.github.com/SeunghyunSEO/ce9a96b83efd928edb1ddc5bbcd05f6a/e2ad89663b0c1315d2004b54b8a8a9be8b3dad2e): the simple function uses coefficient 12; the detailed function applies the causal half but includes logits. Whole-block parameter enumeration also includes norm/bias and cannot select MoE pathways. Neither estimator is used as an opaque wrapper. Forward-only counter results require their FLOP/MAC convention to be checked before comparison.
5. [Megatron-LM, exact requested commit, training.py](https://github.com/NVIDIA/Megatron-LM/blob/78b2236ef85a1c9857fbfcb02861bdbf4086ae88/megatron/training/training.py#L846-L1178): delegates to per-layer estimators, distinguishes real token and squared-length sums, counts hybrid patterns and MTP, and handles indexer backward separately. We inspected the delegated implementations as well. Its MoE helper omits router projection; its MLA helper includes small low-rank norm terms; its aggregate adds vocabulary heads. Our explicit contract counts the router and excludes norms/heads. The referenced GDN module path returned 404 at this commit, so no missing code was invented.

Additional implementation references:

- [Megatron SelfAttention estimate](https://github.com/NVIDIA/Megatron-LM/blob/78b2236ef85a1c9857fbfcb02861bdbf4086ae88/megatron/core/transformer/attention.py#L1861-L1881)
- [Megatron MLP estimate](https://github.com/NVIDIA/Megatron-LM/blob/78b2236ef85a1c9857fbfcb02861bdbf4086ae88/megatron/core/transformer/mlp.py#L175-L191)
- [Megatron MoE / latent adapter estimate](https://github.com/NVIDIA/Megatron-LM/blob/78b2236ef85a1c9857fbfcb02861bdbf4086ae88/megatron/core/transformer/moe/moe_layer.py#L255-L285)
- [Megatron MLA estimate](https://github.com/NVIDIA/Megatron-LM/blob/78b2236ef85a1c9857fbfcb02861bdbf4086ae88/megatron/core/transformer/multi_latent_attention.py#L688-L738)
- [Megatron detached indexer accounting](https://github.com/NVIDIA/Megatron-LM/blob/78b2236ef85a1c9857fbfcb02861bdbf4086ae88/megatron/core/transformer/experimental_attention_variant/dsa.py#L2210-L2273)
- [Kimi Linear, §6.3 and Appendix C](https://arxiv.org/abs/2510.26692v1), [released modules](https://huggingface.co/moonshotai/Kimi-Linear-48B-A3B-Instruct/blob/e1df551a447157d4658b573f9a695d57658590e9/modeling_kimi.py#L326-L605)

## Validation against reported compute

No fitted correction factor is used. Weight-release status does not control eligibility. PaLM 540B is plotted; its smaller variants remain validation cases.

| Model | Published training FLOPs | Requested-scope estimate | Difference | After diagnostic scope conversion |
|---|---:|---:|---:|---:|
| PaLM 8B | 4.29e22 | 3.6746e22 | −14.34% | +0.023% |
| PaLM 62B | 3.08e23 | 2.9322e23 | −4.80% | +0.112% |
| PaLM 540B | 2.56e24 | 2.5207e24 | −1.54% | −0.131% |

[PaLM Table 22](https://arxiv.org/pdf/2204.02311#page=66) reports model compute excluding rematerialization, with a broader head/full-square-attention convention. The separate diagnostic restores exactly those two terms; the remaining differences are at the rounding level of the published figures. The actual estimator still excludes the head and uses causal attention. Projection dimensions come from Table 1 and the multi-query/SwiGLU architecture description.

[Llama 3](https://arxiv.org/abs/2407.21783) reports 3.8e25 FLOPs. Our lower context-allocation scenario is 3.9177e25, +3.10%. The document-mask histogram and full six-stage token allocation are unavailable. The displayed 8K–128K extension interval is a pair of full-sequence scenarios, **not** a confidence interval or a proven bound on actual execution. This comparison is not declared an exact validation.

[GLaM Table 1](https://arxiv.org/abs/2112.06905) reports **180G forward FLOPs/token**, not total training FLOPs. Reconstructing the 64B/64E dimensions and gated-dense/ungated-expert layout gives 191.16G under our convention (+6.20%). The operation scope and expert capacity/drop details are insufficient to reconcile this exactly. The JSON marks it `not_exactly_reconciled`; it is not a passing MoE total-compute validation. MoE arithmetic is separately tested against explicit selected-expert and shared-expert projection shapes.

## Use

```python
from flops_estimate import Workload, attn_flops, moe_flops

work = Workload.uniform(tokens=1_000_000, sequence_length=4096)
attention = attn_flops(work, hidden_size=4096, num_heads=32,
                       num_kv_heads=8, head_dim=128)
experts = moe_flops(work, hidden_size=4096, expert_size=14336,
                   num_experts=8, top_k=2)
print(attention.total, experts.total)  # forward + backward
```

```sh
python3 flops_estimate.py \
  assets/data/model_flops_configs.json \
  --model-id minimax01 --output /tmp/minimax-flops.json
```

For a custom model, pass `{"model": {"name": "...", "layers": [...]}, "phases": [...]}` to the CLI or call `flops_estimate(model, phases=...)`. Each layer group has `repeat` and an explicit `modules` list. Interleaved patterns can be written as individual layers; MoE prefixes and MTP can use separate groups. The library returns every component's forward/backward budget, per-module totals and phase totals.

## Chart and missing inputs

The chart uses the announcement date on the horizontal axis. Each logarithmic vertical axis accepts values independently, including for timeline-only releases. A model can have a known parameter count, a known training budget in tokens, or both without a FLOPs estimate. The model selector keeps the same release when the axis changes.

- **Total parameters** includes inactive experts and separately reported embedding tables. [Qwen 4 Max](https://qwen.ai/blog?id=qwen4-max) has a 2.4T backbone plus 328B in N-gram tables, approximately 2.728T in all. [DeepSeek-V4.1 Flash](https://arxiv.org/pdf/2609.19969#page=7) has 552B backbone and 196B Engram parameters. [Hy4 Flash](https://huggingface.co/tencent/Hy4-flash) already includes Engram in its reported total. Looped layers count once. A greater-than sign marks a published lower bound.
- **Training tokens** counts processed pre-training tokens. The [GLM-4 family report](https://arxiv.org/abs/2406.12793) gives about 10T without establishing the flagship parameter count. [Inkling 1](https://thinkingmachines.ai/news/introducing-inkling/) reports 45T multimodal tokens. Corpus size, context capacity, data from a single healing stage and post-training tokens do not establish a full training budget. For post-training derivatives the original run stays under the base model.
- **Coverage audit** starts from the entire timeline. The FLOPs ledger supplies the reviewed run for each model it covers. For the remaining releases the builder joins timeline parameter counts with `axis_disclosures` in [model_flops_configs.json](../assets/data/model_flops_configs.json). The resulting `metricOnly` rows carry source links and scope without an operator estimate. Timeline-only entries remain outside the architecture statistics.

Eligibility depends on disclosed architecture and processed-token workload, **not released weights**. Unavailable inputs are recorded in the omission list. Paper-reported totals use hollow purple squares with their original scope. GPT-4 now uses a separate public-chart reconstruction, with a dashed cyan circle and an inferred-unit label. Its 280B active / 1.8T total size and 13T training tokens remain unverified leaks, shown as red rumor diamonds on their respective axes. The same leak's 55B is shared attention, not total active parameters.

### GPT-4 public-chart reconstruction (November 23rd 2026)

[Rui-Jie Zhu's reconstruction](https://ridgerzhu.com/gpt4-scaling-ladder/) identifies the raw value `142968.5562703175` in both the [loss chart source](https://api.observablehq.com/d/ee52c8c90aa8010a.js?v=3) and the [HumanEval chart source](https://api.observablehq.com/d/a915a3aee4c87ed8.js?v=3). Both arrays and their normalization were inspected directly. **Assuming PF-days**, multiplication by `1e15 * 86,400` yields approximately **1.235248326e25 FLOPs**. The notebooks do not label the unit or provide complete FLOPs accounting, so this is neither an explicit OpenAI compute disclosure nor an operator-ledger result. The earlier **2.15e25** rumor is retained separately in the detail panel. The raw chart value does not independently reveal model architecture, parameter counts or token workload; no parameter-count shortcut was added to the estimator.

### GPT-NeoX-20B recipe

The [report](https://arxiv.org/abs/2204.06745), [released training config](https://github.com/EleutherAI/gpt-neox/blob/v1.0/configs/20B.yml), and [parallel-block code](https://github.com/EleutherAI/gpt-neox/blob/v1.0/megatron/model/transformer.py) supply 44 layers, width 6,144, 64 attention heads of width 96, and an ungated GELU FFN of width 24,576. The fixed workload is `150,000 * 1,536 * 2,048 = 471.8592B` processed tokens; the paper body's 1,538 sequences conflicts with Appendix B / the config. Full causal attention and both branch matmuls are counted explicitly. Parallel execution changes communication and latency, not the sum of their arithmetic work. Embedding/LM head and post-training remain excluded.

Phi-4 is selectable with a residual-stream architecture and authored notes. Its approximately 10T / 4K calculation describes initial pre-training. The removed 48B-A3B model has no notes/timeline/compute entry; the generic KDA calculation and its scholarly reference remain available for Kimi K3.

## GPT-3 Appendix D comparison

[Appendix D, Table D.1](https://arxiv.org/pdf/2005.14165#page=46) reports 3.14e23 FLOPs and explicitly omits the attention operation. Table 2.1 and §2.1 specify 96 layers, width 12,288, 96 heads of width 128, FFN width 49,152, 300B tokens and 2,048 context. The model alternates 48 global and 48 locally banded sparse layers; the local width is not disclosed. We do not borrow GPT-Neo's 256-token window.

Independent Q/K/V/O + FFN matrix dimensions give 3.131031158784e23 FLOPs before attention. Including causal global attention and allowing local pair cost to range from the zero-cost limiting lower bound to full causal yields **3.15277443072e23–3.174517702656e23**, or **+0.407% to +1.099%** relative to the printed paper value. Neither endpoint is an asserted local mask. The graph plots the paper-reported value and shows this independent range in its detail panel. This is a scope comparison, not a claim of exact reproduction, and the estimator never uses a parameter-count shortcut.

## Recent architecture audit and uncertainty

- **MAI-Base-1** uses 78 blocks, 39 dense / 39 LatentMoE, 5 local / 1 global, hidden 6,656 and latent 3,072. Table 1 reports *fused* SwiGLU gate/up widths: dense 13,312 becomes intermediate width 6,656, expert 10,240 becomes 5,120. Workloads are 30T at 16K, 3.4T at 64K and 150B at 256K. [Architecture and Table 6](https://microsoft.ai/pdf/mai-thinking-1.pdf) support a total **7.4463e24** in the requested scope.
- **MAI-Base-2** discloses 102 blocks, hidden 8,704, latent 4,096, 7 routed + 1 full-width shared expert, and 50T tokens. Its report does not disclose training context or vision workload. The conditional decoder budget inherits head width 128, SWA window 512 and the fused SwiGLU convention from MAI-Base-1; 16K and 256K are sensitivity scenarios, not its actual schedule. The estimate excludes vision-specific computation and MTP. The model uses [encoder-free vision training](https://microsoft.ai/pdf/Frontier-Pre-training-at-Microsoft-AI.pdf#page=12). [Comparison table](https://microsoft.ai/pdf/Frontier-Pre-training-at-Microsoft-AI.pdf?v=2#page=2).
- **DeepSeek-V4 Pro** uses the [released config](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/blob/b5968e9190ef611bbf34a7229255be88a0e937c1/config.json) and [operator code](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/blob/b5968e9190ef611bbf34a7229255be88a0e937c1/inference/model.py#L279-L765). The compression list contains 61 backbone entries plus one pure-SWA MTP entry. Count shared KV, low-rank Q, grouped O, overlapping CSA compressors/indexers, HCA, SWA, mHC and MTP. Hash-selected expert IDs still use a learned router-score projection. MTP applies its hidden projection to all four residual streams. The [Megatron helper](https://github.com/NVIDIA/Megatron-LM/blob/78b2236ef85a1c9857fbfcb02861bdbf4086ae88/megatron/core/transformer/experimental_attention_variant/deepseek_v4_hybrid_attention.py#L553-L608) supplies the compressed-pair leading terms; we exclude its normalization terms and expose indexer backward as a convention. The report discloses 33T tokens and 4K → 16K → 64K → 1M, but not phase allocation or sample-length histograms. All-token 4K dense-CSA and 1M sparse-CSA scenarios therefore do not exactly reproduce the training run.
- **Kimi K3** uses [official projections and residual code](https://huggingface.co/moonshotai/Kimi-K3/blob/f831ab66814297da540d832a5235f8e904f29d06/modeling_kimi_linear.py#L335-L1045). The backbone contains 69 KDA and 24 gated MLA blocks, 92 LatentMoEs after one dense FFN, two full-width shared experts, and Attention Residuals with 12-layer groups. KDA has a rank-128 decay gate and a full-rank output gate. The text-decoder budget is **6.3879e11 FLOPs/token at 8K**, with a separate 64K scenario. Total processed training tokens are not disclosed, so the UI provides per-token results without inventing a total-compute point. Vision and the paper's one MTP layer (absent from the released config) are excluded explicitly. Chunk-64 KDA plus two matrix gradients is an algorithm estimate, not a fused-kernel profile.

The configs also cover the largest reviewed Megatron-LM, Turing-NLG, MT-NLG, Gopher, Chinchilla, PaLM, GLaM, Phi and Qwen variants when workload inputs are disclosed. LaMDA uses its §10 reported value because sequence length is missing. Phi-1 uses the selected 24k-step checkpoint, not its 7B unique corpus. Qwen3 uses rounded 30T + 5T initial stages and omits its imprecisely reported long-context stage. Qwen2 uses 4K–32K allocation scenarios. No model's inference maximum is silently used as the training sequence length.

## GPT-1, GPT-2 and Qwen 1 workload audit

- **GPT-1:** [§4.1, PDF p.5](https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf#page=5) gives 100 epochs, batch 64 and context 512. It does not give the BPE-token count per epoch or the total update count. The [BooksCorpus source, Table 2](https://arxiv.org/pdf/1506.06724#page=3) counts words in 11,038 books; GPT-1 describes over 7,000 unique books. Neither word counts nor the full dataset's book count establish GPT-1's processed BPE-token workload. With E processed BPE tokens per epoch, D = 100 × E. The 12-layer, width-768, FFN-3072 operator ledger gives **537,919,488 FLOPs/token** and **17,626,545,782,784 FLOPs/step** at 32,768 tokens per batch. The UI exposes these costs without a fabricated total point or token-axis schedule.
- **GPT-2 XL:** [§§2.1–3](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf#page=4) gives 40 GB WebText, a 5% holdout, batch 512, context 1,024, 48 layers and width 1,600. Total updates/epochs are not specified. Figure 4 plots performance against model size, not training steps. The official model uses ordinary GELU FFNs of width 6,400. The ledger gives **9,319,219,200 FLOPs/token** and **4,885,954,795,929,600 FLOPs/step**. With U updates, D = 524,288 × U. A corpus-size byte count, later reproduction training length or GPT-3's Appendix D cannot supply U for the original GPT-2 run.
- **Qwen 1 72B:** The [November 30th 2023 release announcement](https://github.com/QwenLM/Qwen#news) explicitly reports training on **3T tokens**. The model card says *over* 3T; the chart uses the rounded announcement workload. The [released configuration](https://huggingface.co/Qwen/Qwen-72B/blob/b8e18ac61df64d35308695769ff46b976b6a00f4/config.json) supplies 80 layers, width 8,192 and 64-head MHA. This is not Qwen 2's GQA. [QWenMLP](https://huggingface.co/Qwen/Qwen-72B/blob/b8e18ac61df64d35308695769ff46b976b6a00f4/modeling_qwen.py#L558-L575) divides `intermediate_size=49152` by two for each SwiGLU gate/up branch, giving width 24,576 and three matrices. [§2.4 of the family report](https://arxiv.org/pdf/2309.16609#page=7) describes 2K training for smaller models; the 72B model card describes 32K as extrapolation. With no verified 72B context allocation, **2K and 32K sensitivity scenarios** give **1.28043712512e24–1.64282499072e24 FLOPs** at nominal 3T. They are not actual training endpoints, confidence intervals or proven bounds. Qwen 1, 2 and 3 now share the Alibaba dotted progression line.

All figures use the existing forward-plus-backward matmul convention, exclude embedding/LM head and post-training, and include causal attention with coefficient 6. The reported model parameter counts are labels, not inputs to a parameter-count shortcut.

### Mistral Large 4: a separate hardware-derived range

GPT-oss uses a different hardware scenario, documented below; its MFU is assumed rather than reported.

The plotted Mistral Large 4 point is **not** produced by the operator ledger and is **not** a reported total FLOPs figure. `hardware_flops()` in [build_model_flops.py](../build_model_flops.py) calculates explicit hardware accounting scenarios from the [report](https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B/blob/af26e7869af601441d5cdf75a1272469ddc3d059/assets/technical_report.pdf) and [NVIDIA specifications](https://www.nvidia.com/en-us/data-center/gb200-nvl72/):

```text
Dense BF16 per GPU = 10 PFLOP/s per Superchip / 2 GPUs / 2 (sparse-to-dense)
                  = 2.5 PFLOP/s
Upper = 3840 x 45 x 86400 x 2.5e15 x .36 = 1.3436928e25 FLOPs
Lower = upper x .941 = 1.2644149248e25 FLOPs
```

The report gives MFU against BF16 peak even though it uses FP8 training. Multiplying by FP8 peak would use the wrong denominator. It separately reports goodput without explaining whether the stated MFU already includes it; the interval encodes these two accounting interpretations, not statistical uncertainty. Use the unrounded GPU-days product; 4.15M GPU-hours is rounded.

The source scope includes matmul and attention and excludes recomputation, but does not specify embedding/head treatment or exactly how surgery reruns enter the 45-day accounting. Do not silently treat this as the same scope as `flops_estimate()`. No per-module breakdown or inferred training-token total is fabricated. A unique token total would require the operation ledger and processed-token allocation across SWA, surgery/full context, DSA and 4K/40K stages. Vision-encoder training is separate. The point is labeled hardware-derived and excludes SFT/RL post-training.

### GPT-oss-120B: reported GPU-hours, assumed MFU

[Model card §2.4](https://arxiv.org/html/2508.10925v1#S2.SS4) reports 2.1M H100 GPU-hours. The plotted pre-training range assumes **H100 SXM and MFU 25–40%**; neither the SKU nor MFU is disclosed. [NVIDIA's specification](https://www.nvidia.com/en-us/data-center/h100/) lists 1,979 TFLOP/s BF16 with sparsity, giving a dense reference of 989.5 TFLOP/s after dividing by two. MoE expert sparsity does not justify using the hardware's structured-sparsity peak.

```text
C = GPU-hours * 3,600 * dense BF16 peak * assumed MFU
  = 2.1e6 * 3,600 * 989.5e12 * (0.25–0.40)
  = 1.870155e24–2.992248e24 FLOPs
```

MFU is treated as an average over the reported GPU-hours, with no extra goodput factor. The range expresses selected assumptions, not a confidence interval or a reported FLOPs total. BF16 is the reference denominator, not evidence of actual pre-training precision. The model card's MXFP4 statement concerns post-training.

This uses the GPU-hours in the pre-training section and excludes SFT/RL. The source does not give an operator ledger: embedding/head exclusions cannot be verified, and no per-module breakdown, token count or sequence length is inferred. Keep this hardware estimate separate from `flops_estimate()`.

## Pangu Ultra · 135B

[§2](https://arxiv.org/pdf/2504.07866#page=2) gives d = 12,288, L = 94, 96 query heads, 8 KV heads and SwiGLU width f = 28,672. Assuming head width 128 gives a KV width k = 1,024. For T tokens at length S the causal training matmul estimate is `6 L T d (2d + 2k + 3f + S)`. Grouping reduces the two KV projections. Every query head still contributes to QK and AV. This convention excludes embeddings, the vocabulary projection, elementwise norms and recomputation.

[Table 2 and §§3.1.3–3.2](https://arxiv.org/pdf/2504.07866#page=5) account for 12T at 4K and another 0.8T at 8K. The final 0.4T has no explicit mapping to the long-context stages. Assigning that same 0.4T to 8K, 32K or 128K yields 1.0713, 1.0781 or 1.1054 × 10²⁵ FLOPs. These scenarios use full sequences and the same 13.2T total. The middle case is in the inspector. The actual sequence-length distribution and the document masks are unknown.

## Huawei and Tencent decoder estimates

The same matrix-product budget applies throughout. For T tokens, one learned projection from A to B costs 6TAB FLOPs including both gradients. For a length S and local width W ≤ S, the leading causal pair count per token is W − W²/(2S). A learned bank of K key/value pairs adds K visible slots to every row. The extra QK and AV work is 6THK(dk + dv), including gradients to the bank. The bank has no per-token input projection.

| Model | Accounted work | Estimated forward + backward |
|---|---|---|
| [PanGu-Σ](https://arxiv.org/pdf/2303.10845#page=8) | 329B new tokens at 1K. Fixed RRE lookup and one two-matrix FFN per upper layer. Approximate the query layer as one ordinary attention block. Excludes PanGu-α training. | 2.525e22 FLOPs |
| [Hunyuan-Large](https://arxiv.org/pdf/2411.02265#page=6) | 32 adjacent pairs, 64 queries and outputs, 32 KV projections. Keep both attention products in both layers. One shared and one selected expert. Illustrative 4K and 8K lengths for the same 7T tokens. | 2.191e24 and 2.262e24 FLOPs |
| [Pangu Pro MoE](https://arxiv.org/pdf/2505.21411#page=6) | 9.6T at 4K, then 3T and 0.4T at 32K. The 64-way router executes once per layer. Count eight routed experts at width 1,344 and the [shared width of 5,376](https://huggingface.co/IntervitensInc/pangu-pro-moe-model/blob/main/config.json). Group selection and output scaling are outside the matmul budget. | 1.387e24 FLOPs |
| [openPangu Ultra MoE 718B V1.1](https://huggingface.co/openpangu/openPangu-Ultra-MoE-718B-V1.1/blob/main/config.json) | 61 unabsorbed MLA layers, 3 dense FFNs and 58 MoEs with 8 routed + 1 shared. Excludes MTP. The token budget is unknown. | 258.76 and 473.68 GFLOPs/token for 4K and 32K examples |
| [openPangu R-72B](https://huggingface.co/openpangu/openPangu-R-72B-2512/blob/main/config.json) | 64 query heads, 4 KV heads, Q/K width 192, value width 128, 128 sink pairs. Assume a single 24T pass at 4K or 32K. Excludes MTP. | 2.299e24 and 4.413e24 FLOPs |
| [openPangu 2.0 Pro](https://huggingface.co/openpangu/openPangu-2.0-Pro/resolve/main/openPangu-2.0%20Tech%20Report.pdf#page=8) | Full MLA in 18 global layers and SWA-512 in 32 local layers. Every layer uses 128 sink pairs and two four-stream mHC operations. | 3.895e24 FLOPs |

[Pangu Ultra MoE training](https://arxiv.org/pdf/2505.04519#page=2) reached 1.46M tokens/s on 6K Ascend NPUs at 30.0% MFU. No total token budget or full-run duration is given. [Pangu Pro MoE Table 2](https://arxiv.org/pdf/2505.21411#page=9) gives a relative MFU improvement of 35%. Pipeline scheduling uses 48 decoder layers plus two no-ops. Only the 48 decoder layers contribute matmuls.

For Hunyuan-Large the second layer in a pair saves 6T × 6,400 × 8 × (80 + 80) FLOPs with shared K/V. Gradients from both reads meet at the shared projections. The paper's separate scaling fit gives 3.492e24 FLOPs using 52B active parameters and 7T tokens. The plotted points use the explicit operators. The two approximately 10B long-context stages are not added to the 7T budget.

For openPangu 2.0 Pro the main stages are 25T at 4K, 8T at 8K, 800B at 32K, 400B at 128K and 200B at 512K. Global attention is still dense during these stages. Exclusions include ModAttn convolutions, MTP, the 8B replay warm-up and 100B sparse replay. Full-length examples are assumed throughout. Packed document boundaries could reduce attention work.

[PanGu-π Table 1](https://arxiv.org/pdf/2312.17276#page=9) specifies the 7B depth, width and head count. The FFN width and training sequence length remain unverified, so the plot omits the model.
