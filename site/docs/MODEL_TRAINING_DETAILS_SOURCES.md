# Training-detail source audit

## November 18th, 2026: concise chronology completion

This pass adds missing contribution notes and a small set of architecture/training facts. Existing authored sentences, titles and emphasis are retained. `notes` additions are editorial one-line summaries of the cited work, not new priority claims. No undisclosed optimizer settings or corpus sizes are inferred. Public-data sources in the Llama note do not imply release of the complete processed training corpus.

| Additions | Primary evidence |
| --- | --- |
| GPT-2 XL depth/width; Megatron training horizon and contribution | [GPT-2, §2.3 / Table 2](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf); [Megatron, §§4.2, 5–6](https://arxiv.org/abs/1909.08053). Megatron's processed-token total is calculated as 300,000 x 512 x 1,024. |
| LaMDA contribution, non-embedding parameter scope, attention/FFN dimensions | [LaMDA, §§3, 7, 9, 11 / Appendix D](https://arxiv.org/abs/2201.08239). Human annotations and tool grounding refer to dialogue fine-tuning; this is not a claim of RLHF pre-training. |
| MT-NLG dimensions, BF16 and contribution | [MT-NLG, §§2.3, 3.2, 4, 9](https://arxiv.org/abs/2201.11990). The 560-node Selene cluster is not reported here as a fixed training-job allocation. |
| Gopher / Chinchilla contribution notes and Chinchilla architecture | [Gopher, §§3–4, 8](https://arxiv.org/abs/2112.11446); [Chinchilla, §§4.1–5 / Table 4](https://arxiv.org/abs/2203.15556). Chinchilla inherits Gopher's normalization, relative positions and context length; explicitly listed changes concern size, data mix, tokenizer, AdamW and precision. |
| PaLM contribution note | [PaLM, §§2, 4, 6, 14](https://arxiv.org/abs/2204.02311). |
| Llama 1/2 contribution notes; Llama 1 dimensions and normalization | [Llama 1, §§2–3, 8 / Table 2](https://arxiv.org/abs/2302.13971); [Llama 2, §§2.2, 5.2, 7](https://arxiv.org/abs/2307.09288). |
| Mistral 7B / Mixtral contribution, context and FFN dimensions | [Mistral 7B, §§2–3, 6 / Table 1](https://arxiv.org/abs/2310.06825); [Mixtral, §§2–3, 6 / Table 1 / Fig. 1](https://arxiv.org/abs/2401.04088). Mixtral remains full-context attention, with routed MoE at every layer and no shared expert. |
| Llama 3 405B architecture and final annealing | [Llama 3, §§3.2, 3.4.3 / Table 3](https://arxiv.org/abs/2407.21783). Existing initial LR/batch bullets remain intact. |
| DeepSeek-V3 contribution and load balancing | [DeepSeek-V3, §§2.1.2, 4.5, 6](https://arxiv.org/abs/2412.19437). Selection bias does not alter combination weights; the complementary sequence-level loss is retained. |
| Kimi k1.5 contribution and pre-training stages | [Kimi k1.5, §§2.3–2.5, 3 / Appendix B.3–B.4](https://arxiv.org/abs/2501.12599). No DeepSeek internals or RL token counts are assigned to its undisclosed pre-training architecture. |
| Kimi K2 contribution | [Kimi K2, §§2, 4–6 / Appendix D](https://arxiv.org/abs/2507.20534). The two existing K2 chronology entries remain; the broken newline before `infra` is repaired. |
| Muse Spark's previously empty architecture list | [Pinned released implementation, normalization, routing, attention and decoder](https://github.com/huggingface/transformers/blob/683b721971417b3b2c64fba9001f525607547e5a/src/transformers/models/muse_spark/modeling_muse_spark.py#L96-L446). Implementation-derived summary; no paper-only training disclosures or unverified configuration dimensions added. |
| DeepSeek-V4 / Inkling contribution notes | [DeepSeek-V4, §§2, 6](https://arxiv.org/abs/2606.19348); [Inkling, Architecture / Training / evaluation discussion](https://thinkingmachines.ai/news/introducing-inkling/). |

Llama 1 Table 2, Llama 3 Table 3, Mistral 7B Table 1 and Mixtral Table 1 / Fig. 1 were checked on rendered PDF pages. `closed source` / `milestone` labels were moved under `notes`; DeepSeek-V1's existing `attn` / `mlp` items were lifted to the common architecture level. These are structural edits, without changes to their wording. Atlas notes are synchronized from the chronology; reviewed diagram profiles, model dates and compute configurations remain independent.

Updated November 17th, 2026. The chronology uses `notes`, `compute`, `arch` (with `attn` and `mlp`), `optim`, and `infra`. Existing authored bullet text and titles are preserved; the additions below are scoped to the cited model size and training phase. Numbers absent from the inspected report are not inferred.

Optimizer hyperparameters remain children of the optimizer; initialization, optimizer, LR scheduler and batch size appear in that order. Dropout belongs under architecture. GPU/TPU type and count, training duration, utilization, throughput and numerical precision belong to `infra`. Keep distributed training configurations, framework details and kernel optimizations out of the notes.

| Entry | Primary-source sections used for additions |
| --- | --- |
| Google Attention Is All You Need: Transformer (Jun 12th 2017) | [§5.3](https://arxiv.org/pdf/1706.03762#page=7); [§5.4](https://arxiv.org/pdf/1706.03762#page=8); [§5.2](https://arxiv.org/pdf/1706.03762#page=7); [§3.5](https://arxiv.org/pdf/1706.03762#page=6) |
| OpenAI GPT-2 (Feb 14th 2019) | [§§2.3–3](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf#page=4); [§3](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf#page=4) |
| NVIDIA Megatron-LM (MGLM) (Aug 13th 2019) | [§4](https://arxiv.org/pdf/1909.08053#page=5); [§4](https://arxiv.org/pdf/1909.08053#page=6); [§4 / Table 1](https://arxiv.org/pdf/1909.08053#page=5) |
| OpenAI GPT-3 (May 28th 2020) | [Table 2.1 / Appendix B](https://arxiv.org/pdf/2005.14165#page=7); [Appendix B](https://arxiv.org/pdf/2005.14165#page=43); [Table 2.1 / Appendix B](https://arxiv.org/pdf/2005.14165#page=43) |
| Google LaMDA (May 18th 2021) | [§3 / Table 27](https://arxiv.org/pdf/2201.08239#page=47); [§3](https://arxiv.org/pdf/2201.08239#page=4) |
| NVIDIA-Microsoft Megatron-Turing NLG 530B (MT-NLG) (Oct 11th 2021) | [§3.2](https://arxiv.org/pdf/2201.11990#page=10) |
| Google Gopher (Dec 8th 2021) | [§3.2 / Appendix G.1](https://arxiv.org/pdf/2112.11446#page=6); [§3.2](https://arxiv.org/pdf/2112.11446#page=6); [§§3.2–3.3](https://arxiv.org/pdf/2112.11446#page=6); [§3.1 / Table 1](https://arxiv.org/pdf/2112.11446#page=5); [Table 1](https://arxiv.org/pdf/2112.11446#page=5) |
| Google Generalist Language Model (GLaM) (Dec 13th 2021) | [§5.2](https://arxiv.org/pdf/2112.06905#page=4) |
| Google Chinchilla Scaling Law (Mar 29th 2022) | [§4.1 / Appendix G](https://arxiv.org/pdf/2203.15556); [Table 4](https://arxiv.org/pdf/2203.15556); [§4.1](https://arxiv.org/pdf/2203.15556) |
| Google PaLM (Apr 5th 2022) | [§5](https://arxiv.org/pdf/2204.02311#page=10); [§1](https://arxiv.org/pdf/2204.02311#page=3); [§§4.1–4.2](https://arxiv.org/pdf/2204.02311#page=7) |
| Meta LLaMa (Feb 27th 2023) | [§2.3](https://arxiv.org/pdf/2302.13971#page=3); [Table 2 / §2.3](https://arxiv.org/pdf/2302.13971#page=3); [§2.4](https://arxiv.org/pdf/2302.13971#page=4) |
| Meta LLaMa 2 (Jul 18th 2023) | [§2.2](https://arxiv.org/pdf/2307.09288#page=5); [Table 1 / §2.2](https://arxiv.org/pdf/2307.09288#page=6); [§2.2](https://arxiv.org/pdf/2307.09288#page=6) |
| OpenAI Scaling Law for LM (Jan 23rd 2020) | [§2.2](https://arxiv.org/pdf/2001.08361); [§2.2 / Appendix D.6](https://arxiv.org/pdf/2001.08361) |
| GShard (Jun 30th 2020) | [§2.4](https://arxiv.org/pdf/2101.03961#page=10); [Abstract / §1](https://arxiv.org/pdf/2006.16668#page=1); [Appendix A.2](https://arxiv.org/pdf/2006.16668#page=31) |
| Mistral Mistral 1 7B (Sep 27th 2023) | [Table 1](https://arxiv.org/pdf/2310.06825#page=2); [§2](https://arxiv.org/pdf/2310.06825) |
| DeepSeek DeepSeek-V1 (Nov 29th 2023) | [§2.3](https://arxiv.org/pdf/2401.02954#page=5); [§2.4](https://arxiv.org/pdf/2401.02954#page=6) |
| Google Gemini 1 (Dec 6th 2023) | [§2](https://arxiv.org/pdf/2312.11805); [§3](https://arxiv.org/pdf/2312.11805) |
| Mistral Mixtral (Dec 11th 2023) | [Table 1](https://arxiv.org/pdf/2401.04088#page=2); [§2 / Table 1](https://arxiv.org/pdf/2401.04088#page=2); [§2](https://arxiv.org/pdf/2401.04088) |
| Google Gemini 1.5 (Feb 15th 2024) | [§3.2](https://arxiv.org/pdf/2403.05530#page=6); [§4](https://arxiv.org/pdf/2403.05530#page=7) |
| DeepSeek DeepSeek-v2 (May 7th 2024) | [§3.1.2](https://arxiv.org/pdf/2405.04434#page=12); [§3.1.3](https://arxiv.org/pdf/2405.04434#page=12) |
| Meta Llama 3 (Apr 18th 2024) | [§3.4](https://arxiv.org/pdf/2407.21783#page=14); [§3.4.1](https://arxiv.org/pdf/2407.21783#page=14); [§3.3](https://arxiv.org/pdf/2407.21783#page=9); [Abstract](https://arxiv.org/pdf/2407.21783#page=1) |
| DeepSeek DeepSeek-V3 (Dec 27th 2024) | [§4.2](https://arxiv.org/pdf/2412.19437#page=23); [§4.2](https://arxiv.org/pdf/2412.19437#page=22); [§3.3](https://arxiv.org/pdf/2412.19437#page=16); [§4.3](https://arxiv.org/pdf/2412.19437#page=23) |
| MoonShot Kimi-K2 (Jul 11th 2025) | [Algorithm 1](https://arxiv.org/pdf/2507.20534#page=4); [§2.5](https://arxiv.org/pdf/2507.20534#page=9) |
| OpenAI GPT-OSS (Aug 5th 2025) | [§2.2](https://arxiv.org/pdf/2508.10925); [§2.4](https://arxiv.org/html/2508.10925v1#S2.SS4): 2.1M H100 GPU-hours for 120B, almost 10x fewer for 20B. GPU count, days, H100 variant, MFU and pre-training precision undisclosed. The compute plot assumes SXM and MFU 25–40%; see FLOPS_ESTIMATE.md. |
| DeepSeek DeepSeek-V4 Pro (Apr 24th 2026) | [§2.4 / §4.2.2](https://arxiv.org/pdf/2606.19348#page=14); [§2.4 / §4.2.2](https://arxiv.org/pdf/2606.19348#page=25); [§4.2.2](https://arxiv.org/pdf/2606.19348#page=25); [§4.2.2](https://arxiv.org/pdf/2606.19348#page=26); [§4.2.3](https://arxiv.org/pdf/2606.19348#page=26) |
| MoonShot Kimi-K3 (Jul 16th 2026) | [Table 1](https://arxiv.org/pdf/2607.24653); [§2.1 / Table 1](https://arxiv.org/pdf/2607.24653); [§2.3 / Table 1](https://arxiv.org/pdf/2607.24653); [§2.5 / §3.3](https://arxiv.org/pdf/2607.24653); [§3.3](https://arxiv.org/pdf/2607.24653); [§§3.3–3.4](https://arxiv.org/pdf/2607.24653); [§5.2](https://arxiv.org/pdf/2607.24653) |
| Microsoft MAI-Base-1 (MAI-Thinking-1) (Aug 12th 2026) | [§2.6](https://microsoft.ai/pdf/mai-thinking-1.pdf#page=21); [§2.6.2](https://microsoft.ai/pdf/mai-thinking-1.pdf#page=22); [Table 6](https://microsoft.ai/pdf/mai-thinking-1.pdf#page=21); [§2.6.1 / Table 6](https://microsoft.ai/pdf/mai-thinking-1.pdf#page=21); [§2.6.3](https://microsoft.ai/pdf/mai-thinking-1.pdf#page=22) |
| Microsoft MAI-Base-2 (Oct 15th 2026) | [architecture comparison, pp.2–3](https://microsoft.ai/pdf/Frontier-Pre-training-at-Microsoft-AI.pdf?v=2#page=2); [architecture comparison](https://microsoft.ai/pdf/Frontier-Pre-training-at-Microsoft-AI.pdf?v=2#page=3); [hyperparameter scaling](https://microsoft.ai/pdf/Frontier-Pre-training-at-Microsoft-AI.pdf?v=2#page=5); [activation gradient clipping](https://microsoft.ai/pdf/Frontier-Pre-training-at-Microsoft-AI.pdf?v=2#page=10); [training system](https://microsoft.ai/pdf/Frontier-Pre-training-at-Microsoft-AI.pdf?v=2#page=10) |
| OpenAI GPT-4 (Mar 15th 2023) | [§2](https://arxiv.org/pdf/2303.08774) |
| xAI Grok-1 (Nov 3rd 2023) | [official run configuration](https://github.com/xai-org/grok-1/blob/7050ed204b8206bb8645c7b7bbef7252f79561b0/run.py#L22-L45) |
| Meta LLaMa 4 (Apr 5th 2025) | [pre-training](https://ai.meta.com/blog/llama-4-multimodal-intelligence/) |
| Meta Muse Spark Open (Apr 8th 2026) | [open-weight announcement](https://research.meta.ai/blog/muse-spark-open) |
| Thinky Inkling 1 (Jul 15th 2026) | [Training](https://thinkingmachines.ai/news/introducing-inkling/); [Architecture](https://thinkingmachines.ai/news/introducing-inkling/) |

## Scope and preserved discrepancies

- Gopher: the authored Adafactor item is retained with a fine-tuning scope clarification; pre-training Adam is listed separately.
- Transformer: the authored positional-embedding item is retained with a child distinguishing the paper’s fixed sinusoidal setup from its learned-embedding experiment.
- Llama 3: the authored static 16M-token batch item is retained with its earlier 4M → 8M → 16M ramp below it.
- DeepSeek-V3 uses [E4M3 tile/block scaling](https://arxiv.org/pdf/2412.19437#page=18). The [schedule](https://arxiv.org/pdf/2412.19437#page=22) ends the cosine segment at 2.2e-5 and uses 7.3e-6 for the last 167B tokens.
- GPT-4: all leaked claims and links stay behind the existing red rumor notice; the official report’s nondisclosure is added separately.
- Grok-1: embedding/output multipliers come from the pinned inference release and do not establish muP or an unpublished training recipe.
- GShard and Switch share one chronology entry. Their supplemental optimizer/architecture/infra groups are explicitly scoped and filtered for the corresponding atlas node.
- Both authored Kimi K2 entries remain in the chronology. The atlas combines their categories and retains their bullet occurrences.
- Closed-model announcements and post-training milestones retain the authored notes. This update does not invent missing pre-training recipes or expand the chronology into RL recipes.
- GPT-OSS and Inkling 1 now have diagrams based on the pinned implementation linked in `diagramReviews`. Grok-2 remains explicitly unmapped. MAI-Base-2 has a full residual-stream body; normalization inherited from MAI-Base-1 is marked †.

## Keeping the atlas synchronized

`chronologySources` links each model to stable URLs in the chronology titles. Register new model nodes explicitly; the script fails on unmapped entries. Reviewed profiles, dates, reference data and curated architecture highlights are not regenerated.

Validation for this update: every original non-structural bullet occurrence and every entry title was checked against the pre-edit snapshot; text outside the chronology was unchanged. Nested Markdown rendering and the atlas regression suite were also checked.


## Token-axis schedules and disclosure indicators

- The atlas now draws attention and FFN/MoE placement per layer, active/total parameter counts, and top-k routed/shared expert selection. These are independently reviewed metadata rather than guesses from model names.
- LR and global batch-size plots share cumulative processed tokens on x. Native step-domain schedules are converted piecewise with each known batch, including gradient accumulation through the reported global batch. Static batch is horizontal. Dashed ramps are endpoint interpolations, not recovered per-step logs.
- The final November 18 update restores linear token axes starting at zero and expanded early-training views. `2,000 × 1,000 × 4,096 = 8.192B` is the fixed-batch calculation. Llama 3's PDF p.14 prints the initial batch transition at 252M tokens; 8,000 steps therefore maps to approximately 63.748B tokens using the printed 4M/8M batches. These rounded counts do not establish an exact training log.
- Llama 3's later approximately 800B-token long-context interval is shaded, rather than extending the initial LR recipe into an unreported phase. The final 40M-token linear anneal-to-zero is described; its unspecified starting LR is not fabricated.
- Gopher's 3M → 6M batch switch halfway through training is established by Chinchilla Table 4; the plotted midpoint interprets 'halfway' as half of the processed-token budget (also for Chinchilla). Its 1,500-step warmup starts at 1e-7 and uses the initial 3M batch, approximately 4.5B tokens.
- MAI-Base-1 includes 30T pre-training, 3.4T mid-training 1 and 150B mid-training 2. The static 134M-token batch spans all phases. The last two phases use their separately reported schedules.
- DeepSeek-V2/V3 warmup token bounds use the reported initial/final batch endpoints. The reports do not give the exact ramp function or warmup batch history, so those intervals are not reconstructed with the final batch.
- Six equal disclosure categories each contribute 1/6: architecture, pre-training workload, optimization, infra, public pre-training codebase and released model weights. MAI-Base-1 scores 4/6; DeepSeek-V3 scores 5/6 because its weights are released. Inference code, fine-tuning-only recipes, isolated kernels and leaked claims do not satisfy the training-code criterion. Unlit means not verified in the mapped public sources, not proof of absence. Sources and review notes are stored per category in `model.openness`.
- `notes` is rendered separately from Building blocks. Section-source bullets were removed from visible notes and retained in Sources. English dates use ordinals, including the 11th/12th/13th exceptions.
- Lab columns are alphabetized within United States → China → Europe. Microsoft and NVIDIA are separate; MT-NLG is a joint node halfway between their rails. Llama 3 uses the April 18th 2024 family announcement; its later 405B release is separately linked.


## OPT-175B addition

Reviewed November 18th, 2026. The authored note is preserved. The Meta timeline node uses May 2nd, 2022 and has a sourced GPT-3 design-influence edge. The architecture shows 96 sequential pre-LayerNorm blocks, global MHA, learned absolute positions, tied embeddings, and a 12,288 → 49,152 → 12,288 ReLU FFN. This reconstruction uses report text and official implementation, not an internal-block figure.

- [OPT report](https://arxiv.org/abs/2205.01068), Table 1 and §§2.2–2.5: dimensions, optimization, initial LR recipe, static batch, precision and hardware.
- [Official training completion record](https://github.com/facebookresearch/metaseq/blob/main/projects/OPT/chronicles/final_update.md): 300B processed tokens versus a 180B-token corpus. The 33-day figure is an idealized uninterrupted run on 1,024 A100s, so it is not presented as observed elapsed time.
- [Official metaseq repository](https://github.com/facebookresearch/metaseq): inspected `metaseq/modules/transformer_decoder_layer.py` for normalization/residual paths, `metaseq/models/transformer_decoder.py` for embedding/head handling, and `metaseq/launcher/opt_baselines.py` plus `opt_job_constants.py` for ReLU, tied weights, learned positions, FFN width, and epsilon. The released baseline launcher is not an exact replay of the 175B run; its LR and warmup defaults are not substituted for the report’s 175B recipe.
- The dashed LR plot is visibly labeled **planned recipe** in both the linear full view and early-training detail. Actual manual reductions/restarts are acknowledged; the plotted line is not claimed to reproduce the empirical curve. Token conversion uses the rounded 2M global batch (2,000 steps ≈ 4B tokens).
- All six disclosure categories are supported, including a public pre-training implementation and the official OPT-175B weight-access process. The indicator measures disclosure rather than licensing or exact reproducibility.
- Model history viewport increased by 1.5× at both responsive sizes: 420 → 630px and 310 → 465px.

## GPT-Neo / GPT-J training evidence (November 18th 2026)

- [GPT-Neo 2.7B model card](https://huggingface.co/EleutherAI/gpt-neo-2.7B) reports 420B tokens and 400k steps. The [official example notebook](https://github.com/EleutherAI/gpt-neo/blob/master/GPTNeo_example_notebook.ipynb) retains the downloaded checkpoint settings in its output: Adam β=(0.9, 0.95), ε=1e-8, weight decay 0, LR 1.6e-4, warmup 3000, decay endpoint 300000, clipping 1, dropout 0. Its source overwrites batch and stop step for a later fine-tuning example: batch 16 and 401000 steps are **not** the pre-training recipe. A static 512-sequence batch is inferred from the rounded workload/steps, not established as a recovered batch history. Dashed batch/LR plots and visible captions retain that limitation; 400000 × 512 × 2048 = 419.4304B and warmup is conditionally 3.145728B tokens.
- [GPT-Neo optimizer implementation](https://github.com/EleutherAI/gpt-neo/blob/master/optimizers.py) applies cosine decay from step zero to 300k with a 0.1 floor, multiplied by min(step/3000, 1). This differs from starting cosine after warmup. The renderer evaluates the multiplied curve and samples the warmup boundary explicitly. Embedding and MLP initialization come from the original `models/gpt2/gpt2.py` and `models/layers.py`; HF's generic initializer setting is not substituted for the original training initialization.
- [GPT-J 6B training config](https://github.com/kingoflolz/mesh-transformer-jax/blob/master/configs/6B_roto_256.json) plus [train.py](https://github.com/kingoflolz/mesh-transformer-jax/blob/master/train.py) give global batch 16 accumulation × 1 per replica × 256 / 8 = 512 sequences, each 2048 tokens. [util.py](https://github.com/kingoflolz/mesh-transformer-jax/blob/master/mesh_transformer/util.py) supplies 3000 linear warmup steps followed by 300000 cosine steps, ending at step 303000: 1.2e-4 → 1.2e-5. The plot is labeled the released recipe, not an empirical trace. The config's 350k stop differs from the model card's 383500-step final checkpoint; the public scheduler is extended to that checkpoint horizon with the discrepancy visible.
- [GPT-J optimizer builder](https://github.com/kingoflolz/mesh-transformer-jax/blob/master/mesh_transformer/build_model.py) uses `scale_by_adam()` defaults plus additive weight decay and global-norm clipping at 1. The [requirements](https://github.com/kingoflolz/mesh-transformer-jax/blob/master/requirements.txt) pin Optax 0.0.9, whose [implementation](https://github.com/google-deepmind/optax/blob/v0.0.9/optax/_src/transform.py#L246-L251) defaults to β=(0.9, 0.999), ε=1e-8. GPT-3's β2=0.95 is not copied into GPT-J. Weight decay 0.1 comes from the 6B config.
- The [GPT-J author post](https://arankomatsuzaki.wordpress.com/2021/06/04/gpt-j/) reports TPU-v3-256, roughly five weeks and 151k tokens/s for GPT-J, and compares GPT-Neo 2.7B at 148k tokens/s on the same hardware. No unverified training precision or parallelism settings were added to infra notes.
- Both entries disclose all six categories, including public pre-training codebases and weights. Their 100% indicators measure the requested disclosure categories; inferred batch history and configuration/run discrepancies remain explicit.


## GPT-1 training evidence (November 18th 2026)

[The original report §4.1, PDF p.5](https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf#page=5) specifies BooksCorpus for 100 epochs, 64 sequences of 512 tokens per batch, Adam with decoupled weight decay 0.01 excluding biases and gains, normal initialization with standard deviation 0.02, peak LR 2.5e-4, 2,000 warmup updates and cosine annealing to zero. Residual, embedding and attention dropout are 0.1. The batch is 32,768 tokens, so the reported warmup is 65.536M tokens. The report does not establish the exact total processed-token horizon; no complete LR/batch curve is synthesized from the epoch count.

Pre-training Adam betas/epsilon, hardware count, precision and duration are left unverified. Defaults in the released fine-tuning script are not substituted for missing pre-training settings. The [repository README](https://github.com/openai/finetune-transformer-lm/blob/a69b5c43b0452462890bca8ff92fb75dee9290cf/README.md) scopes the release to model weights and ROCStories fine-tuning, so it does not satisfy the atlas's public pre-training-code criterion. Three disclosure categories are supported: architecture, pre-training workload and optimization.


## November 18th 2026: GPT-3 batch ramp and token axes

[GPT-3 v4 Table 2.1, PDF p.8](https://arxiv.org/pdf/2005.14165v4#page=8) fixes the 175B full global batch at 3.2M tokens and peak LR at 6e-5, with 300B tokens processed. [Appendix B, PDF p.43](https://arxiv.org/pdf/2005.14165v4#page=43) explicitly specifies a **linear batch ramp from 32K**, a model-dependent **4–12B-token** duration, **375M-token LR warmup**, cosine decay to 10% peak at 260B, then a constant LR floor. The original snapshot incorrectly left the entire batch ramp blank because the exact per-model endpoint was not assigned. The graph now includes the ramp with a shaded envelope between the 4B and 12B endpoint cases. This is uncertainty in the reported schedule, not a measured confidence interval or an exact OpenAI run log.

[NVIDIA's GPT-3 175B reproduction example](https://github.com/NVIDIA/Megatron-LM/blob/main/examples/gpt3/train_gpt3_175b_distributed.sh) independently uses a 12B-token batch ramp. It is not OpenAI's original training code, so it is not used to erase the original report's per-model endpoint ambiguity or award GPT-3 a public-code point.

Every LR/batch chart uses a linear cumulative-token x-axis starting at zero. The requested logarithmic axis was reverted. Full-run panels preserve the exact horizon; early-training panels are expanded by default and span twice the known warmup endpoint (or initial constant-LR interval for GLaM/PaLM). The native scheduler equation is evaluated at the original steps/tokens before clipping to the visible window. Static batches remain horizontal. Unknown intervals are gray, including DeepSeek-V2/V3’s uncertain warmup timing and the unmapped tail from PaLM’s rounded step/token totals. Neither is extrapolated as a known curve. GPT-3’s shaded batch envelope is preserved, and both its upper and lower edge contribute to the visible y-axis range.

## November 18th 2026: released weights as the sixth openness category

All entries now include a separately sourced `weights` item and a weight-review date. The score counts the six categories independently: **GPT-3 = 4/6 (66.7%)**, **DeepSeek-V3 = 5/6 (83.3%)**, **GPT-Neo / GPT-J = 6/6 (100%)**. Code availability never implies checkpoint availability, and inference-only repositories do not satisfy pre-training-code disclosure.

A released checkpoint includes an official license-gated research release, with restrictions stated in the note. API access, plans to release, private partner licensing, leaks and a smaller model's checkpoint do not count. A false item means no public release verified for the specific model represented, unless explicitly labeled not released; it is not a blanket claim about every model in the family.

- [GPT-1](https://github.com/openai/finetune-transformer-lm/tree/master/model), [GPT-2](https://github.com/openai/gpt-2), [GPT-Neo](https://huggingface.co/EleutherAI/gpt-neo-2.7B) and [GPT-J](https://huggingface.co/EleutherAI/gpt-j-6b) have released weights. GPT-1's fine-tuning code still does not count as a full public pre-training pipeline. [GPT-3's official repository](https://github.com/openai/gpt-3) provides paper/data material, not the 175B checkpoint.
- [Switch-C](https://github.com/google-research/t5x/blob/2045b332cf19887885a74ef1bd6b2adb2a7ca634/docs/models.md) has an official converted checkpoint. The original GShard 600B checkpoint remains unverified. The original 8.3B Megatron checkpoint also remains unverified; smaller Megatron checkpoints do not satisfy that entry.
- [OPT-175B](https://github.com/facebookresearch/metaseq/blob/main/projects/OPT/README.md) uses an official access request. [LLaMA 1](https://ai.meta.com/blog/large-language-model-llama-meta-ai/) had an approved-researcher release; this is recorded as restricted rather than unrestricted access. Llama 4's entry describes Behemoth, so Scout/Maverick weights do not award it a point.
- Official model cards support weights for Llama 2/3, Mistral 7B, Mixtral, Mistral Large 2/3/4, DeepSeek V1/V2/V3/R1/V4/V4.1, Kimi K2/K3 and GPT-OSS; the specific model-card URLs are stored beside each indicator.
- Later releases are included: [Grok-2](https://huggingface.co/xai-org/grok-2), [Muse Spark Open](https://research.meta.ai/blog/muse-spark-open), [Inkling](https://thinkingmachines.ai/news/introducing-inkling/), [Inkling 2 Small](https://thinkingmachines.ai/news/inkling-2-small/) and [Beam](https://reflection.ai/blog/beam-is-available). A launch announcement promising future weights alone is insufficient.
- [MAI-Base-2's partner licensing plan](https://microsoft.ai/news/frontier-pre-training-at-microsoft-ai/) does not establish public weights. MAI-Base-1 and MAI-Base-2 retain an unlit weight indicator.

GShard Appendix A.2 supplies Adafactor and dropout 0.1. Main GShard experiments use FP32, and the report's unstable 1T BF16 trial is distinguished from the 600B model. Switch's FP32 router/BF16 activations and smaller initialization come from §2.4. Base/Large fine-tuning dropout 0.1/0.4 is explicitly scoped; its batch and optimizer recipe are not copied into Switch-C without verification.

The released Switch-C configuration inherits [tokens_choose_base.gin](https://github.com/google/flaxformer/blob/399ea3a85e9807ada653fd0de1a9de627eb0acde/flaxformer/t5x/configs/moe/models/tokens_choose_base.gin), which sets Adafactor decay exponent 0.8, step offset 0 and initialization scale 0.1. `switch_base.gin` changes the expert activation to ReLU and router z-loss to 0, while `switch_c.gin` overrides dimensions, all-MoE frequency and the untied head. No intervening model configuration overrides the architecture default of dropout 0. Original-run LR and batch remain unverified.


## Linear-axis rendering audit

All 64 current atlas entries were checked after the axis reversion. The 19 models with numeric schedules produce 70 SVG plots including early-training detail. Every plot was rasterized and visually inspected in five contact sheets. The review covered zero/start/end labels, readable tick spacing, static batches, batch jumps, warmup endpoints, cosine and inverse-square-root curves, uncertain batch ramps, missing schedules, and clipped/unknown phases. Numeric geometry checks cover every curve and band in every rendered plot, including the zoomed GPT-3 uncertainty band. Charts stack before their container becomes too narrow; warmup details default to open. Existing scientific recipes and disclosure scoring remain unchanged; only explicit DeepSeek warmup bounds already stated in the notes were added as plot metadata.


## Turing-NLG source boundaries

[ZeRO v3 §10.6](https://arxiv.org/pdf/1910.02054v3#page=19) reports Turing-NLG's 300k training iterations and sustained 41.4 TFLOP/s per GPU. Its separate 400-GPU scaling benchmarks and 15-PFLOP/s aggregate result are not assigned to Turing-NLG. The [Microsoft announcement](https://www.microsoft.com/en-us/research/blog/turing-nlg-a-17-billion-parameter-language-model-by-microsoft/) supplies the 256 V100 GPUs, FP16, fixed global batch, sequence length and LR schedule. Throughput is not relabeled as MFU; duration is not inferred.

- Training horizon = 300,000 × 512 × 1,024 = 157,286,400,000 tokens.
- Warmup = 3,200 × 512 × 1,024 = 1,677,721,600 tokens.
- Peak LR = 1.5e-4; fixed global batch = 524,288 tokens per step.
- The announcement states a 500k-step cosine schedule despite a 300k-step run. Its exact decay floor and offset are not stated. The plot shows the verified warmup and full constant batch; the remaining LR interval is explicitly gray. Megatron's distinct 3k-step warmup and 300k-step cosine curve are not copied over.
- Initialization, Adam weight decay and gradient clipping are labeled as the inherited [Megatron recipe](https://arxiv.org/pdf/1909.08053v4#page=5), based on Microsoft's explicit same-hyperparameters statement. Turing-specific betas and epsilon are not invented.
- Five of the current six disclosure categories are verified, including training codebase. The [ZeRO SC20 artifact appendix](https://aiichironakano.github.io/cs596/Rajbhandari-ZeRO-SC20.pdf#page=14) confirms release of the integrated Megatron / DeepSpeed experimental code, and the [official pre-training tutorial](https://www.deepspeed.ai/tutorials/megatron/) links the implementation. This category checks public pre-training code, not complete reconstruction of the original run. The private demo does not count as released weights.

## Nemotron 3 Super dates

The [Nemotron 3 family white paper](https://arxiv.org/abs/2512.20856) was submitted on December 24th 2025 and already describes Super's NVFP4, LatentMoE and MTP design. Its abstract explicitly says that Super and Ultra releases will follow in the coming months. The [Super release page](https://research.nvidia.com/labs/nemotron/Nemotron-3-Super/) is dated March 10th 2026, and the [dedicated Super report](https://arxiv.org/abs/2604.12374) was submitted to arXiv on April 14th 2026. These dates do not establish a December 2025 pre-training completion date. The model notes distinguish the early design disclosure, model release and later arXiv report; the timeline stays at the model release date.

## Kimi K3 chronology expansion (November 18th, 2026)

- [Technical report v2](https://arxiv.org/pdf/2607.24653v2): §§2–3 supply architecture and pre-training details; §6 and the conclusion establish the evaluation scope and remaining performance gap. Figure 2 on PDF p.3 and Table 1 on p.11 were visually inspected. No internal diagram topology was changed in this edit.
- §§2.1–2.3, PDF pp.4–9: bounded KDA log-decay with minimum -5, head-wise output RMSNorm and full-rank gates; Block AttnRes in groups of 12; RMSNorm after routed-expert aggregation and before the latent up-projection; two full-width shared experts; SiTU-GLU caps 4 and 25; quantile-derived routing bias applied in the next training step and frozen for inference.
- §2.4 and Figure 6, PDF pp.9–10: MoonViT-V2 is trained from scratch with next-token prediction; the comparison uses SigLIP initialization, not DINO. Table 1 gives 401M parameters, 27 layers, 12 heads and patch size 14. The chronology does not call this encoder-free.
- §§2.5 and 3.2–3.4, PDF pp.10–12: per-head Muon, inherited weight clipping, weight decay 0.1, cosine with 1% warmup, and the 8K → 64K → 256K → 1M context curriculum. The 2.5× gain belongs to fitted scaling curves, not a disclosed full-run compute budget. Numeric total tokens, peak/final LR, momentum, global batch size and batch ramp are unresolved; no token-axis schedule is invented.
- §§2.1.2 and 5.2.2, PDF pp.6 and 20: FP32 MLA attention output during training and block-wise FP8 activation storage. MXFP4 expert weights / MXFP8 activations in §4.1.4 describe post-training QAT and are not presented as the pre-training precision. Evaluation-machine GPU types do not establish the pre-training cluster; no GPU count, elapsed training time, or end-to-end MFU is inferred.
- [Pinned config](https://huggingface.co/moonshotai/Kimi-K3/blob/f831ab66814297da540d832a5235f8e904f29d06/config.json) and [official implementation](https://huggingface.co/moonshotai/Kimi-K3/blob/f831ab66814297da540d832a5235f8e904f29d06/modeling_kimi_linear.py#L243-L1045): first FFN dense with intermediate width 33,792; later 92 FFNs are MoE; routed width 3,584 and expert intermediate width 3,072; two shared experts fused at intermediate width 6,144; pre-RMSNorm and untied embeddings/head; Q/KV compression ranks 1,536/512; KDA width 128 and ShortConv kernel 4. Paper Table 1 specifies one MTP training layer while the released inference config sets `num_nextn_predict_layers` to zero. Paper initialization A = 0 is identified as a report statement, not inferred from constructor defaults in inference code.

### Mistral Large 4 (reviewed 2026-11-18)

[Report, pinned November 2 version](https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B/blob/af26e7869af601441d5cdf75a1272469ddc3d059/assets/technical_report.pdf), §§2–3:

- Backbone AdamW beta1 = beta2 = .975. Do not import post-training LR/epsilon/weight-decay settings into pretraining.
- Three batch stages: 40M, 80M, 160M tokens/update; final stage 50% of tokens, preceding stage 25%. The first 25% is the remainder of this three-stage schedule, labeled as such. Empirical LR rescaling per stage; numeric LR curve/warmup not disclosed. Plot the batch against a linear percentage axis, not invented absolute tokens.
- Broad/high-quality data phases 65% / 35%; context 4K to 40K. Total backbone tokens undisclosed. Vision encoder's 8T-token pretraining is a separate workload; do not use it for backbone FLOPs.
- 3840 GB200 GPUs, 45 days (~4.15M GPU-hours), FP8 pretraining, MFU .36 measured against BF16 peak, goodput .941. Include matmul/attention, exclude recomputation. No TP/PP topology is put into the chronology/atlas infra notes.
- 15.1B frozen-backbone indexer warmup and 198B joint sparse adaptation are reported for the later DSA transition; they do not replace an undisclosed full pretraining horizon.
- Public disclosure 4/7: architecture, optimization, infra and weights. No verified full backbone token count, public pretraining codebase, or full released corpus. PyTorch/CUDA and Transformers inference code are not evidence of a released training stack.

## November 23rd 2026: GPT-NeoX-20B and GPT-4 chart evidence

GPT-NeoX's [report](https://arxiv.org/abs/2204.06745), Appendix B Table 1, [v1.0 config](https://github.com/EleutherAI/gpt-neox/blob/v1.0/configs/20B.yml), [initializers](https://github.com/EleutherAI/gpt-neox/blob/v1.0/megatron/model/init_functions.py) and [scheduler](https://github.com/EleutherAI/gpt-neox/blob/v1.0/megatron/learning_rates.py) supply the new entry. Section 3 has two apparent typos: 1,538 sequences and peak LR 9.7e-6. Appendix/config instead imply global batch 1,536 and peak 9.7e-5. At 2,048 tokens/sequence and 150k updates, the recipe processes 471.8592B tokens; 1% warmup is 1,500 updates or 4.718592B tokens. The scheduler plots a cosine toward zero clamped at 9.7e-6, with the public constant batch. It is a recipe reconstruction, not a recovered logged trace. AdamW settings, small initialization and depth-scaled O/FFN output initialization follow the code. Infrastructure facts are 96 A100 40GB GPUs, FP16, reported 117 TFLOP/s per GPU, and the report's 1,830 training hours (Appendix C.4). No MFU number is invented from throughput. Data disclosure follows the fully released Pile, rather than credit for a partial sample.

GPT-4's new point is a chart-derived estimate, not an operator-ledger result or an official total-compute disclosure. Both public Observable source arrays were inspected; the raw value agrees. PF-day units remain inferred. The derivation, prior rumor, and all linked evidence are recorded in `FLOPS_ESTIMATE.md` and the per-model compute input. The user's wording is retained with a nested provenance qualification in the chronology; notes are synchronized to HTML.

## November 23rd, 2026: GPT-J / GPT-NeoX initialization, traced through callers

GPT-J already scales attention O and MLP down weights by depth. The [pinned model constructor](https://github.com/kingoflolz/mesh-transformer-jax/blob/f2aa66e0925de6593dcbb70e72399b97b4130482/mesh_transformer/transformer_shard.py#L29) passes `init_scale = 2 / layer_count`; [TransformerLayerShard](https://github.com/kingoflolz/mesh-transformer-jax/blob/f2aa66e0925de6593dcbb70e72399b97b4130482/mesh_transformer/layers.py#L210) uses `TruncatedNormal(init_scale / sqrt(d))` for both output projections. This is not the constructor's default `init_scale=1`, and not GPT-2's `1/sqrt(2L)` convention.

The released GPT-J requirements pin Haiku 0.0.5. Its [Linear default](https://github.com/google-deepmind/dm-haiku/blob/v0.0.5/haiku/_src/basic.py) is `TruncatedNormal(1/sqrt(fan_in))`; its [direct TruncatedNormal sampler](https://github.com/google-deepmind/dm-haiku/blob/v0.0.5/haiku/_src/initializers.py) truncates a standard Gaussian to [-2,2] before scaling, without variance correction. These are released-code facts, not a claim that the original checkpoint's exact training checkout is recovered.

| Weights | GPT-J released implementation | GPT-NeoX-20B v1.0 recipe |
| --- | --- | --- |
| Q/K/V and MLP up | Truncated normal; scale `1/sqrt(d)` | Normal; std `sqrt(2/(5*d))` |
| Attention O and MLP down | Truncated normal; scale `2/(L*sqrt(d))` | Normal; std `2/(L*sqrt(d))` |
| Token embedding | Truncated normal; scale `1/sqrt(V)` | Normal; std `sqrt(2/(5*d))` |
| Untied LM head | Truncated normal; scale `1/sqrt(d)` | Normal; std `sqrt(2/(5*d))` |

Here `d` is the full model width, `L` the total block count, and `V` GPT-J's padded vocabulary. GPT-J uses d=4,096, L=28, V=50,400; NeoX uses d=6,144, L=44. GPT-J's realized standard deviation is approximately 0.8796 times the supplied scale; NeoX's normal sampler has the stated std. Consequently the shared output formula does **not** mean identical distributions. In particular, `wang_init` is not a newly introduced depth-scaling formula in NeoX.

NeoX evidence: [20B training configuration](https://github.com/EleutherAI/gpt-neox/blob/v1.0/configs/20B.yml) selects `small_init` and `wang_init`; [initializer implementations](https://github.com/EleutherAI/gpt-neox/blob/v1.0/megatron/model/init_functions.py) both call `torch.nn.init.normal_`. [Transformer constructors](https://github.com/EleutherAI/gpt-neox/blob/v1.0/megatron/model/transformer.py) assign the output initializer only to residual branch output projections. [GPT2ModelPipe](https://github.com/EleutherAI/gpt-neox/blob/v1.0/megatron/model/gpt2_model.py) passes the base initializer to token embedding and untied final Linear. The model notes highlight the base-initialization change and the change of distribution; the inherited depth formula stays plain in the NeoX entry.

### MiniMax-M4 — December 4th 2026

[Technical report](https://github.com/MiniMax-AI/MiniMax-M4/blob/8ec83a291b93a335f62850d78fb46895af75c4b7/docs/MiniMax_M4_Technical_Report.pdf), §§2.3, 2.4.2, 4.2, 5.2 and Appendix C: Muon for hidden matrices; AdamW exceptions; semantic per-head/per-branch orthogonalization and a custom 10-step Newton-Schulz schedule. WSD peak 2e-5, weight decay 0.1 including QK-norm parameters, ViT LR one-tenth; pre-training context 24K. Missing total tokens, batch size, warmup/decay boundaries and dense FFN width prevent a verified total or complete per-token FLOPs ledger. The 20% mid-training budget includes SFT and cannot be treated as a disclosed pre-training total. FP4 QAT begins at the 1M mid-training stage, not at initial pre-training. No numeric LR/token plot is invented. Training GPU count/duration/MFU remain unknown; inference hardware comparisons are excluded from training infra.


## Inkling 2 checkpoint weight samples · December 6th 2026

Direct CPU measurements from pinned released safetensors checkpoints:

- [Inkling 2 Small, revision 885d78b](https://huggingface.co/thinkingmachines/Inkling-2-Small/tree/885d78bfca61a7e9a498e33cfa7ad35850533b8c): layers 0, 5, 23, 47; 24 matrices, 768 sampled rows; mean row L2 0.9999863061, std 4.60215e-5, range 0.9998431953–1.0002078723.
- [Inkling 2 Mini, revision fcd43a4](https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/fcd43a4241eb71e9f56f5f4d4bb125438cc613d9): stored layers 0, 5, 6, 11, 17, 18, 23; 42 matrices, 1,344 sampled rows; mean row L2 0.9999942381, std 6.86441e-5, range 0.9995675502–1.0003271326. Shared core weights are counted once per stored layer, not per loop execution.

For each plotted Q/K/V/O, attention-gate and MoE-router matrix, select eight evenly spaced row starts, taking four consecutive complete rows at each start. HTTP byte ranges retrieve only these rows; BF16 is decoded to FP32 and norms accumulated in FP64. Row L2 norms are complete for these selected rows; element RMS is a sample estimate, not a whole-matrix measurement. Quantized expert weights are excluded.

The JSON files under `checkpoint_stats/` retain source revisions, stored shapes, row indices, individual row norms and aggregate statistics. Additional norm-gain/clipping-scale records in the JSON are separate from the projection statistics in the Inkling figures. Bars are sampled minima/maxima, not confidence intervals. Figures use the same y-axis limits.

These are **released checkpoint-weight samples, not activation measurements or training trajectories**. No model forward was run. The observations alone do not establish the optimizer, when normalization was applied, or whether normalization was folded into an exported checkpoint. This initial row-sample review did not include direct Muse Spark measurements; the subsequent complete-matrix review below does.


## Complete Muse and Inkling matrix measurements · December 6th 2026

The earlier 32-row (or 16-row expert-part) samples are superseded in the UI and model notes. All stored elements of each previously selected matrix are now measured. This is **complete within the listed matrices**, not a census of every model layer or expert.

- [Muse-Spark-Open](https://huggingface.co/meta-models/Muse-Spark-Open-816B-A42B/tree/a604fa753b672b5dca3304d8648cf756120e29db): 104 complete matrices / expert parts (including Q clipping scale matrices for Inkling); layers 0, 1, 15, 31, 47, 61. Data: `checkpoint_stats/Muse-Spark-Open-statistics.json`.
- [Muse-Glimmer](https://huggingface.co/meta-models/Muse-Glimmer-30B/tree/1297fd7dfeac4598948a5d15886968435c81c2b7): 50 complete matrices / expert parts (including Q clipping scale matrices for Inkling); layers 0, 3, 15, 27, 39, 51. Data: `checkpoint_stats/Muse-Glimmer-statistics.json`.
- [Inkling-2-Small](https://huggingface.co/thinkingmachines/Inkling-2-Small/tree/885d78bfca61a7e9a498e33cfa7ad35850533b8c): 28 complete matrices / expert parts (including Q clipping scale matrices for Inkling); layers 0, 5, 23, 47. Data: `checkpoint_stats/Inkling-2-Small-statistics.json`.
- [Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/fcd43a4241eb71e9f56f5f4d4bb125438cc613d9): 49 complete matrices / expert parts (including Q clipping scale matrices for Inkling); layers 0, 5, 6, 11, 17, 18, 23. Data: `checkpoint_stats/Inkling-2-Mini-statistics.json`.

Muse Spark: 96 hidden matrices / expert parts, six routers, and full embedding / LM-head matrices; expert IDs 0, 127, 255. Glimmer: 48 hidden matrices plus full embedding / LM head. Inkling: 24 / 42 BF16 projection matrices plus 4 / 7 Q-clipping scale matrices. Norm gains and Spark residual gates are separately measured complete vectors.

HTTP Range streaming reads approximately 24.23 GB of selected tensor contents. Raw weight chunks are not persisted. BF16 decode uses FP32 and statistical accumulation uses FP64. Chunk-level derived statistics allow resumption. Range status, offsets, byte counts and finite values are checked. Row minima/maxima and histograms include every stored row; they are not confidence intervals. Checkpoint statistics do not establish activation norms or training-time normalization.

Muse Glimmer block norms are all zero-centered (`1 + W_g`) in the [pinned implementation](https://github.com/huggingface/transformers/blob/91c512bc655351d5a38fd355a923ae167518f6fb/src/transformers/models/muse_glimmer/modeling_muse_glimmer.py). Spark gate coefficients use the [pinned implementation](https://github.com/huggingface/transformers/blob/683b721971417b3b2c64fba9001f525607547e5a/src/transformers/models/muse_spark/modeling_muse_spark.py): beta = sigmoid(g / 0.3), alpha = sqrt(max(1 - beta^2, 0.001)); the floor slightly relaxes the squared-sum constraint. Glimmer has additive residuals, not these gates.

The atlas includes the checkpoint statistics and figures.

## Training-dynamics source priority · December 6th 2026

Use the model's public training implementation for initialization and training dynamics, with TorchTitan taking priority for Muse Spark. Forward-path implementation and checkpoint/config evidence remain separately useful for architecture and released inference behavior.

The pinned [TorchTitan residual-gate factory](https://github.com/pytorch/torchtitan/blob/b258f207b5e1b564ae622e39e96f96d6f1c0dfc2/torchtitan/models/muse_spark/flavors.py#L382-L400) sets `target_beta = 1 / (2 * (layer_id + 1))`, clamps it to `[0.001, 0.999]`, then initializes every gate channel with `0.3 * log(target_beta / (1 - target_beta))`. The clamp is inactive for all 62 decoder layers. Both [attention and MoE call the factory with the same layer_id](https://github.com/pytorch/torchtitan/blob/b258f207b5e1b564ae622e39e96f96d6f1c0dfc2/torchtitan/models/muse_spark/flavors.py#L885-L900), creating separate parameters. Thus only the first decoder layer starts at u = 0; later layers start with smaller branch coefficients. This is the public training implementation's recipe, not independent confirmation of the original pre-training run.

The squared-coefficient condition is directly implemented in [TorchTitan's residual connection](https://github.com/pytorch/torchtitan/blob/b258f207b5e1b564ae622e39e96f96d6f1c0dfc2/torchtitan/models/muse_spark/model.py#L346-L377): `sigmoid(-s) * (1 + sigmoid(s)) = 1 - beta^2`, before the epsilon floor. [EDM2, Eq. 88, PDF page 30](https://arxiv.org/pdf/2312.02696#page=30) and its [official mp_sum implementation](https://github.com/NVlabs/edm2/blob/main/training/networks_edm2.py#L47-L50) provide a reference for the same magnitude-preserving principle: divide `(1-t)*x + t*h` by `sqrt((1-t)^2+t^2)`. This normalizes the squared mixing coefficients to one. Equal branch variances and zero covariance imply variance preservation; exact activation RMS and orthogonality are not guaranteed. EDM2 uses a chosen mixing ratio, while Muse learns channelwise coefficients. This is a mathematical comparison, not evidence that Muse's authors adopted EDM2.


## Muse row L2 comparison · December 6th 2026

`checkpoint_stats/Muse-row-l2-comparison.json` reaggregates the complete-matrix statistics above, without another checkpoint download. Coverage: Spark 104 matrices / expert parts, 860,288 rows; Glimmer 50 matrices, 775,808 rows. Every row and element within each selected matrix is included; this is not every layer or expert in either model. Module aggregates use row-weighted population moments, not averages of per-matrix percentiles. Retained complete K/V/router row arrays were cross-checked where available.

For a matrix with input width n, `mean(row L2 squared) = n * matrix RMS squared`. Thus hidden-matrix RMS near `1 / (2 * sqrt(d))` fixes the quadratic mean near `sqrt(n/d) / 2`, not every row's length. Spark K row L2 spans 0.0642–1.9889; Glimmer K spans 0.0758–0.8015, and Glimmer FFN down spans 0.4531–7.6247. Whiskers show actual ranges, not uncertainty intervals.

Spark router and LM-head weights are a separate case: raw row L2 is approximately sqrt(32). Applying the released fixed output multiplier `1 / sqrt(32)` gives effective router row L2 0.9999998371–1.0000000222 and LM-head row L2 0.9993397732–1.0003947909. These are effective linear-weight norms, not measured router/logit activation norms. The comparison figure shows raw and multiplier-adjusted Spark router and both models’ LM-head rows, with arrows and green adjusted rows. A shared linear zoom (0.9825–1.00525) compares all three readouts and includes their full adjusted min–max ranges; the overview retains a log axis. Effective means, population SDs, quadratic means and bounds are obtained by multiplying the corresponding raw statistic by the positive fixed multiplier, and are recorded in the derived JSON/CSV. Embeddings do not receive this readout multiplier.

Glimmer LM head: all 202,048 rows; raw mean 5.0850243837 and range 5.0187869590–5.1185179841. Its released output multiplier is `1 / sqrt(6656 / 256) = 1 / sqrt(26)`. Effective row L2 mean 0.9972553292, population SD 0.0016938814, range 0.9842651015–1.0038239647. This is near one, but visibly more dispersed and slightly lower in mean than Spark LM head (mean 0.9999983762, SD 0.0000358192). Positive fixed scaling preserves the coefficient of variation; it is not per-row normalization. These are checkpoint observations, not an explanation of the difference in training procedures.

Figure: `muse_spark_glimmer_row_l2_comparison_all_elements.png`. The paired model entries, existing atlas and standalone page include the figure and derived-statistics link. Released checkpoint weights alone do not identify a training-time normalization rule or establish activation-scale preservation.

## Muse Spark per-layer RMSNorm count — December 6, 2026

Nine normalization locations per decoder layer: attention prenorm, attention postnorm, Q norm, K norm, per-head attention-context norm, MoE prenorm, MoE postnorm, latent prenorm and per-expert latent postnorm. Q norm and K norm are counted separately throughout the model notes. This counts locations, not repeated applications across heads or selected experts. Embedding and final decoder norms are outside each layer; five learned gain vectors remain inside each layer.

The [TorchTitan attention forward](https://github.com/pytorch/torchtitan/blob/b258f207b5e1b564ae622e39e96f96d6f1c0dfc2/torchtitan/models/muse_spark/model.py#L222-L277) normalizes Q/K separately and applies context RMSNorm before head merge and sigmoid gating. The [attention config](https://github.com/pytorch/torchtitan/blob/b258f207b5e1b564ae622e39e96f96d6f1c0dfc2/torchtitan/models/muse_spark/flavors.py#L467-L494) makes these gain-free. This context norm precedes O projection and is distinct from the full-width attention branch postnorm. [Latent expert norms](https://github.com/pytorch/torchtitan/blob/b258f207b5e1b564ae622e39e96f96d6f1c0dfc2/torchtitan/models/muse_spark/flavors.py#L570-L590) and [four outer branch norms](https://github.com/pytorch/torchtitan/blob/b258f207b5e1b564ae622e39e96f96d6f1c0dfc2/torchtitan/models/muse_spark/flavors.py#L874-L897) complete the count. Code-derived audit; no model diagram topology changed.


## Tensor2Tensor prenorm support — historical source check, December 6, 2026

[Commit f5c9b17](https://github.com/tensorflow/tensor2tensor/commit/f5c9b17e617ea9179b7d84d36b1e8162cb369f25) was authored on August 8, 2017, committed on August 9, and merged in [PR #217 (v1.1.7)](https://github.com/tensorflow/tensor2tensor/pull/217) on August 9, 2017 at 22:23:34 UTC. GitHub's commit-to-pull-request API confirms the association. This is roughly two months after the original paper's June 12 arXiv v1.

The diff adds configurable layer preprocessing/postprocessing. Its common_hparams comment identifies the empty preprocessing sequence and postprocessing sequence dan as the published postnorm setup; n / da is the prenorm alternative. The commit retains postnorm defaults and reports that input normalization helps train deeper networks. This establishes a subsequent implementation option, not a correction of an alleged mistake in the original paper. No model-diagram topology is changed.

GitHub records Noam Shazeer as the author of f5c9b17 and Ryan Sepassi as its committer. The transformer_n_da() docstring reports that prenorm appears to remedy learning failures in very deep networks or difficult mappings and recommends making it the default. The chronology credits this early Tensor2Tensor contribution, which predates GPT-2, without claiming universal invention priority or that postnorm was an acknowledged mistake. The later default-switch commit d5bdfcc was authored by Lukasz Kaiser, with Ryan Sepassi again recorded as committer.

The default base configuration changed in [commit d5bdfcc](https://github.com/tensorflow/tensor2tensor/commit/d5bdfcc85fa3e10a73902974f2c0944dc51f6a33), titled “Make n-da with small dropouts the base config.” It was authored on October 6, 2017, committed on October 16, and merged into the public repository through [PR #361 (v1.2.5)](https://github.com/tensorflow/tensor2tensor/pull/361) on October 16, 2017 at 18:03:25 UTC. GitHub's commit-to-pull-request API confirms this association; the PR merge SHA is 3c5823f37b2728e66b0821771c4069e40431eab8. The public merge date is used in the chronology, distinct from the earlier author date.

The diff renames the former base to transformer_base_v1(), creates transformer_base_v2() with layer_preprocess_sequence = "n" and layer_postprocess_sequence = "da", and makes transformer_base() return v2. Thus the public default switch was about four months after arXiv v1, not immediately after publication. The same change also updates dropout and learning-rate settings; it is a revised training configuration, not evidence that the paper's postnorm description was a typo.


## Architecture path re-review · December 6th 2026

### DeepSeek-V4 Pro note completeness audit

The model notes now include the previously omitted [attention sink (paper §2.3.3, PDF p.13, Eq.27)](https://arxiv.org/pdf/2606.19348v1#page=13): one learned, input-independent sink logit per query head contributes only to the softmax denominator. No value is associated with this entry, so the total attention assigned to real local/compressed KV entries can be below one. This is distinct from pinning an actual token in the KV cache or computing an input-dependent output gate. Both CSA and HCA detail diagrams now show a separate denominator node: real logits and the sink enter Z, only real-entry probabilities reach the value sum, and the shared K=V tensor visibly forks into score lookup and P*K. The sink has no value branch. Figures 3 (PDF p.9) and 4 (p.11) were visually re-inspected for the shared-KV wiring; their figures omit the sink, whose placement instead follows Eq.27 and the official Attention implementation. The diagram keeps inverse output RoPE after the value sum.

Additional architecture details were checked against paper §§2.1–2.3 and the [pinned official inference implementation](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/blob/b5968e9190ef611bbf34a7229255be88a0e937c1/inference/model.py): learned-gain Q-latent RMSNorm followed by gain-free per-head query RMSNorm; separate learned-gain local/compressed KV norms; partial RoPE on 64 of 512 channels and inverse output RoPE because K and V share a representation; grouped low-rank output projection; overlapping CSA pooling and non-overlapping HCA pooling; one softmax over local and selected compressed entries. `Gate.forward` establishes sqrt-softplus affinities, selection-only correction biases, selected-score renormalization and the 2.5 routed scale. Shared-expert output is added outside those routed weights. `MTPBlock` uses the separate final compression-ratio entry, zero, for local attention. Figures 2–4 were visually inspected in the path review recorded below.

Paper §2.2 (PDF pp.7–8) supports the four-stream mHC maps: sigmoid reads, twice-sigmoid writes, and 20 Sinkhorn iterations for the residual mixing matrix. The non-expansiveness argument concerns the constrained bypass mapping, not a guarantee that the full residual state has constant RMS. Paper §§4.2.2–4.2.3 (pp.25–26) confirm batch ramping to 94.4M tokens, dense-to-sparse training with indexer warmup, and Anticipatory Routing using cached expert IDs computed by older parameters. Initial batch size, ramp/token boundaries, Pro's dense-stage token budget, and the LR stable/decay boundary remain undisclosed; no numerical schedule is reconstructed from maximum batch alone.

Scope: released KV-cache precision and the FP4 expert/indexer QAT described in §5.2.1 are not relabeled as a from-scratch FP4 pre-training recipe. NVIDIA/Huawei kernel support does not establish which hardware or how many devices trained Pro. The reviewed inference code is architecture evidence, not a public pre-training codebase.

The V4 overview exposes two independent layer-scheduled switches: HCA / CSA and Hash-routed MoE / Learned-router MoE. There is no separate MLA route in the reviewed backbone. The [official Gate.forward](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/blob/b5968e9190ef611bbf34a7229255be88a0e937c1/inference/model.py#L546-L584) uses fixed token-ID expert indices in the first three layers, then top-six bias-corrected learned scores. Both paths gather the original learned scores, normalize the selected weights and multiply by 2.5; the shared expert is separate. Clicking an inactive circuit opens a real matching layer while preserving the other routing choice when possible.

V4 cache labels show a 128-entry local ring and floor(L / 4) CSA or floor(L / 128) HCA entries of width 512. CSA additionally stores width-128 compressed indexer keys. These are actual shared K=V representations, including rotary channels, not MLA latents awaiting per-head expansion. L counts cached tokens; S in the attention tensors counts local plus selected compressed entries. Compressor working buffers and quantization metadata are excluded. ML4 instead caches one 512-channel latent per token and, in rotary layers, a separate 64-channel positional key; its reference forward expands these into distinct K/V heads after the cache update. DSA top-k controls reads, not the amount of retained history.

- **DeepSeek-V4 Pro:** visually inspected [Figure 2 (PDF p.6)](https://arxiv.org/pdf/2606.19348v1#page=6), [Figure 3 (p.9)](https://arxiv.org/pdf/2606.19348v1#page=9), and [Figure 4 (p.11)](https://arxiv.org/pdf/2606.19348v1#page=11). Four-stream mHC read/mix/write, CSA compressed-entry selection and HCA all-compressed-history paths follow these figures. Exact norms, inverse output RoPE, sinks, grouped output projection and routing follow the [official Pro implementation](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/blob/b5968e9190ef611bbf34a7229255be88a0e937c1/inference/model.py). The [config](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/blob/b5968e9190ef611bbf34a7229255be88a0e937c1/config.json) has 61 backbone entries (31 HCA, 30 CSA), followed by a separate MTP entry. All backbone layers use MoE; only layers 1–3 use hash-based expert IDs. Shared K=V MQA does not use V2/V3-style per-head KV expansion.
- **Mistral Large 4:** visually re-inspected [Figure 3 (PDF p.5)](https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B/blob/af26e7869af601441d5cdf75a1272469ddc3d059/assets/technical_report.pdf#page=5). The initial stage uses SWA + CLA + YOCO; the full-scale surgery removes SWA and CLA while retaining YOCO (§3.2, pp.6–7). Final paths follow the [released attention/indexer implementation](https://github.com/huggingface/transformers/blob/56fd5419aac407c9b8312c6df98748e97a914480/src/transformers/models/mistral_large4/modeling_mistral_large4.py#L187-L497) and [config](https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B/blob/af26e7869af601441d5cdf75a1272469ddc3d059/config.json). Direct Q, KV-only latent RMSNorm, explicit head split/merge, separate DSA indexer input, and normalized-latent sharing are now connected explicitly. YOCO receivers omit their own down projection and latent norm, but retain their own up projection. Reference inference caches compressed states before expanding K/V; absorption into Q/O remains an algebraic alternative, not a claim about the reviewed forward implementation. Initial-checkpoint widths remain unverified.

## Training observations and comparison scope · December 12th 2026

- [Trinity Large §6, pp.15–16](https://arxiv.org/pdf/2602.17004#page=15) describes six changes during recovery. Expert overload and logit growth have different diagnostics. The sequence-level coefficient in that report differs from the [released configuration](https://huggingface.co/arcee-ai/Trinity-Large-Base/blob/main/config.json).
- [Inkling 2 Mini loader](https://huggingface.co/docs/transformers/model_doc/inkling2_loop) removes 966 rows at load time. The saved [201,024, 2,304] unembedding and the 200,058 output logits describe different stages. Weight statistics cannot identify weight decay.
- [MSA2 Table 5 and Figure 6, p.17](https://arxiv.org/pdf/2612.07395#page=17) separate an evaluation without retraining from a lookahead switch during continued training.
- [Beam 2](https://reflection.ai/blog/pretraining-beam2) reports spike counts on the 5.6B ladder and compute efficiency on the full base models. Input and output rows use Adam, while the other matrices use MuonH.
- [LaMDA Table 27](https://arxiv.org/pdf/2201.08239#page=47) gives 256K tokens per batch. Charts and compute inputs interpret K as 1,000 consistently. The total FLOPs remain the published value.

### December 12, 2026 · Training curves

[GLM-130B §2.2](https://arxiv.org/pdf/2210.02414#page=5) uses fixed-length 2,048-token samples. LR and batch warmup end at 0.5% and 2.5% of samples. [Nemotron-H §2.4](https://arxiv.org/pdf/2504.03624#page=10) specifies different 8B and 56B token horizons and peaks. The displayed schedule uses the 8B model. [GLM-4.5 §2.4](https://arxiv.org/pdf/2508.06471#page=5) gives the batch endpoints. [Nemotron 3 Ultra §§2.4–2.5](https://research.nvidia.com/labs/nemotron/files/NVIDIA-Nemotron-3-Ultra-Technical-Report.pdf#page=8) describes a 200B-token warmup, a constant phase ending at 15T and a final 5T minus-square-root decay. Checkpoint averaging and the subsequent long-context phase are separate from this 20T curve.

## December 14, 2026 · Pangu Ultra

[Fig. 7 and Table 5](https://arxiv.org/pdf/2504.07866#page=13) compare Pre-LN with DSSN on a 13B model at 300B tokens. Fig. 8 holds depth at 94 in a 1.6B proxy and isolates output-gain initialization with the sandwich layout fixed. [Table 6](https://arxiv.org/pdf/2504.07866#page=14) is a separate TinyInit experiment. The variance calculation in the notes assumes centered, uncorrelated updates at initialization.

[§3](https://arxiv.org/pdf/2504.07866#page=5) supplies the optimizer, batch and data stages. The chart interpolates warmup linearly, uses step-domain cosine decay with the measured batch transitions for the first phase and stops at 12.8T. The context extension counts are unknown. [§4](https://arxiv.org/pdf/2504.07866#page=7) gives 128 DP × 8 TP × 8 PP = 8,192 Ascend NPUs. The six virtual pipeline stages share those devices.
