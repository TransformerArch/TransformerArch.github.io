**Site:** [https://transformerarch.github.io/](https://transformerarch.github.io/)

**X:** [SeunghyunSeo](https://x.com/SeunghyunSEO7) (DMs are open; corrections and discussion are welcome.)

## Teaser/Promotion

[Watch the 28-second teaser](previews/TransformerArch.mp4)

**Model history**

[![Watch the model tree grow from the Transformer, then select Llama 3 to trace its lineage](previews/model-history.gif)](https://transformerarch.github.io/#history-section)

<details>
<summary><strong>Sort by keyword · MLA, DSA and interleaved SWA by region</strong></summary>

[![Filter for MLA, add content-based attention and local hybrids, then compare with interleaved sliding-window and global attention](previews/attention-by-region.gif)](https://transformerarch.github.io/#keyword-heads)

</details>

<details>
<summary><strong>Sort by keyword · Dense vs. MoE over time</strong></summary>

[![Switch from dense FFNs to MoE on the same timeline to see when each model was released](previews/dense-vs-moe.gif)](https://transformerarch.github.io/#keyword-ffn)

</details>

**Pre-training compute**

[![Switch between pre-training FLOPs, parameter counts and training tokens by release date](previews/pretraining-compute.gif)](https://transformerarch.github.io/#compute-section)

**Inkling 2 Small · Residual stream and self-attention**

[![Follow Inkling 2 Small’s Block AttnRes and layer 12 global attention, then review model notes and weight statistics](previews/inkling-2-small.gif)](https://transformerarch.github.io/#/models/inkling2/)

<details>
<summary><strong>DeepSeek-V3 · Model details and MLA forward pass</strong></summary>

[![Follow the links between DeepSeek-V3 and DeepSeek-V2 to compare active parameters and expert routing per token](previews/model-details.gif)](https://transformerarch.github.io/#/models/dsv3/)

[![Step through multi-head latent attention from the normalized input to the output projection](previews/mla-forward-pass.gif)](https://transformerarch.github.io/#/models/dsv3/attention/)

</details>

<details>
<summary><strong>Appendix A · Architecture statistics</strong></summary>

[![Compare attention patterns by year, switch to percentages and expand the interleaved SWA / GA model list](previews/architecture-statistics.gif)](https://transformerarch.github.io/#statistics-section)

</details>

<details>
<summary><strong>Appendix B · One stream. Many ways to mix.</strong></summary>

### What does a Transformer actually do?

[![A prenorm Transformer from token embedding to unembedding, with vector diagrams for the attention and MLP updates](previews/transformer-basics.png)](https://transformerarch.github.io/#rsm-primer-title)

### Why does the residual stream matter?

[![The same update turns a longer residual vector less. A larger update restores the original angle.](previews/why-residual-stream.png)](https://transformerarch.github.io/#rsm-stream-title)

### Residual stream dynamics

[![Change the embedding RMS, inspect Block Attention Residuals, adjust mHC mixing and switch to nGPT](previews/residual-dynamics.gif)](https://transformerarch.github.io/?mix=depth)

### Block circuit and equations

[![Follow 17 steps from token embedding to the lmhead, then select an equation or a block to replay its update](previews/block-circuit.gif)](https://transformerarch.github.io/?mix=block)

<details>
<summary>Close-ups of looped attention, value residuals, attention temperature and activations</summary>

[![Adjust the damp gate for each pass, then compare separate global Q, K and V reads with a shared sliding-window read in cross-loop attention](previews/residual-stream.gif)](https://transformerarch.github.io/?mix=depth)

[![Follow the first-layer V in ResFormer, inspect nanochat’s learned value embeddings and switch to Ripple’s embedding path](previews/value-residual.gif)](https://transformerarch.github.io/?mix=depth)

[![Adjust the QK scale on a causal attention map, then compare Q/K rmsnorm and L2 clipping against the Inkling 2 Small cap](previews/attention-temperature.gif)](https://transformerarch.github.io/?mix=block)

[![Compare six activations at different zoom levels on linear and symmetric log scales](previews/activation-plots.gif)](https://transformerarch.github.io/?mix=block)

</details>

</details>

<details>
<summary><strong>Appendix C · Selection criteria and scope</strong></summary>

[![Selection criteria, research labs, projects and release date conventions](previews/selection-criteria.png)](https://transformerarch.github.io/#selection-criteria)

</details>

<details>
<summary><strong>Appendix D · Pre-training FLOPs estimation</strong></summary>

[![Compare the Python FLOPs estimator with the JSON settings for Llama 3, DeepSeek-V3 and Inkling 2 Small](previews/flops-estimator.gif)](https://transformerarch.github.io/#compute-code-section)

</details>
