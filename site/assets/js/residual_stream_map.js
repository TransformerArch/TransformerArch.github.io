/* Compose schematic module choices; named-model diagrams remain independently sourced. */
(function(root,factory){const api=factory(typeof module==='object'&&module.exports?require('./residual_depth_flow.js'):root.ResidualDepthFlow,typeof module==='object'&&module.exports?require('./edm2_explorer.js'):root.EDM2Explorer);if(typeof module==='object'&&module.exports)module.exports=api;else{root.ResidualStreamMap=api;const mount=()=>document.querySelectorAll('[data-residual-map]').forEach(api.mount);if(document.readyState==='loading')document.addEventListener('DOMContentLoaded',mount);else mount();}})(typeof globalThis!=='undefined'?globalThis:this,function(depthFlow,edm2Explorer){
  'use strict';
  const paper=id=>'https://arxiv.org/abs/'+id;
  const inkling='https://github.com/huggingface/transformers/blob/109a7d19bf667168837f32929e00b791e195d14d/src/transformers/models/inkling2/modeling_inkling2.py';
  const splitMotivation='https://x.com/SonglinYang4/status/2124821731055714668';
  const miniReads='https://x.com/pixeli99/status/2124771094905377201';
  const nanochat='https://github.com/karpathy/nanochat/blob/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd/nanochat/gpt.py';
  const ripple='https://huggingface.co/ricursiveAI/Ripple-65B-Preview/blob/b172323ffd63e62de9ce1ba3830dfffe493c7671/modeling_ricursive.py';
  // Eq. 2 (p.2) and Algorithm 1 (p.3) specify XSA. Marin’s HTML Figure 2 shows its position before the headwise gate.
  const xsaEvidence={paper:paper('2603.09078'),report:'https://openathena.ai/blog/marin-535b-architecture/',figure:2,pdfPage:null,code:'https://github.com/marin-community/marin/blob/12d8b6f09f96ad4f0277445765c1a00dbc81d5be/experiments/grug/moe_hero_ep/model.py#L573-L591'};
  // No original architecture figure is published with this code; placement follows Block.forward.
  const talkieEvidence={figure:null,basis:'Official implementation: Block.forward and normalized embedding input',url:'https://github.com/talkie-lm/talkie/blob/main/src/talkie/model.py#L115-L129'};
  // HC Fig. 2 (PDF p.2) and mHC Fig. 1 (PDF p.1) visually checked for the three paths.
  // Tencent's DFly2 figure does not show iHC. Identity carry follows the two decoder additions.
  const connectionEvidence={
    hc:{figure:2,pdfPage:2,url:'https://arxiv.org/pdf/2409.19606#page=2'},
    mhc:{figure:1,pdfPage:1,url:'https://arxiv.org/pdf/2512.24880#page=1'},
    // Fig. 1 shows independent GR reads/writes for the mixer and FFN and a final read.
    // Fig. 7 visualizes learned paths in a 20-layer ablation. Gate math follows the paper.
    gr:{figure:1,pdfPage:2,url:'https://arxiv.org/pdf/2608.30320#page=2',
      equations:'30–34',equationsPage:11,rule:'https://arxiv.org/pdf/2608.30320#page=11',
      paths:{figure:7,pdfPage:13,url:'https://arxiv.org/pdf/2608.30320#page=13'}},
    ihc:{figure:null,pdfPage:null,url:'https://huggingface.co/tencent/Hy4-base',code:'https://github.com/huggingface/transformers/blob/1690a1d3ae778f7e0dc81ee87ba13a9513c8dde9/src/transformers/models/hy_v4_vl/modeling_hy_v4_vl.py#L666-L764'}
  };
  // No internal block figure: visually checked Table 1 and the update equations.
  const ngptEvidence={paper:paper('2410.01131v2'),table:1,pdfPage:2,equations:'6–11',equationsPage:3,figure:null,code:'https://github.com/NVIDIA/ngpt/blob/main/model.py',trainingCode:'https://github.com/NVIDIA/ngpt/blob/main/train.py'};
  // Visually inspected Config F/G: residual branches, encoder PixNorm and Q/K/V normalization.
  const edm2Evidence={paper:paper('2312.02696v2'),figure:22,pdfPage:25,comparisonFigure:21,comparisonPage:24,equations:'47, 66, 81, 88, 103',equationPages:[25,27,29,30],code:'https://github.com/NVlabs/edm2/blob/4bf8162f601bcc09472ce8a32dd0cbe8889dc8fc/training/networks_edm2.py'};
  // Visually reviewed Fig. 2 (paths), Fig. 3 (sharing), §2.1.3 (RoPE) and Table 1 (cache).
  // MiniMax-01, Fig. 3, PDF p. 4 (https://arxiv.org/pdf/2501.08313#page=4).
  // Head merge and norm width follow modeling_minimax_text_01.py, lines 320–334.
  // DeepSeek-V3.2, Fig. 2, PDF p. 4 (https://arxiv.org/pdf/2512.02556#page=4).
  // inference/model.py masks index scores before top-k. Head reduction is Eq. 1.
  const headEvidence={paper:paper('2405.04434v5'),figure:3,pdfPage:7,image:'https://arxiv.org/html/2405.04434v5/dsattn.png',positionPage:8,
    pdf:'https://arxiv.org/pdf/2405.04434v5',architecture:{figure:2,pdfPage:5},cache:{table:1,pdfPage:9},
    hyperparameters:{section:'3.1.2',pdfPage:12},example:{H:128,d:128,c:512,r:64,L:60,G:8}};
  // Fig. 6 and Eq. 4.1 visually inspected: four causal taps plus a separate input residual.
  const localMixerEvidence={paper:paper('2512.17351v1'),figure:6,pdfPage:12,equation:'4.1',code:'https://github.com/huggingface/transformers/blob/109a7d19bf667168837f32929e00b791e195d14d/src/transformers/models/inkling/modeling_inkling.py#L487-L546'};
  // Visually inspected Fig. 4 and Eq. 12: the sigmoid reads the uncapped gate projection.
  const situEvidence={paper:paper('2607.24653v2'),figure:4,pdfPage:7,equation:12,a:4,b:25};
  // Visually inspected MoEUT p. 4. Fig. 1 shows sharing, Fig. 2 shows prenorm, Fig. 3 separates router and data paths.
  const primerEvidence={paper:paper('2405.16039v2'),figure:2,pdfPage:4,section:'2.4',url:'https://arxiv.org/pdf/2405.16039v2#page=4'};
  const moeutEvidence={paper:paper('2405.16039v2'),figure:1,architectureFigure:3,pdfPage:4,section:'2.1–2.4',routingEquations:'5–9',url:'https://arxiv.org/pdf/2405.16039v2#page=4'};
  // id, label, purpose, replaces/modifies, composes with, evidence
  const groups=[
    {id:'token',title:'Token mixing',axis:'Across T · contextualize each token',description:'Token mixers let each token gather information from other positions and form a context vector. Self-attention reads from the same sequence; cross-attention reads keys and values from another sequence, such as encoder outputs. Causal self-attention can read only the current and earlier tokens.',items:[
      ['ga','Global attention','Read any earlier token for long-range context.','The token-mixing operator / attention mask.','MHA, GQA or MLA; FFN or MoE.',paper('1706.03762')],
      ['swa','Sliding-window attention','Limit the visible history to reduce attention and cache cost.','Global reach in selected attention layers.','GQA / MLA and interleaved global layers.',paper('2310.06825')],
      ['sparse','Sparse / indexed attention','Select a small set of useful positions in a long context.','Dense evaluation of the causal score map.','A model-specific indexer and KV representation.',paper('2512.02556')],
      ['kda','KDA / delta-rule mixers','Keep an updatable recurrent memory instead of a full score map.','Softmax token mixing in selected layers.','Global attention in hybrid stacks; MoE.',paper('2510.26692')],
      ['lightning','Lightning Attention','Use decayed linear attention for efficient long-context mixing.','Softmax token mixing in selected layers.','Global attention in MiniMax-01; MoE.',paper('2501.08313')],
      ['mamba','Mamba / state-space mixers','Carry selective recurrent state with linear sequence scaling.','The attention sublayer in selected positions.','Attention and MoE in hybrid stacks.',paper('2405.21060')],
      ['aux-local','Residual ShortConv · auxiliary local token mixer','Mix nearby positions with learned per-channel taps shared across token positions.','A direct branch path without a local filter.','After K/V projections, after both sublayer outputs, or both.',localMixerEvidence.paper]
    ]},
    {id:'kv',title:'Inside attention',axis:'Heads, cache and output gates',description:'Q and K determine where to read. V carries the information to combine. Head sharing and latent compression change how this information is represented and cached. An output gate can filter the retrieved context.',items:[
      ['mha','MHA','Give each query head its own K/V representation.','The head-sharing rule.','Global or sliding-window masks.',paper('1706.03762')],
      ['mqa','MQA','Share one K/V head across all query heads.','One K/V head per query head in MHA.','Global or sliding-window masks.',paper('1911.02150')],
      ['gqa','GQA','Share K/V within groups of query heads.','MHA or the single shared K/V head of MQA.','Global or sliding-window masks.',paper('2305.13245')],
      ['mla','MLA','Store a compact KV latent while retaining many attention heads.','The standard MHA / GQA KV representation.','Global or sparse attention; compatible depth wiring.',paper('2405.04434')],
      ['qk-rms','QK RMSNorm','Normalize Q/K magnitudes, then learn how to scale their features.','Unnormalized Q/K scores.','Headwise softmax attention; separate from residual-stream norms.','https://allenai.org/papers/olmpool'],
      ['qk-clip','Q/K L2 clipping (e.g. Inkling 2 Small)','Limit large Q/K norms while preserving smaller vectors.','Normalizing every head vector to a fixed length.','Learned Q gain before clipping; fixed norm cap on both Q and K.',inkling],
      ['qk-ngpt','Q/K unit L2 + gain · nGPT','Normalize each head vector to unit L2, then apply learned feature scales.','Unnormalized or RMS-normalized Q/K scores.','The nGPT attention recipe; selectable here as an isolated schematic component.',ngptEvidence.paper],
      ['attention-gate','Gated attention','Filter the retrieved context before the output projection.','Passing SDPA outputs directly to the output projection.','MHA, GQA or MLA; global or sliding-window masks.',paper('2505.06708')]
    ]},
    {id:'value-path',title:'Value residuals and XSA',axis:'Across layers and within a layer',description:'Value residuals bring early features into V before SDPA. XSA removes the component along the token’s own V from the current layer’s SDPA output.',items:[
      ['value','Value residual · ResFormer','Restore early token information directly to the V path.','Using only the current layer\'s projected V.','The existing Q/K score map and hidden-state residual.',paper('2410.17897')],
      ['ripple','Value residual · Ripple','Blend the initial embedding into each layer\'s V input.','Current hidden state alone as the V-projection input.','GQA, SWA / GA and sandwichnorm in Ripple-65B.',ripple],
      ['xsa','Exclusive Self Attention (XSA)','For each head, subtract the part of the SDPA output that points along the current token’s value vector.','Passing the weighted sum of values directly to the gate or output projection.','Value residuals before SDPA and optional gating after XSA.',xsaEvidence.paper]
    ]},
    {id:'channel',title:'Channel mixing',axis:'Within C · transform each token separately',description:'Channel mixers transform the features inside each token, using the context already gathered. A dense FFN applies the same learned transformation at every position; MoE routes each token to selected expert FFNs. This step does not directly exchange information between token positions.',items:[
      ['mlp','Dense FFN / MLP','Expand, transform and recombine features at each position.','The per-token channel transformation.','Any token mixer and residual recipe.',paper('1706.03762')],
      ['glu','GLU / SwiGLU / GeGLU','Use an activated branch to modulate another feature branch.','The ordinary two-projection FFN.','Dense FFNs or individual MoE experts.',paper('2002.05202')],
      ['relu','ReLU','Keep positive features and zero negative features.','The pointwise activation inside a standard FFN or GLU.','Standard FFN or ReGLU.',paper('2002.05202')],
      ['relu2','ReLU²','ReLU² squares the output of ReLU. For the same inputs, both have the same activation sparsity because they zero exactly the same channels (x ≤ 0).','ReLU or another pointwise FFN activation.','Primer uses ReLU² in a standard FFN. The optional GLU variant here applies it only to the gate branch.',paper('2109.08668')],
      ['gelu','GELU','Smoothly weight features by their Gaussian cumulative probability.','The pointwise activation inside a standard FFN or GLU.','Standard FFN or GeGLU.',paper('1606.08415')],
      ['silu','SiLU','Use x * sigmoid(x) as a smooth pointwise activation.','The pointwise activation inside a standard FFN or GLU.','Standard FFN or SwiGLU.',paper('1702.03118')],
      ['situ','SiTU-GLU (e.g. Kimi K3)','Smoothly cap both feature branches before their product.','SwiGLU; changes both gate and up factors.','Dense FFNs or individual MoE experts.',situEvidence.paper],
      ['gptoss','GPT-oss · biased, clamped SiLU','Limit the gate and up activations before their product.','Ordinary SwiGLU; changes both branches.','GLU experts; the diagram isolates this FFN variant.','https://github.com/openai/gpt-oss/blob/main/gpt_oss/torch/model.py#L232-L239'],
      ['moe','Routed MoE','Increase parameter capacity while activating only a few experts.','One dense FFN evaluated for every token.','GLU experts, shared experts and any token mixer.',paper('2401.06066')],
      ['shared','Shared + routed experts','Separate always-used features from selectively routed ones.','A routed-only MoE bank.','Different hidden widths for shared and routed experts.',paper('2401.06066')],
      ['latent','LatentMoE','Run routed experts in a narrower latent space to reduce cost.','Full-width routed expert inputs and outputs.','A separate full-width shared path when specified.',paper('2601.18089')]
    ]},
    {id:'read',title:'Read across depth',axis:'Which existing representation enters the sublayer?',description:'Depth reads decide which stage of processing supplies a sublayer’s input. A standard residual connection reads the current accumulated state. Attention Residuals instead form a learned mixture of existing depth sources at the same token position.',items:[
      ['attnres','Full / Block AttnRes','Use depth-wise softmax attention over earlier states at the same token position. The learned query is input-independent, but the attention weights are input-dependent.','Reading only the accumulated residual state.','Sublayer input norms; token attention or recurrent mixers.',paper('2603.15031')],
      ['dca','DeepCrossAttention (DCA)','Build separate Q/K/V inputs from earlier layer outputs.','One accumulated state shared by Q, K and V.','Causal token attention and a revised decoder-block skip layout.',paper('2502.06785')],
      ['split','QKV-split AttnRes','Q, K and V use separate learned queries for depth-wise softmax attention at the same token position. Each query is shared across tokens, but its weights depend on the token’s block states.','One shared depth mixture for the attention input.','Inkling global attention; SWA and MoE keep single reads.',inkling]
    ]},
    {id:'norm',title:'Normalize the read / write',axis:'Placement is separate from LayerNorm vs RMSNorm',description:'Normalization controls representation scale to help stabilize training. Prenorm normalizes what a sublayer reads; postnorm normalizes the updated stream; sandwichnorm normalizes both the input and the branch output before addition.',items:[
      ['prenorm','Prenorm','Condition the sublayer input while keeping a direct skip path.','Postnorm placement.','Ordinary addition, AttnRes or other depth wiring.',paper('2002.04745')],
      ['postnorm','Postnorm','Normalize the combined stream after the residual addition.','Prenorm placement; gradients pass through the norm.','Careful initialization and warmup.',paper('2002.04745')],
      ['sandwich','Sandwichnorm','Normalize the input and the outgoing branch before addition.','Prenorm with an unnormalized branch output.','Depth scaling or learned residual gates.','https://arxiv.org/abs/2105.13290'],
      ['deepnorm','DeepNorm','Pair a scaled skip with initialization designed for deep stacks.','Ordinary postnorm residual and initialization.','Its depth-dependent alpha / initialization beta recipe.',paper('2203.00555')]
    ]},
    {id:'embedding',title:'Input embeddings',axis:'What starts the stream?',description:'Choose the starting scale and whether each layer reuses the initial embedding.',items:[
      ['embedding-norm','Gain-free RMSNorm','Normalize the embedding once per forward pass. This sets RMS(x₀) ≈ 1 before the first layer.','Passing the embedding directly into the stream.','Independent of the embedding skip and sublayer norms.','https://github.com/talkie-lm/talkie/blob/main/src/talkie/model.py'],
      ['embedding-skip','Learned embedding skip (e.g. Talkie)','Add a learned multiple of the initial embedding after each A/M pair.','Carrying the embedding only through the residual stream.','Additive prenorm with raw or normalized embeddings.',talkieEvidence.url]
    ]},
    {id:'write',title:'Write / combine streams',axis:'How does a sublayer update the state?',description:'After a sublayer computes its update, this rule determines how it joins the residual stream. Plain addition retains the old state and adds the update. Scaling or gates adjust their balance, while mHC mixes and updates multiple streams.',items:[
      ['add','Additive residual','Preserve the old state and add the new sublayer output.','No skip connection.','Prenorm, sandwichnorm and many token mixers.',paper('1512.03385')],
      ['dsres','Depth-scaled residual','Control the balance of old and new information as depth grows.','An unscaled x + h update.','Sandwichnorm, as in Reflection Beam.','https://reflection.ai/documents/beam-model-tech-report'],
      ['depthscale','1/L branch scaling · CompleteP','Shrink each branch by total depth to support hyperparameter transfer.','Unit branch-output scale; the identity skip is unchanged.','Prenorm and coordinated optimizer scaling; isolated here as a forward rule.',paper('2512.05620v2')],
      ['gated','Learned residual gates','Learn how much of the stream and branch to retain.','Fixed residual coefficients.','Branch normalization; constraints depend on the model.','https://github.com/pytorch/torchtitan/blob/b258f207b5e1b564ae622e39e96f96d6f1c0dfc2/torchtitan/models/muse_spark/model.py#L346-L377'],
      ['edm2','Magnitude preservation · EDM2','Control scale drift through normalized weights and magnitude-preserving operators.','Uncontrolled weight growth and unscaled branch sums.','The diagram isolates MP-Sum; the full method is a diffusion U-Net recipe.',edm2Evidence.paper],
      ['ngpt','nGPT · hypersphere','Learn a channelwise update direction, then return the state to the unit sphere.','Unconstrained residual addition and conventional branch norms.','A coupled recipe: unit-L2 states and weights, normalized Q/K, SwiGLU and learned scales.',ngptEvidence.paper],
      ['hc','Hyper-Connections (HC)','Learn how parallel streams are read, carried and updated.','A fixed single-stream skip connection.','A fixed-size stream bank; static or input-dependent coefficients.',paper('2409.19606')],
      ['mhc','mHC','Mix multiple residual streams with a stability constraint.','The single-stream residual topology; unconstrained HC mixing.','Token / channel sublayers still read and write width C.',paper('2512.24880')],
      ['ihc','iHC · identity Hyper-Connections','Keep each skip intact and share a gated branch update across streams.','The learned carry matrix in mHC.','Parallel streams with learned read and write gates, as in Hy4.',connectionEvidence.ihc.url],
      ['gr','Gated Residual (GR)','Choose which channels to read from four streams and how much of a shared update to add to each.','iHC uses one read coefficient per stream. GR can select different streams for different channels.','Each token mixer and FFN has its own gates and per-stream rmsnorm.',paper('2608.30320')]
    ]},
    {id:'execution',title:'Execution & feedback',axis:'Reuse weights or feed state into the next step',description:'These choices act around the stack. Depth recurrence reuses parameters for further refinement; latent feedback carries a completed hidden state into the next token’s input.',items:[
      ['ut','Looped Transformer · 2 passes','Run the same core twice at one token position. Pass 2 starts from the state that pass 1 produced.','Distinct layers use new weights at every depth. A loop reuses the same weights across passes.','Any selected token and channel mixers.',paper('1807.03819')],
      ['glm-loop','Looped Transformer w/ damp gates','At the end of each pass, a gate decides how far each token moves from the input x toward the candidate h.','A plain loop carries h forward. The damped loop carries x + β × (h − x). Each pass learns its own gate.','The same shared core and a separate gate per pass.','https://z.ai/blog/glm-5.4'],
      ['cross-loop','Looped Transformer w/ cross-loop attention (AttnRes)','Both passes start from the same saved prelude. Each pass 2 sublayer also reads a message from pass 1 at the same token position.','A plain loop carries the last state forward. With ordinary Block AttnRes + looping, B1 and B2 join the same depth softmax as the current sources. Cross-loop attention reads B1 and B2 with a separate softmax and gates that message into the current read.','Block AttnRes within each pass. Q, K, V and the FFN each have their own message query and gate in Inkling 2 Mini.','https://www.goodfire.com/research/interpreting-inkling-2-mini/'],
      ['moeut','MoEUT · grouped sharing','Repeat layers A and B with the same expert pools and routers. Each token can activate different experts on its next pass.','Both examples run A → B → A → B. Our two-layer baseline already shares weights this way. In MoEUT, each head keeps its Q and K projections and independently picks two V experts and two O experts per token. The FFN has its own router.','SwitchHead routes value and output projections. σ-MoE routes the FFN.',moeutEvidence.paper],
      ['fbt','Full-bandwidth Transformer','Use the previous token’s last hidden state, taken before the lmhead, to build the current token’s input. The current embedding controls a multiplicative gate.','A depth loop refines one token. FBT carries information from token t−1 to token t, even with distinct layers.','Token embeddings, the existing stack and its KV cache.',paper('2608.08888v2')]
    ]}
  ];
  const groupById=id=>groups.find(g=>g.id===id);
  const baseline={id:'baseline',label:'GPT-2-style starting point',group:'baseline'};
  const categories=[
    {id:'token',number:'01',title:'Token mixing',axis:groupById('token').axis,description:groupById('token').description,sections:[
      {...groupById('token'),title:'Attention, recurrence & local filters',axis:'',description:''},
      groupById('kv')
    ]},
    {id:'channel',number:'02',title:'Channel mixing',axis:groupById('channel').axis,description:groupById('channel').description,sections:[
      {...groupById('channel'),title:'',axis:'',description:''}
    ]},
    {id:'dynamics',number:'03',title:'Residual stream dynamics',axis:'Through depth · read, carry and write state',description:'Residual connections govern what each layer reads, carries forward and writes. Normalization controls scale. Value residuals carry early features across layers. XSA filters the attention update within a single layer.',sections:[
      groupById('embedding'),
      {id:'connections',title:'Residual connections · READ / CARRY / WRITE',axis:'One family of state-update rules',description:'Additive residuals, depth scaling, learned gates, EDM2, nGPT, Attention Residuals, DCA, HC, mHC, iHC and GR belong here. They change different parts of the same process, sometimes together: the read, the carried state, or the write. Their state can be a running sum, a depth-source bank, or parallel streams.',items:[...groupById('write').items.filter(a=>!['hc','mhc','ihc','gr'].includes(a[0])),...groupById('read').items,...groupById('write').items.filter(a=>['hc','mhc','ihc','gr'].includes(a[0]))]},
      {...groupById('norm'),id:'branch-norm',title:'Branch normalization · READ / WRITE',axis:'Before the merge',description:'Prenorm normalizes the sublayer input. Sandwichnorm also normalizes its output before it returns to the stream. Neither normalizes the accumulated stream at the merge.',items:groupById('norm').items.filter(a=>['prenorm','sandwich'].includes(a[0]))},
      {...groupById('norm'),id:'stream-norm',title:'Stream normalization · AFTER MERGE',axis:'On the main residual path',description:'Postnorm normalizes the combined state after addition. DeepNorm combines this placement with skip scaling and a paired initialization; one method can span several design choices.',items:groupById('norm').items.filter(a=>['postnorm','deepnorm'].includes(a[0]))},
      groupById('value-path')
    ]},
    {id:'execution',number:'04',title:'Execution & feedback',axis:groupById('execution').axis,description:groupById('execution').description,sections:[groupById('execution')]}
  ];
  const residualRoles={
    add:{tag:'Fixed additive update',read:'Current accumulated state.',carry:'Keep the existing state unchanged.',write:'Add the branch output with coefficient 1.'},
    depthscale:{tag:'Fixed total-depth scale',read:'Current state, with the selected branch normalization.',carry:'Keep the identity skip unchanged.',write:'Multiply every attention and FFN output by the same 1/L.'},
    dsres:{tag:'Depth-dependent merge',read:'Current accumulated state.',carry:'Scale the existing state by a depth-dependent coefficient.',write:'Scale the branch output by a separate depth-dependent coefficient.'},
    gated:{tag:'Learned merge weights',read:'Current state; it may also condition the gates.',carry:'Weight the existing state with a learned coefficient.',write:'Weight the branch output; coefficients may be static or input-dependent.'},
    edm2:{tag:'Fixed balance · expected magnitude',read:'Current state with the chosen branch normalization; an illustrative composition.',carry:'Multiply by (1 - t) / sqrt((1 - t)^2 + t^2).',write:'Multiply the branch by t / sqrt((1 - t)^2 + t^2), then add. U-Net block default t = 0.3. The coefficient is fixed across depth and is not a learned gate.'},
    ngpt:{tag:'Learned update + unit-sphere projection',read:'Current unit-L2 state; no branch prenorm.',carry:'Retain (1 - alpha) * h, separately for each channel.',write:'Add alpha * L2(F(h)), then L2-normalize the combined state. Attention and FFN have separate learned alpha vectors.'},
    attnres:{tag:'Softmax over depth sources',read:'Softmax-weighted mixture of available depth sources.',carry:'Retain earlier outputs or block summaries as separate sources.',write:'Store new outputs; Block AttnRes adds them into the current block sum.'},
    split:{tag:'Separate Q / K / V depth reads',read:'Independent depth mixtures for Q, K and V on global-attention layers.',carry:'Retain block summaries and the current partial sum.',write:'Accumulate the sublayer output into the current block sum.'},
    hc:{tag:'Learned cross-stream mixing',read:'A_m^T combines parallel streams into one width-C input.',carry:'A_r^T mixes the existing streams; no stochastic-matrix constraint.',write:'B^T distributes the branch output across streams.'},
    dca:{tag:'Independent Q/K/V history reads',read:'Three GRNs mix the same available layer-output bank.',carry:'Keep previous layer outputs as separate sources.',write:'Append a + FFN(Norm(r_Q + a)); do not append r_Q again.'},
    gr:{tag:'Channelwise read · scalar write',read:'Apply rmsnorm separately to each stream. Gate each channel, then average over the four streams.',carry:'Each original stream passes through unchanged until the addition.',write:'All streams receive the same output y, each multiplied by its own scalar between 0 and 2.'},
    ihc:{tag:'Identity carry',read:'A learned weighted sum of the streams enters the sublayer.',carry:'The identity matrix passes each stream straight through.',write:'Each stream gets its own gated share of the same branch output.'},
    mhc:{tag:'Constrained cross-stream mixing',read:'H_pre aggregates parallel streams into the sublayer input.',carry:'H_res mixes existing streams under a doubly stochastic constraint.',write:'H_post distributes the sublayer output back to the streams.'}
  };
  // These are mechanism-level tradeoffs, not guarantees across every model.
  const tradeoffs={
    'embedding-norm':['Training can change embedding weights without changing the starting scale.','Differences in the original embedding magnitudes are lost.'],
    'embedding-skip':['Provides a direct learned path to the original token representation at every layer.','An extra write can change stream magnitude; a scalar cannot select individual channels.'],
    ga:['Direct access to all earlier tokens.','Attention compute grows quadratically with sequence length during prefill. The KV cache grows linearly.'],
    swa:['Bounds each layer’s attention work and potentially its KV cache by the window.','Distant information must pass through intermediate layers or global layers; a wider receptive field is not direct global access.'],
    sparse:['Spends attention work on selected context positions.','Indexer overhead and selection errors; useful tokens may be missed.'],
    kda:['Linear sequence scaling with a fixed-size recurrent state.','Finite state must compress history; exact retrieval of distant tokens can be harder.'],
    lightning:['Efficient chunked linear attention and bounded recurrent memory.','Decay and state compression limit which details persist; global layers can complement it.'],
    mamba:['Selective memory with linear sequence scaling.','Compressing the history into a fixed-size state can make individual tokens harder to retrieve.'],
    conv:['Prepares local features before retrieval. A K filter can carry the previous token into a key, enabling a one-layer induction circuit without a separate attention-based copy stage.','Short kernels cannot provide global context; gains depend on placement and need ablation. Dynamic taps add work.'],
    'aux-local':['Adds a direct local path: prepare neighboring features before the main mixer, or pass fresh FFN outputs to nearby positions without waiting for the next attention layer.','Adds local convolution work and a small history buffer; it does not replace long-range token mixing or guarantee a quality gain.'],
    mha:['Independent K/V features for every head.','Largest KV cache among MHA, GQA and MQA at equal head dimensions.'],
    mqa:['Small KV cache and less memory traffic during decoding.','All query heads share one K/V representation, which can reduce quality.'],
    gqa:['Balances KV-cache savings and head diversity.','Retains more KV state than MQA; quality depends on the grouping.'],
    mla:['Compresses cached state without requiring one K/V head.','Extra projections and specialized inference contractions; training compute is not reduced automatically.'],
    'qk-rms':['Reduces logit growth driven by Q/K magnitudes and can stabilize training.','Removes magnitude cues and can make attention diffuse; long-context retrieval may suffer. Learned gains are not a fixed logit cap.'],
    'qk-clip':['Preserves norms below the threshold and bounds Q/K dot products.','Clipping suppresses magnitude differences above the threshold; threshold choice matters and long-context quality is not guaranteed.'],
    'qk-ngpt':['Separates vector magnitude from learned feature scales and controls the initial score scale.','Removes magnitude cues and adds normalization; unrestricted learned scales do not impose a fixed logit cap.'],
    'attention-gate':['Adds input-dependent filtering and nonlinearity; the paper reports better stability and fewer attention sinks.','Adds a gate projection; near-zero outputs do not automatically save SDPA compute.'],
    value:['Lets later attention reuse early token information.','Introduces an additional value dependency and may require storing the first V.'],
    ripple:['Preserves an embedding anchor while keeping each layer’s own V projection.','Retains an extra state and blend; differs from reusing projected first-layer values.'],
    xsa:['Encourages the attention branch to bring in context beyond what the residual stream already carries.','Can discard useful information from other tokens if it points along the same direction.'],
    mlp:['Simple, efficient per-token feature transformation; can store learned associations.','Every token uses all FFN weights; routed MoE computes only the selected experts.'],
    glu:['Adds multiplicative feature selection within each token.','Three projections instead of two; hidden widths must be matched for a fair compute comparison.'],
    relu:['Simple and cheap.','Zero gradient on the negative side; inactive units may stop learning.'],
    relu2:['Squaring shrinks values between 0 and 1 (0.5 → 0.25) and amplifies values above 1 (2 → 4).','The derivative is zero for x ≤ 0 and 2x for x > 0. Gradients weaken near zero and can grow large for strong positive inputs.'],
    gelu:['Smooth gating around zero, including small negative outputs.','More work than ReLU; implementations may approximate the Gaussian CDF.'],
    silu:['Smooth, with nonzero negative-side gradients near zero.','Large negative inputs still have near-zero gradients.'],
    situ:['Bounds the feature product without a hard clipping boundary, limiting large intermediate activations.','Saturated tails still have small gradients. The cap does not bound the final down-projection output.'],
    gptoss:['Bounds the gate’s positive tail and the up path before multiplication.','Clamped regions have zero gradient; this is a two-input GLU variant, not only a scalar activation.'],
    moe:['More parameter capacity for a given amount of active FFN compute.','Uneven routing can overload some experts and leave others undertrained, especially across modalities.'],
    shared:['Keeps a common always-active path alongside specialized experts.','Shared experts add work for every token; routing still needs balancing.'],
    latent:['Reduces expert input/output width and associated compute.','The latent bottleneck can discard information; adapters add their own cost.'],
    attnres:['Can retrieve earlier depth information instead of repeatedly diluting it in one sum.','Depth-source storage and extra attention work; block sums give coarser access than full history.'],
    split:['V can recover token identity from the embedding while Q and K use deeper context.','Global attention needs three depth reads instead of one.'],
    prenorm:['Preserves an identity route through the residual connection, easing deep-network optimization.','The accumulated state can grow in norm, reducing the relative influence of later updates.'],
    postnorm:['Controls the scale of the combined residual state after each update.','The skip gradient passes through normalization; deep stacks can be harder to optimize.'],
    sandwich:['Controls both the sublayer input and outgoing branch scale.','The accumulated stream can still grow; a normalized update may have a small relative contribution.'],
    deepnorm:['Pairs residual scaling and initialization to stabilize very deep stacks.','Its coefficients and initialization are a joint recipe, not a drop-in normalization layer.'],
    add:['Simple identity path for information and gradients.','Repeated additions can grow the state and mix earlier contributions indiscriminately.'],
    depthscale:['Helps transfer hyperparameters across depths when paired with the optimizer scaling rules.','Caveat: 1/L branch scaling alone does not guarantee maximal updates or hyperparameter transfer. It must be paired with the corresponding optimizer learning-rate scaling rules.'],
    dsres:['Controls how old state and new branch outputs contribute as depth increases.','Its behavior depends on branch scaling and depth indexing; contributions are prescribed, not selected per token.'],
    gated:['Learns the balance between retained state and new information.','Unconstrained gates do not guarantee bounded states; constraints differ by model.'],
    ngpt:['Controls state and weight norms while learning each channel’s update size.','Extra normalization and weight reprojection; it changes the attention, FFN and optimizer-step recipe together.'],
    edm2:['Reduces uncontrolled magnitude drift and makes effective update scales easier to control.','Expected-scale preservation depends on input statistics and cross terms; it is not exact activation normalization.'],
    hc:['Learns routes across several representations without storing every layer output.','Extra stream memory; unconstrained carried-state mixing can amplify magnitudes.'],
    dca:['Lets Q, K and V retrieve different earlier depth information.','Depth-source storage and mixing overhead; its decoder skips differ from a standard residual block.'],
    gr:['A channel can draw on an early feature while another reads a recent update.','Four streams take extra memory, and the read gate predicts four values per channel and token.'],
    ihc:['Preserves a direct path in each stream without learning a carry matrix.','Streams can exchange information only through the shared branch, and the updates can still change their lengths.'],
    mhc:['Adds cross-stream routes while constraining residual mixing for stability.','Multiple streams consume more activation memory and require extra projections.'],
    ut:['More refinement steps without a new parameter set for each step.','Every repetition still costs compute; tied weights reduce independent capacity.'],
    'glm-loop':['Damping helps keep the updated state on the scale expected by the coda.','Even a small write requires a full pass through the core.'],
    'cross-loop':['Early layers can reuse deeper features computed in the previous pass.','Each pass still requires computation and separate caches. The two previous block sums must stay available.'],
    moeut:['Different layers within a shared group provide more variety than one repeated layer.','Repetition still costs compute; the paper’s results depend on its MoE and normalization recipe too.'],
    fbt:['Preserves continuous information across decoding steps without verbalizing it.','Requires feedback-aware multi-pass training; stability and extra training work matter.']
  };
  const items=new Map(groups.flatMap(g=>g.items.map(a=>[a[0],{id:a[0],label:a[1],why:a[2],alternative:a[3],with:a[4],source:a[5],group:g.id,pros:tradeoffs[a[0]][0],cons:tradeoffs[a[0]][1]}])));
  const esc=x=>String(x).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
  const defaults=Object.freeze({token:'attention',auxLocal:'off',sparsity:'dense',heads:'mha',qkScale:'off',attentionGate:'off',channel:'mlp',ffn:'standard',activation:'gelu',shared:'off',latent:'off',residual:'add',norm:'prenorm',embeddingNorm:'off',embeddingSkip:'off',value:'none',xsa:'off',execution:'untied',feedback:'off'});
  const ngptPreset=Object.freeze({...defaults,residual:'ngpt',norm:'ngpt',qkScale:'ngpt',ffn:'glu',activation:'silu'});
  const settings=[
    {key:'token',label:'Token mixer',category:'token',options:[['attention','Softmax attention'],['kda','KDA'],['lightning','Lightning Attention'],['mamba','Mamba-2']]},
    {key:'sparsity',label:'Attention sparsity',category:'token',options:[['dense','Dense · global causal'],['local','Locality-based sparse · SWA'],['content','Content-based sparse · DSA indexer']]},
    {key:'heads',label:'Attention heads / KV representation',category:'token',options:[['mha','MHA'],['mqa','MQA'],['gqa','GQA'],['mla','MLA']]},
    {key:'qkScale',label:'Attention temperature & Q/K scale',category:'token',options:[['off','No additional control'],['rms','QK RMSNorm + learned gain'],['clip','L2 clipping (e.g. Inkling 2 Small)'],['ngpt','Unit L2 + learned gain (e.g. nGPT)']]},
    {key:'attentionGate',label:'SDPA output gate',category:'token',options:[['off','Off'],['shared','SDPA Head-Shared'],['headwise','SDPA Headwise'],['on','SDPA Elementwise']]},
    {key:'auxLocal',label:'Auxiliary local token mixer',category:'token',options:[['off','Off'],['before','ShortConv · K/V after projection'],['after','ShortConv · after every sublayer'],['both','ShortConv * all (Inkling 2 style)']]},
    {key:'channel',label:'Channel mixer',category:'channel',options:[['mlp','Dense FFN'],['moe','Routed MoE']]},
    {key:'ffn',label:'FFN architecture',category:'channel',options:[['standard','Standard FFN · 2 projections'],['glu','Gated Linear Unit · 3 projections']]},
    {key:'activation',label:'Activation / GLU variant',category:'channel',options:[['relu','ReLU'],['relu2','ReLU²'],['gelu','GELU'],['silu','SiLU'],['situ','SiTU-GLU · smooth caps'],['gptoss','GPT-oss · biased, clamped SiLU']]},
    {key:'shared',label:'Shared experts',category:'channel',options:[['off','Off'],['on','Always-active shared path']]},
    {key:'latent',label:'Routed expert space',category:'channel',options:[['off','Full width'],['on','LatentMoE · narrower routed space']]},
    {key:'embeddingNorm',label:'Embedding normalization',category:'dynamics',options:[['off','Off'],['rms','Gain-free RMSNorm']]},
    {key:'residual',label:'Residual connection',category:'dynamics',options:[['add','Additive residual'],['dsres','Depth-scaled residual · Beam'],['depthscale','1/L branch scaling · CompleteP'],['gated','Learned residual gates'],['edm2','Magnitude-preserving sum · EDM2'],['ngpt','nGPT · hypersphere recipe'],['attnres','Block Attention Residuals'],['split','QKV-split Block AttnRes'],['dca','DeepCrossAttention · QKV history reads'],['hc','HC · parallel streams'],['mhc','mHC · constrained mixing'],['ihc','iHC · identity skip'],['gr','Gated Residual · GR']]},
    {key:'norm',label:'Normalization placement',category:'dynamics',options:[['prenorm','Prenorm · read'],['sandwich','Sandwichnorm · read + write'],['postnorm','Postnorm · after merge'],['deepnorm','DeepNorm · coupled recipe'],['ngpt','nGPT · unit L2 on branch + stream'],['gr','GR · per-stream rmsnorm']]},
    {key:'embeddingSkip',label:'Initial embedding skip',category:'dynamics',options:[['off','Off'],['talkie','Learned scalar skip (e.g. Talkie)']]},
    {key:'value',label:'Value residual',category:'dynamics',options:[['none','None'],['value','ResFormer · blend projected V'],['ripple','Ripple · blend before V projection']]},
    {key:'xsa',label:'Exclusive Self Attention (XSA)',category:'dynamics',options:[['off','Off'],['on','Remove self-V direction · Marin']]},
    {key:'execution',label:'Depth / parameter sharing',category:'execution',options:[['untied','Distinct layers'],['ut','Looped Transformer · 2 passes'],['glm-loop','Loop w/ damp gates'],['cross-loop','Cross-loop attention (AttnRes)'],['moeut','MoEUT · grouped sharing']]},
    {key:'feedback',label:'Across token positions',category:'execution',options:[['off','No top-state feedback'],['fbt','Cross-token feedback · Full-bandwidth']]}
  ];
  const settingByKey=key=>settings.find(s=>s.key===key);
  const choiceLabel=(key,value)=>settingByKey(key).options.find(o=>o[0]===value)?.[1]||value;
  const softmax=s=>s.token==='attention';
  function cleanConfig(raw={}){return Object.fromEntries(settings.map(s=>[s.key,s.options.some(o=>o[0]===raw[s.key])?raw[s.key]:defaults[s.key]]));}
  // Keep the user's mixer and FFN selections when comparing loop variants.
  // A damp gate blends two single states. Mini-style messages read block sums.
  const incompatibleWithDamping=rule=>['hc','mhc','ihc','gr','attnres','split','dca','ngpt'].includes(rule);
  function loopSettings(s){
    if(s.execution==='cross-loop')return {...s,residual:softmax(s)&&s.heads!=='mla'&&s.sparsity==='dense'?'split':'attnres',norm:s.norm==='sandwich'?'sandwich':'prenorm'};
    if(s.execution==='glm-loop'&&incompatibleWithDamping(s.residual))return {...s,residual:'add'};
    // A loop override can hide an earlier choice while its prerequisites change.
    // Apply the same fallback to option validation, the selected value and the drawing.
    if(s.residual==='split'&&(!softmax(s)||s.sparsity!=='dense'||s.heads==='mla'))s={...s,residual:'attnres'};
    if(['attnres','split','hc','mhc','ihc'].includes(s.residual)&&!['prenorm','sandwich'].includes(s.norm))s={...s,norm:'prenorm'};
    return s;
  }
  function settingReason(s,key){
    s=loopSettings(s);
    if(s.execution==='cross-loop'&&key==='residual')return (s.residual==='split'?'Three current reads for Q, K and V. ':'One current read. ')+'Pass 2 reads messages separately.';
    if(s.residual==='gr'&&key==='norm')return 'The GR read applies rmsnorm before gating each stream. It replaces the usual prenorm.';
    if(s.residual==='dca'&&!['residual','ffn','activation'].includes(key))return 'DCA uses the paper’s causal MHA and decoder skips here. FFN choices remain configurable; your other choices return when you leave DCA.';
    if(s.residual==='ngpt'&&!['residual','ffn','activation'].includes(key))return 'This sketch uses the nGPT recipe here. FFN architecture and activation remain configurable; other saved choices return when you switch residual connection.';
    if(key==='embeddingSkip'&&(s.residual!=='add'||s.norm!=='prenorm'||s.feedback!=='off'||s.execution!=='untied'))return 'This sketch maps Talkie’s embedding skip with distinct additive-prenorm layers and no cross-token feedback. Your choice is preserved.';
    if(['sparsity','heads','qkScale','attentionGate','value','xsa'].includes(key)&&!softmax(s))return 'Inactive for this recurrent mixer.';
    if(key==='qkScale'&&s.heads==='mla')return 'This sketch keeps the original MLA compressed-cache path; post-expansion Q/K controls are not mapped here.';
    if(key==='value'&&s.heads==='mla')return 'This sketch does not map value shortcuts or K/V ShortConv onto compressed MLA latents.';
    
    if(key==='value'&&['before','both'].includes(s.auxLocal))return 'The ordering of K/V ShortConv and a value shortcut is not mapped here. Choose one for this sketch.';
    if(['shared','latent'].includes(key)&&s.channel!=='moe')return 'Available with routed MoE. Your expert choices are kept when switching back.';
    return '';
  }
  function optionReason(s,key,value){
    s=loopSettings(s);
    if(s.execution==='glm-loop'&&key==='residual'&&incompatibleWithDamping(value))return 'The damp gate here blends two single residual states.';
    if(key==='auxLocal'&&['before','both'].includes(value)&&(!softmax(s)||s.heads==='mla'||s.value!=='none'))return 'K/V filtering is mapped after ordinary attention projections. Use After every sublayer for this combination.';
    
    if(key==='qkScale'&&value==='ngpt'&&s.heads!=='mha')return 'This nGPT component shares a scale vector between each Q/K head pair; its mapping here uses MHA.';
    if(key==='heads'&&value!=='mha'&&s.qkScale==='ngpt')return 'Select another Q/K scale control first; this nGPT head-pair mapping uses MHA.';
    if(key==='activation'&&['gptoss','situ'].includes(value)&&s.ffn!=='glu')return 'This variant modifies both branches. Select Gated Linear Unit first.';
    if(key==='ffn'&&value==='standard'&&['gptoss','situ'].includes(s.activation))return 'Choose ReLU, ReLU², GELU or SiLU before switching to Standard FFN.';
    if(key==='norm'&&value==='ngpt')return s.residual==='ngpt'?'':'Select nGPT under Residual connection to load its coupled recipe.';
    if(key==='norm'&&value==='gr')return s.residual==='gr'?'':'Select Gated Residual to use its built-in rmsnorm.';
    if(key==='residual'&&['ngpt','dca','gr'].includes(value))return '';
    if(key==='residual'&&value==='split'&&(!softmax(s)||s.sparsity!=='dense'||s.heads==='mla'))return 'QKV-split depth reads are mapped for global MHA / MQA / GQA here.';
    if(s.execution!=='cross-loop'&&s.residual==='split'&&((key==='token'&&value!=='attention')||(key==='sparsity'&&value!=='dense')||(key==='heads'&&value==='mla')))return 'Change QKV-split AttnRes first; its separate reads are mapped for global MHA / MQA / GQA.';
    if(key==='residual'&&value!=='add'&&s.norm==='deepnorm')return 'DeepNorm couples a scaled additive skip, postnorm and initialization. Choose another norm placement first.';
    if(key==='norm'&&value==='deepnorm'&&s.residual!=='add')return 'The original DeepNorm recipe is mapped with the additive residual topology.';
    if(key==='norm'&&['postnorm','deepnorm'].includes(value)&&['attnres','split','hc','mhc','ihc'].includes(s.residual))return 'This sketch maps depth-source / multi-stream connections with prenorm or sandwichnorm.';
    if(key==='residual'&&['attnres','split','hc','mhc','ihc'].includes(value)&&!['prenorm','sandwich'].includes(s.norm))return 'Select prenorm or sandwichnorm before this depth-source / multi-stream connection.';
    return '';
  }
  function changeConfig(raw,key,value){
    const state=cleanConfig(raw),field=settingByKey(key);
    if(!field||!field.options.some(o=>o[0]===value))return {state,error:'Unknown setting.'};
    const error=settingReason(state,key)||optionReason(state,key,value);
    return error?{state,error}:{state:{...state,[key]:value},error:''};
  }
  function effectiveConfig(raw){
    const s=loopSettings(cleanConfig(raw));
    s.conv=['before','both'].includes(s.auxLocal)?(s.sparsity==='local'?'static':'dynamic'):'off';
    if(raw.edm2Balance!==undefined)s.edm2Balance=depthFlow.magnitudePreservingCoefficients(raw.edm2Balance).t;
    if(s.residual==='dca')return {...defaults,conv:'off',residual:'dca',ffn:['gptoss','situ'].includes(s.activation)?'glu':s.ffn,activation:s.activation};
    if(s.residual==='ngpt')return {...ngptPreset,conv:'off',ffn:['gptoss','situ'].includes(s.activation)?'glu':s.ffn,activation:s.activation};
    if(Number.isFinite(raw.embeddingRms))s.embeddingRms=raw.embeddingRms;
    if(s.residual==='gr')s.norm='gr';
    else if(['ngpt','gr'].includes(s.norm))s.norm=defaults.norm;
    if(['gptoss','situ'].includes(s.activation))s.ffn='glu';
    // Inactive choices are remembered in UI state, but never drawn as active.
    if(!softmax(s)){s.sparsity=null;s.heads=null;s.qkScale='off';s.attentionGate='off';s.value='none';s.xsa='off';s.conv='off';}
    if(s.heads==='mla'){s.value='none';s.conv='off';s.qkScale='off';}
    if(s.qkScale==='ngpt'&&s.heads!=='mha')s.qkScale='off';
    if(s.value!=='none')s.conv='off';
    if(s.channel!=='moe'){s.shared='off';s.latent='off';}
    if(['before','both'].includes(s.auxLocal)&&s.conv==='off')s.auxLocal=s.auxLocal==='both'?'after':'off';
    if(s.norm==='deepnorm')s.residual='add';
    if(s.residual!=='add'||s.norm!=='prenorm'||s.feedback!=='off'||s.execution!=='untied')s.embeddingSkip='off';
    return s;
  }
  function conceptFor(key,value){
    if(value==null)return null;
    if(key==='token')return value==='attention'?'ga':value;
    if(key==='embeddingNorm')return value==='off'?null:'embedding-norm';
    if(key==='embeddingSkip')return value==='off'?null:'embedding-skip';
    if(key==='auxLocal')return value==='off'?null:'aux-local';
    if(key==='sparsity')return ({dense:'ga',local:'swa',content:'sparse'})[value];
    if(key==='qkScale')return value==='off'?null:({rms:'qk-rms',clip:'qk-clip',ngpt:'qk-ngpt'})[value];
    if(['heads','residual'].includes(key))return value;
    if(key==='execution')return value==='untied'?null:value;
    if(key==='feedback')return value==='off'?null:'fbt';
    if(['attentionGate','conv','shared','latent'].includes(key)&&value==='off')return null;
    if(key==='value'&&value==='none')return null;
    if(key==='xsa')return value==='on'?'xsa':null;
    if(key==='norm')return value==='none'?'prenorm':value;
    return ({attentionGate:'attention-gate',value:value==='none'?'value':value,conv:'conv',channel:value,ffn:value==='glu'?'glu':'mlp',activation:value,shared:'shared',latent:'latent'})[key]||'baseline';
  }
  function configurationSummary(raw){
    const s=effectiveConfig(raw),token=(softmax(s)?choiceLabel('sparsity',s.sparsity):choiceLabel('token',s.token))+(s.heads?' · '+s.heads.toUpperCase():'');
    const parts=[token,ffnType(s).label+' '+(s.channel==='moe'?'MoE':'FFN'),choiceLabel('residual',s.residual),choiceLabel('norm',s.norm)];
    if(s.embeddingNorm==='rms')parts.push('Gain-free RMSNorm on embeddings');
    if(s.embeddingSkip==='talkie')parts.push('Learned initial-embedding skip');
    if(s.auxLocal!=='off')parts.push(choiceLabel('auxLocal',s.auxLocal));
    if(s.residual==='ngpt')parts.push(s.ffn==='glu'&&s.activation==='silu'?'Original nGPT FFN':'Modified FFN · illustrative combination');
    if(s.qkScale!=='off')parts.push(choiceLabel('qkScale',s.qkScale));
    if(s.value!=='none')parts.push(choiceLabel('value',s.value));
    if(s.xsa==='on')parts.push('XSA · after SDPA');
    if(s.attentionGate!=='off')parts.push(choiceLabel('attentionGate',s.attentionGate));
    if(s.conv!=='off')parts.push(s.conv==='dynamic'?'K/V: static + input-dependent taps':'K/V: static taps');if(s.shared==='on')parts.push('Shared experts');if(s.latent==='on')parts.push('Latent routed experts');
    if(s.execution!=='untied')parts.push(({ut:'Shared block',moeut:'Shared A / B group','glm-loop':'Pass-end damp gates','cross-loop':'Cross-loop attention (AttnRes)'})[s.execution]+' · 2 passes (example)');
    if(s.feedback==='fbt')parts.push('Latent feedback across tokens');
    return parts;
  }
  const formula={'embedding-norm':'x₀ = e / sqrt(mean(e²) + eps)',prenorm:'y = x + F(N(x))',postnorm:'y = N(x + F(x))',sandwich:'y = x + N_out(F(N_in(x)))',deepnorm:'y = N(alpha * x + F(x)); paired initialization uses beta',add:'y = x + h',depthscale:'x_next = x + c * h; c = 1/L (code: L_base/L)',dsres:'y_n = sqrt((n - 1) / n) * x + h / sqrt(n)',gated:'y = alpha * x + beta * h; learned, model-specific constraints',edm2:'y = ((1 - t) * x + t * h) / sqrt((1 - t)^2 + t^2)',attnres:'h_read = sum_i softmax(depth_scores)_i * source_i',split:'h_Q, h_K, h_V = three separately weighted depth reads',hc:'r = A_m^T * X; X_next = A_r^T * X + B^T * F(N(r))',dca:'r_Q, r_K, r_V = GRN_Q/K/V(G); a = Attention(N(r_Q), N(r_K), N(r_V)); f = a + FFN(N(r_Q + a))',mhc:'X_next = H_res X + H_post h',ihc:'X_next = X + H_post h',gr:String.raw`\(x=\tfrac14\sum_{i=1}^{4}G_i\odot\widehat R_i\) \(R'_i=R_i+s_i F(x)\)`,value:'V_mix = lambda_1 * V_first + lambda_2 * V_current; output = A_current * V_mix',ripple:'V_l = W_l^V * ((1 - g_l) * embedding + g_l * N(x_l)); g_l = sigmoid(a_l)'};
  // Both sublayers sit on the same side of the shared state.
  const streamFormulas=new Set(['z = H_pre X','Y = H_res X','U = H_post h']);
  function canvas(width,height,label,prefix){
    const shapes=[],edges=[],rails=[];
    const text=(label,x,y,cls='')=>shapes.push(`<text class="${cls}" x="${x}" y="${y}" text-anchor="middle">${esc(label)}</text>`);
    const box=(key,labels,x,y,w,h,tone='orange')=>shapes.push(`<g data-map-node="${key}" class="rsm-node ${tone}"><rect x="${x}" y="${y}" width="${w}" height="${h}" rx="7"/>${labels.map((t,i)=>`<text${streamFormulas.has(t)?' data-math-equation="true"':''} x="${x+w/2}" y="${y+h/2+(i-(labels.length-1)/2)*20+5}" text-anchor="middle">${esc(t)}</text>`).join('')}</g>`);
    const path=(d,tone='orange')=>edges.push(`<path d="${d}" class="rsm-wire ${tone}" fill="none" marker-end="url(#${prefix}-arrow)"/>`);
    const finish=()=>`<svg xmlns="http://www.w3.org/2000/svg" class="rsm-diagram" viewBox="0 0 ${width} ${height}" role="img" aria-label="${esc(label)}"><title>${esc(label)}</title><defs><marker id="${prefix}-arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse"><path d="M 0 0 L 10 5 L 0 10 z" fill="#a66b32"/></marker><linearGradient id="${prefix}-water" gradientUnits="userSpaceOnUse" x1="250" x2="290" y1="0" y2="0"><stop stop-color="#eaa052"/><stop offset=".48" stop-color="#f5c27f"/><stop offset="1" stop-color="#eaa052"/></linearGradient></defs>${rails.join('')}${edges.join('')}${shapes.join('')}</svg>`;
    return {text,box,path,finish,rails,shapes,edges};
  }
  const mhcCenters=[243,261,279,297];
  function readMhcStreams(c,xs,y,mid,top){
    c.path(`M ${xs[0]} ${y} H ${mid} V ${top}`);
    for(const [i,x] of xs.entries())c.edges.push(`<circle data-mhc-tap="${i}" cx="${x}" cy="${y}" r="3.5" fill="#98512d" stroke="white"/>`);
  }
  function diagram(id='baseline'){
    if(id==='embedding-norm')return configuredDiagram({...defaults,embeddingNorm:'rms'});
    if(id==='embedding-skip')return configuredDiagram({...defaults,embeddingSkip:'talkie'});
    if(['hc','dca'].includes(id))return configuredDiagram({...defaults,residual:id});
    const item=items.get(id)||baseline,basic=item.id==='baseline',depth=['attnres','split'].includes(id),gr=id==='gr',multi=['mhc','ihc','gr'].includes(id);
    const ngpt=id==='ngpt',post=['postnorm','deepnorm','ngpt'].includes(id),sandwich=['sandwich','dsres','gated'].includes(id),vpath=['value','ripple'].includes(id);
    const c=canvas(720,840,item.label+': read, mix and write along the residual stream','rsm-main'),{text,box,path}=c;
    const rail=270,x=430,w=250,mid=x+w/2;
    for(const r of multi?[252,264,276,288]:[rail]){
      c.rails.push(`<path d="M ${r} 70 V ${multi?688:755}" class="rsm-stream${multi?' multi':''}" style="stroke:url(#rsm-main-water)"/><path d="M ${r} 70 V ${multi?688:755}" class="rsm-water${multi?' multi':''}"/>`);
    }
    box('embedding',basic?['Token + position','embeddings']:['Token embedding'],165,20,210,50);
    text(depth?'Current block sum':multi?'Parallel state lanes':'Residual stream',136,211,'rsm-stream-title');
    text(multi?'[B, T, streams, C]':'[B, T, C]',136,235,'rsm-small');
    text('Carry state through depth',136,260,'rsm-small');
    if(depth){box('bank',['Stored depth sources'],15,84,195,45,'blue');path('M 270 70 V 78 H 112 V 84','blue');}
    if(vpath)box('v-source',[id==='value'?'First-layer V':'Initial embedding'],15,84,195,45,'blue');
    for(const i of [0,1]){
      const offset=i*300,tap=118+offset,read=140+offset,op=205+offset,branch=280+offset,write=340+offset;
      text(i?'02  CHANNEL MIXING':'01  TOKEN MIXING',555,100+offset,'rsm-section-label');
      text('READ',post?390:354,tap-10,'rsm-action-label rsm-read-label');
      if(multi)readMhcStreams(c,[252,264,276,288],tap,mid,read);
      else path(`M ${rail} ${tap} H ${mid} V ${read}`);
      if(depth){
        box('depth-read'+i,[id==='split'&&!i?'Q / K / V depth reads':'Depth read'],x,read-12,w,35,'blue');
        path(`M 112 129 H 32 V ${read+5} H ${x}`,'blue');
        path(`M ${mid} ${read+23} V ${read+31}`);
        box('read'+i,['Read norm'],x,read+31,w,30,'green');path(`M ${mid} ${read+61} V ${op+12}`);
      }else{
        box('read'+i,[post?'Read state':gr?'rmsnorm + gated mean':multi?'z = H_pre X':basic?'LayerNorm · read':'Read norm'],x,read,w,43,post?'orange':'green');
        path(`M ${mid} ${read+43} V ${op}`);
      }
      let opLabel=basic?(i?'Dense GELU FFN':'Global causal MHA'):(i?'Channel mixer':'Token mixer');
      if(!i&&item.group==='token')opLabel={ga:'Global attention',swa:'Sliding-window attention',sparse:'Sparse attention',kda:'KDA',lightning:'Lightning Attention',mamba:'Mamba',conv:'Mixer + ShortConv','aux-local':'Mixer + ShortConv'}[id];
      const attentionDetail=!i&&(item.group==='kv'||item.group==='value-path');
      if(attentionDetail)opLabel=vpath?'Attention + value residual':id==='attention-gate'?'Gated attention':id==='xsa'?'SDPA -> XSA':item.label;
      if(i&&item.group==='channel')opLabel={mlp:'Dense FFN',glu:'GLU / SwiGLU',moe:'Routed MoE',shared:'Shared + routed experts',latent:'LatentMoE'}[id]||item.label;
      const top=op+(depth?12:0);
      box('mixer'+i,[opLabel,i?'Mix C at each token':'Mix information across T'],x,top,w,56,item.group===(i?'channel':'token')||attentionDetail?'blue':'orange');
      path(`M ${mid} ${top+56} V ${branch}`);
      box('branch'+i,[ngpt?'b = L2(branch output)':gr?'Scalar write per stream':multi?'U = H_post h':sandwich?'Write norm':'Branch output h'],x,branch,w,36,ngpt||multi||sandwich?'green':'orange');
      if(gr)path(`M ${x} ${read+22} H 370 V ${branch+18} H ${x}`,'green');
      path(`M ${mid} ${branch+36} V ${write} H ${multi?296:300}`);
      box('write'+i,[ngpt?'h + alpha * (b - h)':'+'],ngpt?170:244,write-23,ngpt?200:52,46,ngpt?'green':'orange');
      text('WRITE',ngpt?104:180,write+7,'rsm-action-label rsm-write-label');
      if(post)box('postnorm'+i,[ngpt?'L2 · unit sphere':'Stream norm'],193,write+35,154,36,'green');
      if(multi)box('stream-mix'+i,[gr?'Identity':id==='ihc'?'Y = X':'Y = H_res X'],215,branch-10,110,38,'green');
      if(id==='deepnorm')box('skip-scale'+i,['* alpha'],210,branch-10,120,38,'purple');
      if(id==='depthscale')box('output-scale'+i,['* 1/L'],335,write-18,140,36,'purple');
      if(id==='edm2'){box('skip-scale'+i,['* 0.919'],185,branch-10,170,38,'purple');box('output-scale'+i,['* 0.394'],335,write-18,140,36,'purple');}
      if(['dsres','gated'].includes(id)){
        box('skip-scale'+i,[id==='dsres'?'* sqrt((n-1)/n)':'* alpha'],185,branch-10,170,38,id==='dsres'?'purple':'green');
        // Scaling follows the branch norm, before residual addition.
        box('output-scale'+i,[id==='dsres'?'* 1/sqrt(n)':'* beta'],335,write-18,140,36,id==='dsres'?'purple':'green');
      }
      if(vpath&&!i)path(`M 112 129 V 193 H 405 V ${top+28} H ${x}`,'blue');
    }
    if(depth){path('M 112 129 H 32 V 715 H 165','blue');box('output',['Final depth read'],165,695,210,40,'blue');path('M 270 735 V 750');}
    else if(multi){
      box('final-read',[gr?'Final GR read':'Read four streams'],165,688,210,32,'green');
      if(gr)path('M 270 720 V 795');
      else{path('M 270 720 V 735');box('output',['Final norm'],165,735,210,40,'green');}
    }
    else box('output',[post?'Final state':basic?'Final LayerNorm':'Final norm'],165,735,210,40,post?'orange':'green');
    if(depth)box('final-norm',['Final norm'],165,750,210,32,'green');
    if(!gr)path(`M 270 ${depth?782:775} V 795`);
    box('head',['LM head'],165,795,210,37);
    text('Repeat through depth',555,730,'rsm-small');
    if(depth)text('Read existing sources, then write',555,753,'rsm-small');
    else text(multi?'Each write updates four streams':'Both branches preserve [B, T, C]',555,753,'rsm-small');
    return c.finish();
  }
  function gateShape(kind){return kind==='shared'?'[B, T, 1, d_head]':kind==='headwise'?'[B, T, H, 1]':'[B, T, H, d_head]';}
  function gateExample(kind='on'){
    const context=[[1.2,-.8,.6,1],[-.7,1.1,.9,-.4]];
    const gates=kind==='shared'?[[.01,.8,.1,.95],[.01,.8,.1,.95]]:kind==='headwise'?[[.02,.02,.02,.02],[.9,.9,.9,.9]]:[[.01,.8,.1,.95],[.9,.02,.7,.1]];
    return {context,gates,output:context.map((head,h)=>head.map((z,c)=>z*gates[h][c]))};
  }
  function attentionGatePreview(config){
    const s=effectiveConfig(config);if(!softmax(s)||s.attentionGate==='off')return '';
    const kind=s.attentionGate,source=s.xsa==='on'?'XSA':'SDPA',{context,gates,output}=gateExample(kind);
    const shared=kind==='shared',headwise=kind==='headwise';
    const meaning=shared?'One channelwise vector, shared by both heads.':headwise?'One scalar per head, shared by all channels in that head.':'One gate per head and channel (e.g. Muse Glimmer).';
    const fmt=x=>x.toFixed(3).replace(/0+$/,'').replace(/\.$/,'');
    let cells='';
    for(let h=0;h<2;h++){
      const top=26+h*113;
      cells+=`<text x="6" y="${top}" class="rsm-gate-head">Head ${h+1}</text>`;
      for(const [r,label,values,tone] of [[0,source+' z',context[h],'context'],[1,'Sigmoid g',gates[h],'sigmoid'],[2,'z * g',output[h],'product']]){
        const y=top+10+r*27;cells+=`<text x="6" y="${y+17}" class="rsm-gate-label">${label}</text>`;
        values.forEach((value,c)=>{const x=80+c*52;cells+=`<g data-gate-row="${tone}" data-gate-head="${h}" data-gate-channel="${c}"><rect x="${x}" y="${y}" width="48" height="23" rx="3" class="rsm-gate-cell ${tone}${tone==='product'&&gates[h][c]<=.02?' suppressed':''}"/><text x="${x+24}" y="${y+16}">${fmt(value)}</text></g>`;});
      }
    }
    return `<figure class="rsm-gate-preview" data-gate-kind="${kind}"><figcaption>${esc(choiceLabel('attentionGate',kind))}</figcaption><p>${meaning}</p><code>g: ${gateShape(kind)}<br>z_gated = z * broadcast(g)</code><svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 292 244" role="img" aria-label="Two attention heads with four channels each: ${source} output, sigmoid gates, and gated output"><title>Same ${source} outputs, different gate-sharing patterns</title>${cells}</svg><p>Same z in all three examples. Small gates suppress information toward 0; a finite sigmoid does not produce exact zeros. Gating precedes Merge heads and W_O.</p><details class="rsm-head-evidence"><summary>Sources &amp; scope</summary><p>Illustrative values for one token; B = T = 1, H = 2, d_head = 4. Bias omitted. Gate shapes describe broadcasting, not projection parameter counts. <a href="https://arxiv.org/pdf/2505.06708#page=2" target="_blank" rel="noopener">Gated Attention · Fig. 1 (PDF p.2), section 2.2 and Table 1</a>: G1 rows 12 (Head-Shared), 10 (Headwise), and 5 (Elementwise).</p></details></figure>`;
  }
  function gateDiagram(kind='on',xsa=false){
    const c=canvas(660,545,'SDPA output gating: an input-dependent sigmoid gate acts before output projection','rsm-gate'),{text,box,path}=c;
    box('gate-input',['Attention input u'],180,12,300,44);
    path('M 330 56 V 73 H 155 V 95');path('M 330 73 H 510 V 95','green');
    box('qkv',['Q / K / V projections'],20,95,270,46);
    box('gate-projection',['Gate projection: u W_g'],380,95,260,46,'green');
    path('M 155 141 V 178');path('M 510 141 V 178','green');
    box('sdpa',xsa?['SDPA(Q, K, V)','then XSA with own V']:['SDPA(Q, K, V)'],20,178,270,50,'blue');
    box('sigmoid',['Sigmoid'],380,178,260,50,'purple');
    text('[B, T, H, d_head]',155,253,'rsm-small');
    text(gateShape(kind),510,253,'rsm-small');
    path('M 155 228 V 287 H 330 V 305');path('M 510 228 V 287 H 330','green');
    box('gate-product',['Elementwise product'],180,305,300,44,'green');
    path('M 330 349 V 375');box('gate-concat',['Merge heads: [B, T, H * d_head]'],140,375,380,44);
    path('M 330 419 V 445');box('gate-output',['Output projection W_O'],180,445,300,44);
    text('Output: [B, T, C]',330,520,'rsm-small');
    return c.finish();
  }
  // Binary visibility examples, not attention weights or measured indexer output.
  function maskCells(kind,size=9){
    return Array.from({length:size},(_,q)=>Array.from({length:size},(_,k)=>{
      if(k>q)return false;
      if(kind==='local')return q-k<3;
      if(kind==='content')return Array.from({length:q+1},(_,j)=>j).sort((a,b)=>((a*13+q*7+a*q*3)%23)-((b*13+q*7+b*q*3)%23)||a-b).slice(0,3).includes(k);
      return true;
    }));
  }
  function attentionMaskPreview(raw){
    const s=effectiveConfig(raw);if(!softmax(s))return '';
    const kind=s.sparsity,cells=maskCells(kind),label={dense:'Global causal',local:'SWA · example window = 3',content:'Content-selected · example top-3'}[kind];
    const grid=cells.flatMap((row,q)=>row.map((allowed,k)=>`<rect data-mask-cell="${q},${k}" data-allowed="${allowed}" x="${40+k*16}" y="${20+q*16}" width="15" height="15" fill="${allowed?'#3b78a7':'#e8eef1'}"/>`)).join('');
    const ticks=[0,4,8].map(i=>`<text x="${48+i*16}" y="180" text-anchor="middle">${i}</text><text x="32" y="${32+i*16}" text-anchor="end">${i}</text>`).join('');
    return `<figure class="rsm-mask-example"><figcaption>${esc(label)}</figcaption><svg xmlns="http://www.w3.org/2000/svg" class="rsm-mask-plot" data-sparsity-example="${kind}" viewBox="0 0 200 206" role="img" aria-label="${esc(label)} attention mask; rows are query positions, columns are key positions; blue means allowed"><title>${esc(label)} attention mask</title>${grid}${ticks}<text class="rsm-mask-axis" x="112" y="201" text-anchor="middle">Key position</text><text class="rsm-mask-axis" transform="translate(13 92) rotate(-90)" text-anchor="middle">Query position</text></svg><p class="rsm-mask-legend"><span>Blue: allowed</span><span>Gray: masked</span></p>${kind==='content'?'<p class="rsm-mask-caption">Illustrative query-dependent selection.</p>':''}</figure>`;
  }
  // Fixed scores with a causal mask isolate the effect of a scalar QK multiplier.
  const attentionScoreExample=Object.freeze([
    [1.8,.4,-.5,.8,-1],[-.7,1.5,.3,-.1,.9],[.2,.1,0,.3,-.2],
    [1,-.6,.7,-.3,1.7],[-.4,.6,1.4,.2,-.8]
  ].map(row=>Object.freeze(row)));
  function rowwiseAttentionProbabilities(scores=attentionScoreExample,scale=1){
    if(!Number.isFinite(scale)||scale<0)throw new RangeError('QK scale must be nonnegative.');
    if(!scores.length||!scores[0].length||scores.some(row=>row.length!==scores[0].length||row.some(x=>!Number.isFinite(x))))throw new RangeError('Scores must form a finite, nonempty matrix.');
    return scores.map((row,q)=>{
      const max=Math.max(...row.slice(0,q+1)),weights=row.map((x,k)=>k>q?0:Math.exp((x-max)*scale)),sum=weights.reduce((a,b)=>a+b,0);
      return weights.map(x=>x/sum);
    });
  }
  function attentionMapGraph(kind='scores',scale=1){
    const probability=kind==='probabilities',values=probability?rowwiseAttentionProbabilities(attentionScoreExample,scale):attentionScoreExample;
    const label=probability?'Causal row-wise softmax probabilities':'QK scores with a causal mask';
    const color=value=>{
      const t=Math.min(1,probability?value:Math.abs(value)/2),target=!probability&&value<0?[180,91,47]:[32,91,141];
      return `rgb(${[247,250,252].map((v,i)=>Math.round(v+(target[i]-v)*t)).join(',')})`;
    };
    const cells=values.flatMap((row,q)=>row.map((v,k)=>{
      const masked=k>q,printed=masked?(probability?'0':'−∞'):probability?(v>0&&v<.005?'<.01':v.toFixed(2)):v.toFixed(1);
      const description=masked?'future key masked; logit −∞; probability 0':probability?'probability '+v.toFixed(5):'score '+v.toFixed(1)+'; scaled score '+(v*scale).toFixed(2);
      return `<g data-attention-map-cell="${q},${k}" data-masked="${masked}" data-value="${masked&&!probability?'masked':v}"><title>Query ${q+1}, key ${k+1}: ${description}</title><rect x="${28+k*27}" y="${28+q*27}" width="26" height="26" rx="2" fill="${masked?'#e4e8eb':color(v)}"/><text x="${41+k*27}" y="${44+q*27}" text-anchor="middle" style="fill:${masked?'#7e8991':(probability?v:Math.abs(v)/2)>.62?'#fff':'#24435a'}">${esc(printed)}</text></g>`;
    })).join('');
    const ticks=Array.from({length:5},(_,i)=>`<text x="${41+i*27}" y="23" text-anchor="middle">${i+1}</text><text x="22" y="${44+i*27}" text-anchor="end">${i+1}</text>`).join('');
    const legend=Array.from({length:27},(_,i)=>`<rect x="${28+i*5}" y="172" width="5" height="6" fill="${color(probability?i/26:-2+4*i/26)}"/>`).join('');
    return `<svg xmlns="http://www.w3.org/2000/svg" class="rsm-score-map" data-attention-map="${probability?'probabilities':'scores'}" viewBox="0 0 177 194" role="img" aria-label="${label}; 5 queries by 5 keys${probability?'; QK scale '+scale.toFixed(2)+'; each row sums to one':''}"><title>${label}</title><text x="95" y="10" text-anchor="middle">Key</text><text transform="translate(9 95) rotate(-90)" text-anchor="middle">Query</text>${ticks}${cells}${legend}<text x="28" y="190">${probability?'0':'-2'}</text><text x="95" y="190" text-anchor="middle">${probability?'Probability':'0'}</text><text x="163" y="190" text-anchor="end">${probability?'1':'+2'}</text></svg>`;
  }
  // Ratios to sqrt(d): RMSNorm then scalar gain, versus scalar gain then clipping.
  // The illustration chooses cap c = sqrt(d); epsilon is omitted and zero stays zero.
  const qkNormExample=Object.freeze({dimension:64,cap:8,gains:Object.freeze([1,1.5])});
  function qkNormResponse(inputRatio,gain=1){
    if(!Number.isFinite(inputRatio)||inputRatio<0)throw new RangeError('The input norm must be nonnegative.');
    if(!Number.isFinite(gain)||gain<=0)throw new RangeError('The example gain must be positive.');
    return {normalized:inputRatio===0?0:gain,clipped:Math.min(gain*inputRatio,1)};
  }
  function qkNormGraph(inputRatio=.5,mode='off'){
    const {cap,gains}=qkNormExample,x=v=>42+v*92,y=v=>163-v*48,colors=['#28775c','#3266b4'];
    const ticks=[0,1,2].map(v=>`<text x="${x(v)}" y="181" text-anchor="middle">${v*cap}</text>`).join('')+[0,1,1.5,2].map(v=>`<text x="34" y="${y(v)+4}" text-anchor="end">${v*cap}</text>`).join('');
    const curves=gains.map((gain,i)=>{
      const {normalized,clipped}=qkNormResponse(inputRatio,gain),color=colors[i];
      return `<path data-qk-curve="rms" data-gain="${gain}" d="M${x(0)} ${y(gain)} H${x(2.5)}" fill="none" stroke="${color}" stroke-width="3"/><path data-qk-curve="clip" data-gain="${gain}" d="M${x(0)} ${y(0)} L${x(1/gain)} ${y(1)} H${x(2.5)}" fill="none" stroke="${color}" stroke-width="2" stroke-dasharray="${i?'3 5':'8 5'}"/><circle cx="${x(0)}" cy="${y(gain)}" r="3.5" fill="#fff" stroke="${color}"/><circle data-qk-output="rms" data-gain="${gain}" data-l2="${normalized*cap}" cx="${x(inputRatio)}" cy="${y(normalized)}" r="5" fill="#fff" stroke="${color}" stroke-width="2"/><circle data-qk-output="clip" data-gain="${gain}" data-l2="${clipped*cap}" cx="${x(inputRatio)}" cy="${y(clipped)}" r="3" fill="${color}"/><text x="${x(2.5)-3}" y="${y(gain)-7}" text-anchor="end" style="fill:${color}">gain ${gain.toFixed(1)}</text>`;
    }).join('');
    const inklingCap=Math.sqrt(512),refY=y(inklingCap/cap);
    const inklingRule=`<g data-qk-reference="inkling2-small" data-cap="${inklingCap}" style="color:var(--accent,#8b5124)">
      <path d="M${x(0)} ${refY} H${x(2.5)}" fill="none" stroke="currentColor" stroke-width="2" stroke-dasharray="7 3 1.5 3"/>
      <text x="36" y="${refY+4}" text-anchor="end" style="fill:currentColor;font-size:11px">${inklingCap.toFixed(2)}</text>
      <text x="${x(0)+5}" y="${refY-7}" style="fill:currentColor;font-weight:650">Inkling 2 Small · Q/K cap · d = 128</text>
    </g>`;
    return `<svg xmlns="http://www.w3.org/2000/svg" class="rsm-temperature-plot" data-qk-norm-example="${esc(mode)}" viewBox="0 -24 300 232" role="img" aria-label="64-dimensional example; input L2 norm ${(inputRatio*cap).toFixed(2)}. RMSNorm then gain 1.0 or 1.5 gives L2 norm 8 or 12 for nonzero input. Example cap 8. Inkling 2 Small reference cap ${inklingCap.toFixed(2)} for 128-dimensional heads."><title>Q/K RMSNorm then gain versus gain then L2 clipping</title><text x="42" y="-7">Output L2 norm · example d = 64</text><path d="M42 10 V163 H280" fill="none" stroke="#aabac3"/><path d="M${x(0)} ${y(0)} L${x(2.5)} ${y(2.5)}" stroke="#cbd3d7" stroke-dasharray="3 4"/><path d="M${x(inputRatio)} 35 V163" stroke="#aabac3" stroke-dasharray="2 4"/>${inklingRule}${curves}<circle cx="${x(0)}" cy="${y(0)}" r="3" fill="#637682"/>${ticks}<text x="160" y="202" text-anchor="middle">Input L2 norm</text></svg>`;
  }
  function qkNormResult(inputRatio){return qkNormExample.gains.map(g=>{const r=qkNormResponse(inputRatio,g);return `gain ${g.toFixed(1)}: RMSNorm ${(r.normalized*qkNormExample.cap).toFixed(2)}, clip ${(r.clipped*qkNormExample.cap).toFixed(2)}`;}).join(' · ');}
  function qkNgptComparison(){return `<p class="rsm-comparison-highlight"><strong>L2-based Q/K magnitude control.</strong> Inkling 2 Small: learned Q scale -&gt; L2 clipping; K is clipped without a gain. Smaller vectors stay inside the ball. <a href="${ngptEvidence.paper}" target="_blank" rel="noopener">nGPT</a>: unit-L2 normalization of Q/K -&gt; learned feature scale. Only the normalized intermediate has unit L2; the scaled Q/K need not. Inkling's cap precedes its extra global Q scale. This connection concerns Q/K activations, not adoption of nGPT's full training recipe.</p>`;}
  function attentionScalePreview(raw,scale=1,inputRatio=.5){
    const s=effectiveConfig(raw);if(!softmax(s))return '';
    const {cap}=qkNormExample;
    return `<div class="rsm-scale-demo"><figure><figcaption>Attention temperature</figcaption><p class="rsm-temperature-note">(Q/K RMSNorm gains can control attention temperature. This is clearest with one positive scalar per head. <a href="https://github.com/talkie-lm/talkie/blob/main/src/talkie/model.py#L43-L49" target="_blank" rel="noopener">Talkie’s Q gain after gain-free Q/K RMSNorm</a> starts at 1 and can change sign. Positive gains act as inverse temperatures. Channelwise gains can also change direction.)</p><label class="rsm-demo-control"><span>QK scale factor s <output data-qk-scale-value>${scale.toFixed(2)}</output></span><input data-qk-scale-factor type="range" min="0" max="8" step="0.01" value="${scale}" aria-label="Illustrative QK score scale factor"></label><p class="rsm-demo-formula">P = softmax_row(s * S + M)<br>Temperature T = 1/s = <output data-equivalent-temperature>${scale===0?'∞':(1/scale).toFixed(2)}</output></p><div class="rsm-attention-map-pair"><div class="rsm-attention-map-card"><strong>QK scores + causal mask</strong><div data-qk-score-map>${attentionMapGraph('scores',scale)}</div></div><div class="rsm-attention-map-card"><strong>Probabilities P</strong><div data-qk-probability-map>${attentionMapGraph('probabilities',scale)}</div></div></div><p>Starts at <strong>s = 1</strong>: unit gain / no extra QK scaling. S includes the usual 1/sqrt(head_dim).<br>Larger s: sharper rows. At s = 0, only allowed keys share probability equally.<br>M is 0 for past/current keys and −∞ for future keys. Gray cells are masked. Each row sums to 1; displayed values are rounded. Color scales stay fixed.</p></figure><figure><figcaption>Conventional Q/K RMSNorm with gain vs L2 clipping</figcaption><label class="rsm-demo-control"><span>Input L2 norm <output data-input-norm-value>${(inputRatio*cap).toFixed(2)}</output></span><input data-qk-input-norm type="range" min="0.4" max="20" step="0.4" value="${inputRatio*cap}" aria-label="Illustrative input L2 norm in 64 dimensions"></label><div data-qk-norm-graph>${qkNormGraph(inputRatio,s.qkScale)}</div><p class="rsm-norm-legend"><span class="gain-one">RMSNorm, gain 1.0</span><span class="gain-one-five">RMSNorm, gain 1.5</span><span class="gain-one is-clipped">Clip, gain 1.0</span><span class="gain-one-five is-clipped">Clip, gain 1.5</span></p><p class="rsm-norm-results" data-norm-result data-math-skip>Output L2 · ${qkNormResult(inputRatio)}</p><p>Solid: RMSNorm then gain. Dashed: gain then L2 clipping at c = 8. Both clipped curves share the same cap; the gray diagonal shows unchanged norm. Scalar gains are illustrative; channelwise gains can also change direction.</p><div class="rsm-norm-equations"><div data-qk-formula="rms"><strong>Conventional Q/K RMSNorm with gain</strong><code>rms(x) = x / sqrt(mean(x^2) + eps)<br>q' = rms(q) * g_Q<br>k' = rms(k) * g_K</code><p><strong>Unit RMS is not unit L2.</strong> For nonzero x, ignoring epsilon: RMS(rms(x)) = 1 and ||rms(x)||_2 = sqrt(d). With a positive scalar gain g, these become g and g * sqrt(d). Here d = 64: gain 1.0 gives RMS 1, L2 8; gain 1.5 gives RMS 1.5, L2 12.</p></div><div data-qk-formula="clip"><strong>L2 clipping (e.g. Inkling 2 Small)</strong><code>C_c(x) = x / max(1, ||x||_2 / c)<br>q' = C_c(g_Q * q)<br>k' = C_c(k)</code><p>||C_c(x)||_2 = min(||x||_2, c)</p></div></div><p>g_Q and g_K are learned gains; * is elementwise. d is the head dimension; c &gt; 0 is the clipping cap. Inkling scales Q before clipping and uses no K gain.</p>${qkNgptComparison()}</figure><figure class="rsm-scale-order"><figcaption>Scale order matters</figcaption><p><b>scale -&gt; norm or cap</b><br>For a positive scalar a, N(a * x) = N(x): normalization cancels its magnitude (ignoring eps). With clipping, C_c(a * x) = min(a * r, c) * x / r, where r = ||x||_2. The scale matters below the cap; once a * r exceeds c, the output is c * x / r.<br>A channelwise gain g generally changes direction. N(g * x) and C_c(g * x) keep that changed direction; controlling length does not undo feature reweighting.</p><p><b>norm or cap -&gt; scale</b><br>a * N(x) sets the final length. a * C_c(x) has norm a * min(r, c), which can exceed c. A channelwise g changes both direction and length after normalization or clipping, so the original output-norm constraint no longer holds.</p><p>N means unit-L2 or gain-free RMS normalization; a &gt; 0, c &gt; 0, x is nonzero. A single scalar can act as attention temperature; channelwise gains also reweight features.</p><details class="rsm-head-evidence"><summary>Scope</summary><p>The plot uses d = 64 and an illustrative cap c = sqrt(d) = 8. Gain-free RMSNorm targets L2 norm sqrt(head_dim); unit-L2 normalization targets 1. Gains 1.0 and 1.5 are scalar examples, not measured checkpoint values. Epsilon is ignored; zero remains zero. Inkling applies a channelwise Q gain before clipping, so the scalar curves isolate only magnitude behavior. The orange line marks the <a href="https://huggingface.co/thinkingmachines/Inkling-2-Small/blob/1df2d97d45210d94f781f42a6521392e5a539e46/config.json#L26" target="_blank" rel="noopener">Inkling 2 Small Q/K cap</a> of √512 ≈ 22.63 at d = 128, before any position-dependent Q scaling.</p></details></figure></div>`;
  }
  const cacheLengths=[1024,4096,8192,16384,32768,65536,131072],defaultCacheLength=8192;
  // Table 1 counts elements across L layers, for one sequence with T retained tokens.
  // H, d, c, r and L follow §3.1.2. G is an illustrative GQA baseline.
  function cacheRows(T){
    const {H,d,c,r,L,G}=headEvidence.example;
    return [
      ['mha','2THdL',2*H*d],
      ['gqa','2TGdL',2*G*d],
      ['mqa','2TdL',2*d],
      ['mla','T(c + r)L',c+r]
    ].map(([id,expression,perLayer])=>({id,expression,perLayer,elements:T*L*perLayer,bytes:2*T*L*perLayer}));
  }
  function cacheBody(kind,T){
    return cacheRows(T).map(({id,expression,bytes})=>{
      const unit=bytes>=2**30?'GiB':'MiB',size=bytes/(unit==='GiB'?2**30:2**20);
      return `<tr data-cache-method="${id}"${id===kind?' aria-current="true"':''}><th scope="row">${id.toUpperCase()}</th><td>${expression}</td><td>${Number(size.toFixed(2))} ${unit}</td></tr>`;
    }).join('');
  }
  function cacheTable(kind,T){
    const {H,d,c,r,L,G}=headEvidence.example;
    return `<div class="rsm-cache">
      <label><span>Sequence length T</span><select data-cache-length aria-label="Sequence length in cached tokens">${cacheLengths.map(t=>`<option value="${t}"${t===T?' selected':''}>${t.toLocaleString('en-US')}</option>`).join('')}</select></label>
      <table><caption>KV cache · one sequence · BF16</caption>
        <thead><tr><th scope="col">Method</th><th scope="col">Elements</th><th scope="col">Memory</th></tr></thead>
        <tbody data-cache-body aria-live="polite">${cacheBody(kind,T)}</tbody>
      </table>
      <p>All four use O(T) space at fixed dimensions. Only the storage per token changes.</p>
      <p>DeepSeek-V2 dimensions · L = ${L} layers, H = ${H} heads, d = ${d} per head. GQA uses G = ${G} groups in this example.</p>
      <p>MLA stores c + r = ${c} + ${r} = ${c+r} values per token per layer, equivalent to 2.25 KV heads.</p>
    </div>`;
  }
  function attentionHeadPreview(raw,T=defaultCacheLength){
    const s=effectiveConfig(raw);if(!softmax(s))return '';
    const kind=s.heads,mla=kind==='mla',count=kind==='mqa'?1:kind==='gqa'?4:8;
    // Figure 3 places Q below K and V. Match heads vertically, hatch only stored vectors.
    const pitch=mla?21:37,xs=Array.from({length:8},(_,i)=>(mla?35:41)+i*pitch);
    const group=xs.length/count,kvXs=Array.from({length:count},(_,i)=>xs[i*group]+(group-1)*pitch/2);
    const labels=[],cells=[],lines=[];
    const text=(v,x,y,cls='')=>labels.push(`<text x="${x}" y="${y}" class="${cls}" text-anchor="middle">${esc(v)}</text>`);
    const hatch='rsm-hatch-'+kind,arrow='rsm-latent-arrow';
    const defs=`<defs><pattern id="${hatch}" width="5" height="5" patternUnits="userSpaceOnUse"><rect width="5" height="5" fill="#daecfa"/><path d="M-1 1L4 6 M3 0L6 3" stroke="#326493" stroke-width="1.4"/></pattern>
      <marker id="${arrow}" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="4" markerHeight="4" orient="auto"><path d="M0 0L8 4L0 8Z" fill="#3776aa"/></marker></defs>`;
    const vector=(name,i,x,y,stored)=>cells.push(`<rect data-head-cell="${name}" data-head-index="${i}" x="${x-6}" y="${y}" width="12" height="34" rx="2" fill="${stored?'url(#'+hatch+')':name==='Q'?'#fff0d5':'#e1effb'}" stroke="${name==='Q'?'#a06928':'#28547c'}" stroke-width="1.5"/>`);
    const vY=25,kY=92,qY=159;
    for(const [name,y] of [['V',vY],['K',kY],['Q',qY]])text(name,12,y+22);
    xs.forEach((x,i)=>{
      vector('Q',i,x,qY,false);
      const j=Math.floor(i/group);
      lines.push(`<path data-head-link="${i}:${j}" d="M ${x} ${qY} L ${kvXs[j]} ${kY+34}"/>`);
    });
    kvXs.forEach((x,i)=>{
      vector('K',i,x,kY,!mla);vector('V',i,x,vY,!mla);
      lines.push(`<path d="M ${x} ${vY+34} V ${kY}"/>`);
    });
    if(mla){
      text('Cache',291,15,'rsm-head-small');
      const {c,r}=headEvidence.example;
      // The latent maps to content K and V. Only the keys receive the shared RoPE part.
      cells.push(`<g data-mla-preview="latent"><rect x="280" y="28" width="22" height="65" rx="3" fill="url(#${hatch})" stroke="#28547c" stroke-width="1.5"/></g>
        <g data-mla-preview="rope-key"><rect x="280" y="147" width="22" height="15" rx="2" fill="url(#${hatch})" stroke="#28547c" stroke-width="1.5"/></g>`);
      text('KV latent',291,111,'rsm-head-small');text(String(c),291,128,'rsm-head-number');
      text('RoPE key',291,180,'rsm-head-small');text(String(r),291,197,'rsm-head-number');
      const project=(d,name)=>lines.push(`<path class="rsm-head-project" data-mla-link="${name}" d="${d}" marker-end="url(#${arrow})"/>`);
      for(const [key,y,source] of [['v',vY,45],['k',kY,77]]){
        const label=key.toUpperCase()+' up proj';
        text(label,224,y+5,'rsm-head-projection');
        project(`M 280 ${source} H 255 V ${y+17} H 193`,'latent-to-'+key);
        cells.push(`<g data-mla-preview="${key}-up"><path d="M 247 ${y+14} V ${y+20} L 207 ${y+27} V ${y+7} Z" fill="#aed0ed" stroke="#4983b4"/></g>`);
        xs.forEach((x,i)=>lines.push(`<path class="rsm-head-fan" data-mla-link="${key}-${i}" d="M 193 ${y+17} H 189 V ${y-6} H ${x} V ${y}"/>`));
      }
      project('M 280 154 H 229 V 121 H 193','rope-key-to-k');
      text('Shared',228,171,'rsm-head-projection');
    }
    const title=mla?'One KV latent → eight K/V pairs':`8 Q heads · ${count} K + ${count} V heads`;
    return `<figure class="rsm-head-example"><figcaption>${esc(title)}</figcaption>
      <svg xmlns="http://www.w3.org/2000/svg" class="rsm-head-plot" data-head-example="${kind}" viewBox="0 0 332 206" role="img" aria-label="${esc(kind.toUpperCase()+': '+title)}">
        <title>${mla?'The latent supplies all content keys and values. One RoPE key is shared by all heads.':'Dotted lines connect each query to its key and value head.'}</title>
        ${defs}<g class="rsm-head-links">${lines.join('')}</g>${cells.join('')}${labels.join('')}
      </svg>
      <p class="rsm-head-caption"><span class="rsm-cache-key">Cached per token</span> · 8 query heads shown for clarity.</p>
      ${mla?'<p class="rsm-head-caption">Each head has its own K and V projections. The shared RoPE key joins K only. Q stays out of the cache.</p>':''}
      ${cacheTable(kind,T)}
      <details class="rsm-head-evidence"><summary>Sources &amp; scope</summary><p>DeepSeek-V2 · <a href="${headEvidence.pdf}#page=5" target="_blank" rel="noopener">Fig. 2, p. 5</a> · <a href="${headEvidence.pdf}#page=7" target="_blank" rel="noopener">Fig. 3, p. 7</a> · <a href="${headEvidence.pdf}#page=8" target="_blank" rel="noopener">RoPE key, p. 8</a> · <a href="${headEvidence.pdf}#page=9" target="_blank" rel="noopener">Table 1, p. 9</a> · <a href="${headEvidence.pdf}#page=12" target="_blank" rel="noopener">§3.1.2, p. 12</a>.</p><p>Table 1 multiplied by T at 2 bytes per element. These full-history baselines exclude allocator overhead and indexer state. T counts retained tokens, which can be capped by a sliding window. Shapes are schematic.</p>${mla?'<p>For clarity the diagram expands K and V. Absorbed inference can fold their up projections into Q and O and need not materialize expanded K/V.</p>':''}</details>
    </figure>`;
  }
  function drawMask(c,kind,x,y){
    const cells=maskCells(kind),size=8;
    c.shapes.push(`<g data-mask-pattern="${kind}" aria-label="${esc(choiceLabel('sparsity',kind))}; rows are queries, columns are keys; blue means allowed">${cells.flatMap((row,q)=>row.map((on,k)=>`<rect data-mask-cell="${q},${k}" data-allowed="${on}" x="${x+k*size}" y="${y+q*size}" width="7" height="7" fill="${on?'#3b78a7':'#e8eef1'}"/>`)).join('')}</g>`);
    c.text('Key',x+36,y-6,'rsm-small');c.text('Q',x-10,y+40,'rsm-small');
    c.text(kind==='local'?'Example: w=3':kind==='content'?'Example: top-3':'Causal visibility',x+36,y+88,'rsm-small');
  }
  // Fig. 2 and equations (9)–(19). The cache contains just the two marked tensors.
  // This view expands content K/V to explain what the absorbed projections represent.
  const mlaUpOffset=156,mlaConcatHeight=56;
  function drawMlaProjections(c,y){
    const {box,path}=c;
    const down=(id,name,x,w)=>box(id,[name],x,y,w,34,'blue mla-down compact');
    down('q-down','Q down proj',405,110);
    down('k-rope-projection','Position K proj',530,124);
    down('kv-down','KV down proj',675,124);
    for(const [id,x,w,center] of [['q',405,110,460],['k',530,124,592],['kv',675,124,737]]){
      path(`M ${center} ${y+34} V ${y+46}`);
      if(id==='k')box('k-rope',['RoPE'],x,y+46,w,28,'purple compact');
      else box(id+'-latent-norm',['rmsnorm'],x,y+46,w,28,'green compact');
      path(`M ${center} ${y+74} V ${y+88}`);
    }
    box('q-latent',['Q latent','1,536'],405,y+88,110,44,'orange compact');
    box('k-rope-cache',['Shared key','64 cached'],530,y+88,124,44,'blue mla-cache compact');
    box('kv-latent',['KV latent','512 cached'],675,y+88,124,44,'blue mla-cache compact');
    const up=y+mlaUpOffset;
    path(`M 460 ${y+132} V ${up}`);
    path(`M 737 ${y+132} V ${up}`,'blue');
    path(`M 737 ${y+144} H 592 V ${up}`,'blue');
    c.edges.push(`<circle cx="737" cy="${y+144}" r="3" fill="#3776aa"/>`);
    box('q-projection',['Q up proj'],405,up,110,34,'blue mla-up compact');
    box('k-projection',['K up proj'],536,up,112,34,'blue mla-up compact');
    box('v-projection',['V up proj'],675,up,124,34,'blue mla-up compact');
    // Kʳ bypasses the K projection and is concatenated after head splitting.
    path(`M 556 ${y+132} V ${y+144} H 525 V ${up+109} H 536`,'blue');
  }
  function mixerHeight(s){return softmax(s)?344+(s.xsa==='on'?88:0)+(s.qkScale!=='off'?82:0)+(s.heads==='mla'?mlaUpOffset+mlaConcatHeight:0)+(s.sparsity==='content'?164:0)+(s.conv!=='off'||s.value!=='none'?66:0):s.token==='kda'?396:s.token==='mamba'?360:312;}
  function drawMixer(c,s,y){
    const {box,path,text}=c,mid=600,h=mixerHeight(s),attn=softmax(s);
    c.rails.push(`<rect x="400" y="${y}" width="${s.xsa==='on'?440:420}" height="${h}" rx="10" fill="#f7fbff" stroke="#a9c7df" stroke-dasharray="5 4"/>`);
    const row=(id,lines,yy,tone='orange',xx=430,ww=260,hh=34)=>box(id,lines,xx,yy,ww,hh,tone);
    const splitInputs=attn&&s.heads!=='mla'&&(s.residual==='split'||s.execution==='cross-loop');
    if(splitInputs){
      // Keep the projection inputs continuous through the title row.
      text(s.heads.toUpperCase(),526,y+23,'rsm-mixer-title');
      text(({dense:'Causal',local:'Local',content:'Content'})[s.sparsity],665,y+23,'rsm-mixer-title');
    }else text(attn?s.heads.toUpperCase()+' · '+({dense:'Dense causal',local:'Locality-based sparse',content:'Content-based sparse'})[s.sparsity]:choiceLabel('token',s.token),610,y+23,'rsm-mixer-title');
    if(attn){
      let p=y+42;
      const mla=s.heads==='mla';
      if(splitInputs){
        for(const x of [460,592,737])path(`M ${x} ${y} V ${p}`,'blue');
      }else{
        path(`M 600 ${y} V ${y+31} H 460 V ${p}`);
        path(`M 600 ${y+31} H 592 V ${p}`);
        path(`M 600 ${y+31} H 737 V ${p}`);
      }
      if(mla){
        drawMlaProjections(c,p);p+=mlaUpOffset;
      }else{
        row('q-projection',['Q proj'],p,'orange',410,100);
        row('k-projection',['K proj'],p,'orange',530,125);
        if(s.value==='ripple'){
          row('value-input-blend',['Input blend'],p,'green',675,125);
          text('Embedding anchor',735,y-8,'rsm-small');path(`M 830 ${y-12} V ${p+17} H 800`,'blue');
          path(`M 737 ${p+34} V ${p+66}`);row('v-projection',['V proj'],p+66,'orange',675,125);
          path(`M 460 ${p+34} V ${p+100}`);path(`M 592 ${p+34} V ${p+100}`);p+=66;
        }else row('v-projection',['V proj'],p,'orange',675,125);
      }
      if(s.conv!=='off'){
        const convY=p+47,dynamic=s.conv==='dynamic';
        for(const [name,cx,xx] of [['k',592,530],['v',737,675]]){
          path(`M ${cx} ${p+34} V ${convY}`);
          row(name+'-shortconv',[dynamic?'Dynamic ShortConv':'Static ShortConv',dynamic?'(skip + S + D) / 3':'(skip + S) / sqrt(5)'],convY,'blue',xx,125,48);
          c.shapes[c.shapes.length-1]=c.shapes.at(-1).replace('rsm-node blue','rsm-node blue rsm-sconv-factor');
          path(`M ${cx} ${convY+48} V ${p+100}`);
        }
        path(`M 460 ${p+34} V ${p+100}`);p+=66;
      }
      const next=p+47;
      path(`M 460 ${p+34} V ${next}`);path(`M 592 ${p+34} V ${next}`);path(`M 737 ${p+34} V ${next}`);
      row('q-reshape',['Split heads'],next,'orange',410,100,28);
      row('k-reshape',['Split heads'],next,'orange',mla?536:530,mla?112:125,28);
      row('v-reshape',['Split heads'],next,'orange',675,125,28);
      p=next+62;
      let qBottom=next+28,kvBottom=next+28,vBottom=kvBottom;
      if(mla){
        const join=next+40;
        path(`M 460 ${qBottom} V ${join}`);
        path(`M 592 ${kvBottom} V ${join}`);
        row('mla-q-concat',['Concat Q','128 | RoPE 64'],join,'blue compact',405,110,44);
        row('mla-k-concat',['Concat K','128 | shared 64'],join,'blue compact',536,112,44);
        path(`M 737 ${vBottom} V ${join}`);
        row('mla-value-head',['V per head','128'],join,'orange compact',675,125,44);
        qBottom=kvBottom=vBottom=join+44;p+=mlaConcatHeight;
      }else text('[B, H, T, d]',460,next+45,'rsm-small');
      if(s.value==='value'){
        row('kv-conv-or-value',['V blend','first + current'],p,'green',675,125,48);path(`M 737 ${vBottom} V ${p}`);
        text('First-layer V',735,y-8,'rsm-small');path(`M 830 ${y-12} V ${p+24} H 800`,'blue');vBottom=p+48;p+=66;
      }
      if(s.qkScale!=='off'){
        const clip=s.qkScale==='clip',l2=s.qkScale==='ngpt';
        path(`M 460 ${qBottom} V ${p}`);
        if(clip){
          row('q-scale',['* g_Q'],p,'green',410,100,28);
          path(`M 460 ${p+28} V ${p+40}`);
          row('q-norm',['L2 clip'],p+40,'green',410,100,28);
          path(`M 592 ${kvBottom} V ${p+40}`);
          row('k-norm',['L2 clip'],p+40,'green',530,125,28);
        }else{
          path(`M 592 ${kvBottom} V ${p}`);
          row('q-norm',[l2?'Unit L2':'RMS norm'],p,'green',410,100,28);
          row('k-norm',[l2?'Unit L2':'RMS norm'],p,'green',530,125,28);
          path(`M 460 ${p+28} V ${p+40}`);path(`M 592 ${p+28} V ${p+40}`);
          row('q-scale',[l2?'* s_qk':'* g_Q'],p+40,'green',410,100,28);
          row('k-scale',[l2?'* s_qk':'* g_K'],p+40,'green',530,125,28);
        }
        qBottom=kvBottom=p+68;p+=82;
      }
      const sparse=s.sparsity==='content',xsa=s.xsa==='on';
      const tapX=sparse?826:800,tapY=sparse?p+126:p-7;
      if(sparse){
        row('dsa-indexer-projections',['Indexer Q_I / K_I / w_I'],p,'blue',430,240,32);
        path(`M ${splitInputs?460:600} ${y+31} H 814 V ${p+16} H 670`,'blue');
        row('dsa-relu',['ReLU(Q_I * K_I^T)'],p+44,'purple',430,240,30);path(`M 550 ${p+32} V ${p+44}`);
        row('dsa-scores',['sum_h w_h * score_h'],p+86,'green',430,240,30);path(`M 550 ${p+74} V ${p+86}`);
        row('dsa-topk',['Causal top-k','j ≤ i'],p+42,'blue',690,115,48);path(`M 670 ${p+101} H 678 V ${p+66} H 690`,'blue');
        row('dsa-gather',['Gather K/V'],p+104,'blue',690,115,32);path(`M 747 ${p+90} V ${p+104}`,'blue');
        path(`M 592 ${kvBottom} V ${p-14} H 808 V ${p+114} H 805`);
        path(`M 737 ${vBottom} V ${p-7} H 826 V ${p+126} H 805`);
        text('Per-layer selection · shared across heads',595,p+151,'rsm-small');
        p+=164;
      }
      path(`M 460 ${qBottom} H 414 V ${p+17} H 430`);
      if(s.sparsity==='content')path(`M 747 ${p-28} V ${p+17} H 670`,'blue');else path(`M 592 ${kvBottom} V ${p}`);
      const score=(s.sparsity==='content'?'Q * K_selected^T':'Q * K^T')+(mla?' / sqrt(192)':s.qkScale==='ngpt'?' * sqrt(d)':' / sqrt(d)');
      row('mixer0',[score],p,'orange',430,240,34);
      drawMask(c,s.sparsity,720,p+6);path(`M 704 ${p+42} H 688 V ${p+63} H 670`,'blue');
      path(`M 550 ${p+34} V ${p+48}`);row('masked-scores',['Apply causal / selected mask'],p+48,'blue',430,240,30);
      path(`M 550 ${p+78} V ${p+92}`);row('attention-softmax',['Softmax over visible keys'],p+92,'purple',430,240,30);
      const sum=sparse?'Weights * V_selected':'Weights * V';
      path(`M 550 ${p+122} V ${p+136}`);
      row('attention-values',[sum+(xsa?' -> y_t':sparse?'':' -> context')],p+136,'orange',430,240,34);
      path(sparse?`M 747 ${p-28} H 800 V ${p+153} H 670`:`M 737 ${vBottom} H 800 V ${p+153} H 670`);
      if(xsa){
        // Take v_t from the actual V path, before any sparse gather. The diagonal may be absent from top-k.
        const top=p+188,center=top+28;
        c.edges.push(`<circle data-xsa-tap="own-v" cx="${tapX}" cy="${tapY}" r="3.5" fill="#285c87"/>`);
        path(`M ${tapX} ${tapY} H 826 V ${center} H 800`,'blue');
        row('xsa-self-value',['Token t','own v_t'],top,'blue',696,104,56);
        path(`M 696 ${center} H 670`,'blue');
        path(`M 550 ${p+170} V ${top}`);
        row('xsa',['XSA · per head','z_t = y_t − c * v_t'],top,'blue',430,240,56);
        path(`M 550 ${top+56} V ${y+h} H ${mid}`);
      }else path(`M 550 ${p+170} V ${y+h} H ${mid}`);
      if(sparse)text('DSA example · DeepSeek-V3.2 · k = 2,048',686,y+h-12,'rsm-small');
      return;
    }
    // Minimal source-specific circuits: memory update, readout, then gated output.
    const mamba=s.token==='mamba',kda=s.token==='kda';let p=y+42;
    row('recurrent-projections',[mamba?'Input proj: X, B, C, dt':'Q / K / V projections'],p,'orange',420,270);path(`M ${mid} ${y} V ${p}`);
    let last=p+34;
    const chain=(id,label,tone='orange',height=30)=>{p=last+12;path(`M 555 ${last} V ${p}`);row(id,Array.isArray(label)?label:[label],p,tone,420,270,height);last=p+height;};
    if(kda||mamba)chain('recurrent-conv',mamba?'ShortConv on X / B / C':'ShortConv on Q / K / V','blue');
    chain('recurrent-activation','SiLU','purple');
    if(kda)chain('recurrent-qk-norm','L2 norm on Q / K; V unchanged','green');
    const memoryStart=last+12;
    chain('mixer0',kda?['Gated delta-rule memory','decay + error-correcting write']:mamba?['Selective SSM / SSD','state update + readout']:['Decayed K^T V memory','Q reads the accumulated state'],'blue',48);
    path(`M 420 ${memoryStart+10} H 408 V ${memoryStart+38} H 420`,'blue');
    if(!mamba)chain('recurrent-output-norm',kda?'Per-head RMSNorm':'Merge heads → full-width rmsnorm','green');
    const productY=last+12;
    chain('recurrent-gate-product',mamba?'State output * gate':'Context * gate','green');
    if(mamba)chain('recurrent-output-norm','Norm after gating','green');
    chain('recurrent-output-projection','Output projection');
    path(`M 555 ${last} V ${y+h} H ${mid}`);
    row('recurrent-gate-projection',['Gate proj'],y+42,'green',710,100);path(`M 600 ${y+31} H 760 V ${y+42}`,'green');
    row('recurrent-gate-activation',[mamba?'SiLU':'Sigmoid'],y+88,'purple',710,100,30);path(`M 760 ${y+76} V ${y+88}`,'green');path(`M 760 ${y+118} H 832 V ${productY+15} H 690`,'green');
    if(kda){row('kda-control',['alpha / beta'],y+142,'green',710,100,32);text('input-dependent',760,y+189,'rsm-small');path(`M 600 ${y+31} H 815 V ${y+158} H 810`,'green');path(`M 760 ${y+174} V ${memoryStart+24} H 690`,'green');}
    if(mamba){text('dt controls decay',760,y+152,'rsm-small');path(`M 690 ${y+59} H 700 V ${memoryStart+24} H 690`,'green');}
  }
  function ffnType(s){
    const gated=s.ffn==='glu',activation={relu:'ReLU',relu2:'ReLU²',gelu:'GELU',silu:'SiLU',situ:'SiTU',gptoss:'SiLU · slope 1.702'}[s.activation];
    return {gated,activation,label:gated?{relu:'ReGLU',relu2:'ReLU² GLU',gelu:'GeGLU',silu:'SwiGLU',situ:'SiTU-GLU',gptoss:'GPT-oss GLU'}[s.activation]:activation};
  }
  function ffnHeight(s){return s.activation==='situ'?352:s.activation==='gptoss'?336:ffnType(s).gated?248:208;}
  function channelHeight(s){return s.channel==='moe'?68+ffnHeight(s)+(s.latent==='on'?92:0)+90:ffnHeight(s);}
  function drawFFN(c,s,{id,x,y,width,title,input='C',hidden='F',expert=false}){
    const type=ffnType(s),h=ffnHeight(s),mid=x+width/2,{box,path,text}=c;
    c.rails.push(`<rect x="${x}" y="${y}" width="${width}" height="${h}" rx="7" fill="#f7fbff"/>`);
    box(id,[],x,y,width,h,'blue');c.shapes[c.shapes.length-1]=c.shapes.at(-1).replace('rx="7"','rx="7" style="fill:none"');text(title,mid,y+19,'rsm-ffn-title');
    text(expert?`Weights shown · input width ${input}`:`[B, T, C] · ${type.gated?'3':'2'} projections`,mid,y+38,'rsm-small');
    const projection=(key,label,shape,px,py,pw,direction)=>{
      box(key,[label,shape],px,py,pw,40);
      if(direction){
        const inset=10,top=direction==='up'?inset:0,bottom=direction==='down'?inset:0;
        const group=c.shapes.pop();
        c.shapes.push(group.replace('rx="7"', 'rx="7" style="fill:none;stroke:none"').replace(/(<text)/,`<path class="rsm-ffn-projection" d="M ${px+top} ${py} H ${px+pw-top} L ${px+pw-bottom} ${py+40} H ${px+bottom} Z"/>$1`));
      }
      c.shapes[c.shapes.length-1]=c.shapes.at(-1).replace('class="rsm-node orange"','class="rsm-node orange rsm-ffn-proj"');
    };
    if(type.gated){
      const gap=12,pw=(width-36)/2,l=x+12,r=l+pw+gap,lc=l+pw/2,rc=r+pw/2;
      path(`M ${mid} ${y+42} H ${lc} V ${y+48}`);path(`M ${mid} ${y+42} H ${rc} V ${y+48}`);
      projection(id+'-gate',s.activation==='gptoss'?'Gate + bias':'Gate proj',`${input} x ${hidden}`,l,y+48,pw,expert?null:'up');
      projection(id+'-up',s.activation==='gptoss'?'Up + bias':'Up proj',`${input} x ${hidden}`,r,y+48,pw,expert?null:'up');
      if(s.activation==='situ'){
        const factor=(key,lines,px,py,hh)=>{box(key,lines,px,py,pw,hh,'purple');c.shapes[c.shapes.length-1]=c.shapes.at(-1).replace('rsm-node purple','rsm-node purple rsm-situ-factor');};
        path(`M ${lc} ${y+88} V ${y+100}`);
        factor(id+'-gate-cap',['a*tanh(g/a)','a = 4'],l,y+100,44);
        path(`M ${rc} ${y+88} V ${y+100}`);
        factor(id+'-up-cap',['b*tanh(u/b)','b = 25'],r,y+100,44);
        // Raw g reaches sigmoid; the capped g is multiplied with sigmoid(g), not fed into it.
        path(`M ${lc} ${y+94} H ${l-5} V ${y+176} H ${l}`);
        factor(id+'-activation',['sigmoid(g)'],l,y+160,32);
        path(`M ${lc} ${y+144} V ${y+151} H ${l+pw+3} V ${y+212} H ${lc+14}`);
        path(`M ${lc} ${y+192} V ${y+198}`);
        box(id+'-gate-product',['*'],lc-14,y+198,28,28,'green');
        path(`M ${lc} ${y+226} V ${y+260} H ${mid-27}`);
        path(`M ${rc} ${y+144} V ${y+260} H ${mid+27}`);
        box(id+'-product',['*'],mid-27,y+246,54,28,'green');
        text(`width ${hidden} · |product| <= 100`,mid,y+285,'rsm-situ-bound');
        path(`M ${mid} ${y+274} V ${y+298}`);
        projection(id+'-down','Down proj',`${hidden} x ${input}`,x+18,y+298,width-36,expert?null:'down');
        path(`M ${mid} ${y+338} V ${y+h}`);
        return;
      }
      if(s.activation==='gptoss'){
        path(`M ${lc} ${y+88} V ${y+100}`);box(id+'-gate-clamp',['Clamp','max: 7'],l,y+100,pw,44,'purple');
        path(`M ${lc} ${y+144} V ${y+156}`);box(id+'-activation',['SiLU','slope 1.702'],l,y+156,pw,44,'purple');
        c.shapes[c.shapes.length-1]=c.shapes.at(-1).replace('rsm-node purple','rsm-node purple rsm-compact');
        path(`M ${rc} ${y+88} V ${y+100}`);box(id+'-up-clamp',['Clamp','[-7, 7]'],r,y+100,pw,44,'purple');
        path(`M ${rc} ${y+144} V ${y+156}`);box(id+'-up-bias',['+ 1'],r,y+156,pw,28,'purple');
        path(`M ${lc} ${y+200} V ${y+232} H ${mid-27}`);path(`M ${rc} ${y+184} V ${y+232} H ${mid+27}`);
        box(id+'-product',['*'],mid-27,y+218,54,28,'green');text(`width ${hidden}`,mid,y+263,'rsm-small');
        path(`M ${mid} ${y+246} V ${y+276}`);projection(id+'-down','Down proj + bias',`${hidden} x ${input}`,x+18,y+276,width-36,expert?null:'down');
        path(`M ${mid} ${y+316} V ${y+h}`);text(expert?`Output width ${input}`:'[B, T, C]',mid,y+331,'rsm-small');
        return;
      }
      path(`M ${lc} ${y+88} V ${y+100}`);box(id+'-activation',[type.activation],l,y+100,pw,28,'purple');
      path(`M ${lc} ${y+128} V ${y+154} H ${mid-27}`);path(`M ${rc} ${y+88} V ${y+154} H ${mid+27}`);
      box(id+'-product',['*'],mid-27,y+140,54,28,'green');
      text(`width ${hidden}`,mid,y+179,'rsm-small');
      projection(id+'-down','Down proj',`${hidden} x ${input}`,x+18,y+188,width-36,expert?null:'down');
      path(`M ${mid} ${y+168} V ${y+188}`);
      path(`M ${mid} ${y+228} V ${y+h}`);
      text(expert?`Output width ${input}`:'[B, T, C]',mid,y+243,'rsm-small');
    }else{
      projection(id+'-up','Up proj',`${input} x ${hidden}`,x+18,y+48,width-36,expert?null:'up');
      path(`M ${mid} ${y+42} V ${y+48}`);path(`M ${mid} ${y+88} V ${y+100}`);
      box(id+'-activation',[type.activation],x+18,y+100,width-36,28,'purple');
      projection(id+'-down','Down proj',`${hidden} x ${input}`,x+18,y+140,width-36,expert?null:'down');
      path(`M ${mid} ${y+128} V ${y+140}`);
      path(`M ${mid} ${y+180} V ${y+h}`);
      text(expert?`Output width ${input}`:'[B, T, C]',mid,y+199,'rsm-small');
    }
  }
  function dynamicsClassification(raw=defaults){
    const s=effectiveConfig(raw),depth=['attnres','split'].includes(s.residual);
    const state=['hc','mhc','ihc','gr'].includes(s.residual)?'Parallel streams':s.residual==='dca'?'Earlier decoder outputs + embedding':depth?'Depth source bank + current block sum':'One running stream';
    const norm=s.residual==='gr'?['Per-stream rmsnorm','Normalize each stream with its own gain before reading it.']:s.residual==='dca'?['Separate Q/K/V norms + FFN input norm','Normalize each depth read; FFN reads Norm(r_Q + attention output).']:{prenorm:['Branch normalization','Normalize the branch input. The residual rule determines how the stream is carried.'],sandwich:['Branch normalization','Normalize READ and WRITE; learned gains set branch scale.'],postnorm:['Merged-stream normalization','Normalize the sum, then apply learned gain.'],deepnorm:['Coupled recipe','Scale the skip, normalize the sum, and pair with beta initialization.'],ngpt:['Unit-sphere recipe','Normalize branch direction and project each updated state to unit L2.']}[s.norm];
    const merge={edm2:['Magnitude-preserving sum','Fixed coefficients with squared sum 1; preserves equal RMS in expectation when cross terms vanish.'],depthscale:['Fixed branch multiplier','Every write uses the same total-depth scale; the identity skip stays unchanged.'],add:['Additive accumulation','Old state + branch output; magnitude can accumulate.'],dsres:['Depth-weighted sum','Preserves branch RMS approximately when cross terms are small; with equal branch RMS c; not necessarily RMS 1.'],gated:['Learned weighted sum','Channel gates weight carry and write; the constraints and branch scale matter.'],ngpt:['Projected update','Learn a step toward the branch direction, then restore unit L2 length.'],attnres:['Depth-weighted READ','Read from available depth sources; WRITE still adds into the current block sum.'],split:['Separate Q/K/V depth READs','Different depth mixtures for Q, K and V; WRITE adds into the current block sum.'],hc:['Unconstrained cross-stream mixing','Read with A_m; carry with A_r; distribute with B. Dynamic HC conditions these on X.'],dca:['Append one decoder output','Store a + FFN(Norm(r_Q + a)); keep earlier outputs available for later reads.'],gr:['One scalar per stream','Each token gets four write scales. The skip paths remain separate.'],ihc:['Identity carry','Every stream keeps its own skip and receives a gated write.'],mhc:['Cross-stream mixing','H_pre reads, H_res mixes carried streams, and H_post distributes the write.']}[s.residual];
    return {state,norm,merge};
  }
  function dynamicsSummary(raw,scenario='orthogonal'){
    const d=dynamicsClassification(raw);
    if(effectiveConfig(raw).residual==='edm2')d.merge[1]+=' Here only MP-Sum is selected; see Details for EDM2 weight normalization and MP-SiLU.';
    if(effectiveConfig(raw).residual==='dca')return `<div class="rsm-dynamics-summary"><div><strong>STATE</strong><span>${esc(d.state)}</span></div><div><strong>NORMALIZATION</strong><span>${esc(d.norm[1])}</span></div><div><strong>WRITE</strong><span>${esc(d.merge[1])}</span></div></div><p class="rsm-magnitude-scope">DCA keeps a history bank, not one accumulated stream. Line width here indicates paths, not a simulated state norm.</p>`;
    return `<div class="rsm-dynamics-summary"><div><strong>STATE</strong><span>${esc(d.state)}</span></div><div><strong>NORMALIZATION</strong><span>${esc(d.norm[0])}</span><small>${esc(d.norm[1])}</small></div><div><strong>RESIDUAL UPDATE</strong><span>${esc(d.merge[0])}</span><small>${esc(d.merge[1])}</small></div></div><p class="rsm-magnitude-scope">Stream thickness is a qualitative illustration of accumulation and normalization, not a measured norm or a numerical bound. Tensor width stays unchanged.</p>`;
  }
  function drawMagnitudeStream(c,s,branches,o){
    const multi=['hc','mhc','ihc','gr'].includes(s.residual),depth=['attnres','split'].includes(s.residual),post=['postnorm','deepnorm'].includes(s.norm)||s.residual==='ngpt';
    const t=depthFlow.normTrajectory(s),centers=multi?mhcCenters:[o.rail],prefix=o.prefix;
    centers.forEach((center,lane)=>{
      const states=multi?t.laneStates[lane]:t.states,carried=multi?t.laneCarried[lane]:t.carried,merged=multi?states.slice(1):t.merged;
      const start=depth?t.readNorms[0]:states[0];
      const points=[{y:o.start,n:start}];if(depth)points.push({y:o.stackTop+10,n:start},{y:o.stackTop+54,n:0});
      branches.forEach((b,i)=>{
        points.push({y:b.tap,n:depth&&i===0?0:states[i]},{y:b.write-85,n:depth&&i===0?0:states[i]},{y:b.write-43,n:carried[i]},{y:b.write-22,n:carried[i]},{y:b.write+22,n:merged[i]});
        if(s.embeddingSkip==='talkie'&&i===1)points.push({y:b.write+61,n:merged[i]},{y:b.write+105,n:states[i+1]});
        if(post)points.push({y:b.normStart??b.write+35,n:merged[i]},{y:b.normEnd??b.write+71,n:states[i+1]});
      });
      points.push({y:o.end,n:states[branches.length]});
      const half=n=>(multi?2:7)*n,shape=points.map(p=>(center-half(p.n))+','+p.y).concat(points.slice().reverse().map(p=>(center+half(p.n))+','+p.y)).join(' '),id=prefix+'-magnitude-'+lane;
      c.rails.push(`<g data-stream-magnitude="${depth?'block-sum':multi?'parallel':'running'}" data-stream-lane="${lane}" data-stream-rule="${s.residual}" data-magnitude-scenario="${t.scenario}"><title>Illustrative ${multi?'stream '+(lane+1):depth?'block sum':'state'} norm: qualitative illustration</title><defs><clipPath id="${id}"><polygon points="${shape}"/></clipPath></defs><polygon points="${shape}" class="rsm-magnitude-band" fill="url(#${prefix}-water)"/><path d="M ${center} ${o.start} V ${o.end}" class="rsm-water${multi?' multi':''}" clip-path="url(#${id})"/></g>`);
      if(!multi)c.rails.push(`<path d="M ${center} ${o.end} V ${o.stop}" class="rsm-magnitude-tail"/>`);
    });
    c.text('Qualitative magnitude',130,o.stackTop+203,'rsm-small');
    return t;
  }
  function configuredDiagram(raw=defaults){
    if(effectiveConfig(raw).residual==='dca')return dcaDiagram(effectiveConfig(raw));
    if(effectiveConfig(raw).residual==='ngpt')return ngptDiagram({...effectiveConfig(raw),magnitudeScenario:raw.magnitudeScenario});
    const s={...effectiveConfig(raw),magnitudeScenario:raw.magnitudeScenario},depth=['attnres','split'].includes(s.residual),multi=['hc','mhc','ihc','gr'].includes(s.residual),hc=s.residual==='hc',post=['postnorm','deepnorm'].includes(s.norm),sandwich=s.norm==='sandwich',attn=softmax(s);
    const loop=s.execution!=='untied',group=s.execution==='moeut',feedback=s.feedback==='fbt',embedNorm=s.embeddingNorm==='rms',embedSkip=s.embeddingSkip==='talkie';
    const cross=s.execution==='cross-loop',damp=s.execution==='glm-loop',gr=s.residual==='gr';
    const embeddingBottom=embedNorm?133:75;
    const inputBottom=embeddingBottom+(feedback?161:embedSkip?12:0),stackTop=inputBottom+(loop?(hc?144:84):0),bankY=stackTop+32;
    const norm=role=>[role+' norm'];
    const plans=[0,1].map(i=>{
      const rows=[];
      if(depth)rows.push({id:'depth-read'+i,lines:[s.residual==='split'&&!i?'Independent Q / K / V reads':cross&&!i&&attn?'Shared depth read · h':'Depth-weighted read'],tone:'blue',h:42,kind:'depth'});
      if(cross)rows.push({id:'message-gate'+i,lines:[
        i?'Pass 2 · FFN message gate':attn&&s.heads!=='mla'?'Pass 2 · separate Q / K / V gates':'Pass 2 · token mixer gate',
        'h′ = (1 − f) ⊙ h + g ⊙ m'],tone:'green',h:58,kind:'message'});
      if(gr){
        rows.push({id:'gr-norm'+i,lines:['rmsnorm · separate gain per stream','4 normalized streams → z [4C]'],tone:'green',h:56});
        rows.push({id:'stream-read'+i,lines:['GR read · 4 × C channel gates','Gate each channel, then average'],tone:'green',h:56});
      }else if(multi)rows.push({id:'stream-read'+i,lines:[s.residual==='hc'?'A_m^T · read streams':'z = H_pre X'],tone:'green',h:42});
      if(['prenorm','sandwich'].includes(s.norm))rows.push({id:'read'+i,lines:!i&&s.residual==='split'?['Separate Q / K / V norms']:!i&&cross&&attn&&s.heads!=='mla'?['Q / K / V norms · shared gain']:norm('Read'),tone:'green',h:36});
      if(!i){
        rows.push({id:'token-circuit',h:mixerHeight(s),kind:'token'});
        if(attn&&s.attentionGate!=='off')rows.push({id:'attention-output-gate',kind:'gate',h:186});
        if(attn)rows.push({id:'attention-output',lines:[s.heads==='mla'?'Merge heads -> [B, T, H * 128]':'Merge heads -> [B, T, H * d_v]','O proj -> [B, T, C]'],h:54});
      }else{
        rows.push({id:'mixer1',kind:'channel',h:channelHeight(s)});
      }
      if(['after','both'].includes(s.auxLocal))rows.push({id:'aux-local-output'+i,kind:'aux-local',h:144});
      if(sandwich)rows.push({id:'branch'+i,lines:norm('Write'),tone:'green',h:36});
      if(gr)rows.push({id:'stream-write'+i,lines:['GR write · 4 scalar gates from z','Scale the same output for each stream'],tone:'green',h:56});
      else if(multi&&!hc)rows.push({id:'stream-write'+i,lines:['U = H_post h'],tone:'green',h:42});
      return rows;
    });
    let cursor=stackTop+(depth||multi?85:60);const branches=plans.map(rows=>{const tap=cursor;cursor+=24;for(const row of rows){row.y=cursor;cursor+=row.h+14;}const write=cursor+(hc?70:24);cursor=write+(hc?150:post?124:95);return {rows,tap,write};});
    if(embedSkip)cursor+=70;
    const layerEnd=cursor-30,coreEnd=layerEnd+(damp?168:loop?76:0),finalY=coreEnd+(loop?104:feedback?86:0),extra=(depth||multi?62:0)+(post||gr||s.norm==='none'?0:66),height=finalY+extra+(feedback?338:95);
    const c=canvas(900,height,configurationSummary(s).join('; '),'rsm-config'),{box,path,text}=c,rail=270,x=420,w=360,mid=600;
    if(hc)drawHcStreams(c,s,branches,{start:inputBottom+65,end:loop?coreEnd+78:feedback?layerEnd+66:finalY-35,prefix:'rsm-config'});
    else drawMagnitudeStream(c,s,branches,{rail,start:inputBottom,stackTop,end:finalY,stop:finalY+extra+10,prefix:'rsm-config'});
    if(loop){
      c.rails.unshift(`<rect data-execution-scope="${s.execution}" x="${hc?55:207}" y="${stackTop-8}" width="${hc?797:645}" height="${coreEnd-stackTop+24}" rx="16" fill="#f4f9ff" fill-opacity=".45" stroke="#81aaca" stroke-dasharray="7 5"/>`);
      box('execution-prelude',['Initial layers (prelude)',cross?'Run once · save output':'if used · outside the loop'],hc?55:145,inputBottom+(hc?73:16),hc?240:250,50,'blue');
      text(group?'Shared group · A then B':'Two-layer core · Same weights',600,stackTop+8,'rsm-mixer-title');
      text(group?'Layer A expanded · weights θA':'Layer 1 expanded · weights W₁',600,stackTop+25,'rsm-small');
    }
    const inputScale=depthFlow.embeddingScale(s);
    box('embedding',feedback?['Token embedding e_t']:['Input embeddings',`Example RMS · ${inputScale.raw}`],155,20,230,55);
    if(embedNorm){
      path('M 270 75 V 89');
      box('embedding-norm',['Gain-free RMSNorm','Output RMS ≈ 1'],155,89,230,44,'green');
    }
    if(embedSkip){
      path(`M 270 ${embeddingBottom} V ${inputBottom}`);
      box('initial-embedding',[embedNorm?'Normalized e0':'Raw embedding e0','Reused every layer'],12,inputBottom+23,208,48,'blue');
      path(`M 270 ${inputBottom} H 116 V ${inputBottom+23}`,'blue');
      const y=branches[1].write+83;
      path(`M 116 ${inputBottom+71} H 30 V ${y} H 60`,'blue');box('embedding-skip-gain',['* s_l · learned scalar','Constructor value: 0'],60,y-22,160,44,'green');
      path(`M 220 ${y} H 244`,'green');box('embedding-skip-add',['+'],244,y-22,52,44);
      text('After the A/M pair',480,y+4,'rsm-small');
    }

    if(feedback){
      box('feedback-hidden',['Previous top state h_(t-1)','before the LM head'],525,20,280,55,'blue');
      const gateY=embeddingBottom+13;
      path(`M 270 ${embeddingBottom} V ${gateY}`,'green');box('feedback-gate-proj',['W_G: C -> C'],155,gateY,230,40,'green');
      path(`M 270 ${gateY+40} V ${gateY+52}`,'green');box('feedback-sigmoid',['Sigmoid'],155,gateY+52,230,30,'purple');
      path(`M 270 ${gateY+82} V ${gateY+104}`,'green');box('feedback-product',['Projected hidden * gate','Fused input u_t [B, 1, C]'],155,gateY+104,230,44,'green');
      path('M 665 75 V 88','blue');box('feedback-projection',['W_H: C -> C'],525,88,280,40,'blue');
      path(`M 665 128 V 137 H 456 V ${inputBottom-22} H 385`,'blue');
      text('One-token delay · carry h_(t-1) into step t',665,160,'rsm-small');
    }
    if(!hc)text(depth?'Block sum':multi?'Parallel streams':'Residual stream',130,stackTop+125,'rsm-stream-title');
    if(!hc){text(multi?'[B, T, streams, C]':feedback?'[B, 1, C]':'[B, T, C]',130,stackTop+150,'rsm-small');text('CARRY',130,stackTop+178,'rsm-action-label');}
    if(depth){box('bank',[feedback?'Input u_t +':'Embedding +',cross?'prelude':'earlier blocks'],15,stackTop+10,165,44,'blue');path(`M 270 ${stackTop} H 97 V ${stackTop+10}`,'blue');box('block-start',['Block sum = 0'],190,stackTop+10,160,44);path(`M 180 ${bankY} H 185`,'blue');}
    if(multi)box('expand-streams',[hc?'Repeat input: x1 = x2':'Expand to parallel streams'],150,(hc?inputBottom:stackTop)+13,240,35,'blue');
    if(hc){
      path(`M 270 ${inputBottom} V ${inputBottom+13}`);
      for(const lane of [100,250])path(`M 270 ${inputBottom+48} V ${inputBottom+58} H ${lane} V ${inputBottom+65}`);text('x1',77,stackTop+76,'rsm-small');text('x2',227,stackTop+76,'rsm-small');}
    for(const [i,b] of branches.entries()){
      text((i?'02  CHANNEL MIXING':'01  TOKEN MIXING')+(group?' · LAYER A':''),mid,b.tap-20,'rsm-section-label');text('READ',350,b.tap-8,'rsm-action-label');
      if(hc){
        path(`M 100 ${b.tap} H 238 Q 250 ${b.tap-12} 262 ${b.tap} H 365 V ${b.rows[0].y+12} H 420`,'green');
        path(`M 250 ${b.tap+12} H 345 V ${b.rows[0].y+30} H 420`,'green');
      }else if(multi)readMhcStreams(c,mhcCenters,b.tap,mid,b.rows[0].y);
      else if(!depth||i)path(`M ${rail} ${b.tap} H ${mid} V ${b.rows[0].y}`);
      if(gr){
        // Both gates see the same normalized state before F. Keep this wire
        // outside the mixer, including wider expert and attention-gate choices.
        const norm=b.rows[0],writeGate=b.rows.at(-1);
        path(`M 420 ${norm.y+norm.h/2} H 355 V ${writeGate.y+writeGate.h/2} H 420`,'green');
        text('z',341,norm.y+norm.h/2+20,'rsm-small');
      }
      let inputY=b.tap;
      for(const [j,r] of b.rows.entries()){
        const y=r.y;
        if(r.kind==='depth')path(`M 185 ${bankY} V ${y+21} H ${x}`,'blue');
        if(r.kind==='aux-local'){
          path(`M ${mid} ${y} V ${y+12}`,'blue');
          box(r.id,[i?'FFN / MoE output ShortConv':(attn?'Attention':choiceLabel('token',s.token))+' output ShortConv','Static taps · current + 3 previous'],420,y+12,360,52,'blue');
          path(`M ${mid} ${y+64} V ${y+76}`,'blue');
          box(r.id+'-sum',['+'],582,y+76,36,26);
          path(`M ${mid} ${y} H 812 V ${y+89} H 618`);
          text('skip',833,y+62,'rsm-small');
          path(`M ${mid} ${y+102} V ${y+116}`);box(r.id+'-scale',['/ sqrt(5)'],530,y+116,140,28,'purple');
        }else if(r.kind==='token')drawMixer(c,s,y);
        else if(r.kind==='gate'){
          path(`M ${mid} ${y} H 490 V ${y+133}`);
          const separateInputs=s.heads!=='mla'&&(cross||s.residual==='split');
          path(`M ${separateInputs?460:mid} ${inputY} H 850 V ${y+21} H 800`,'green');
          box('gate-projection',[separateInputs?'X_Q W_g':post?'x W_g':'X W_g'],625,y,175,42,'green');path(`M 712 ${y+42} V ${y+56}`,'green');
          box('sigmoid',['Sigmoid'],625,y+56,175,40,'purple');
          text(gateShape(s.attentionGate),635,y+116,'rsm-small');path(`M 712 ${y+96} V ${y+154} H 580`,'green');
          box('gate-product',[s.xsa==='on'?'z_t * gate':'Context * gate'],400,y+133,180,42,'green');path(`M 490 ${y+175} V ${y+r.h} H ${mid}`);
        }else if(r.kind==='channel'){
          const shared=s.shared==='on',latent=s.latent==='on',fh=ffnHeight(s);
          if(s.channel==='moe'){
            const cx=shared?505:600,rx=shared?410:420,rw=shared?190:360;
            // LatentMoE Fig. 1b, PDF p. 2 https://arxiv.org/pdf/2601.18089#page=2
            // Reduce the routed outputs at width L, then apply one up projection.
            const routedY=y+68,expertY=routedY+(latent?46:0),sumY=expertY+fh+14;
            const routedBottom=sumY+36+(latent?46:0);
            path(`M ${mid} ${y} H ${cx} V ${y+10}`);
            box('moe-router',['Router · top-k'],rx,y+10,rw,36,'blue');
            path(`M ${cx} ${y+46} V ${y+68}`,'blue');
            path(`M ${mid} ${y} H ${rx-12} V ${routedY-7} H ${cx} V ${routedY}`);text('x',rx-22,routedY-12,'rsm-small');
            if(latent){box('expert-latent-down',['Latent down: C -> L (z)'],rx,routedY,rw,34,'blue');path(`M ${cx} ${routedY+34} V ${expertY}`);}
            drawFFN(c,s,{id:'mixer1',x:rx,y:expertY,width:rw,title:'Expert 1, 2, ... k',input:latent?'L':'C',hidden:'F_r',expert:true});
            path(`M ${cx} ${sumY-14} V ${sumY}`);box('moe-weighted-sum',[latent?'Σ wᵢ Eᵢ(z) · width L':'sum_i w_i * E_i(x)'],rx,sumY,rw,36,'green');
            if(latent){
              path(`M ${cx} ${sumY+36} V ${sumY+48}`);
              box('expert-latent-up',['Latent up: L -> C'],rx,sumY+48,rw,34,'blue');
            }
            path(`M ${rx+rw} ${y+28} H ${rx+rw+8} V ${sumY+18} H ${rx+rw}`,'green');
            if(shared){
              path(`M ${mid} ${y} H 705 V ${routedY}`);text('Always active',705,y+53,'rsm-small');
              drawFFN(c,s,{id:'shared-experts',x:610,y:routedY,width:190,title:'Shared experts',input:'C',hidden:'F_s',expert:true});
              path(`M 505 ${routedBottom} V ${routedBottom+24} H 580`);path(`M 705 ${routedY+fh} V ${routedBottom+24} H 620`);box('expert-sum',['+'],580,routedBottom+9,40,30);path(`M 600 ${routedBottom+39} V ${y+r.h}`);
            }else path(`M ${mid} ${routedBottom} V ${y+r.h}`);
          }else drawFFN(c,s,{id:'mixer1',x:420,y,width:360,title:ffnType(s).label+' FFN',hidden:ffnType(s).gated?'C_ff':'4C'});
        }else box(r.id,r.lines,x,y,w,r.h,r.tone||'orange');
        if(r.id==='read'+i||r.kind==='depth'||r.id==='stream-read'+i)inputY=y+r.h+7;
        if(j<b.rows.length-1){
          const separate=!i&&attn&&s.heads!=='mla'&&(r.kind==='depth'?s.residual==='split':
            (r.kind==='message'||r.id==='read0')&&(cross||s.residual==='split'));
          for(const cx of separate?[460,592,737]:[mid])path(`M ${cx} ${y+r.h} V ${b.rows[j+1].y}`,separate?'blue':'');
        }
      }
      const last=b.rows.at(-1);
      if(hc){
        const end=last.y+last.h;
        path(`M 600 ${end} V ${end+7} H 420 V ${end+15}`,'green');path(`M 600 ${end+7} H 660 V ${end+15}`,'green');
        box('stream-write'+i+'-lane0',['beta_1 * h'],370,end+15,100,34,'green');box('stream-write'+i+'-lane1',['beta_2 * h'],610,end+15,100,34,'green');
        c.edges.push(`<path data-hc-write="${i}:0" d="M 420 ${end+49} V ${b.write} H 262 Q 250 ${b.write-12} 238 ${b.write} H 118" class="rsm-wire green" fill="none" marker-end="url(#rsm-config-arrow)"/>`);
        c.edges.push(`<path data-hc-write="${i}:1" d="M 660 ${end+49} V ${b.write+44} H 268" class="rsm-wire green" fill="none" marker-end="url(#rsm-config-arrow)"/>`);
        box('write'+i+'-lane0',['+'],82,b.write-18,36,36);box('write'+i+'-lane1',['+'],232,b.write+26,36,36);
        box('stream-mix'+i,['CARRY · A_r^T','Mix x1 and x2'],55,b.write-96,240,52,'green');
        text('WRITE to each stream',555,b.write+76,'rsm-action-label');
      }else if(multi){
        path(`M ${mid} ${last.y+last.h} V ${b.write} H 324`,'green');
        box('write'+i,['+ per stream'],216,b.write-22,108,44);
        text('WRITE',165,b.write+6,'rsm-action-label');
      }else{path(`M ${mid} ${last.y+last.h} V ${b.write} H 298`);box('write'+i,['+'],244,b.write-22,52,44);text('WRITE',165,b.write+6,'rsm-action-label');}

      if(post)box('postnorm'+i,norm('Stream'),158,b.write+35,224,36,'green');
      if(multi&&!hc)box('stream-mix'+i,[gr?'Identity':s.residual==='ihc'?'Y = X':'Y = H_res X'],216,b.write-85,108,42,'green');
      if(s.norm==='deepnorm')box('skip-scale'+i,['* alpha'],203,b.write-85,134,42,'purple');
      if(s.residual==='edm2'){const mp=depthFlow.magnitudePreservingCoefficients(s.edm2Balance);box('skip-scale'+i,['* '+mp.carry.toFixed(3)],177,b.write-85,186,42,'purple');box('output-scale'+i,['* '+mp.write.toFixed(3)],342,b.write-18,160,36,'purple');}
      if(s.residual==='depthscale'){const L=depthFlow.branchDepthScale(s).layers;box('output-scale'+i,['* 1/L = 1/'+L],342,b.write-18,160,36,'purple');}
      if(['dsres','gated'].includes(s.residual)){
        const fixed=s.residual==='dsres';box('skip-scale'+i,[fixed?'* sqrt((n-1)/n)':'* alpha'],177,b.write-85,186,42,fixed?'purple':'green');box('output-scale'+i,[fixed?'* 1/sqrt(n)':'* beta'],342,b.write-18,160,36,fixed?'purple':'green');
      }
    }
    if(loop){
      box(group?'execution-group-b':'execution-second',group?['Layer B · token + channel mixing','Own weights θB']:['Layer 2 · token + channel mixing','Own weights W₂'],hc?55:135,layerEnd,hc?797:270,58,'blue');
      if(damp){
        const gy=layerEnd+112;
        box('execution-damp',['Damp gate · once per pass','x + β × (h − x)'],117,gy-32,306,64,'green');
        path(`M 270 ${layerEnd+58} V ${gy-32}`);
        text('h',296,gy-38,'rsm-small');
        path(`M 270 ${stackTop} H 405 V ${stackTop-30} H 871 V ${gy} H 793`,'green');
        box('execution-damp-input',['Saved pass input x','β = sigmoid(Linear(rmsnorm(x)))'],470,gy-32,323,64,'green');
        path(`M 470 ${gy} H 423`,'green');
      }
      if(cross){
        // Separate channels for the two block sums. The local depth reader
        // starts over at the prelude, so no return into the pass input.
        const by=layerEnd+29;
        path(`M 270 ${layerEnd-27} H 498 V ${by-30}`,'blue');
        path(`M 405 ${by} H 452`,'blue');
        box('execution-messages',['Pass 1 · save B1 and B2','Pass 2 · read with separate softmax'],452,by-30,352,60,'green');
        for(const [i,b] of branches.entries()){
          const r=b.rows.find(row=>row.kind==='message');
          c.edges.push(`<path data-message-return="${i}" d="M 804 ${by} H 876 V ${r.y+r.h/2} H 780" class="rsm-message-return" fill="none" marker-end="url(#rsm-config-arrow)"/>`);
        }
        text('Pass 2 reuses the saved prelude',620,stackTop-25,'rsm-small');
      }else if(hc){
        c.edges.push(`<path data-depth-return="0" d="M 100 ${coreEnd} H 20 V ${stackTop+65} H 100" class="rsm-loop-return" fill="none" marker-end="url(#rsm-config-arrow)"/><path data-depth-return="1" d="M 250 ${coreEnd+12} H 40 V ${stackTop+77} H 88 Q 100 ${stackTop+89} 112 ${stackTop+77} H 250" class="rsm-loop-return" fill="none" marker-end="url(#rsm-config-arrow)"/>`);
        text('Pass 1 -> pass 2: carry both streams',600,stackTop-22,'rsm-small');
      }else{
        c.edges.push(`<path data-depth-return="" d="M 270 ${coreEnd} H 44 V ${stackTop}${depth?' H 97 V '+(stackTop+10):' H 270'}" class="rsm-loop-return" fill="none" marker-end="url(#rsm-config-arrow)"/>`);
        c.shapes.push(`<text class="rsm-loop-label" transform="translate(66 ${(stackTop+coreEnd)/2}) rotate(-90)" text-anchor="middle">${damp?'After pass 1 · carry the gated state x₁':depth?'After pass 1 · keep completed sums for the next read':'After pass 1 · carry the state back to the first layer'}</text>`);
      }
      box('execution-coda',['Final layers (coda)',cross?'Depth read only':'if used · after the loop'],hc?55:145,coreEnd+28,hc?240:250,50,'blue');
      if(cross){
        text('Coda reads '+(feedback?'u_t':'the embedding')+', prelude, B3 and B4',620,coreEnd+47,'rsm-small');
        text('It also reads its own sum after the first write.',620,coreEnd+69,'rsm-small');
      }else{
        text(damp?'After gate 2 · carry x₂ to the coda':'After pass 2 · leave the shared core',600,coreEnd+47,'rsm-small');
        text(group?'A → B → A → B':'Same token · W₁ → W₂ → W₁ → W₂',600,coreEnd+69,'rsm-small');
      }
    }else if(feedback){
      box('execution-rest',['Remaining decoder layers','Complete all N blocks'],hc?55:135,layerEnd+8,hc?240:270,58);
    }
    let y=finalY;
    if(hc){const tail=loop?coreEnd+78:feedback?layerEnd+66:finalY-35;path(`M 100 ${tail} V ${finalY-12} H 205 V ${finalY}`);path(`M 250 ${tail} V ${finalY-24} H 335 V ${finalY}`);}
    if(depth||multi){box('final-read',[depth?'Final depth read':hc?'Sum streams':gr?'Final GR read':'Final stream read'],155,y,230,46,depth?'blue':'green');if(depth)path(`M 185 ${bankY} V ${y-12} H 110 V ${y+23} H 155`,'blue');y+=62;}
    if(multi)path(`M 270 ${y-16} V ${y}`);
    if(!post&&!gr&&s.norm!=='none'){box('output',norm('Final'),155,y,230,52,'green');y+=66;if(multi)path(`M 270 ${y-14} V ${y}`);}
    box('head',['LM head'],155,y,230,50);
    if(feedback){
      // Two routes across a token boundary. The continuous top state bypasses
      // sampling. Its projection is gated by the newly sampled token embedding.
      path(`M 270 ${y-7} H 600 V ${y+8}`,'blue');
      box('feedback-current-hidden',['Top state h_t · before lmhead'],432,y+8,336,42,'blue');
      path(`M 270 ${y+50} V ${y+72}`);
      box('feedback-sampled-token',['Sample token t+1','Look up embedding e_(t+1)'],127,y+72,286,50);
      path(`M 270 ${y+122} V ${y+142}`,'green');
      box('feedback-next-gate',[embedNorm?'sigmoid(W_G rms(e_(t+1)))':'sigmoid(W_G e_(t+1))'],127,y+142,286,42,'purple');
      c.edges.push(`<path data-token-feedback="" d="M 600 ${y+50} V ${y+142}" class="rsm-token-feedback" fill="none" marker-end="url(#rsm-config-arrow)"/>`);
      text('Continuous path · one-token delay',735,y+103,'rsm-small');
      box('feedback-next-proj',['W_H h_t'],457,y+142,286,42,'blue');
      path(`M 270 ${y+184} V ${y+211} H 413`,'green');
      path(`M 600 ${y+184} V ${y+211} H 457`,'blue');
      box('feedback-next-product',['×'],413,y+193,44,36,'green');
      path(`M 435 ${y+229} V ${y+250}`,'green');
      box('feedback-next-input',['Next input u_(t+1)','Run all N blocks for the next token'],230,y+250,410,58,'blue');
    }else if(!loop){
      text('One representative layer',mid,finalY+5,'rsm-small');text('Repeat token + channel mixing through depth',mid,finalY+28,'rsm-small');
    }
    return c.finish();
  }

  function drawHcStreams(c,s,branches,o){
    const t=depthFlow.normTrajectory(s),centers=[100,250];
    centers.forEach((x,j)=>{
      const points=[{y:o.start,n:t.laneStates[j][0]}];
      branches.forEach((b,i)=>points.push({y:b.write-96,n:t.laneStates[j][i]},{y:b.write-44,n:t.laneCarried[j][i]},{y:b.write+j*44,n:t.laneCarried[j][i]},{y:b.write+j*44+18,n:t.laneStates[j][i+1]}));
      points.push({y:o.end,n:t.laneStates[j][branches.length]});
      const polygon=points.map(p=>`${x-4*p.n},${p.y}`).concat(points.slice().reverse().map(p=>`${x+4*p.n},${p.y}`)).join(' '),id=o.prefix+'-hc-lane-'+j;
      c.rails.push(`<g data-stream-lane="${j}" data-stream-magnitude="parallel" data-stream-rule="hc" data-magnitude-scenario="${t.scenario}"><defs><clipPath id="${id}"><polygon points="${polygon}"/></clipPath></defs><polygon points="${polygon}" class="rsm-magnitude-band" fill="url(#${o.prefix}-water)"/><path d="M ${x} ${o.start} V ${o.end}" class="rsm-water multi" clip-path="url(#${id})"/></g>`);
      branches.forEach(b=>c.text('Stream '+(j+1),x,b.write+j*44+39,'rsm-magnitude-label'));
    });
  }

  // DCA Fig. 4 supplies the decoder skips. Its history is retained, not remixed
  // like HC streams. Q/K/V stay separate up to the token-attention operations.
  function dcaDiagram(raw=defaults){
    const s=effectiveConfig({...raw,residual:'dca'}),ffnY=768,writeY=ffnY+ffnHeight(s)+48,finalY=writeY+94;
    const c=canvas(900,finalY+140,'DCA: retain depth history, read it independently for Q K V, and append a new decoder output','rsm-dca'),{box,path,text}=c;
    box('embedding',['Input embeddings'],35,16,220,44);path('M 145 60 V 104');
    c.rails.push('<rect data-dca-history="before" x="20" y="80" width="250" height="190" rx="10" fill="#f6faff" stroke="#a9c7df"/>');
    text('READ · History G_t',145,97,'rsm-action-label');
    box('dca-history-embedding',['Embedding e'],40,110,210,36);
    box('dca-history-outputs',['Earlier decoder outputs','f_1, ... f_(t-1)'],40,163,210,54,'blue');
    text('Each entry: [B, T, C]',145,244,'rsm-small');
    // G is a bank, so readers may share this input bus. Their outputs may not.
    path('M 270 116 H 750 V 130','blue');path('M 380 116 V 130','blue');path('M 565 116 V 130','blue');
    ['Q','K','V'].forEach((name,i)=>{
      const x=310+i*185,mid=x+70;
      box('dca-read-'+name,['GRN_'+name,'Read all entries'],x,130,140,50,'green');
      path(`M ${mid} 180 V 212`,'green');box('dca-norm-'+name,['Norm'],x,212,140,30,'green');
      path(`M ${mid} 242 V 258`);box('dca-proj-'+name,[name+' projection','C -> H * d'],x,258,140,42);
      path(`M ${mid} 300 V 316`);box('dca-heads-'+name,['Split heads','[B, H, T, d]'],x,316,140,42);
    });
    text('Independent depth reads',565,53,'rsm-section-label');text('No depth softmax',565,75,'rsm-small');
    c.rails.push('<rect x="310" y="376" width="530" height="194" rx="10" fill="#f7fbff" stroke="#a9c7df" stroke-dasharray="5 4"/>');
    c.edges.push('<path data-dca-q="" d="M 380 358 V 374 H 420 V 390" class="rsm-wire" fill="none" marker-end="url(#rsm-dca-arrow)"/><path data-dca-k="" d="M 565 358 V 390" class="rsm-wire" fill="none" marker-end="url(#rsm-dca-arrow)"/><path data-dca-v="" d="M 750 358 H 815 V 543 H 645" class="rsm-wire" fill="none" marker-end="url(#rsm-dca-arrow)"/>');
    box('mixer0',['Q * K^T / sqrt(d)'],335,390,310,34);
    path('M 490 424 V 438');box('dca-causal-mask',['Causal mask'],335,438,310,30,'blue');drawMask(c,'dense',714,394);
    path('M 490 468 V 482');box('dca-softmax',['Softmax over token positions'],335,482,310,30,'purple');
    path('M 490 512 V 526');box('dca-context',['Attention weights * V'],335,526,310,34);
    path('M 490 560 V 574 H 580 V 590');box('dca-attention-output',['Merge heads -> O projection','a [B, T, C]'],410,590,340,44);
    c.edges.push('<path data-dca-query-skip="" d="M 380 195 H 285 V 675 H 556" class="rsm-wire green" fill="none" marker-end="url(#rsm-dca-arrow)"/>');
    text('r_Q · before Norm',382,659,'rsm-small');path('M 580 634 V 656');box('dca-ffn-input',['+'],556,656,48,38);
    text('r_Q + a',663,681,'rsm-small');path('M 580 694 V 712');box('dca-ffn-norm',['Norm'],410,712,340,30,'green');path(`M 580 742 V ${ffnY}`);
    drawFFN(c,s,{id:'mixer1',x:400,y:ffnY,width:360,title:ffnType(s).label+' FFN',hidden:ffnType(s).gated?'C_ff':'4C'});
    path(`M 580 ${ffnY+ffnHeight(s)} V ${writeY-18}`);box('dca-layer-output',['+'],562,writeY-18,36,36);
    c.edges.push(`<path data-dca-attention-skip="" d="M 750 612 H 865 V ${writeY} H 598" class="rsm-wire" fill="none" marker-end="url(#rsm-dca-arrow)"/>`);
    text('a',842,writeY-13,'rsm-small');text('f_t = a + m',580,writeY+43,'rsm-small');
    c.rails.push(`<rect data-dca-history="after" x="20" y="${writeY-98}" width="250" height="150" rx="10" fill="#f6faff" stroke="#a9c7df"/>`);
    text('WRITE · append f_t',145,writeY-78,'rsm-action-label');
    box('dca-retained-history',['e, f_1, ... f_(t-1)'],40,writeY-62,210,34);
    c.edges.push(`<path data-dca-retain="" d="M 145 270 V ${writeY-62}" class="rsm-history-retain" fill="none" marker-end="url(#rsm-dca-arrow)"/>`);
    text('KEEP earlier entries',145,321,'rsm-small');
    box('dca-append',['New entry: f_t = a + m'],40,writeY-18,210,36,'blue');path(`M 562 ${writeY} H 250`,'blue');
    path(`M 145 ${writeY+52} V ${finalY}`);box('dca-final-read',['Final GRN read','after all decoder layers'],35,finalY,220,48,'green');
    path(`M 145 ${finalY+48} V ${finalY+70}`);box('head',['LM head'],35,finalY+70,220,44);
    text('History grows by one entry per A/M pair',580,finalY+22,'rsm-small');text('r_Q is read, not added again to f_t',580,finalY+46,'rsm-small');
    return c.finish();
  }

  function ngptDiagram(raw=ngptPreset){
    const s={...effectiveConfig({...raw,residual:'ngpt'}),magnitudeScenario:raw.magnitudeScenario},original=s.ffn==='glu'&&s.activation==='silu';
    const mergeY=original?1184:910+ffnHeight(s)+20,headY=mergeY+166;
    const c=canvas(900,mergeY+286,'nGPT residual dynamics with '+(original?'original SwiGLU':ffnType(s).label+'; illustrative modified FFN'),'rsm-ngpt'),{box,path,text}=c;
    drawMagnitudeStream(c,s,[{tap:134,write:755,normStart:794,normEnd:832},{tap:895,write:mergeY+65,normStart:mergeY+104,normEnd:mergeY+142}],{rail:270,start:75,stackTop:75,end:headY,stop:headY+10,prefix:'rsm-ngpt'});
    box('embedding',['Token embedding','Unit-L2 vectors · [B, T, C]'],135,20,270,55,'green');
    text('Residual stream',120,198,'rsm-stream-title');text('||h||_2 = 1',120,222,'rsm-small');text('CARRY',120,250,'rsm-action-label');
    box('weight-constraint',['TRAINING · after optimizer step','Unit-L2 weight vectors along C','Fixed norm -> weight decay = 0'],430,14,410,72,'green');
    // Table 1 / Eqs. 10–11: the branch and merged state have separate L2 norms.
    function merge(i,y,alpha){
      box('branch'+i,['b = L2(branch output)'],430,y,360,36,'green');
      path(`M 610 ${y+36} V ${y+65} H 410`,'green');
      box('write'+i,[`h + ${alpha} * (b - h)`],130,y+44,280,42,'green');
      text('WRITE',70,y+71,'rsm-action-label');
      box('postnorm'+i,['L2 · return to unit sphere'],130,y+104,280,38,'green');
      text(`${alpha}: learned nonnegative [C] vector`,610,y+94,'rsm-small');
      text('One coefficient per channel; shared across tokens',610,y+115,'rsm-small');
    }
    text('01  TOKEN MIXING · nGPT ATTENTION',610,109,'rsm-section-label');
    text('READ',350,124,'rsm-action-label');path('M 270 134 H 610 V 160');
    c.rails.push('<rect x="420" y="150" width="400" height="464" rx="10" fill="#f7fbff" stroke="#a9c7df" stroke-dasharray="5 4"/>');
    for(const [name,x] of [['Q',430],['K',565],['V',700]]){
      const mid=x+55;path(`M 610 160 H ${mid} V 174`);
      box(name.toLowerCase()+'-projection',[name+' proj','C -> H * d'],x,174,110,44);
      path(`M ${mid} 218 V 230`);box(name.toLowerCase()+'-reshape',['Split heads'],x,230,110,28);
    }
    text('[B, H, T, d] · H * d = C',610,278,'rsm-small');
    for(const [name,x] of [['Q',430],['K',565]]){
      const mid=x+55;path(`M ${mid} 258 V 294`);box(name.toLowerCase()+'-rope',['RoPE'],x,294,110,28,'blue');
      path(`M ${mid} 322 V 334`);box(name.toLowerCase()+'-l2',['Unit L2'],x,334,110,28,'green');
      path(`M ${mid} 362 V 374`);box(name.toLowerCase()+'-scale',['* s_qk'],x,374,110,28,'green');
      path(`M ${mid} 402 V 412 H 550 V 422`,'green');
    }
    text('Learned s_qk [H, d]',750,342,'rsm-small');text('shared by Q and K',750,361,'rsm-small');
    box('mixer0',['Q * K^T'],430,422,240,30);path('M 550 452 V 462');
    box('attention-score-scale',['* sqrt(d)'],430,462,240,28,'purple');path('M 550 490 V 500');
    box('attention-mask',['Causal mask'],430,500,240,28,'blue');drawMask(c,'dense',720,425);path('M 720 461 H 700 V 514 H 670','blue');
    path('M 550 528 V 538');box('attention-softmax',['Softmax over keys'],430,538,240,28,'purple');
    path('M 550 566 V 576');box('attention-values',['Weights * V'],430,576,240,28);
    path('M 755 258 H 835 V 590 H 670');path('M 550 604 V 618 H 610 V 628');
    box('attention-output',['Merge heads -> [B, T, C]','O proj · C -> C'],430,628,360,48);path('M 610 676 V 690');merge(0,690,'alpha_A');

    text('02  CHANNEL MIXING · '+(original?'nGPT SwiGLU':'MODIFIED FFN'),610,866,'rsm-section-label');
    text('READ',350,885,'rsm-action-label');path(`M 270 895 H 610 V ${original?923:910}`);
    if(original){
    // Paper Eqs. 20–21 place sqrt(C) on the gate. The public code applies
    // the same fixed scalar to both branches; branch-output L2 cancels it on up.
    c.rails.push('<rect x="420" y="910" width="400" height="264" rx="10" fill="#f7fbff" stroke="#a9c7df" stroke-dasharray="5 4"/>');
    for(const [name,x] of [['Gate',430],['Up',630]]){
      const mid=x+85;path(`M 610 923 H ${mid} V 934`);
      box('mixer1-'+name.toLowerCase(),[name+' proj','C -> F'],x,934,170,42);
      const shape=c.shapes.pop();c.shapes.push(shape.replace('rx="7"','rx="7" style="fill:none;stroke:none"').replace(/(<text)/,`<path class="rsm-ffn-projection" d="M ${x+15} 934 H ${x+155} L ${x+170} 976 H ${x} Z"/>$1`));
      path(`M ${mid} 976 V 988`);box('mixer1-'+name.toLowerCase()+'-scale',[name==='Gate'?'* s_v':'* s_u'],x,988,170,28,'green');
    }
    path('M 515 1016 V 1026');box('mixer1-fixed-scale',['* sqrt(C)'],430,1026,170,28,'purple');
    path('M 515 1054 V 1064');box('mixer1-activation',['SiLU'],430,1064,170,28,'purple');
    path('M 515 1092 V 1104 H 580');path('M 715 1016 V 1104 H 640');box('mixer1-product',['*'],580,1090,60,28,'green');
    path('M 610 1118 V 1130');box('mixer1',['Down proj · F -> C'],430,1130,360,32);
    const down=c.shapes.pop();c.shapes.push(down.replace('rx="7"','rx="7" style="fill:none;stroke:none"').replace(/(<text)/,'<path class="rsm-ffn-projection" d="M 430 1130 H 790 L 775 1162 H 445 Z"/>$1'));
    text('s_u, s_v: learned [F] vectors',715,1047,'rsm-small');text('F = 4C in public code',715,1067,'rsm-small');
    path(`M 610 1162 V ${mergeY}`);
    }else{
      drawFFN(c,s,{id:'mixer1',x:430,y:910,width:360,title:ffnType(s).label+' FFN',hidden:s.ffn==='glu'?'C_ff':'4C'});
      path(`M 610 ${910+ffnHeight(s)} V ${mergeY}`);
    }
    merge(1,mergeY,'alpha_M');
    box('head',['LM head · C -> V','Unit-L2 output weight vectors'],130,headY,280,50,'green');
    path(`M 270 ${headY+50} V ${headY+64}`);box('logit-scale',['Logits * s_z · learned [V]'],130,headY+64,280,36,'green');
    text(original?'Repeat both sublayers through depth':'Custom FFN · not evaluated in the nGPT paper',610,headY+10,'rsm-small');
    text(original?'State is already unit L2; no final RMSNorm':'Activation scale and initialization need separate tuning',610,headY+32,'rsm-small');
    text('L2(x) = x / ||x||_2 · no gain',610,headY+67,'rsm-small');text('Learned alpha is not restricted to [0, 1]',610,headY+89,'rsm-small');
    return c.finish();
  }

  const activationFormula={relu:'f(x) = max(0, x)',relu2:'f(x) = max(0, x)^2',gelu:'f(x) = x * Phi(x)',silu:'f(x) = x * sigmoid(x)',situ:'g = W_g x; u = W_u x; output = W_d [(4 * tanh(g / 4) * sigmoid(g)) * (25 * tanh(u / 25))]',gptoss:'g = min(gate, 7); u = clip(up, -7, 7); output = g * sigmoid(1.702 * g) * (u + 1)'};
  function activationValue(id,x){
    if(id==='relu')return Math.max(0,x);
    if(id==='relu2')return Math.max(0,x)**2;
    if(id==='silu')return x/(1+Math.exp(-x));
    if(id==='gptoss'){const g=Math.min(x,7);return g/(1+Math.exp(-1.702*g));}
    if(id==='situ')return 4*Math.tanh(x/4)/(1+Math.exp(-x));
    if(id==='situ-up')return 25*Math.tanh(x/25);
    if(id==='gptoss-up')return Math.min(7,Math.max(-7,x))+1;
    // Gaussian CDF via the Abramowitz-Stegun erf approximation (absolute error < 1.5e-7).
    const z=Math.abs(x)/Math.SQRT2,t=1/(1+.3275911*z),erf=1-(((((1.061405429*t-1.453152027)*t)+1.421413741)*t-.284496736)*t+.254829592)*t*Math.exp(-z*z);
    return .5*x*(1+Math.sign(x)*erf);
  }
  const activationRanges={detail:{xmin:-3,xmax:3,ymin:-1,ymax:9,ticks:[-3,-2,-1,0,1,2,3],yTicks:[-1,0,3,6,9]},full:{xmin:-8,xmax:8,ymin:-8,ymax:64,ticks:[-8,-4,0,4,8],yTicks:[-8,0,16,32,48,64]}};
  // Keep zero and both signs. Tick labels report the original activation values.
  function activationGraph(id,range='full',scale='symlog'){
    const up=id.endsWith('-up'),situ=id.startsWith('situ'),{xmin,xmax,ymin,ymax,ticks,yTicks}=activationRanges[range==='full'?'full':'detail'],clipId='rsm-activation-clip-'+id+'-'+(range==='full'?'full':'detail');
    const symlog=scale==='symlog',transform=y=>symlog?Math.sign(y)*Math.log1p(Math.abs(y)/.5):y;
    const grid=symlog?(range==='full'?[-8,-1,0,1,8,64]:[-1,0,1,3,9]):yTicks;
    const px=x=>32+(x-xmin)/(xmax-xmin)*190,py=y=>145-(transform(y)-transform(ymin))/(transform(ymax)-transform(ymin))*122;
    const pathFor=key=>Array.from({length:241},(_,i)=>{const x=xmin+(xmax-xmin)*i/240;return `${i?'L':'M'}${px(x).toFixed(2)} ${py(activationValue(key,x)).toFixed(2)}`;}).join(' ');
    const reference=['situ','gptoss'].includes(id)?`<path data-gate-reference="silu" d="${pathFor('silu')}" clip-path="url(#${clipId})" fill="none" stroke="#13837d" stroke-width="2.5" stroke-dasharray="5 4"/>`:'';
    const cutoff=id==='gptoss'&&xmax>7?`<path d="M ${px(7)} 23 V 145" stroke="#bc7841" stroke-dasharray="3 3"/><text x="${px(7)}" text-anchor="middle" y="14">7</text>`:'';
    return `<svg xmlns="http://www.w3.org/2000/svg" class="rsm-activation-plot" data-y-scale="${symlog?'symlog':'linear'}" data-x-domain="${xmin},${xmax}" data-y-domain="${ymin},${ymax}" viewBox="0 0 240 176" role="img" aria-label="${esc(up?(situ?'SiTU-GLU up factor: 25 * tanh(x / 25)':'GPT-oss up path: clip(x, -7, 7) + 1'):choiceLabel('activation',id)+(['gptoss','situ'].includes(id)?' gate factor only':'')+' activation curve')}"><title>${esc(up?(situ?'25 * tanh(x / 25)':'clip(x, -7, 7) + 1'):activationFormula[id])}</title><defs><clipPath id="${clipId}"><rect x="32" y="23" width="190" height="122"/></clipPath></defs><path d="M 32 ${py(0)} H 222 M ${px(0)} 23 V 145" stroke="#bcc9ce" fill="none"/>${ticks.map(x=>`<path d="M ${px(x)} 23 V 145" stroke="#e9edf0" stroke-dasharray="3 3"/><text x="${px(x)}" y="162" text-anchor="middle">${x}</text>`).join('')}${grid.map(y=>`<path d="M 32 ${py(y)} H 222" stroke="${y===0?'#bcc9ce':'#e9edf0'}"/><text x="26" y="${py(y)+4}" text-anchor="end">${y}</text>`).join('')}<path data-activation-curve="${id}" d="${pathFor(id)}" clip-path="url(#${clipId})" fill="none" stroke="#8455a7" stroke-width="3.1"/>${reference}${cutoff}<text x="222" y="175" text-anchor="end">x</text><text x="32" y="14">${up?'up factor':['gptoss','situ'].includes(id)?'gate factor':'f(x)'}</text></svg>`;
  }
  function activationGallery(raw,range='full',scale='symlog'){
    range=range==='full'?'full':'detail';
    const s=effectiveConfig(raw),limits=activationRanges[range];
    return `<div class="rsm-activation-range" role="group" aria-label="Activation plot range"><button type="button" data-activation-range="detail" aria-pressed="${range==='detail'}">Zoom in</button><button type="button" data-activation-range="full" aria-pressed="${range==='full'}" title="Show GPT-oss clamp regions">Full range</button></div>
      <div class="rsm-activation-range" role="group" aria-label="Activation y-axis scale"><span>Y</span><button type="button" data-activation-scale="symlog" aria-pressed="${scale==='symlog'}">SymLog</button><button type="button" data-activation-scale="linear" aria-pressed="${scale==='linear'}">Linear</button></div>
      <p class="rsm-activation-caption">${scale==='symlog'?'SymLog keeps zero and negative values while compressing large outputs. ':''}All plots share x [${limits.xmin}, ${limits.xmax}] and y [${limits.ymin}, ${limits.ymax}].</p>
      <p class="rsm-activation-caption"><span class="rsm-silu-key">SiLU</span> is the dashed reference on both GLU gates. Compare their gate factors before multiplying by the up branch.</p><div class="rsm-activation-grid">${settingByKey('activation').options.map(([id,label])=>{
      const reason=settingReason(cleanConfig(raw),'activation')||optionReason(s,'activation',id);
      return `<button type="button" class="rsm-activation-choice" data-activation-choice="${id}" aria-pressed="${id===s.activation}" ${reason?'disabled':''} title="${esc(reason||'Select '+label)}"><strong>${esc(label)}</strong>${activationGraph(id,range,scale)}<span class="rsm-curve-value">f(${limits.xmax}) = ${activationValue(id,limits.xmax).toFixed(2)}</span></button>`;
    }).join('')}</div>${s.activation==='gptoss'?`<p class="rsm-activation-caption">GPT-oss uses a steeper sigmoid and clamps the gate input at 7. The up branch is clamped to [−7, 7] and shifted by +1.</p>${activationGraph('gptoss-up',range,scale)}`:''}${s.activation==='situ'?`<p class="rsm-activation-caption">SiTU-GLU bends smoothly toward 4 on the gate branch. With the up factor bounded by 25, the product has magnitude at most 100 before the down projection.</p>${activationGraph('situ-up',range,scale)}<details class="rsm-situ-tail"><summary>Compare positive tails with SwiGLU</summary>${situTailGraph()}<p class="rsm-activation-caption">Illustrative slice g = u = x, as in Figure 4; real gate and up projections are independent. This separate view expands the axes to reveal saturation.</p></details>`:''}`;
  }


  function situTailGraph(){
    const px=x=>34+(x+10)/110*272,py=y=>165-(y+10)/130*140;
    const curve=fn=>Array.from({length:331},(_,i)=>{const x=-10+i/3;return `${i?'L':'M'}${px(x).toFixed(2)} ${py(fn(x)).toFixed(2)}`;}).join(' ');
    return `<svg xmlns="http://www.w3.org/2000/svg" class="rsm-situ-tail-plot" viewBox="0 0 330 214" role="img" aria-label="Equal-input slice: SiTU-GLU saturates at 100; SwiGLU keeps growing"><defs><clipPath id="rsm-situ-tail-clip"><rect x="34" y="25" width="272" height="140"/></clipPath></defs><path d="M 34 ${py(0)} H 306 M ${px(0)} 25 V 165" stroke="#bcc9ce" fill="none"/>${[0,25,50,75,100].map(x=>`<text x="${px(x)}" y="182" text-anchor="middle">${x}</text>`).join('')}${[0,50,100].map(v=>`<text x="28" y="${py(v)+4}" text-anchor="end">${v}</text>`).join('')}<path d="M 34 ${py(100)} H 306" stroke="#9eabb5" stroke-dasharray="3 3"/><g clip-path="url(#rsm-situ-tail-clip)"><path data-situ-tail="swiglu" d="${curve(x=>activationValue('silu',x)*x)}" fill="none" stroke="#b77b39" stroke-width="2"/><path data-situ-tail="situ" d="${curve(x=>activationValue('situ',x)*activationValue('situ-up',x))}" fill="none" stroke="#8455a7" stroke-width="2.5"/></g><text x="34" y="14">Gate factor * up factor</text><text x="300" y="196" text-anchor="end">g = u = x</text><text x="40" y="212" fill="#8455a7">SiTU-GLU</text><text x="160" y="212" fill="#b77b39">SwiGLU</text></svg>`;
  }

  function edm2Operators(){
    const c=canvas(480,445,'EDM2 operator recipe: weight normalization, corrected SiLU and width-aware concatenation','rsm-edm2-operators'),{text,box,path}=c;
    text('WEIGHTS · MPConv / linear',240,24,'rsm-section-label');
    box('edm2-project-weight',['Stored W -> row / filter RMS 1','Training: forced projection, no gradient'],25,40,430,48,'green');
    path('M 240 88 V 104','green');
    box('edm2-forward-weight',['Normalize W again in forward','Differentiable weight normalization'],25,104,430,48,'green');
    path('M 240 152 V 168','green');
    box('edm2-fanin',['* 1 / sqrt(fan_in)'],85,168,310,36,'purple');
    text('Additional learned gains on output / conditioning paths',240,225,'rsm-small');
    text('NONLINEARITY · MP-SiLU',240,264,'rsm-section-label');
    box('edm2-silu',['SiLU(x) / 0.596'],85,279,310,36,'purple');
    text('Unit Gaussian input -> expected squared magnitude near 1',240,336,'rsm-small');
    text('U-NET SKIPS · MP-Cat',240,375,'rsm-section-label');
    box('edm2-cat',['Scale each input by its width and t','Then concatenate along channels'],25,390,430,48,'purple');
    return `<div class="rsm-edm2-operators"><h4>Other parts of the EDM2 recipe</h4><div class="rsm-focus">${c.finish()}</div><p class="rsm-scope">The training forward first projects stored weights without gradients, then normalizes them differentiably for use. Ignoring epsilon, the default effective weight row has L2 norm 1 and RMS 1 / sqrt(fan_in). This differs from the stored row, whose RMS is 1. Projection prevents weight-size drift; the differentiable normalization also projects loss gradients onto the tangent plane.</p><p class="rsm-scope">MP-SiLU uses a fixed Gaussian-calibrated correction, not an input-dependent norm. It is not automatically applied to the selected FFN. MP-Cat balances U-Net skip inputs independently of their channel counts; it is not attention head merging.</p><code class="rsm-formula">q = sqrt((1 - t)^2 + t^2)<br>MP-Cat(a,b) = sqrt(C_a + C_b) / q * concat((1 - t) * a / sqrt(C_a), t * b / sqrt(C_b))</code></div>`;
  }

  function xsaExample(){
    return `<code class="rsm-formula">c = (y_t^T v_t) / (v_t^T v_t + 1e-6)<br>z_t = y_t - c * v_t</code>
    <div class="rsm-focus"><svg class="rsm-xsa-example" xmlns="http://www.w3.org/2000/svg" viewBox="-18 0 302 168" role="img" aria-label="One head. With own value (1, 0), subtracting the horizontal component of context (3, 2) leaves approximately (0, 2).">
      <g fill="none" stroke-width="2.5" stroke-linecap="round">
        <path d="M 46 132 H 208 V 24" stroke="#c4d3df" stroke-width="1.5" stroke-dasharray="3 5"/>
        <path d="M 46 120 H 58 V 132" stroke="#80909b" stroke-width="1.5"/>
        <path d="M 46 132 L 206 25 m -10 1 l 10 -1 -4 10" stroke="#b36b28"/>
        <path d="M 46 132 H 100 m -7 -4 l 7 4 -7 4" stroke="#40734f"/>
        <path d="M 208 24 H 51" stroke="#8972aa" stroke-dasharray="4 4"/>
        <path d="M 59 19 L 51 24 59 29" stroke="#8972aa"/>
        <path d="M 46 132 V 24 m -4 8 l 4 -8 4 8" stroke="#21679c"/>
      </g>
      <g font-family="system-ui, sans-serif" font-size="12" font-weight="600">
        <text x="129" y="15" text-anchor="middle" fill="#79549b">Subtract c v_t</text>
        <text x="215" y="28" fill="#b36b28">y_t (3, 2)</text>
        <text x="37" y="64" text-anchor="end" fill="#21679c">z_t</text>
        <text x="37" y="80" text-anchor="end" fill="#21679c">≈ (0, 2)</text>
        <text x="46" y="152" fill="#40734f">v_t (1, 0)</text>
      </g>
    </svg></div>`;
  }
  function relu2History(){
    const ref=(label,url)=>`<a href="${esc(url)}" target="_blank" rel="noopener">${esc(label)}</a>`;
    return `<p class="rsm-scope">NVIDIA kept ReLU² as it moved from dense FFNs in ${ref('Nemotron-3 (2023)','https://github.com/NVIDIA/NeMo-Framework-Launcher/blob/main/launcher_scripts/conf/training/nemotron/nemotron_8b.yaml#L87')} and ${ref('Nemotron-H','https://arxiv.org/pdf/2504.03624#page=4')} to MoE in ${ref('Nemotron 3 Nano','https://arxiv.org/pdf/2512.20848#page=3')} and LatentMoE in ${ref('Super','https://arxiv.org/pdf/2604.12374#page=5')} and ${ref('Ultra','https://arxiv.org/pdf/2606.15007#page=3')}.</p>`;
  }
  function valueEmbeddingNote(){
    const ref=(label,url)=>`<a href="${esc(url)}" target="_blank" rel="noopener">${esc(label)}</a>`;
    return `<p class="rsm-scope"><strong>Learned value embeddings · nanochat.</strong> Every other layer, including the last, has its own ${ref('lookup table',nanochat+'#L174-L178')}. The ${ref('token ID',nanochat+'#L456-L459')} picks the vector <code>ve</code>. Each KV head uses the first 12 channels of the normalized attention input to decide how much to add before attention.</p>
      <code class="rsm-formula" data-math-skip>gate = 3 * sigmoid(gate_proj(x[..., :12]))<br>v = v + gate[..., None] * ve</code>
      <p class="rsm-scope">${ref('Xidulu','https://x.com/xidulu/status/2124885229852676407')} trained a 16-layer nanochat for 14 passes over a code corpus. Stronger weight decay lowered validation loss with value embeddings (500M parameters) and raised it without them (250M). The twofold difference in parameter count makes it hard to isolate the effect of the tables on ${ref('overfitting','https://x.com/xidulu/status/2124872904462532660')}.</p>`;
  }
  function detail(id,config=defaults){
    if(id==='baseline')return `<p class="rsm-detail-kicker">STARTING COMBINATION</p><h3>${baseline.label}</h3><p class="rsm-scope">Global causal MHA + dense GELU FFN + LayerNorm prenorm + additive residuals. Each sublayer reads a normalized copy; the main state continues through the skip path.</p><code class="rsm-formula">a = x + MHA(LayerNorm(x))<br>y = a + FFN(LayerNorm(a))</code><dl class="rsm-relations"><div><dt>Branch read</dt><dd>LayerNorm before attention and FFN</dd></div><div><dt>Branch write</dt><dd>No output norm before addition</dd></div><div><dt>Stream after merge</dt><dd>No per-sublayer stream norm; final LayerNorm before the LM head</dd></div><div><dt>Merge rule</dt><dd>Old state + branch output, both with coefficient 1</dd></div></dl><p class="rsm-scope">A schematic starting point, with checkpoint dimensions and training details omitted. The FFN expands [B, T, C] to [B, T, 4C], applies GELU, then projects back to [B, T, C].</p><a href="https://github.com/openai/gpt-2/blob/master/src/model.py" target="_blank" rel="noopener">Official code -></a>`;
    const m=items.get(id);let scope='';
    if(id==='embedding-norm'&&config.feedback==='fbt')scope='Here normalization sets the scale of the token embedding before it gates the previous hidden state. The fused input u_t can have a different RMS.';
    else if(id==='embedding-norm')scope='With zero mean and Var(W_emb) = 1, wide embeddings start near unit RMS. That scale can drift during training. The embedding norm acts only at lookup, before the first layer.';
    if(id==='embedding-skip'){
      const normalized=effectiveConfig(config).embeddingNorm==='rms';
      scope=(normalized?'Save e0 = rms(Embedding(tokens)) once, as in Talkie.':'Save e0 = Embedding(tokens) once. Enable Gain-free RMSNorm to match Talkie’s input.')+' After each A/M pair, add s_l * e0 at the same token position. Each layer learns one scalar s_l, initialized to 0 in the public constructor.';
    }
    if(id==='attnres'||id==='split')scope='Full AttnRes reads earlier sublayer outputs; the diagram shows Block AttnRes with completed sums and a current partial sum. Kimi K3 normalizes depth keys only; Inkling normalizes depth keys and values. With just the embedding available, the first attention has one source with weight 1. With two sources, the first MLP’s query can learn even from a 50/50 start.';
    if(id==='hc')scope='X has n width-C streams. A_m [n, 1] reads, A_r [n, n] carries, and B [1, n] writes. Static HC learns these coefficients. Dynamic HC adds learned-scale * tanh(projection(Norm(X))) corrections conditioned on the token. Coefficients are shared across channels, can be signed and need not sum to one. Each attention and FFN branch has its own connection. Repeat the embedding at entry and sum streams at exit. Unlike mHC, HC does not constrain A_r to be doubly stochastic.';
    if(id==='dca')scope='Three independent GRN-v3 readers use embedding and previous decoder outputs. Each mixes sources with learned channel-dependent base weights plus an input-dependent term. This is not depth softmax: weights need not sum to one. The token attention still uses a causal softmax. Figure 4 supplies the skip layout: r_Q enters the FFN input through r_Q + a, but the stored decoder output is a + FFN(Norm(r_Q + a)). Section 3.1 also describes a memory-saving bank: embedding, sum of older outputs, and the most recent k outputs. The sketch shows full history. Figure 3 puts Norm and base-weight addition before ReLU, while the displayed section 3.1 equation adds the base after ReLU and omits that Norm; the exact coefficient ordering remains unresolved here, so the reader stays schematic.';
    if(id==='gr')scope='In Qwen’s 20-layer experiment, one stream carried early features across more than ten layers. The other three mostly served short paths. The model learned these roles during training.';
    if(id==='ihc')scope='Hy4 uses four streams. H_pre reads across them, then H_post writes a gated copy of h to each stream. The identity skip fixes only the carry, so the update can change the activation norm.';
    if(id==='mhc')scope='H_res is constrained toward a doubly stochastic matrix: nonnegative entries with row/column sums near one. H_pre aggregates streams; H_post writes back. It mixes parallel streams rather than the layer history.';
    if(id==='depthscale')scope='L is total decoder depth, not the current layer index. The code applies c = L_base/L to both attention and FFN outputs; its depth sweep uses L_base = 3. This sketch sets L_base = 1 to display 1/L. CompleteP-style transfer also scales optimizer hyperparameters (Table 1); this selector shows only the forward multiplier. Other module choices are schematic compositions.';
    if(id==='edm2')scope='EDM2 is a diffusion U-Net method. This selectable Transformer-style diagram isolates MP-Sum; it does not silently replace the selected mixers or activations with an EDM2 network. The mp_sum helper defaults to t = 0.5. At the U-Net block default t = 0.3, carry and write coefficients are approximately 0.919 and 0.394: their squares sum to 1, not their values. Equal input RMS and zero cross moment imply preserved expected RMS. Correlated branches can change it; there is no post-sum normalization in MP-Sum itself. Unlike Beam, t stays fixed across depth. Unlike nGPT, this does not project every state to unit L2. The original encoder also applies pixel normalization, and attention normalizes Q, K and V across head channels. Diffusion conditioning, resampling and U-Net skips are outside the main sketch.';
    if(id==='dsres')scope='h is the normalized branch output in Beam; n counts sublayer additions. These coefficients satisfy a^2 + b^2 = 1, not a + b = 1. This is a depth-dependent weighted sum, not a convex interpolation. With equal branch RMS c and negligible cross terms, Beam derives RMS(x_n) approximately c, not necessarily 1. Learned output gains set c; Beam initializes them to 1 / sqrt(L).';
    if(id==='gated')scope='Learned coefficients may be static parameters or input-dependent gates. The diagram uses a normalized branch as an example; gating and normalization placement are separate choices. Convex interpolation additionally requires nonnegative coefficients summing to one.';
    if(id==='ngpt')scope='L2(x) = x / ||x||_2, without a gain; unit L2 is not unit RMS. alpha_A and alpha_M are learned nonnegative [C] vectors, not scalars or sigmoid gates, and need not be at most 1. Weights are renormalized to unit L2 after each optimizer step; the original recipe uses zero weight decay because their norm is constrained. The normalization runs along C: PyTorch input-projection rows and output-projection columns. The original SwiGLU FFN follows paper Eqs. 20–21; public code also multiplies the up path by sqrt(C), which cancels under branch-output L2. Standard FFN and other activations can be composed with the same residual update; the diagram labels them as modified combinations, with activation scale and initialization left for separate tuning. NVIDIA’s public nanoGPT implementation is a reproduction of the paper’s internal Megatron experiments.';
    if(id==='add')scope='h denotes the completed branch output, with any branch normalization already applied. Addition itself does not specify prenorm, sandwichnorm or postnorm; the diagram shows it with prenorm.';
    if(id==='prenorm'||id==='sandwich')scope='The norms sit on the branch. The accumulated state is not normalized at each merge; a separate final norm may still be used before the LM head. LayerNorm vs RMSNorm is another choice.';
    if(id==='deepnorm')scope='Scale the skip by alpha and initialize FFN, V and O weights with beta; Q/K keep their usual initialization. This coupled recipe stabilizes training-time model updates in deep stacks. Both DeepNorm and postnorm normalize the merged state: smaller output norm is not the distinction. For L decoder-only layers, alpha = (2 * L)^(1/4), beta = (8 * L)^(-1/4).';
    if(id==='value')scope='ResFormer blends first-layer and current-layer projected V with fixed or learned coefficients. SVFormer shares the first V outright. Songlin Yang links this work to Inkling 2’s Q/K/V-split AttnRes, where V can read the embedding before projection.';
    if(id==='ripple')scope='Ripple-65B saves e₀ = √5120 × Embedding(tokens) before layer 1. Blend e₀ with the normalized current state before each layer’s own V projection. Inkling 2’s global layers also mix before projection, but a separate V depth query can choose among the embedding and several block states. The Ripple model card reports 65B dense / 12T tokens.';
    if(id==='xsa')scope='Value residuals change V before the weighted sum. XSA keeps the softmax weights intact, including the diagonal when visible. It uses the current token’s value before any sparse selection. Marin leaves V unfiltered and applies a 2 × sigmoid gate per head after XSA.';
    if(id==='conv')scope='Both attention and ShortConv form weighted sums across tokens. Attention compares each Q with eligible K vectors, then uses softmax probabilities shared across the value channels of a head. Static ShortConv reuses learned per-channel taps indexed by relative position. Inkling 2 dynamic taps also depend on the current input, but are predicted directly without QK comparisons against each neighbor. Taps can be negative and are not softmax-normalized. Locality alone is not the distinction: SWA still uses QK-based weights.';
    if(id==='aux-local')scope='K/V filters run after their projections and before attention; Q is unfiltered. Inkling 2 uses static taps on SWA and static + input-dependent taps on global K/V. Both sublayer outputs use separate static filters, after O projection or the combined FFN/MoE output, before the main residual merge (and before an optional write norm in this schematic). Each kernel covers the current token and three predecessors. Static: (h + SConv(h)) / sqrt(5). Dynamic: (h + SConv(h) + DConv(h)) / 3; 3 = sqrt(9). Dynamic taps come from the corresponding K/V projection input and are shared within a head; static taps are per channel. Learning the kernel does not by itself preserve output RMS. Marin uses K-only filtering, plus attention and MoE output filters; it does not filter V. All means these four Inkling 2 placements, not every projection or Q. Recurrent mixers keep their native convolutions separate.';
    if(id==='moe')scope='FFNs can encode learned associations, but knowledge is not confined to them. Sparse activation improves capacity per active compute; matching a dense model with the same total parameters is not guaranteed.';
    if(id==='mlp')scope='Two projections: C x 4C, then 4C x C, with the selected activation between them. The 4C expansion is the illustrated baseline, not a universal width. B and T stay unchanged. Matrix labels use input width x output width.';
    if(id==='glu')scope='Three projections: gate and up each map C to C_ff; ReLU (ReGLU), GELU (GeGLU) or SiLU (SwiGLU) acts only on the gate branch. Multiply the branches, then project C_ff back to C. Matching the parameter count of a two-projection 4C FFN gives C_ff = 8C/3 before rounding. Actual widths vary; routed and shared experts use separate F_r and F_s labels.';
    if(id==='postnorm')scope='The norm acts on the combined stream, so the main skip path also passes through it. The original Transformer used this placement; LayerNorm itself predates the Transformer.';
    if(id==='swa')scope='A smaller softmax domain does not by itself guarantee less noise. Cache savings depend on evicting out-of-window states.';
    if(id==='sparse')scope='The displayed mask is an illustrative query-dependent selection, not measured indexer output. DSA is one content-based method: DeepSeek-V3.2 combines its top-k indexer with MLA. Sparsity and KV representation are separate choices.';
    if(id==='latent')scope='The router reads x at full width. The routed experts read z = W_down x. Combine their outputs at width L, apply W_up once and add the full-width shared branch if enabled.';
    if(id==='mla')scope='DeepSeek-V2 projects one 512-channel latent into distinct content keys and values. Each query concatenates 128 content channels with its own 64 RoPE channels. All keys share the same 64-channel RoPE vector. During decoding, folding the K and V projections into Q and O lets attention use the cached latent directly.';
    if(id==='qk-rms')scope='The illustrated RMS reduction is within each head. Gain parameters are input-independent; normalization factors depend on the input. For a scalar scale, logits = beta_h * cosine(q, k), with beta_h = 1 / temperature_h; larger positive beta gives sharper attention. Per-channel gains also change feature weighting and need not reduce to a scalar temperature. Normalization removes input-scale growth, but unconstrained learned gains can still produce large logits. Long-context attention dilution is a possible tradeoff, not a universal outcome. The original 2020 QKNorm paper used unit L2 plus a learned scalar, rather than this modern RMS variant.';
    if(id==='qk-clip')scope='C_c(x) = x * min(1, c / ||x||_2). Inkling 2 scales Q with a learned [H_Q, d] gain before clipping; K has no learned gain here. Immediately after clipping, |QK^T / sqrt(d)| <= c^2 / sqrt(d). Inkling 2 global attention then multiplies Q by a position-dependent τ(p), so the content bound becomes τ(p)c^2 / sqrt(d) before additive position bias. Unlike normalization, clipping leaves smaller vectors unchanged. This is activation clipping, not weight or gradient clipping.';
    if(id==='qk-ngpt')scope='nGPT uses unit-L2 normalization, not L2 clipping. Each head has a learned [d] scale shared by its Q and K; this is feature-wise weighting rather than one scalar temperature. The score multiplier is sqrt(d), rather than 1 / sqrt(d). Selecting this component alone does not load nGPT weight projection or its residual recipe. The schematic omits model-specific RoPE ordering; the full nGPT view follows its code.';
    if(id==='lightning')scope='MiniMax-01 merges 64 heads of width 128 before a single rmsnorm across 8,192 channels. The sigmoid gate comes next, followed by the output projection.';
    if(id==='mamba')scope='The compact circuit follows Mamba-2: parallel X/B/C/dt projection, ShortConv and SiLU on X/B/C, selective state update/readout, SiLU output gating, normalization and output projection. dt bypasses the convolution. This is not the original Mamba-1 block.';
    if(id==='glm-loop')scope='Example · GLM-5.4 applies one damp gate after each pass through 28 shared layers. This example uses two layers per pass. The gate reads the pass input and determines how far to move toward the new state.';
    if(id==='cross-loop')scope='Inkling 2 Mini runs two six-layer blocks three times. This example uses two passes with one A/M pair per block. Local layers share a current-pass depth read. Global layers split it into Q, K and V reads. Both use separate Q/K/V message gates on later passes. The coda reads the input, the prelude and the two sums from the last pass (B3 and B4 here). After its first write, it also reads its own partial sum.';
    if(id==='ut')scope='The Universal Transformer also studies adaptive halting. Here the core always runs twice, with the same two layers on both passes.';
    if((id==='ut'||id==='attnres'||id==='split')&&config.execution==='ut'&&['attnres','split'].includes(config.residual)){
      scope='Block AttnRes + looping keeps one history across passes. Pass 2 reads B1 and B2 alongside the current sources in each depth softmax. Cross-loop attention uses a separate softmax for B1 and B2 and a gate for each message.';
    }
    if(id==='split')scope+=' Inkling 2 Small splits the current read without looping. Mini adds a second softmax over the previous pass for each message. Songlin Yang cites Value Residual Learning as motivation. In Pengxiang Li’s Mini and VarLoop comparison, the L23 V read gave the embedding a depth softmax weight of 0.87 before V projection.';
    if(id==='cross-loop')scope+=' At the first core attention layer (L6), Pengxiang Li reports a message-to-current-pass norm ratio of 8× in Mini and 2× in VarLoop. Goodfire’s Fig. 4 measures each source’s contribution along the combined input direction after gating.';
    if(id==='moeut')scope='The diagram keeps your mixer and norm choices. In the paper, layernorm feeds Q/K, the routers and the final classifier. The V and FFN data paths read the unnormalized stream, so updates can grow with the residual across passes (Fig. 3).';
    if(id==='fbt')scope='During decoding, h_(t-1) branches before the lmhead. One path predicts token t. The other supplies a continuous vector to its input. The stack runs once per new token. Training shifts hidden states one position to the right between parallel passes (Fig. 2).';
    if(id==='attention-gate')scope='u is the attention input after its input normalization, at the query position. The gate filters the retrieved context, not the QK score map. Headwise gates broadcast over head channels; elementwise gates use a separate coefficient for each head-channel. This is separate from gating the main residual addition.';
    const active=effectiveConfig(config);
    const gateInput=active.xsa==='on'?'XSA(SDPA(Q, K, V), V)':'SDPA(Q, K, V)';
    if(id==='situ')scope='Kimi K3 Figure 4 and Eq. 12 use a = 4, b = 25. Gate and up projections are independent: a*tanh(g/a) multiplies sigmoid(g), which receives raw g. The up factor is b*tanh(u/b). Their product is bounded by a*b = 100; the final down projection is not bounded by this number. Near the origin the factors approach SwiGLU. Smooth saturation avoids a hard clipping boundary but still reduces tail gradients. These are illustrative Kimi K3 constants, not universal SiTU-GLU hyperparameters.';
    if(id==='gptoss')scope='Official swiglu() uses sigmoid slope 1.702. The gate is capped only above at 7; the up path is clamped to [-7, 7], then receives a fixed +1. That +1 is not inside SiLU. The graph shows the gate factor separately from the up factor. Projection biases in GPT-oss are additional learned parameters; they are separate from this fixed +1.';
    if(id==='relu2')scope='A neuron can output zero for one token and fire on the next. A dead neuron contributes little across many inputs and receives persistently small updates during training.';
    if(id==='gelu')scope='Phi is the standard normal CDF. The plotted curve uses an erf approximation; implementations may instead use a tanh approximation.';
    const qkFormula={'qk-rms':'q = rms(q) * g_Q; k = rms(k) * g_K; logits = q @ k^T / sqrt(d)','qk-clip':'q = C_c(g_Q * q); k = C_c(k)','qk-ngpt':'q = L2(q) * s_qk; k = L2(k) * s_qk; logits = sqrt(d) * (q @ k^T)'};
    const f=id==='fbt'?`u_t = (W_H h_(t-1)) × sigmoid(W_G ${effectiveConfig(config).embeddingNorm==='rms'?'rms(e_t)':'e_t'})`:(id==='embedding-skip'?'u = x + A(N(x)); v = u + M(N(u)); x_next = v + s_l * e0':null)||(id==='aux-local'?'static: y[t,c] = (h[t,c] + sum_(j=0..3) w[j,c] * h[t-j,c]) / sqrt(5)':null)||qkFormula[id]||(id==='ngpt'?'b = L2(F(h)); h_next = L2(h + alpha * (b - h))':activationFormula[id]||(id==='attention-gate'?`g = sigmoid(u W_g); z = ${gateInput} * g; output = merge_heads(z) W_O`:formula[id]));
    const roles=residualRoles[id],roleHTML=roles?['read','carry','write'].map(key=>`<div><dt>${key.toUpperCase()}</dt><dd>${esc(roles[key])}</dd></div>`).join(''):'';
    const comparison=['glm-loop','cross-loop','moeut','fbt'].includes(id);
    return `<p class="rsm-detail-kicker">${roles?'RESIDUAL CONNECTIONS · READ / CARRY / WRITE':'SELECTED CONTRIBUTION'}</p><h3>${esc(m.label)}</h3><dl class="rsm-tradeoffs"><div><dt>Summary</dt><dd>${esc(m.why)}</dd></div>${comparison?`<div class="rsm-loop-difference"><dt>Compared with a plain loop</dt><dd>${esc(m.alternative)}</dd></div>`:''}<div><dt>Pros</dt><dd>${esc(m.pros)}</dd></div><div><dt>Cons</dt><dd>${esc(m.cons)}</dd></div></dl>${f?`<code class="rsm-formula">${esc(f)}</code>`:''}${id==='xsa'?xsaExample():''}${id==='attention-gate'?`<div class="rsm-focus">${gateDiagram(active.attentionGate,active.xsa==='on')}</div>`:''}<dl class="rsm-relations">${roleHTML}${comparison?'':`<div><dt>Changes / alternative to</dt><dd>${esc(m.alternative)}</dd></div>`}<div><dt>Works with</dt><dd>${esc(m.with)}</dd></div></dl>${scope?`<p class="rsm-scope">${esc(scope)}</p>`:''}${id==='value'?valueEmbeddingNote():''}${id==='relu2'?relu2History():''}${id==='edm2'?edm2Operators():''}${id==='ngpt'?depthFlow.ngptGeometry('rsm-ngpt-contribution'):''}${['qk-clip','qk-ngpt'].includes(id)?qkNgptComparison():''}${methodSourcesHTML(id)}`;
  }

  function methodSources(id){
    const m=items.get(id);if(!m)return [];
    const link=(kind,label,url)=>({kind,label,url});
    if(id==='hc'||id==='mhc'){
      const ref=connectionEvidence[id];
      return [link('Paper / figure',id==='hc'?'HC · Fig. 2, p. 2':'mHC · Fig. 1, p. 1',ref.url)];
    }
    if(id==='gr'){
      const ref=connectionEvidence.gr;
      return [link('Qwen3.8-Flash-Next','GR · Eqs. 30–34, p. 11',ref.rule),link('Architecture','Fig. 1, p. 2',ref.url),link('Learned paths','Fig. 7, p. 13',ref.paths.url)];
    }
    if(id==='ihc')return [link('Model card','Hy4 · four iHC streams',m.source),link('Official code','Hy4 · read gates and identity skips',connectionEvidence.ihc.code)];
    if(id==='mla')return [link('Paper / figure','DeepSeek-V2 · Fig. 2, p. 5',headEvidence.pdf+'#page=5'),link('Cache','Fig. 3, p. 7',headEvidence.pdf+'#page=7'),link('Memory','Table 1, p. 9',headEvidence.pdf+'#page=9')];
    if(id==='embedding-norm')return [link('Official code','Talkie · input embedding normalization',m.source)];
    if(id==='embedding-skip')return [link('Official code','Talkie · Block.forward; one embedding write per A/M pair',talkieEvidence.url)];
    if(id==='glm-loop')return [link('Official post','GLM-5.4 · gated progressive updates',m.source),link('Figure','Z.ai · two-pass loop and hybrid KV cache','https://z-ai-bj.oss-cn-beijing.aliyuncs.com/prompts-rich-media-resources/5.4-blog/image.png')];
    if(id==='ut')return [link('Paper / figure','Universal Transformer · Figure 2 · PDF p.4','https://arxiv.org/pdf/1807.03819#page=4')];
    if(id==='cross-loop')return [link('Architecture','Thinking Machines · Looping design','https://thinkingmachines.ai/news/inkling-2-mini/#looping-design'),link('Figures 1–4','Goodfire · cross-loop attention and attribution',m.source),link('Measurements','Pengxiang Li · Mini and VarLoop',miniReads),link('Official code','Loop state and message reads','https://github.com/huggingface/transformers/blob/2f1bc5e321b9a736200a590d6e7743ccdeb60772/src/transformers/models/inkling2_loop/modeling_inkling2_loop.py#L1397-L1442')];
    if(id==='moeut')return [link('Paper / figures','MoEUT · grouped sharing Fig. 1; full architecture Fig. 3 · PDF p.4',moeutEvidence.url)];
    if(id==='aux-local')return [link('Paper','Canon(res) · local-copy motivation, section 4',localMixerEvidence.paper),link('Official code','Inkling 2 · K/V and both output filters',inkling),link('Architecture ablation','Marin · ShortConv placement','https://openathena.ai/blog/marin-535b-architecture/')];
    if(id==='conv')return [link('Paper','Canon · induction-circuit motivation, section 4',localMixerEvidence.paper),link('Architecture ablation','Marin · ShortConv placement','https://openathena.ai/blog/marin-535b-architecture/'),link('Official code','Inkling 2 · K/V ShortConv',inkling)];
    if(id==='qk-rms')return [link('Paper','QKNorm · original L2 method',paper('2010.04245')),link('Paper','OlmPool · RMS variants',m.source)];
    if(id==='ngpt')return [link('Paper / equations','nGPT · Table 1, Eqs. 6–11 · PDF pp.2–3',ngptEvidence.paper),link('Official code','Forward · normalized channelwise update',ngptEvidence.code+'#L126-L157'),link('Official code','Training · AdamW step, then unit-norm weight projection; weight decay 0',ngptEvidence.trainingCode+'#L358-L461')];
    if(id==='qk-clip')return [link('Official code','Inkling Q/K clipping',inkling+'#L136-L162'),link('Related method','nGPT · unit-L2 normalization',ngptEvidence.paper)];
    if(id==='split')return [link('Technical report','Inkling 2 Small','https://huggingface.co/thinkingmachines/Inkling-2-Small'),link('Official code',m.label,inkling+'#L816-L852'),link('Paper','Value Residual Learning',paper('2410.17897')),link('Design motivation','Songlin Yang · split depth reads',splitMotivation),link('Measurements','Pengxiang Li · L23 V input',miniReads)];
    if(id==='relu2')return [link('Paper','Primer · squared ReLU',m.source),link('Neuron death','Aurora · §3.2 and Appendix B','https://arxiv.org/html/2606.27715v1#S3.SS2')];
    if(id==='situ')return [link('Paper / figure','Kimi K3 · Figure 4, Eq. 12 · PDF p.7','https://arxiv.org/pdf/2607.24653v2#page=7')];
    if(id==='gptoss')return [link('Model card','GPT-oss',paper('2508.10925')),link('Official code','swiglu()',m.source)];
    if(id==='gated')return [link('Official code','Muse Spark residual gates · TorchTitan',m.source),
      link('Official code','Muse Spark residual gates · Transformers','https://github.com/huggingface/transformers/blob/683b721971417b3b2c64fba9001f525607547e5a/src/transformers/models/muse_spark/modeling_muse_spark.py#L432-L444')];
    if(id==='value')return [link('Paper / figure','ResFormer · Fig. 1(d), PDF p. 2','https://arxiv.org/pdf/2410.17897v5#page=2'),link('Design motivation','Songlin Yang · Inkling 2',splitMotivation),
      link('Official code','nanochat · per-head value gate',nanochat+'#L73-L88')];
    if(id==='ripple')return [link('Official code','Ripple · save the input embedding',m.source+'#L655-L714'),link('Official code','Blend before the V projection',m.source+'#L320-L331'),link('Official code','Inkling 2 · separate depth reads',inkling+'#L816-L852')];
    if(id==='xsa')return [link('Paper','Exclusive Self Attention · Eq. 2 and Algorithm 1 (PDF pp. 2–3)',m.source),link('Architecture',`Marin 535B-A23B · Figure ${xsaEvidence.figure}`,xsaEvidence.report),link('Official code','Marin · GQA head alignment, XSA and output gate',xsaEvidence.code)];
    if(id==='depthscale')return [link('Paper','Depthwise HP transfer · section 3.3',m.source),link('Official code','TransformerBlock','https://github.com/charliezchen/scaling-matrix-preconditioning/blob/main/model.py')];
    if(id==='edm2')return [link('Paper','EDM2 · Fig. 22 / MP operators',edm2Evidence.paper),link('Official code','MPConv, mp_silu, mp_sum, mp_cat',edm2Evidence.code)];
    if(id==='sandwich')return [link('Placement','CogView · Sandwich-LN',m.source),
      link('DSSN origin','Huawei · Pangu Ultra, Fig. 1 and Eq. 1','https://arxiv.org/pdf/2504.07866#page=3'),
      link('Simplified DSSN','Arcee · Trinity Large, §2.4','https://arxiv.org/pdf/2602.17004#page=8')];
    if(id==='dsres')return [link('Technical report','Beam · DSRes',m.source)];
    if(id==='dca')return [link('Paper','DeepCrossAttention',m.source),link('Research blog','Google Research','https://research.google/blog/supercharging-transformer-residual-connections/')];
    return [link('Paper',m.label,m.source)];
  }
  function methodSourcesHTML(id){
    return methodSources(id).map(r=>`<a href="${esc(r.url)}" target="_blank" rel="noopener" class="rsm-method-source" aria-label="${esc(r.kind+': '+r.label)}"><span>${esc(r.kind)}</span> · ${esc(r.label)} -&gt;</a>`).join('');
  }
  function groupHTML(g){return `<section class="rsm-options rsm-options-${g.id}" aria-label="${esc(g.title||'Module options')}">${g.title?`<h4>${esc(g.title)}</h4>`:''}${g.axis?`<p class="rsm-axis">${esc(g.axis)}</p>`:''}${g.description?`<p class="rsm-group-description">${esc(g.description)}</p>`:''}<div class="rsm-option-buttons">${g.items.map(a=>`<button type="button" data-module="${a[0]}" aria-pressed="false" title="${esc(a[2])}"><strong>${esc(a[1])}</strong>${residualRoles[a[0]]?`<small>${esc(residualRoles[a[0]].tag)}</small>`:''}</button>`).join('')}</div></section>`;}
  function categoryHTML(category){return `<section class="rsm-category rsm-category-${category.id}" data-category="${category.id}" aria-label="${esc(category.title)}"><header class="rsm-category-heading"><span class="rsm-category-number" aria-hidden="true">${category.number}</span><h3>${esc(category.title)}</h3></header><p class="rsm-axis">${esc(category.axis)}</p><p class="rsm-group-description">${esc(category.description)}</p><div class="rsm-subgroups">${category.sections.map(groupHTML).join('')}</div></section>`;}
  function settingOptions(setting){
    const option=([value,label])=>`<option value="${esc(value)}">${esc(label)}</option>`;
    if(setting.key==='execution'){
      const [distinct,...loops]=setting.options;
      return option(distinct)+'<optgroup label="Shared core · 2 passes">'+loops.map(option).join('')+'</optgroup>';
    }
    const groups=setting.key==='norm'?[
      ['Branch normalization',['prenorm','sandwich']],['Merged-stream normalization',['postnorm']],['Coupled recipes',['deepnorm','ngpt','gr']]
    ]:setting.key==='residual'?[
      ['One running stream',['add','dsres','depthscale','gated','edm2']],['Unit-sphere update',['ngpt']],['Depth source bank',['attnres','split','dca']],['Parallel streams',['hc','mhc','ihc','gr']]
    ]:null;
    return groups?groups.map(([label,ids])=>`<optgroup label="${esc(label)}">${setting.options.filter(o=>ids.includes(o[0])).map(option).join('')}</optgroup>`).join(''):setting.options.map(option).join('');
  }
  function auxiliaryLocalPreview(raw){
    const s=effectiveConfig(raw);if(s.auxLocal==='off')return '';
    const c=canvas(360,292,'Residual causal ShortConv: current token and three predecessors, with an input skip','rsm-local'),{box,path,text}=c;
    [45,125,205,285].forEach((x,i)=>{
      const lag=3-i;
      box('local-tap-'+lag,[lag?'h[t-'+lag+']':'h[t]'],x-35,15,70,34);
      path(`M ${x} 49 V 68`,'blue');
      box('local-weight-'+lag,['* w'+lag],x-30,68,60,32,'blue');
      path(`M ${x} 100 V 117 H 180 V 130`,'blue');
    });
    box('local-sum',['sum'],140,130,80,32,'blue');path('M 180 162 V 178','blue');
    box('local-add',['+'],165,178,30,28);
    path('M 320 32 H 342 V 192 H 195');text('skip',312,178,'rsm-small');
    path('M 180 206 V 218');box('local-scale',['/ sqrt(5)'],115,218,130,28,'purple');path('M 180 246 V 258');box('local-result',['y[t]'],130,258,100,30,'blue');
    return `<figure class="rsm-local-example"><figcaption>Residual ShortConv · kernel 4</figcaption>${c.finish()}<p>One channel shown. Same learned taps at every position; no channel mixing. Current token + three previous tokens. S means static convolution; D means input-dependent convolution. This preview is the static operator; global K/V also add four input-dependent terms and divide by 3.</p></figure>`;
  }
  const defaultDemoRms=2;
  function embeddingControl(){
    return `<div class="rsm-embedding-demo" data-embedding-demo>
      <label><span>Raw embedding RMS · example</span>
        <input type="range" min="0.25" max="3" step="0.25" value="${defaultDemoRms}" data-embedding-rms>
      </label>
      <output data-embedding-result></output>
      <div data-embedding-compare></div>
    </div>`;
  }
  function embeddingComparison(scale,active){
    const bank=['attnres','split'].includes(active.residual);
    const row=(label,value,normalized)=>`<div class="rsm-start-row${(active.embeddingNorm==='rms')===normalized?' is-picked':''}">
      <span>${label}</span><i><b style="width:${100*value/3}%"></b></i><strong>${normalized?'≈ 1':value}</strong>
    </div>`;
    return `${row('Plain',scale.raw,false)}${row('+ RMSNorm',1,true)}
      <small>${bank?'Only the stored embedding changes. Each block sum starts at zero.':'With RMSNorm, only x₀ starts near 1. The first residual addition can already change its RMS.'}</small>`;
  }
  function configurationControls(){
    return categories.map(category=>`<section class="rsm-category rsm-category-${category.id}" data-category="${category.id}" aria-label="${esc(category.title)}"><header class="rsm-category-heading"><span class="rsm-category-number">${category.number}</span><h3>${esc(category.title)}</h3></header><p class="rsm-group-description">${esc(category.description)}</p><div class="rsm-settings">${settings.filter(s=>s.category===category.id).map(s=>`<div class="rsm-setting" data-setting-row="${s.key}"><label><span>${esc(s.label)}</span><select data-setting="${s.key}" aria-label="${esc(s.label)}">${settingOptions(s)}</select></label><div class="rsm-method-sources" data-method-sources="${s.key}"></div>${s.key==='auxLocal'?'<div class="rsm-local-preview" data-aux-local-preview></div>':''}${s.key==='sparsity'?'<div class="rsm-mask-preview" data-attention-mask-preview></div>':''}${s.key==='heads'?'<div class="rsm-head-preview" data-attention-head-preview></div>':''}${s.key==='attentionGate'?'<div data-attention-gate-preview></div>':''}<button type="button" data-explain="${s.key}" aria-label="Explain ${esc(s.label)}">Details</button><p class="rsm-setting-help" data-setting-help="${s.key}"></p>${s.key==='embeddingNorm'?embeddingControl():''}${s.key==='activation'?'<div class="rsm-activation-gallery" data-activation-gallery></div>':''}<aside class="rsm-detail rsm-setting-detail" data-setting-detail="${s.key}" aria-live="polite" hidden></aside></div>`).join('')}</div></section>`).join('');
  }
  function primerFlow(vertical=false){
    const id=vertical?'rsm-primer-mobile':'rsm-primer-wide',w=vertical?350:1190,h=vertical?810:370;
    const parts=[],text=(t,x,y,cls='')=>parts.push(`<text x="${x}" y="${y}" class="${cls}" text-anchor="middle">${esc(t)}</text>`);
    const box=(key,label,x,y,width,height,tone='ordinary')=>{parts.push(`<rect data-primer-block="${key}" class="${tone}" x="${x}" y="${y}" width="${width}" height="${height}" rx="7"/>`);text(label,x+width/2,y+height/2+5);};
    const wire=(key,d)=>parts.push(`<path data-primer-link="${key}" d="${d}" class="flow" marker-end="url(#${id}-arrow)"/>`);
    const sum=(key,x,y)=>{parts.push(`<circle data-primer-sum="${key}" cx="${x}" cy="${y}" r="13"/>`);text('+',x,y+5,'sum');};
    const callout=(key,x,y,width,height,ax,ay)=>{
      const r=9,right=x+width,bottom=y+height;
      const top=vertical?`M ${x+r} ${y} H ${right-r}`:`M ${x+r} ${y} H ${ax-12} L ${ax} ${ay} L ${ax+12} ${y} H ${right-r}`;
      const left=vertical?`V ${y+42} L ${ax} ${ay} L ${x} ${y+18} V ${y+r}`:`V ${y+r}`;
      parts.push(`<g data-primer-callout="${key}" data-anchor="${ax},${ay}" class="rsm-primer-callout"><path class="bubble" d="${top} Q ${right} ${y} ${right} ${y+r} V ${bottom-r} Q ${right} ${bottom} ${right-r} ${bottom} H ${x+r} Q ${x} ${bottom} ${x} ${bottom-r} ${left} Q ${x} ${y} ${x+r} ${y} Z"/>`);
      text(key==='attention'?'Attention write':'Final MLP write',x+width/2,y+19,'callout-title');
      const vectors=primerVectors(key).replace(/^<svg[^>]*>/,'').replace(/<\/svg>$/,'').replaceAll('rsm-primer-vector-'+key,id+'-'+key),scale=(width-24)/250;
      parts.push(`<g class="rsm-primer-vectors" transform="translate(${x+12} ${y+28}) scale(${scale}) translate(-15 -60)">${vectors}</g></g>`);
    };
    if(vertical){
      box('embedding','Embedding',10,14,120,48);
      wire('embedding-to-attention-skip','M 70 62 V 181');
      wire('attention-read','M 70 84 H 245 V 91');box('attention-norm','Norm',185,91,120,28,'norm');
      wire('attention-norm-to-module','M 245 119 V 133');box('attention','Attention',185,133,120,42);
      wire('attention-write','M 245 175 H 100 V 194 H 83');sum('attention',70,194);text('x0',44,145,'state');
      wire('attention-to-mlp-skip','M 70 207 V 336 M 70 368 V 480');text('…',70,357,'omission');text('x1',44,290,'state');
      wire('mlp-read','M 70 383 H 245 V 390');box('mlp-norm','Norm',185,390,120,28,'norm');
      wire('mlp-norm-to-module','M 245 418 V 432');box('mlp','MLP',185,432,120,42);
      wire('mlp-write','M 245 474 H 100 V 493 H 83');sum('mlp',70,493);text('x(N−1)',40,442,'state');
      wire('to-final-norm','M 70 506 V 685');box('final-norm','Final norm',20,685,100,30,'norm');text('xN',44,610,'state');
      wire('readout','M 70 715 V 732');box('unembedding','Unembedding',10,732,120,48);text('Vocabulary logits',75,802,'small');
      callout('attention',116,218,224,160,70,207);callout('mlp',116,517,224,160,70,506);
      text('Intermediate layers omitted',240,704,'small');
    }else{
      parts.push('<rect class="repeat" x="205" y="29" width="715" height="153" rx="11"/>');
      box('embedding','Embedding',20,98,150,60);text('Token ID -> vector',95,80,'small');
      wire('embedding-to-attention-skip','M 170 128 H 477');
      wire('attention-read','M 224 128 V 83 H 250');box('attention-norm','Norm',250,68,66,30,'norm');
      wire('attention-norm-to-module','M 316 83 H 335');box('attention','Attention',335,58,130,50);
      wire('attention-write','M 465 83 H 490 V 115');sum('attention',490,128);
      wire('attention-to-mlp-skip','M 503 128 H 555 M 595 128 H 877');text('…',575,131,'omission');
      wire('mlp-read','M 630 128 V 83 H 650');box('mlp-norm','Norm',650,68,66,30,'norm');
      wire('mlp-norm-to-module','M 716 83 H 735');box('mlp','MLP',735,58,130,50);
      wire('mlp-write','M 865 83 H 890 V 115');sum('mlp',890,128);
      wire('to-final-norm','M 903 128 H 937');box('final-norm','Norm',937,111,65,34,'norm');
      wire('readout','M 1002 128 H 1030');box('unembedding','Unembedding',1030,98,140,60);text('Vocabulary logits',1100,181,'small');
      text('x0',224,152,'state');text('x1',525,154,'state');text('x(N−1)',630,154,'state');text('xN',921,163,'state');
      text('RESIDUAL STREAM',346,175,'stream');
      callout('attention',360,185,250,166,490,141);callout('mlp',760,185,250,166,890,141);
      text('Attention + MLP repeat across depth · intermediate sublayers omitted',595,365,'small');
    }
    return `<svg xmlns="http://www.w3.org/2000/svg" class="rsm-primer-flow ${vertical?'mobile':'wide'}" viewBox="0 0 ${w} ${h}" role="img" aria-label="Prenorm example: embedding x0, attention addition x1, omitted intermediate sublayers and final MLP addition xN. Vector-addition callouts point to each residual merge."><defs><marker id="${id}-arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5" markerHeight="5" orient="auto"><path d="M 0 0 L 10 5 L 0 10 z" fill="#ac793d"/></marker></defs>${parts.join('')}</svg>`;
  }
  function primerVectors(kind='attention'){
    const id='rsm-primer-vector-'+kind,parts=[];
    const arrow=(key,a,b,tone)=>parts.push(`<path data-primer-vector="${key}" class="${tone}" d="M ${a[0]} ${a[1]} L ${b[0]} ${b[1]}" marker-end="url(#${id}-${tone})"/>`);
    const text=(t,x,y,cls='')=>parts.push(`<text x="${x}" y="${y}" class="${cls}" text-anchor="middle">${esc(t)}</text>`);
    const origin=(x,y)=>parts.push(`<circle cx="${x}" cy="${y}" r="3" class="origin"/>`);
    if(kind==='scale'){
      for(const [key,ox,length] of [['short',25,40],['long',168,120]]){
        const y=144,tip=[ox+length,y],end=[ox+length,y-35];origin(ox,y);
        arrow(key+'-old',[ox,y],tip,'old');arrow(key+'-update',tip,end,'update');arrow(key+'-new',[ox,y],end,'result');
        text(key==='short'?'Shorter stream':'Longer stream',key==='short'?70:235,58);
        text((Math.atan2(35,length)*180/Math.PI).toFixed(0)+'° turn',key==='short'?70:235,174,'small');
      }
      text('Same update; less directional change',167,205,'small');
    }else{
      const o=[38,177],v=kind==='attention'?[95,-24]:[125,-98],delta=kind==='attention'?[30,-74]:[58,30],tip=[o[0]+v[0],o[1]+v[1]],end=[tip[0]+delta[0],tip[1]+delta[1]];
      origin(...o);arrow('old',o,tip,'old');arrow('update',tip,end,'update');arrow('new',o,end,'result');
      if(kind==='attention'){text('x0',94,177,'old-label');text('a',166,124,'update-label');text('x1',93,114,'result-label');}
      else{text('x(N−1)',78,108,'old-label');text('m',204,80,'update-label');text('xN',156,156,'result-label');}
      text(kind==='attention'?'x1 = x0 + a':'xN = x(N−1) + m',167,205,'small');
    }
    const colors={old:'#b77830',update:'#367eb5',result:'#183d63'};
    return `<svg xmlns="http://www.w3.org/2000/svg" class="rsm-primer-vectors" data-primer-vectors="${kind}" viewBox="0 0 335 220" role="img" aria-label="${kind==='scale'?'The same perpendicular update turns a longer residual vector less':'Tip-to-tail addition of a '+kind+' update to the previous residual vector'}"><defs>${Object.entries(colors).map(([tone,color])=>`<marker id="${id}-${tone}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5" markerHeight="5" orient="auto"><path d="M 0 0 L 10 5 L 0 10 z" fill="${color}"/></marker>`).join('')}</defs>${parts.join('')}</svg>`;
  }
  const primerNormCases=[
    {id:'early',title:'Early · shorter stream',residual:2,update:1},
    {id:'late-fixed',title:'Later · same update',residual:6,update:1},
    {id:'late-turn',title:'Later · same turn',residual:6,update:3}
  ];
  function primerNormPressureCase(index){
    const example=primerNormCases[index],{id,title,residual,update}=example;
    const ox=35,oy=146,unit=26,tip=[ox+residual*unit,oy],end=[tip[0],oy-update*unit];
    const angle=Math.atan2(update,residual),norm=Math.hypot(residual,update),marker='rsm-prenorm-'+id;
    const arrow=(key,a,b)=>`<path data-prenorm-vector="${key}" class="${key}" d="M ${a.join(' ')} L ${b.join(' ')}" marker-end="url(#${marker}-${key})"/>`;
    const text=(value,x,y,cls='')=>`<text x="${x}" y="${y}" text-anchor="middle" class="${cls}">${esc(value)}</text>`;
    const radius=24,ax=ox+radius*Math.cos(angle),ay=oy-radius*Math.sin(angle);
    return `<svg xmlns="http://www.w3.org/2000/svg" class="rsm-prenorm-case" data-prenorm-case="${id}" data-stream-norm="${residual}" data-update-norm="${update}" viewBox="0 0 285 227" role="img" aria-label="${esc(title)}: stream norm ${residual}, perpendicular update norm ${update}, ${(angle*180/Math.PI).toFixed(1)} degree turn, new norm ${norm.toFixed(2)}">
      <defs>${Object.entries({old:'#b77830',update:'#367eb5',result:'#183d63'}).map(([key,color])=>`<marker id="${marker}-${key}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5" markerHeight="5" orient="auto"><path d="M 0 0 L 10 5 L 0 10 z" fill="${color}"/></marker>`).join('')}</defs>
      ${text(title,142.5,24,'case-title')}${text('Stream norm '+residual+' · Update norm '+update,142.5,47,'case-meta')}
      <path class="angle" d="M ${ox} ${oy} L ${ox+radius} ${oy} A ${radius} ${radius} 0 0 0 ${ax} ${ay} Z"/>
      ${arrow('old',[ox,oy],tip)}${arrow('update',tip,end)}${arrow('result',[ox,oy],end)}
      <circle cx="${ox}" cy="${oy}" r="2.5" fill="#647785"/>
      ${text('x',(ox+tip[0])/2,oy+16,'old-label')}${text('u',tip[0]+15,(tip[1]+end[1])/2+4,'update-label')}${text('x + u',(ox+end[0])/2-5,(oy+end[1])/2-14,'result-label')}
      ${text((angle*180/Math.PI).toFixed(1)+'° turn',142.5,188,'case-angle')}
      ${text('New stream norm '+norm.toFixed(2),142.5,211,'case-meta')}
    </svg>`;
  }
  function primerNormPressure(){return `<figure class="rsm-prenorm-pressure" aria-labelledby="rsm-prenorm-pressure-title"><h4 id="rsm-prenorm-pressure-title">A longer stream is harder to steer</h4><div class="rsm-prenorm-cases">${primerNormCases.map((_,i)=>primerNormPressureCase(i)).join('')}</div><figcaption><strong>Same plotting scale; perpendicular updates.</strong> Tripling the stream norm reduces the turn from 26.6° to 9.5°. Matching the early turn needs a 3x larger update, which also increases the stream norm here—from 6 to 6.71.</figcaption><p class="rsm-prenorm-chain">Larger stream -> larger update for the same turn -> the stream can grow further.</p></figure>`;}
  const guideParts=[
    {id:'rsm-primer-title',topic:'Transformer basics',title:'What does a Transformer actually do?'},
    {id:'rsm-stream-title',topic:'Residual stream',title:'Why does the residual stream matter?'},
    {id:'rsm-motivation-title',topic:'Design choices',title:'What motivates these architectural changes?'},
    {id:'rsm-explorer-title',topic:'Interactive explorer',title:'Explore a Transformer block'}
  ];
  function guideHeader(){
    const links=guideParts.map(({id,topic},i)=>
      `<button type="button" data-atlas-jump="modules" aria-controls="${id}"><span>0${i+1}</span> ${topic}</button>`
    ).join('');
    return `<header class="rsm-header">
      <p class="rsm-eyebrow">ANATOMY OF A LANGUAGE MODEL</p>
      <h2>Appendix B. One stream. Many ways to mix.</h2>
      <p>Follow a token through a Transformer, then change how each sublayer reads from and writes to the residual stream.</p>
      <nav class="rsm-guide-nav" aria-label="Appendix B sections">${links}</nav>
    </header>`;
  }
  function guideHeading(part){
    const {id,title}=guideParts[part-1];
    return `<h3 class="rsm-part-title" tabindex="-1" id="${id}"><span>0${part}</span> ${title}</h3>`;
  }
  function transformerPrimer(){
    return `<section class="rsm-primer" aria-labelledby="rsm-primer-title">
      ${guideHeading(1)}
      <ol class="rsm-primer-summary"><li><strong>Embedding:</strong> Map each token ID to a learned, context-free vector.</li><li><strong>Attention (token mixing):</strong> Exchange information across tokens to build context-dependent representations.</li><li><strong>MLP (channel mixing):</strong> Nonlinearly transform each token’s channels to refine its features.</li><li><strong>Residual stream:</strong> Carry the embedding forward, adding attention and MLP updates that steer its direction and magnitude through depth.</li><li><strong>Unembedding (readout):</strong> Project the final hidden vector to vocabulary logits for next-token prediction.</li></ol>
      <figure class="rsm-primer-overview"><p class="rsm-primer-example-label">Prenorm example</p>${primerFlow()}${primerFlow(true)}<figcaption>Prenorm example: each sublayer reads a normalized copy and adds its output to the stream. Callouts show the vector addition at each +; intermediate layers are omitted.</figcaption></figure>
      <p class="rsm-primer-vector-key"><span>Orange · previous vector</span><span>Blue · added update</span><span>Dark blue · new vector</span></p>
    </section>
    <section class="rsm-primer" aria-labelledby="rsm-stream-title">
      ${guideHeading(2)}
      <p>At each token position, attention and the MLP take turns updating the same vector. What one sublayer writes becomes part of the input to the next.</p>
      <p class="rsm-primer-insight"><strong>The prenorm tradeoff.</strong> Information is often encoded in the residual vector’s direction. Prenorm normalizes the copy read by each sublayer; the skip path keeps the accumulated stream. If its norm grows with depth, the same-sized update turns it less. A comparable turn then needs a larger perpendicular contribution, which can grow the stream further—even though the sublayer received a normalized input.</p>
      ${primerNormPressure()}
      <p class="rsm-primer-source"><a href="${primerEvidence.url}" target="_blank" rel="noopener">Inspired by the MoEUT diagram · Figure 2, section 2.4 (PDF p.4)</a>. Illustrative 2D vectors, not measured training trajectories. Update alignment matters; length need not grow at every addition.</p>
    </section>`;
  }
  const singleSourceNote = 'Here AttnRes skips the query for a single source. A one-element softmax gives the query the same zero-gradient signal as <a href="https://arxiv.org/pdf/1701.06538#page=4" target="_blank" rel="noopener">MoE routing with top-1 before softmax</a>.';
  function designMotivations(){
    const {H,G,c,r}=headEvidence.example;
    // Use the explorer's sources so that each example links to its implementation or paper.
    const cite=(id,name,source=0)=>`<a href="${esc(methodSources(id)[source].url)}" target="_blank" rel="noopener">${name}</a>`;
    const rule=(id,label,tex,plain,why,sourceId=id,sourceIndex=0)=>`<tr data-write-rule="${id}">
      <th scope="row">${cite(sourceId,label,sourceIndex)}</th>
      <td><span class="atlas-math" data-latex="${esc(tex)}" aria-label="${esc(plain)}">${esc(plain)}</span></td>
      <td>${why}</td>
    </tr>`;
    return `<section class="rsm-primer rsm-motivation" aria-labelledby="rsm-motivation-title">
      ${guideHeading(3)}
      <p>Tripling the update restored the original turn. But scaling the whole sum cannot single out one earlier contribution. That depends on <strong>what the next layer can read</strong> as well as <strong>how much each layer writes</strong>.</p>

      <section class="rsm-writes" aria-labelledby="rsm-writes-title">
        <h4 id="rsm-writes-title">How much of the old state and the new update should we keep?</h4>
        <p>For one token, <strong>x</strong> is the incoming state, <strong>h</strong> is the attention or MLP output and <strong>y</strong> is the updated state. <strong>L</strong> counts Transformer layers.</p>
        <table class="rsm-write-rules" aria-labelledby="rsm-writes-title">
          <thead><tr><th scope="col">Residual update</th><th scope="col">Update rule</th><th scope="col">What controls the balance?</th></tr></thead>
          <tbody>
            ${rule('add','Additive residual','y=x+h','y = x + h',
              'Both coefficients are one. The same perpendicular update turns a longer stream less.')}
            ${rule('deepnorm','DeepNorm',String.raw`y=\mathrm{LayerNorm}(\alpha x+h)`,'y = LayerNorm(αx + h)',
              'DeepNorm strengthens the skip before postnorm. A decoder-only stack uses fixed α = (2L)<sup>1/4</sup> and scales V, O and FFN weights by (8L)<sup>−1/4</sup> at initialization.')}
            ${rule('dssn','Depth-scaled sandwichnorm (DSSN)',String.raw`y=x+g\odot\mathrm{rms}(h)`,'y = x + g ⊙ rms(h)',
              `Arcee Trinity Large adapts ${cite('sandwich','Pangu Ultra’s DSSN',1)}. It normalizes the sublayer input and output and initializes each output gain g at 1/√L. Attention and MLP then learn separate gains per channel.`,'sandwich',2)}
            ${rule('dsres','Depth-scaled residual (DSRes)',String.raw`y=\frac{\sqrt{n-1}}{\sqrt{n}}\,x+\frac{1}{\sqrt{n}}\,h`,'y = √((n−1)/n) x + h/√n',
              'In Reflection Beam, later writes give more weight to x. Counting the embedding as the first term, the first sublayer uses n = 2.')}
            ${rule('depthscale','1/L branch scaling · CompleteP',String.raw`y=x+\frac{1}{L}\,h`,'y = x + h/L',
              'Total depth L sets the same scale for every branch. Transfer across depths also requires learning-rate scaling.')}
            ${rule('gated','Learned residual gates',String.raw`y=\alpha\odot x+\beta\odot h`,'y = α ⊙ x + β ⊙ h',
              'In Muse Spark, each branch learns one gate per channel. The gate sets both coefficients, which are shared across tokens.')}
            ${rule('edm2','Magnitude-preserving sum · EDM2',String.raw`y=\frac{ax+bh}{\sqrt{a^2+b^2}}`,'y = (ax + bh) / √(a² + b²)',
              'MP-Sum normalizes two fixed weights. It preserves RMS for equal-RMS inputs with zero dot product.')}
            ${rule('ngpt','Unit hypersphere · nGPT',String.raw`y=\mathrm{unit}\big(x+s\odot(\hat h-x)\big)`,'y = unit(x + s ⊙ (unit(h) − x))',
              'From unit x, take a learned step s per channel toward the unit branch direction ĥ. Project the result back to unit L2 length.')}
          </tbody>
        </table>
        <p class="rsm-rule-note">⊙ means elementwise multiplication. Here rms(h) normalizes h to unit RMS before applying the learned gain. In EDM2, a = 1 − t and b = t. The formulas isolate each method’s residual update.</p>
        <p class="rsm-primer-insight"><strong>What gets normalized?</strong> EDM2 normalizes the mixing weights. With equal weights and two unit vectors, MP-Sum gives length 1 for perpendicular inputs and √2 for identical inputs. nGPT normalizes the resulting vector, so every nonzero result has length 1.</p>
      </section>

      <div class="rsm-residual-questions">
        <section data-design-group="read">
          <h4>Which earlier states should a layer read?</h4>
          <p>Self-attention mixes information across token positions. Here the model learns a weighted sum of earlier outputs at the <strong>same token position</strong>.</p>
          <ul>
            <li>${cite('attnres','Attention Residuals (AttnRes)')} uses <strong>depth-wise softmax attention</strong>. Each reader learns a query shared across tokens. Its scores depend on the token’s earlier states. The weights sum to one for each token.</li>
            <li>${cite('dca','Google’s',1)} ${cite('dca','DeepCrossAttention (DCA)')} builds separate Q, K and V inputs. Channel weights plus token-dependent adjustments need not sum to one.</li>
            <li>Inkling 2 uses ${cite('split','Q/K/V-split AttnRes')} in global attention. Three learned queries let V draw on the embedding while Q and K use more context. Small does this without a loop. Mini also uses ${cite('cross-loop','cross-loop attention')} to read the previous pass through separate message gates.</li>
          </ul>
          ${depthQueryLesson()}
        </section>

        <section data-design-group="carry">
          <h4>How many streams carry information forward?</h4>
          <p>Parallel streams let a sublayer read a mixture and write a different amount back to each path.</p>
          <ul>
            <li>With ${cite('hc','Hyper-Connections (HC)')}, the model learns how to mix streams on the skip path.</li>
            <li>${cite('mhc','mHC')} limits amplification during repeated mixing. Its nonnegative mixing matrix has rows and columns that each sum to approximately one.</li>
            <li>${cite('ihc','iHC')} keeps an identity skip for each stream. Information crosses streams through the shared sublayer.</li>
            <li>${cite('gr','Gated Residual (GR)')} also keeps each skip intact. Each channel can read a different mix of the four streams, while one scalar per stream controls the write.</li>
          </ul>
        </section>

        <section data-design-group="normalize">
          <h4>Where should we control activation scale?</h4>
          <p>Placement determines whether normalization affects the skip path itself.</p>
          <ul>
            <li>${cite('prenorm','Prenorm')} normalizes the copy the sublayer reads, leaving the skip path intact.</li>
            <li>${cite('sandwich','Sandwichnorm')} also normalizes the branch output before addition. The accumulated stream can still grow.</li>
            <li>${cite('postnorm','Postnorm')} normalizes the merged state. ${cite('deepnorm','DeepNorm')} also scales the skip and adjusts initialization to stabilize deep stacks.</li>
          </ul>
        </section>

        <section data-design-group="reuse">
          <h4>Which early features deserve a direct path?</h4>
          <p>A shortcut keeps one early feature available without storing every layer output.</p>
          <ul>
            <li>${cite('embedding-skip','Talkie’s embedding skip')} adds a learned multiple of the initial embedding after each attention–MLP pair.</li>
            <li>${cite('value','Value residuals')} in ResFormer bring the first layer’s projected values into later attention layers.</li>
            <li>${cite('value','nanochat',2)} looks up a separate value vector by token ID and gates it into the projected V of alternating layers.</li>
            <li>${cite('ripple','Ripple')} mixes the embedding with the current normalized state before each layer’s own value projection.</li>
          </ul>
        </section>
      </div>
      <p class="rsm-primer-insight"><strong>Try it below.</strong> Under <strong>Residual connection</strong>, compare additive and depth-scaled updates. Then compare AttnRes and DCA in <strong>Depth propagation</strong>. Which earlier outputs can each sublayer read?</p>

      <h4>What does the model spend compute and memory on?</h4>
      <dl class="rsm-design-choices">
        <div><dt>Attention sparsity</dt>
          <dd><strong>Which positions does each query read?</strong>
            <ul>
              <li>${cite('ga','Dense (global)')} attention reads every position up to and including the current token.</li>
              <li>${cite('swa','Locality-based sparsity (SWA)')} restricts each query to a sliding window. Distant tokens fall outside the window regardless of relevance.</li>
              <li>${cite('sparse','Content-based sparsity (DSA)')} uses an indexer to rank positions for each query. Main attention reads the top k, which can include distant tokens.</li>
            </ul>
            A sliding window can drop old KV entries. DSA may need them again for the next query.
          </dd></div>
        <div><dt>Attention cache memory</dt>
          <dd><strong>What does each layer store per cached token?</strong> Take ${H} query heads as an example.
            <ul>
              <li>${cite('mha','MHA')} stores a separate K/V pair per query head (${H} pairs).</li>
              <li>${cite('gqa','GQA')} shares a pair within each group (${G} pairs for ${G} groups). ${cite('mqa','MQA')} shares one pair across all heads.</li>
              <li>DeepSeek-V2’s ${cite('mla','MLA')} stores a ${c}-dimensional KV latent and a ${r}-dimensional RoPE key. See the ${cite('mla','cache comparison',2)}.</li>
            </ul>
          </dd></div>
        <div><dt>MLP sparsity</dt>
          <dd>A ${cite('mlp','dense MLP')} uses all its weights for every token, even when a token may need only a fraction of them. In a ${cite('moe','routed MoE')}, the router activates just a few experts per token and combines their outputs.</dd></div>
        <div><dt>More steps with the same weights</dt>
          <dd>A ${cite('ut','looped Transformer')} runs the same block again on an updated state. Each pass costs compute but reuses the block’s parameters.</dd></div>
      </dl>
    </section>`;
  }
  function startingPointHTML(){return `<section class="rsm-baseline" aria-label="Basic architecture combination"><div class="rsm-baseline-heading"><div><p class="rsm-eyebrow">START HERE</p><h3>${baseline.label}</h3><a class="rsm-method-source" href="https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf" target="_blank" rel="noopener"><span>Technical report</span> · GPT-2 -&gt;</a></div><button type="button" data-reset-config>Reset to GPT-2</button></div><dl class="rsm-baseline-parts"><div><dt>Token mixing</dt><dd>Global causal MHA</dd></div><div><dt>Channel mixing</dt><dd>Dense GELU FFN</dd></div><div><dt>Normalization</dt><dd>LayerNorm prenorm</dd></div><div><dt>Residual merge</dt><dd>Addition: x + h</dd></div></dl></section>`;}
  // One depth reader, two fixed sources per position. No training traces.
  // Take an SGD step from token A alone. Token B is a second forward pass
  // with the same parameter, so its states cannot change the update.
  function depthQueryExample(){
    const states=[[1,1],[1,-1]],g=[0,-1],w0=[0,0],lr=0.5;
    const dot=(x,y)=>x[0]*y[0]+x[1]*y[1];
    const read=(w,z)=>{
      const scores=z.map(k=>dot(w,k));
      const exp=scores.map(s=>Math.exp(s-Math.max(...scores)));
      const alpha=exp.map(x=>x/(exp[0]+exp[1]));
      const h=w.map((_,j)=>alpha[0]*z[0][j]+alpha[1]*z[1][j]);
      return {alpha,h};
    };
    const {alpha,h}=read(w0,states);
    const delta=states.map((v,i)=>alpha[i]*(dot(g,v)-dot(g,h)));
    const dw=w0.map((_,j)=>delta[0]*states[0][j]+delta[1]*states[1][j]);
    return [w0,w0.map((x,j)=>x-lr*dw[j])].map(w=>[read(w,states).alpha,read(w,states.slice().reverse()).alpha]);
  }

  function depthQueryLesson(){
    const math=(tex,plain)=>`<span class="atlas-math" data-latex="${esc(tex)}" aria-label="${esc(plain)}">${esc(plain)}</span>`;
    const paperLink=(page,label)=>`<a href="https://arxiv.org/pdf/2603.15031#page=${page}" target="_blank" rel="noopener">${label}</a>`;
    return `<details class="dql" data-query-lesson data-math-skip>
      <summary><span>How does a depth query learn?</span>
        <small><b>Input-independent query</b> · <strong>Input-dependent weights</strong></small>
      </summary>
      <div class="dql-body">
        <p>Each <b class="dql-param">depth query w</b> is shared across token positions. Each token supplies its own keys and values from earlier depths. With Q/K/V-split AttnRes, each projection gets its own query.</p>
        <p>The ${paperLink(8,'original AttnRes paper')} initializes each learned query to zero. All N sources start with equal weight 1/N. The example below starts from the embedding alone. A cross-loop core also has the prelude output.</p>
        <pre class="dql-init"><code class="language-python">w = nn.Parameter(torch.zeros(d))</code></pre>
        <div class="dql-equations">
          ${math(String.raw`s_i=w^\top k_i`,'sᵢ = wᵀkᵢ')}
          ${math(String.raw`\alpha_i=\operatorname{softmax}(s)_i`,'αᵢ = softmax(s)ᵢ')}
          ${math(String.raw`h=\textstyle\sum_i\alpha_i v_i`,'h = Σᵢ αᵢ vᵢ')}
        </div>
        <p><strong>Can a zero query learn?</strong> It depends on how many sources the query can read (${paperLink(5,'AttnRes, Eq. (6)')}).</p>
        <div class="dql-reads">
          <div>
            <strong>Before A₁ · one source</strong>
            ${math(String.raw`\operatorname{softmax}([s])=[1]`,'softmax([s]) = [1]')}
            <p>Only the embedding is available. Its weight is always 1. ${singleSourceNote} Gradients still reach the embedding through the value.</p>
          </div>
          <div>
            <strong>Before M₁ · two sources</strong>
            ${math(String.raw`\operatorname{softmax}([0,0])=[\tfrac12,\tfrac12]`,'softmax([0, 0]) = [½, ½]')}
            <p>The first MLP has its own query. It starts by averaging the embedding and the first attention output. If one helps predict the next token more, the <b>next-token loss</b> can already shift that balance on the first update.</p>
          </div>
        </div>
        <div class="dql-demo">
          <div class="dql-title"><strong>One query, two tokens</strong><span>Illustrative · d = 2</span></div>
          <p>AttnRes normalizes the keys and uses the original vectors as values. Token A’s sources (1, 1) and (1, −1) already have unit RMS, so ${math(String.raw`k_i=v_i`,'kᵢ = vᵢ')} in this example. Token B sees them in reverse order.</p>
          <div class="dql-controls" role="group" aria-label="Depth query training step">
            <button type="button" aria-pressed="true" data-query-step="0">Zero init</button>
            <button type="button" aria-pressed="false" data-query-step="1">One SGD step</button>
          </div>
          <div class="dql-output" aria-live="polite" aria-atomic="true">${depthQueryBars(0)}</div>
          <p>After one illustrative update on A, the same query favors (1, 1) at both positions. That’s source 1 for A and source 2 for B.</p>
        </div>
        <p><strong>Why not use the token as the query?</strong> In self-attention, the token already has a hidden state to project into Q. Here the depth read is still building that input. A query derived from the preceding sublayer must wait for its output. A learned w lets several layers ${paperLink(7,'read completed blocks in parallel')} while the current block is still being built.</p>
        <p>In the ${paperLink(11,'16-layer Full AttnRes ablation')}, projecting the current hidden state lowered loss from 1.737 to 1.731. The ${paperLink(12,'tested variant')} added a d × d projection per layer and sequential memory access during decoding.</p>
      </div>
    </details>`;
  }

  function depthQueryBars(step){
    const rows=depthQueryExample()[step].map((weights,i)=>{
      const cells=weights.map((a,j)=>`<span class="dql-source" style="flex-basis:${a*100}%" aria-label="Source ${j+1}, ${(a*100).toFixed(1)} percent">${(100*a).toFixed(step)}%</span>`).join('');
      return `<div class="dql-row"><b>Token ${i?'B':'A'}</b><div>${cells}</div></div>`;
    });
    return `<div class="dql-legend"><b>w = ${step?'(0, 0.5)':'(0, 0)'}</b><span>Source 1</span><span>Source 2</span></div>${rows.join('')}`;
  }

  function mount(root){
    if(root.dataset.mounted)return;root.dataset.mounted='true';root.classList.add('residual-map');
    root.innerHTML=`${guideHeader()}${transformerPrimer()}${designMotivations()}
    <section class="rsm-explorer" aria-labelledby="rsm-explorer-title">
      ${guideHeading(4)}
      <p class="rsm-scope-notice"><strong>Scope.</strong> Choose whether to normalize the input embeddings. The diagram omits embedding lookup and lmhead internals. MLA includes the positional key because it contributes to the cache.</p>
      ${startingPointHTML()}<section class="rsm-current" aria-label="Current architecture combination"><strong>YOUR COMBINATION</strong><div data-map-summary aria-live="polite"></div><p class="rsm-config-status" data-map-status role="status" hidden></p></section><div class="rsm-layout"><details class="rsm-controls" open><summary>Configure modules</summary><p class="rsm-instruction">Your choices are preserved. nGPT sets its normalization and attention recipe while keeping FFN architecture and activation configurable. Details explains the selected option without changing the architecture.</p><div class="rsm-categories">${configurationControls()}</div><section class="rsm-scale-preview" data-attention-scale-preview aria-label="Attention temperature and Q/K scale examples"></section></details><div class="rsm-center" tabindex="0" role="region" aria-label="The residual stream; scroll to explore the full diagram"><div class="rsm-stage"><div class="rsm-stage-heading"><span>THE RESIDUAL STREAM</span><span>[B, T, C]</span></div><div data-fundamental-depth></div><div data-depth-lesson hidden>${depthQueryLesson()}</div><div data-dynamics-summary></div><div data-edm2-explorer hidden></div><div class="rsm-diagram-viewport" data-diagram-viewport="Module map" tabindex="0" aria-label="Module map; enlarge to read and scroll inside the diagram"><div data-map-diagram data-diagram-canvas></div></div><p class="rsm-key"><span>Orange · state / ordinary path</span><span>Blue · selected module / depth sources</span><span>Green · normalization / learned mixing</span><span>Purple · activation / fixed scale</span></p></div></div></div>
      <details class="rsm-evidence"><summary>Sources &amp; scope</summary>
      <p>The explorer combines methods to illustrate how they work. The combination may differ from a trained model. Inactive choices return when their parent module is selected again.</p>
      <p>Blue mask cells show which positions a token can attend to. Content-based selections are examples. Attention mixes both tokens and channels. In <a href="https://arxiv.org/pdf/2105.01601#page=2" target="_blank" rel="noopener">MLP-Mixer</a>, an MLP can mix tokens (T → D_T → T, shared across channels) or channels (C → D_C → C, shared across tokens).</p>
      <p>Execution options isolate weight sharing and cross-token feedback. nGPT uses explicit unit-L2 normalization and SwiGLU. Other FFN choices are illustrative variants.</p>
      <p>The GPT-2-style starting point uses <a href="https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf#page=4" target="_blank" rel="noopener">report text, section 2.3 (PDF p.4)</a> and <a href="https://github.com/openai/gpt-2/blob/master/src/model.py" target="_blank" rel="noopener">official code: block, attn, mlp and model</a>; that report section has no internal block figure. Original figures visually inspected: <a href="https://arxiv.org/pdf/2607.24653v2#page=7" target="_blank" rel="noopener">SiTU-GLU · Fig. 4 / Eq. 12, PDF p.7</a>; <a href="https://arxiv.org/pdf/2312.02696v2#page=25" target="_blank" rel="noopener">EDM2 · Fig. 22, PDF p.25; Fig. 21, p.24</a> (original diffusion U-Net; the selectable stream uses only MP-Sum; equations 47/66/81/88/103 and pinned official code supply the operator details); <a href="https://arxiv.org/pdf/2512.17351v1#page=12" target="_blank" rel="noopener">Residual ShortConv · Canon Fig. 6 / Eq. 4.1, PDF p.12</a> (operator basis; Inkling 2 placement and fixed divisors follow its linked implementation); <a href="https://arxiv.org/pdf/2409.19606v3#page=2" target="_blank" rel="noopener">HC · Fig. 2, PDF p.2; Fig. 8, p.14</a> (read/carry/write: Eqs. 1–7; dynamic coefficients: section 2.2); <a href="https://arxiv.org/pdf/2502.06785v2#page=3" target="_blank" rel="noopener">DCA · Fig. 3, PDF p.3; decoder skips: Fig. 4, p.4</a> (GRN-v3 coefficient ordering differs between Fig. 3 and the equation in section 3.1; the exact ordering is left explicit in Details); <a href="https://arxiv.org/pdf/2405.04434v5#page=7" target="_blank" rel="noopener">Head / KV comparison · Fig. 3, PDF p.7</a> (MLA paths in Fig. 2, p.5, positional key on p.8 and cache in Table 1, p.9); <a href="https://arxiv.org/pdf/2512.02556v1#page=4" target="_blank" rel="noopener">DSA · Fig. 2, PDF p.4</a>; <a href="https://arxiv.org/pdf/1807.03819#page=2" target="_blank" rel="noopener">Universal Transformer · Fig. 1, PDF p.2</a>; <a href="https://arxiv.org/pdf/2608.08888v2#page=2" target="_blank" rel="noopener">Full-bandwidth · Fig. 1, PDF p.2; fusion Eq. 4, p.3</a>; <a href="https://arxiv.org/pdf/2510.26692v2#page=6" target="_blank" rel="noopener">KDA · Fig. 3, PDF p.6</a>; <a href="https://arxiv.org/pdf/2501.08313#page=4" target="_blank" rel="noopener">Lightning Attention · Fig. 3, PDF p.4</a>; <a href="https://arxiv.org/pdf/2405.21060#page=23" target="_blank" rel="noopener">Mamba-2 · Fig. 6, PDF p.23</a>; <a href="https://arxiv.org/pdf/2002.04745#page=2" target="_blank" rel="noopener">Pre-/postnorm · Fig. 1, PDF p.2</a>; <a href="https://arxiv.org/pdf/2203.00555#page=2" target="_blank" rel="noopener">DeepNorm · Fig. 2 pseudocode, PDF p.2</a>; <a href="https://arxiv.org/pdf/2603.15031v1#page=5" target="_blank" rel="noopener">AttnRes · Fig. 2, PDF p.5</a>; <a href="https://arxiv.org/pdf/2512.24880v2#page=1" target="_blank" rel="noopener">mHC · Fig. 1, PDF p.1</a>; <a href="https://arxiv.org/pdf/2410.17897v5#page=2" target="_blank" rel="noopener">Value residual · Fig. 1, PDF p.2</a>; <a href="https://arxiv.org/pdf/2105.01601#page=2" target="_blank" rel="noopener">MLP-Mixer · Fig. 1, PDF p.2</a>; <a href="https://arxiv.org/pdf/2505.06708#page=2" target="_blank" rel="noopener">Gated attention · Fig. 1, PDF p.2</a>. Gate placement is also checked in the <a href="https://github.com/qiuzh20/gated_attention/blob/main/modeling_qwen3.py" target="_blank" rel="noopener">official implementation</a>. Inkling’s QKV split and Ripple’s V-input blend use implementation evidence. Q/K control uses <a href="https://arxiv.org/abs/2010.04245" target="_blank" rel="noopener">original QKNorm</a>, <a href="https://allenai.org/papers/olmpool" target="_blank" rel="noopener">RMS variants and long-context ablations (section 2.1, Appendix B)</a>, and <a href="${inkling}#L136-L162" target="_blank" rel="noopener">Inkling clipping code</a>; nGPT Q/K equations are in section 2.3.2. These are text / equation / implementation sources, not inferred block figures. The fixed 1/L branch scale follows <a href="https://arxiv.org/pdf/2512.05620v2#page=8" target="_blank" rel="noopener">section 3.3 and Fig. 4 (PDF p.8)</a>, visually inspected. Fig. 4 is a transfer experiment, not an architecture diagram; branch placement follows the official TransformerBlock code. DSRes scale preservation follows <a href="https://reflection.ai/documents/beam-model-tech-report#page=7" target="_blank" rel="noopener">Beam section 2.1.1, Eqs. 2.4–2.5 (PDF pp.7–8)</a>: equal branch RMS c and negligible cross terms imply stream RMS approximately c. This is equation/text evidence, not an architecture figure. Supporting tradeoffs: <a href="https://arxiv.org/abs/2012.14913" target="_blank" rel="noopener">FFN key-value memories</a>, <a href="https://arxiv.org/abs/2206.02770" target="_blank" rel="noopener">multimodal MoE routing</a>. The drawing abstracts model-specific norms, shapes and caches; each option links its own source. nGPT has no internal block figure: its <a href="https://arxiv.org/pdf/2410.01131v2#page=2" target="_blank" rel="noopener">Table 1 (PDF p.2)</a> and <a href="https://arxiv.org/pdf/2410.01131v2#page=3" target="_blank" rel="noopener">Eqs. 10–11 (PDF p.3)</a> were visually checked. Q/K and FFN paths follow sections 2.3–2.4 and <a href="${ngptEvidence.code}" target="_blank" rel="noopener">official forward code</a>; weight reprojection follows <a href="${ngptEvidence.trainingCode}" target="_blank" rel="noopener">official training code</a>. GPT-oss clamping and bias placement use <a href="https://github.com/openai/gpt-oss/blob/main/gpt_oss/torch/model.py#L232-L239" target="_blank" rel="noopener">official swiglu() code</a>, rather than an architecture figure.</p></details>
    </section>`;
    let state={...defaults},selectedKey='norm',selected='prenorm',demoQkScale=1,demoInputNorm=.5,demoEmbeddingRms=defaultDemoRms,demoDepthStep=2,demoMagnitudeScenario='orthogonal',demoComparisonDepth=32,demoDamp=[.5,.5],demoActivationRange='full',demoActivationScale='symlog',demoCacheLength=defaultCacheLength,demoEdm2={...edm2Explorer.defaults};
    const rawConfig=()=>({...state,edm2Balance:demoEdm2.balance,embeddingRms:demoEmbeddingRms});
    const updateReset=()=>{
      root.querySelector('[data-reset-config]').disabled=demoQkScale===1&&demoInputNorm===.5&&demoComparisonDepth===32&&demoDamp.every(x=>x===.5)&&demoCacheLength===defaultCacheLength&&demoEmbeddingRms===defaultDemoRms&&demoActivationRange==='full'&&demoActivationScale==='symlog'&&demoMagnitudeScenario==='orthogonal'&&settings.every(s=>state[s.key]===defaults[s.key]);
    };
    const renderStreams=active=>{
      root.mxLive=active;
      const demo=root.querySelector('[data-embedding-demo]'),scale=depthFlow.embeddingScale(active);
      demo.hidden=!scale;
      if(scale){
        root.querySelector('[data-embedding-rms]').value=scale.raw;
        root.querySelector('[data-embedding-compare]').innerHTML=embeddingComparison(scale,active);
        const source=['attnres','split'].includes(active.residual)?'Stored RMS':'RMS(x₀)';
        root.querySelector('[data-embedding-result]').textContent=`RMS(e) = ${scale.raw} → ${source} ${active.embeddingNorm==='rms'?'≈ 1':'= '+scale.start}`;
      }
      root.querySelector('[data-map-diagram]').innerHTML=configuredDiagram({...rawConfig(),magnitudeScenario:demoMagnitudeScenario});
      const depth=root.querySelector('[data-fundamental-depth]');if(depth)depth.innerHTML=depthFlow.fundamental(active,demoDepthStep);
    };
    const demoConfig=()=>({...effectiveConfig(rawConfig()),magnitudeScenario:demoMagnitudeScenario,comparisonDepth:demoComparisonDepth,damp:demoDamp});
    const renderDetail=()=>{
      root.dataset.selected=selected||'';
      for(const panel of root.querySelectorAll('[data-setting-detail]')){
        panel.hidden=!selected||panel.dataset.settingDetail!==selectedKey;
        panel.innerHTML=panel.hidden?'':detail(selected,state);
      }
    };
    const render=(message='')=>{
      const active=demoConfig();
      root.dataset.selected=selected||'';root.dataset.config=JSON.stringify(state);
      renderStreams(active);
      const lesson=root.querySelector('[data-depth-lesson]');
      if(lesson)lesson.hidden=!['attnres','split'].includes(active.residual);
      root.querySelector('[data-dynamics-summary]').innerHTML=dynamicsSummary(state,demoMagnitudeScenario);
      const edm=root.querySelector('[data-edm2-explorer]');edm.hidden=active.residual!=='edm2';edm.innerHTML=edm.hidden?'':edm2Explorer.render(demoEdm2);
      renderDetail();
      const gallery=root.querySelector('[data-activation-gallery]');if(gallery)gallery.innerHTML=activationGallery(state,demoActivationRange,demoActivationScale);
      const local=root.querySelector('[data-aux-local-preview]');
      if(local){local.innerHTML=auxiliaryLocalPreview(rawConfig());local.hidden=!local.innerHTML;}
      const heads=root.querySelector('[data-attention-head-preview]');
      if(heads){heads.innerHTML=attentionHeadPreview(state,demoCacheLength);heads.hidden=!heads.innerHTML;}
      const scale=root.querySelector('[data-attention-scale-preview]');
      if(scale){scale.innerHTML=attentionScalePreview(state,demoQkScale,demoInputNorm);scale.hidden=!scale.innerHTML;}
      const gate=root.querySelector('[data-attention-gate-preview]');
      if(gate){gate.innerHTML=attentionGatePreview(state);gate.hidden=!gate.innerHTML;}
      const mask=root.querySelector('[data-attention-mask-preview]');
      if(mask){mask.innerHTML=attentionMaskPreview(rawConfig());mask.hidden=!mask.innerHTML;}
      root.querySelector('[data-map-summary]').innerHTML=configurationSummary(state).map(t=>`<span>${esc(t)}</span>`).join('');
      const status=root.querySelector('[data-map-status]');status.textContent=message;status.hidden=!message;
      const visible=['ngpt','dca'].includes(state.residual)?active:loopSettings(state);
      for(const field of root.querySelectorAll('[data-setting]')){
        const key=field.dataset.setting,reason=settingReason(visible,key);
        field.value=reason&&key!=='norm'?visible[key]:active[key];field.disabled=!!reason;
        const unavailable=[];
        for(const option of field.options){
          if(key==='norm'&&option.value==='gr'){
            option.hidden=active.residual!=='gr';option.disabled=option.hidden;
            continue;
          }
          const why=optionReason(state,key,option.value);option.disabled=!!why;option.title=why;if(why)unavailable.push(why);
        }
        const help=root.querySelector(`[data-setting-help="${key}"]`),inactive=active[key]!==state[key];
        const saved=inactive&&visible[key]!==active[key]&&!reason
          ?`Saved choice “${choiceLabel(key,state[key])}” is inactive for this combination.`:'';
        help.textContent=reason?reason+(inactive?' Saved choice is inactive.':''):saved||[...new Set(unavailable)].join(' ');
        help.hidden=!help.textContent;
        root.querySelector(`[data-setting-row="${key}"]`).classList.toggle('is-inactive',!!reason);
        const explain=root.querySelector(`[data-explain="${key}"]`);
        if(explain)explain.disabled=!conceptFor(key,active[key]||state[key]);
        const sources=root.querySelector(`[data-method-sources="${key}"]`);
        if(sources){const id=conceptFor(key,active[key]);sources.innerHTML=reason?'':methodSourcesHTML(id);sources.hidden=!sources.innerHTML;}
      }
      updateReset();
    };
    root.addEventListener('input',event=>{
      if(depthFlow.updateCarryGeometry(event.target))return;
      const embedding=event.target.closest('[data-embedding-rms]');
      if(embedding&&root.contains(embedding)){
        const value=Number(embedding.value);
        if(value>=.25&&value<=3){demoEmbeddingRms=value;renderStreams(demoConfig());updateReset();}
        return;
      }
      const slider=event.target.closest('[data-damp-slider]');
      if(slider&&root.contains(slider)){
        const beta=Number(slider.value);
        demoDamp[Math.floor(demoDepthStep/4)]=beta;
        updateReset();
        root.querySelector('[data-damp-point]').style.left=(100*beta)+'%';
        root.querySelector('[data-damp-value]').textContent=beta.toFixed(2);
        return;
      }
      const edm=event.target.closest('[data-edm2-control]');
      if(edm&&root.contains(edm)){
        const key=edm.dataset.edm2Control;if(!['radius','update','balance'].includes(key))return;
        demoEdm2=edm2Explorer.clean({...demoEdm2,[key]:Number(edm.value)});
        edm2Explorer.update(root.querySelector('[data-edm2-explorer]'),demoEdm2);
        if(key==='balance')renderStreams(demoConfig());return;
      }
      const scale=event.target.closest('[data-qk-scale-factor]');
      if(scale&&root.contains(scale)){
        const value=Number(scale.value);if(!Number.isFinite(value))return;
        demoQkScale=Math.max(0,Math.min(8,value));updateReset();
        root.querySelector('[data-qk-scale-value]').textContent=demoQkScale.toFixed(2);
        root.querySelector('[data-equivalent-temperature]').textContent=demoQkScale===0?'∞':(1/demoQkScale).toFixed(2);
        root.querySelector('[data-qk-score-map]').innerHTML=attentionMapGraph('scores',demoQkScale);
        root.querySelector('[data-qk-probability-map]').innerHTML=attentionMapGraph('probabilities',demoQkScale);
        return;
      }
      const norm=event.target.closest('[data-qk-input-norm]');
      if(norm&&root.contains(norm)){
        const value=Number(norm.value);if(!Number.isFinite(value))return;
        demoInputNorm=Math.max(.05,Math.min(2.5,value/qkNormExample.cap));updateReset();
        root.querySelector('[data-input-norm-value]').textContent=(demoInputNorm*qkNormExample.cap).toFixed(2);
        root.querySelector('[data-qk-norm-graph]').innerHTML=qkNormGraph(demoInputNorm,effectiveConfig(state).qkScale);
        root.querySelector('[data-norm-result]').textContent=`Output L2 · ${qkNormResult(demoInputNorm)}`;
      }
    });
    root.addEventListener('change',event=>{
      const length=event.target.closest('[data-cache-length]');
      if(length&&root.contains(length)){
        const T=Number(length.value);
        if(cacheLengths.includes(T)){
          demoCacheLength=T;
          root.querySelector('[data-cache-body]').innerHTML=cacheBody(effectiveConfig(state).heads,T);
          updateReset();
        }
        return;
      }
      const compareDepth=event.target.closest('[data-depth-scale-l]');
      if(compareDepth&&root.contains(compareDepth)){if([2,8,32,128].includes(Number(compareDepth.value))){demoComparisonDepth=Number(compareDepth.value);render();}return;}
      const scenario=event.target.closest('[data-magnitude-scenario]');
      if(scenario&&root.contains(scenario)){if(['orthogonal','aligned'].includes(scenario.value)){demoMagnitudeScenario=scenario.value;render();}return;}
      const field=event.target.closest('[data-setting]');if(!field||!root.contains(field))return;
      const result=changeConfig(state,field.dataset.setting,field.value);
      if(state.execution!==result.state.execution){
        if(result.state.execution==='untied')demoDepthStep%=4;
        else if(state.execution==='untied')demoDepthStep=demoDepthStep%4+4;
      }
      state=result.state;
      if(!result.error){selectedKey=field.dataset.setting;selected=conceptFor(selectedKey,field.value);}render(result.error);
    });
    const inspectDepth=event=>{
      const target=event.target.closest('[data-depth-demo-step]');if(!target||!root.contains(target))return false;
      demoDepthStep=Number(target.dataset.depthDemoStep);
      root.querySelector('[data-fundamental-depth]').innerHTML=depthFlow.fundamental(demoConfig(),demoDepthStep);
      if(event.type==='keydown'){
        const selector=target.tagName==='BUTTON'?'button':'';
        root.querySelector(`${selector}[data-depth-demo-step="${demoDepthStep}"]`)?.focus({preventScroll:true});
      }
      return true;
    };
    root.addEventListener('keydown',event=>{if(['Enter',' '].includes(event.key)&&inspectDepth(event))event.preventDefault();});
    root.addEventListener('click',event=>{
      const stepButton=event.target.closest('[data-query-step]');
      if(stepButton&&root.contains(stepButton)){
        const lesson=stepButton.closest('[data-query-lesson]');
        const step=Number(stepButton.dataset.queryStep);
        if(!lesson||![0,1].includes(step))return;
        for(const button of lesson.querySelectorAll('[data-query-step]')){
          button.setAttribute('aria-pressed',String(button===stepButton));
        }
        lesson.querySelector('.dql-output').innerHTML=depthQueryBars(step);
        return;
      }
      if(inspectDepth(event))return;
      const compare=event.target.closest('[data-cross-sparsity]');
      if(compare&&root.contains(compare)&&state.execution==='cross-loop'){
        const value=compare.dataset.crossSparsity;
        const result=changeConfig(state,'sparsity',value);
        if(!result.error){
          state=result.state;
          render();
          root.querySelector(`[data-cross-sparsity="${value}"]`)?.focus({preventScroll:true});
        }
        return;
      }
      const edmTab=event.target.closest('[data-edm2-tab]');
      if(edmTab&&root.contains(edmTab)){
        demoEdm2=edm2Explorer.clean({...demoEdm2,tab:edmTab.dataset.edm2Tab});
        const host=root.querySelector('[data-edm2-explorer]');host.innerHTML=edm2Explorer.render(demoEdm2);
        host.querySelector(`[data-edm2-tab="${demoEdm2.tab}"]`)?.focus();return;
      }
      const edmDefault=event.target.closest('[data-edm2-default]');
      if(edmDefault&&root.contains(edmDefault)){
        demoEdm2.balance=.3;edm2Explorer.update(root.querySelector('[data-edm2-explorer]'),demoEdm2);renderStreams(demoConfig());return;
      }
      const range=event.target.closest('[data-activation-range]'),axis=event.target.closest('[data-activation-scale]');
      if((range||axis)&&root.contains(range||axis)){
        if(range&&['detail','full'].includes(range.dataset.activationRange))demoActivationRange=range.dataset.activationRange;
        else if(axis&&['linear','symlog'].includes(axis.dataset.activationScale))demoActivationScale=axis.dataset.activationScale;
        else return;
        const gallery=root.querySelector('[data-activation-gallery]');gallery.innerHTML=activationGallery(state,demoActivationRange,demoActivationScale);
        gallery.querySelector?.(axis?`[data-activation-scale="${demoActivationScale}"]`:`[data-activation-range="${demoActivationRange}"]`)?.focus({preventScroll:true});
        updateReset();
        return;
      }
      const reset=event.target.closest('[data-reset-config]');if(reset&&root.contains(reset)){state={...defaults};demoQkScale=1;demoInputNorm=.5;demoComparisonDepth=32;demoDamp=[.5,.5];demoEmbeddingRms=defaultDemoRms;demoDepthStep=2;demoCacheLength=defaultCacheLength;demoEdm2={...edm2Explorer.defaults};demoMagnitudeScenario='orthogonal';demoActivationRange='full';demoActivationScale='symlog';selectedKey='norm';selected='prenorm';render('Reset to the GPT-2-style starting point.');return;}
      const activation=event.target.closest('[data-activation-choice]');
      if(activation&&root.contains(activation)){
        const result=changeConfig(state,'activation',activation.dataset.activationChoice);state=result.state;
        if(!result.error){selectedKey='activation';selected=state.activation;}render(result.error);return;
      }
      const explain=event.target.closest('[data-explain]');if(!explain||!root.contains(explain))return;
      selectedKey=explain.dataset.explain;selected=conceptFor(selectedKey,effectiveConfig(state)[selectedKey]||state[selectedKey]);renderDetail();
    });render();
  }
  return {cacheRows,connectionEvidence,talkieEvidence,moeutEvidence,primerEvidence,primerFlow,primerVectors,primerNormCases,primerNormPressureCase,primerNormPressure,transformerPrimer,situEvidence,edm2Evidence,edm2Operators,localMixerEvidence,auxiliaryLocalPreview,methodSources,methodSourcesHTML,dcaDiagram,baseline,groups,categories,items,defaults,settings,cleanConfig,changeConfig,effectiveConfig,configurationSummary,configuredDiagram,configurationControls,dynamicsClassification,dynamicsSummary,maskCells,attentionMaskPreview,headEvidence,attentionHeadPreview,attentionScoreExample,rowwiseAttentionProbabilities,attentionMapGraph,qkNormExample,qkNormResponse,qkNormGraph,attentionScalePreview,diagram,gateDiagram,gateExample,attentionGatePreview,ngptEvidence,ngptDiagram,activationValue,activationGraph,activationGallery,situTailGraph,detail,mount};
});
