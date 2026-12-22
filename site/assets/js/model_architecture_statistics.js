/* Model-level counts from the atlas's documented text-backbone inventories. */
(function(root,factory){
  const commonJS=typeof module==='object'&&module.exports;
  const historyMap=commonJS?require('./model_history_map.js'):root.ModelHistoryMap;
  const api=factory(historyMap.hasCoverage);
  if(commonJS)module.exports=api;
  else{
    root.ModelArchitectureStatistics=api;
    const section=document.getElementById('statistics-section');
    if(section){
      const controller=api.mount(section,root.ModelEvolutionData,root.ModelComputeInspectorData?.inputs||{},
        id=>root.ModelEvolutionSelection?.select(id),document.getElementById('model-keywords'),
        document.getElementById('history-keywords'),(...args)=>root.ModelEvolutionSelection?.highlight(...args));
      api.records=controller.stats.records;
      controller.select(root.ModelEvolutionSelection?.current());
      root.ModelEvolutionSelection?.subscribe(id=>controller.select(id));
    }
  }
})(typeof window!=='undefined'?window:globalThis,function(hasCoverage){
  'use strict';
  const esc=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
  const groups={
    attention:[
      {id:'interleaved',label:'Interleaved SWA / GA',color:'#2876b5',description:'Local-window and full-context attention in different layers.'},
      {id:'global',label:'GA throughout',color:'#568975',description:'Full-context attention in every attention layer; includes global MLA.'},
      {id:'local',label:'SWA throughout',color:'#b47b43',description:'Local-window attention throughout the text backbone.'},
      {id:'content_sparse',label:'Content-based sparse attention',color:'#8273ac',description:'DSA, MSA or CSA selects keys/blocks by content; GA, SWA or compressed-attention layers may coexist.'},
      {id:'linear',label:'Linear + dense softmax',color:'#24838d',description:'Linear attention layers alternate with softmax layers that read the entire causal prefix.'},
      {id:'linear_sparse',label:'Linear + sparse softmax',color:'#a45675',description:'Linear attention layers alternate with softmax layers that read a content-selected subset of the prefix.'},
      {id:'state_space',label:'SSM + Softmax Attn',color:'#647685',description:'State-space model (SSM) layers and softmax attention layers each act as primary token mixers.'}
    ],
    ffn:[
      {id:'dense',label:'Dense',color:'#568975',description:'All FFNs are dense; no MoE layer.'},
      {id:'moe',label:'MoE',color:'#2876b5',description:'At least one MoE layer, including models that also use dense FFNs.'}
    ],
    normalization:[
      {id:'pre',label:'prenorm',color:'#2876b5',description:'Normalize the branch input; the residual stream bypasses that norm.'},
      {id:'post',label:'postnorm',color:'#b47b43',description:'Normalize the residual stream after addition. Includes DeepNorm.'},
      {id:'sandwich',label:'sandwichnorm',color:'#568975',description:'Normalize both branch input and branch output, before residual addition.'}
    ],
    residual:[
      {id:'additive',label:'Additive residual',color:'#356fa0',description:'Add the branch output to the stream (x + h). Parallel layers can add multiple outputs in one step.'},
      {id:'scaled',label:'Fixed or depth-scaled addition',color:'#a56331',description:'The skip, branch or sum is scaled. DSSN starts with depth-scaled output gains that can change during training.'},
      {id:'gated',label:'Learned or gated addition',color:'#397b68',description:'Learned gains or gates control how much of the branch output enters a single residual stream.'},
      {id:'attnres',label:'Attention residuals',color:'#7655a1',description:'Each sublayer reads a softmax mixture of depth sources. Outputs accumulate within the current block.'},
      {id:'multistream',label:'Multi-stream residuals',color:'#a34562',description:'Each sublayer reads from and writes to several parallel streams. The skip path differs across mHC, iHC and GR.'}
    ]
  };
  // Reviewed against architectureNotes, profile scope and diagramReviews. This is
  // an explicit review, not a default inferred from RMSNorm or a decoder family.
  // Do not classify Q/K, embedding, final or expert-internal norms as placement.
  const normalizationModels={
    pre:new Set(['commandr','commandrplus','commandr7b','commanda','commandaplus','hy4','pangupi','hunyuanlarge','pangupro','nemotronh','qwen3','glm45','nemotron3ultra','glm53flash','gpt2','megatron','turing','gpt3','switch','gptneo','gptj','gopher','glam','gptneox','chinchilla','palm','opt','llama1','llama2','mistral7b','dsv1','mixtral','minicpm1','llama3','dsv2','phi4','dsv3','kimik2','gptoss','qwen3next','minimaxm2','glm5','nemotron3super','talkie1930','dsv4','minimaxm3','inkling1','kimik3','kimik31','dsv41','mistral4','inkling2','marin535b','inkling2mini','glm54','minimaxm4']),
    post:new Set(['glm130b','transformer','gpt1','minimax01']),
    sandwich:new Set(['hy4flash','pangu718','pangur','pangu2pro','grok1','grok2','muse','museglimmer','mai1','beam','panguultra','trinitylarge'])
  };
  const normalizationNotes={
    hy4:'Each iHC read is normalized before the sublayer.',
    hy4flash:'The attention and FFN branches each have input and output rmsnorm. The MoE norm follows the combined expert output.',
    glm130b:'DeepNorm applies LayerNorm after adding the scaled skip.',
    glm53flash:'Prenorm after each mHC read, before KDA or sparse MLA and before the FFN.',
    transformer:'Original 2017 paper architecture; later Tensor2Tensor prenorm defaults are not counted as a second model.',
    minimax01:'DeepNorm-style postnorm; the norm acts on the residual stream.',
    beam:'Sandwichnorm plus depth-scaled residual addition (DSRes).',
    panguultra:'Introduced DSSN. Attention and FFN output gains start at 0.283/√94 and 0.432/√94.',
    trinitylarge:'Arcee simplifies Pangu Ultra’s DSSN. Both output gains start at 1/√60 and train independently.',
    inkling2:'Prenorm with Block Attention Residuals; Q/K L2 clipping is a separate operation.',
    inkling2mini:'Prenorm with Block Attention Residuals; repeated core passes count once.',
    kimik3:'Prenorm with Block Attention Residuals.',
    kimik31:'The K3 backbone applies rmsnorm before KDA, gated DSA and the FFN.',
    glm54:'Prenorm inherited from the explicitly identified GLM-5 base; GLM-5.4-specific norm gains are not disclosed.',
    dsv4:'Prenorm on the sublayer read from the mHC streams.',
    dsv41:'Prenorm with Single-Pass mHC.',
    gshard:'Paper schematic and public builder differ; exact original-run placement is unresolved.',
    mtnlg:'The atlas shows a conceptual GPT-2-based block; normalization placement was not independently mapped.',
    mai2:'Sandwichnorm is an inherited diagram assumption, not a confirmed setting.',
    minimaxm4:'MSA2 Figure 1 (PDF p.1) shows both attention and FFN/MoE prenorm; MoE gain convention is not separately specified.',
    beam2:'Reported nGPT-inspired unit-L2 mHC; exact branch norms are undisclosed, so it is not assigned to a classic category.'
  };
  function classifyNormalization(m){
    const normalization=Object.keys(normalizationModels).find(k=>normalizationModels[k].has(m.id))||'unknown';
    return {normalization,normalizationNote:normalizationNotes[m.id]||(normalization==='unknown'?'Whole-block normalization placement is not classified in this atlas.':'')};
  }
  // Classify the sublayer merge independently of norm placement. Use explicit
  // reviewed IDs so an unknown model never defaults to an ordinary addition.
  const dssn=['panguultra','pangu718','pangur','trinitylarge'];
  const residualModels={
    additive:new Set([
      'transformer','gpt1','gpt2','megatron','turing','gpt3','gshard','switch','gptneo','gptj','gopher','glam',
      'gptneox','chinchilla','palm','opt','llama1','llama2','mistral7b','grok1','dsv1','mixtral','pangupi',
      'commandr','commandrplus','llama3','dsv2','grok2','hunyuanlarge','phi4','commandr7b','dsv3','commanda',
      'nemotronh','qwen3','pangupro','kimik2','glm45','gptoss','qwen3next','minimaxm2',
      'glm5','nemotron3super','commandaplus','minimaxm3','nemotron3ultra','inkling1',
      'museglimmer','mai1','mistral4','marin535b','glm54','minimaxm4'
    ]),
    scaled:new Set(['glm130b','minicpm1','minimax01','beam',...dssn]),
    gated:new Set(['talkie1930','muse']),
    attnres:new Set(['kimik3','kimik31','inkling2','inkling2mini']),
    mhc:new Set(['dsv4','pangu2pro','glm53flash','dsv41','beam2']),
    ihc:new Set(['hy4','hy4flash']),
    gr:new Set(['qwen4max'])
  };
  const streamVariants={
    mhc:['mHC','Mix the old streams with a doubly stochastic matrix, then add the gated branch output. X′ = H X + g hᵀ.'],
    ihc:['iHC','Keep each stream’s own skip and add the gated branch output. X′ = X + g hᵀ. Streams interact through the shared branch.'],
    gr:['Gated Residual (GR)','Qwen4-Max has four branches with dynamic read and write gates. Its skip matrix is unspecified.']
  };
  const residualNotes={
    transformer:'Postnorm acts on the sum x + h.',
    gpt1:'Postnorm acts on the sum x + h.',
    gpt2:'Depth scaling applies at initialization. The forward pass adds x + h.',
    gshard:'The paper and builder both show addition, though they differ on norm placement.',
    pangupi:'The augmented shortcut adds token-wise transforms alongside attention.',
    panguultra:'DSSN scales each normalized branch through a learned gain initialized at c/√94. The skip stays unchanged.',
    pangu718:'DSSN scales the normalized branch through its output gain. Exact initial values are undisclosed.',
    pangur:'DSSN scales the branch before addition. Exact initial gains are undisclosed.',
    trinitylarge:'DSSN initializes each branch output gain at 1/√60. Attention and FFN gains then train independently.',
    museglimmer:'Adds the normalized branch output directly to the stream.',
    marin535b:'GatedNorm controls the branch input. The output after ShortConv is added to the stream.',
    glm54:'Sublayers add x + h. A separate damp gate runs once at the end of each core pass.',
    glm130b:'DeepNorm scales the skip before postnorm.',
    minimax01:'DeepNorm scales the skip by (2L)^(1/4) before postnorm.',
    minicpm1:'The 40-layer model multiplies each branch output by 1.4 / √40.',
    beam:'DSRes scales the skip and the branch output at every sublayer.',
    talkie1930:'Separate learned scalar gains on attention and MLP outputs. An extra embedding skip follows each pair.',
    muse:'Learned channelwise gates balance the skip and the branch output.',
    kimik3:'Block AttnRes with one depth read per sublayer.',
    kimik31:'Block AttnRes keeps the same eight depth blocks as K3.',
    inkling2:'QKV-split AttnRes with separate Q/K/V reads in global attention.',
    inkling2mini:'QKV-split AttnRes uses separate global Q, K and V reads. Later passes also receive gated messages from the previous pass.',
    dsv4:'Four-stream mHC.',
    pangu2pro:'Four-stream mHC with two levels of normalization.',
    glm53flash:'Four-stream mHC with separate maps for attention and the FFN.',
    dsv41:'Single-Pass mHC.',
    beam2:'Four-stream mHC with nGPT-inspired unit-L2 updates.',
    hy4:'Four iHC streams keep separate identity skips. Attention and MoE each learn their own read and write gates.',
    hy4flash:'Four iHC streams with identity skips and separate read and write gates.',
    qwen4max:'Gated Residual (GR) uses dynamic reads and writes over four streams. The announcement does not specify an mHC mixing matrix.'
  };
  function classifyResidual(m){
    const residual=Object.keys(residualModels).find(k=>residualModels[k].has(m.id))||'unknown';
    return {residual,unitL2:m.id==='beam2',residualNote:residualNotes[m.id]||(residual==='unknown'?'Sublayer update rule not established in this atlas.':'')};
  }
  // The timeline includes releases without a full diagram. Review the specific
  // checkpoint and decoder, never just the name of an imported model class.
  // A null axis stays unclassified. Code links use the same revision as Model code.
  const releaseReviews=new Map();
  function review(ids,attention,ffn,normalization,residual,heads,note,reference){
    for(const id of ids.split(' '))releaseReviews.set(id,{attention,ffn,normalization,residual,heads,note,reference});
  }
  review('llama4',null,'moe',null,null,null,'Maverick alternates dense layers with MoE layers.','#L55-L115');
  review('glm1','global','dense','pre','additive','MHA','GLM adds each branch to the unnormalized skip.',
    'https://github.com/THUDM/GLM/blob/4f61ed7237a3b0187f4d62062429348276a78c84/mpu/transformer.py#L568-L579');
  review('cpm1 cpm2','global','dense',null,'additive',null,'ModelCenter adds the sublayer output to the skip. Norm placement is configurable.',
    'https://github.com/OpenBMB/ModelCenter/blob/d0c176a20b5b0e241d591a374061aa8887116ae3/model_center/layer/blocks.py#L138-L157');
  review('cpmant cpmbee','global','dense','pre','scaled',null,'CPM-Live divides the sum (x + h) by 1.05 after both attention and FFN.',
    'https://github.com/OpenBMB/CPM-Live/blob/3b27173f67827faf329ab649ee1d0cb2a873e56b/cpm-live/cpm_live/native_layers/blocks.py#L84-L156');
  review('pangualpha','global','dense',null,'additive',null,'The MindSpore implementation adds attention and FFN outputs to their skips.','#L121-L154');
  review('chatglm','global','dense','post','scaled','MHA','ChatGLM-6B scales the normalized skip by √(2L) before each addition.','#L624-L651');
  review('chatglm2 chatglm3','global','dense','pre','additive','GQA','The 6B configs use two KV groups and preserve the unnormalized skip.','#L542-L578');
  review('phi1 phi2','global','dense','pre','additive','MHA','Attention and MLP share a normalized input and add to the same skip.','#L272-L288');
  review('phi3','local','dense','pre','additive','GQA','The Phi-3 Medium 4K checkpoint uses a 2,047-token sliding window. Appendix C uses a simplified compute model.',
    'https://huggingface.co/microsoft/Phi-3-medium-4k-instruct/blob/main/config.json');
  review('qwen1','global','dense','pre','additive','MHA','Qwen-72B adds the attention and MLP outputs separately.','#L606-L630');
  review('qwen2','global','dense','pre','additive','GQA','The 72B config disables sliding-window attention.','#L272-L291');
  review('mistral2','global','dense','pre','additive','GQA','Mistral Large 2 uses separate attention and FFN additions.','#L223-L241');
  review('mistral3','global','moe','pre','additive','MLA','SGLang maps the released MLA and expert weights into its DeepSeek-V3 decoder.','#L9-L39');
  review('ayaexpanse','global','dense','pre','additive','GQA','The 32B model uses the parallel Cohere block with a single residual sum.','#L324-L338');
  review('minicpm3','global','dense','pre','scaled','MLA','Each branch uses a forward multiplier of 1.4 / √62.','#L925-L948');
  review('minicpm4','global','dense','pre','scaled','GQA','Each branch uses 1.4 / √32. The base configuration excludes optional sparse inference.','#L1593-L1614');
  review('minicpm5 minicpm5_2b','global','dense','pre','additive','GQA','The released Llama decoder adds each branch directly.','#L291-L314');
  review('nemotronnano2','state_space','dense','pre','additive','GQA','The 12B base uses Mamba, attention and dense FFN sublayers.','#L741-L795');
  review('nemotron3nano','state_space','moe','pre','additive','GQA','The 30B-A3B hybrid uses Mamba, attention and MoE sublayers.','#L741-L796');
  review('glm46 glm47','global','moe','pre','additive','GQA','GLM-4 MoE decoder with separate attention and FFN additions.','#L413-L439');
  review('glm51 glm52 glm53','content_sparse','moe','pre','additive','MLA','GLM-MoE-DSA uses sparse MLA and separate residual additions.','#L683-L701');
  review('hy3','global','moe','pre','additive','GQA','Hy3 adds attention and FFN outputs to a single stream.','#L389-L407');
  review('hy4preview','content_sparse','moe','pre','ihc','MLA','Four iHC streams with identity skips and independent read and write gates.','#L788-L809');
  const connectionSources={
    hy4preview:'https://huggingface.co/tencent/Hy4-preview/blob/main/README.md',
    hy4:'https://github.com/Tencent-Hunyuan/Hy4/blob/main/README.md',
    hy4flash:'https://huggingface.co/tencent/Hy4-flash/blob/main/README.md',
    qwen4max:'https://qwen.ai/blog?id=qwen4-max',
    beam2:'https://reflection.ai/blog/pretraining-beam2'
  };
  const full=new Set(['GA','MLA']);
  const contentSparse=new Set(['DSA','MSA','MSA2','CSA','CSA2 Full','CSA2 Reindex','CSA2 Reuse','QSA']);
  const linear=new Set(['Lightning','DeltaNet','KDA']);
  const stateSpace=new Set(['Mamba-2']);
  const recognized=new Set(['GA','MLA','SWA','DSA','MSA','MSA2','HCA','CSA','CSA2 Full','CSA2 Reindex','CSA2 Reuse','Lightning','DeltaNet','KDA','Mamba-2','QSA']);
  const chronological=(a,b)=>a.date.localeCompare(b.date)||a.label.localeCompare(b.label);
  function attentionTypes(m){
    if(m.id==='qwen4max')return ['DeltaNet','QSA'];
    const s=m.stack||{};
    return s.moduleTypes?.filter(t=>!['MoE','FFN'].includes(t))||s.attentionTypes||s.attentionCycle||(s.attention?[s.attention]:[]);
  }
  function classify(m,profile){
    const p=profile||{},s=m.stack||{},types=attentionTypes(m);
    let attention='unknown',ffn='unknown',basis='Atlas architecture and layer inventory',attentionNote='',ffnNote='';
    if(m.id==='qwen4max'){
      // The official architecture figure discloses GDN:QSA and MoE, without depth.
      ffn='moe';basis='Official architecture figure recorded in the atlas';
    }
    // Reflection confirms the mix, but the 5:1 ratio belongs only to the illustration.
    if(m.id==='beam2'){
      attention='interleaved';
      attentionNote='Reflection confirms local and global attention across 60 layers. The illustration assumes a 5:1 ratio.';
    }else if(s.attentionAssumption){attentionNote='Attention pattern is assumed, not disclosed.';}
    else if(types.length&&types.every(t=>recognized.has(t))){
      if(types.every(t=>full.has(t)))attention='global';
      else if(types.every(t=>t==='SWA'))attention='local';
      else if(types.some(t=>t==='SWA')&&types.some(t=>full.has(t))&&types.every(t=>t==='SWA'||full.has(t)))attention='interleaved';
      else{
        const sparse=types.some(t=>contentSparse.has(t)),recurrent=types.some(t=>linear.has(t)),ssm=types.some(t=>stateSpace.has(t));
        // Exclusive model-level buckets: interleaving global attention does not
        // erase a linear/sparse mechanism, and a mixed model is counted once.
        if(sparse&&recurrent&&!ssm)attention='linear_sparse';
        else if(sparse&&!ssm)attention='content_sparse';
        else if(recurrent&&!ssm)attention='linear';
        else if(ssm&&!sparse&&!recurrent)attention='state_space';
        // Compression alone (HCA without a selector) is not content-based sparse.
      }
      attentionNote=[...new Set(types)].join(' + ');
    }else attentionNote='Attention pattern not classified in this atlas.';
    const variants=p.layerVariants||[];
    if(p.moe||variants.some(v=>v.moe)||s.ffnTypes?.includes('MoE')||s.moduleTypes?.includes('MoE')||s.ffn==='MoE')ffn='moe';
    else if(ffn==='unknown'&&s.ffn!=='unknown'){
      if(s.ffn==='FFN'||(s.ffnTypes?.length&&s.ffnTypes.every(t=>t==='FFN'))||
        (profile&&Number.isInteger(p.layers)&&p.ffnSize>0&&p.activation&&!['unknown','partial','documented-topology'].includes(p.kind)))ffn='dense';
    }
    if(ffn==='unknown')ffnNote='Dense / MoE structure not classified in this atlas.';
    else if(ffn==='moe'&&(p.densePrefix||p.alternating||s.ffnTypes?.includes('FFN')))ffnNote='Dense + MoE';
    else ffnNote=ffn==='moe'?'Contains MoE':'All dense';
    // This is a reviewed base-model conversion, not an assumption from a name.
    if(p.reviewedInheritance?.ffn==='moe'){
      ffn='moe';ffnNote='MoE inherited from the explicitly identified GLM-5 base; GLM-5.4 expert counts and widths remain unspecified.';
      basis='Official GLM-5.4 topology plus reviewed GLM-5 base-code inheritance';
    }
    const record={attention,ffn,attentionNote,ffnNote,basis,...classifyNormalization(m),...classifyResidual(m)};
    const review=releaseReviews.get(m.id);
    if(review){
      record.basis=review.note;
      for(const key of Object.keys(groups))if(review[key]){
        record[key]=review[key];
        record[key+'Note']=key==='residual'||key==='attention'?review.note:'';
      }
      record.reference=review.reference.startsWith('#')?(m.modelCode?.url?m.modelCode.url.split('#')[0]+review.reference:null):review.reference;
    }
    if(connectionSources[m.id])record.reference=connectionSources[m.id];
    if(streamVariants[record.residual]){
      record.streamVariant=record.residual;
      record.residual='multistream';
    }
    return record;
  }
  // Each row has one primary filter key per model. Variants stay in the
  // model-specific explanations and the independent Appendix A breakdown.
  // Count undocumented auxiliaries as None for these entries only.
  const assumeNoAuxiliary=new Set(['gpt4','llama4','beam2']);
  // Count a local convolution wherever it sits, including inside a recurrent mixer.
  const shortConv=new Set(['marin535b','inkling1','inkling2','inkling2mini','qwen3next','kimik3','kimik31','glm53flash','pangu2pro',
    'nemotronh','nemotron3super','nemotron3ultra']);
  // A loop revisits the SAME stored layer group within a forward pass.
  // Keep undisclosed backbones out of both sets, including new timeline entries.
  const looped=new Set(['inkling2mini','glm54']);
  const singlePass=new Set([
    'transformer','gpt1','gpt2','megatron','turing','gpt3','gshard','switch','gptneo','lamda','gptj','mtnlg',
    'gopher','glam','gptneox','chinchilla','palm','opt','glm130b','llama1','pangusigma','llama2','mistral7b',
    'grok1','dsv1','mixtral','pangupi','minicpm1','commandr','commandrplus','llama3','dsv2','grok2','hunyuanlarge',
    'phi4','commandr7b','dsv3','minimax01','commanda','nemotronh','panguultra','qwen3','pangu718','pangupro',
    'kimik2','glm45','gptoss','qwen3next','minimaxm2','pangur','trinitylarge','glm5','nemotron3super',
    'talkie1930','muse','dsv4','commandaplus','minimaxm3','nemotron3ultra','inkling1','kimik3','kimik31','pangu2pro',
    'museglimmer','mai1','glm53flash','dsv41','beam','mistral4','mai2','hy4','inkling2','marin535b','hy4flash',
    'qwen4max','minimaxm4','beam2',...releaseReviews.keys()
  ]);
  const headsByFamily={
    MLA:['minicpm3','kimik3','kimik31','mistral4','glm53flash','glm54','hy4','hy4flash'],
    MQA:['dsv4','dsv41','minimaxm4'],
    GQA:['minimax01','minimaxm3','qwen3next']
  };
  // Filter rows are independent of the four mutually exclusive charts.
  // Visual groups only. Each row keeps its own OR set in keywordGroups().
  const keywordPanels=[
    ['Block structure',{
      normalization:'Sublayer read/write norm',residual:'Residual stream',
      merge:'Residual stream control',layout:'Mixer (Attention + MLP) layout'
    }],
    ['Token mixing',{
      attention:'Token mixer (Attention, KDA, ...) type',heads:'Attention type',sparsity:'Attention sparsity',
      position:'Positional embedding',mixers:'Auxiliary local token mixer',memory:'Auxiliary memory'
    }],
    ['Channel mixing',{mlp:'Channel mixer (MLP) type',ffn:'MLP sparsity'}],
    ['Training',{optimizer:'Optimizer',parameterization:'Parameterization'}]
  ];
  const keywordRows=Object.assign({},...keywordPanels.map(([,rows])=>rows),{execution:'Layer execution'});
  const unknownLabels={
    normalization:'Unknown norm placement',residual:'Unknown stream count',merge:'Unknown stream control',
    layout:'Unknown mixer layout',attention:'Unknown token mixer type',heads:'Unknown attention type',sparsity:'Unknown attention sparsity',
    position:'Unknown positional embedding',mixers:'Unknown auxiliary local token mixer',memory:'Unknown auxiliary memory',mlp:'Unknown MLP type',
    ffn:'Unknown MLP sparsity',optimizer:'Unknown optimizer',parameterization:'Unknown parameterization',
    execution:'Unknown layer execution'
  };
  const mergeLabels={additive:'Additive',scaled:'Scaled addition',gated:'Gated addition',attnres:'AttnRes'};
  function residualKeywords(r,group,add){
    // Count persistent residual lanes, not Q/K/V reads, saved blocks or loop passes.
    const multi=group.id==='multistream',variant=r.streamVariant;
    if(multi)add('residual','multistream','Multi-stream','Each token carries several parallel residual streams between sublayers.');
    else add('residual','single','Single stream','Each token has one running residual stream. AttnRes also stores earlier blocks for depth reads.');
    // GR has multiple lanes but its skip matrix is unspecified.
    if(['hc','mhc','ihc'].includes(variant)){
      const tag=add('merge','hc','Hyper-Connections','This family includes HC, mHC and iHC.');
      tag.detail=r.residualNote+' '+streamVariants[variant][1];
    }else if(!multi||variant==='gr'){
      const key=multi?'gated':group.id;
      const description=key==='gated'?'Learned gains or gates control how much of a branch output enters the residual stream.':group.description;
      add('merge',key,mergeLabels[key],description).detail=r.residualNote;
    }
  }
  // Reviewed against the pre-training notes, not simple word matches. For
  // example, Gopher mentions Adafactor for fine-tuning and Talkie compares μP.
  // Classify hybrid recipes by the optimizer for hidden matrices. Keep the
  // per-parameter breakdown and variant names in each model’s training notes.
  const trainingTags=[
    ['optimizer','adam','Adam','transformer megatron turing gpt3 gptneo mtnlg gopher pangusigma minicpm1 nemotronh'],
    ['optimizer','adamw','AdamW','gpt1 gptj gptneox chinchilla opt glm130b llama1 llama2 dsv1 pangupi llama3 dsv2 hunyuanlarge dsv3 minimax01 panguultra pangupro nemotron3super mai1 mistral4','Adam with decoupled weight decay.'],
    ['optimizer','adamc','AdamC','beam','AdamC uses a separate decay schedule for scale-invariant weights.'],
    ['optimizer','adafactor','Adafactor','gshard switch glam palm'],
    ['optimizer','muonw','Muon(W)','kimik2 glm45 trinitylarge glm5 dsv4 inkling1 kimik3 pangu2pro dsv41 mai2 minimaxm4','Muon with weight decay, including MuonClip. Inferred labels refer to weight decay only.'],
    ['optimizer','muonh','MuonH','marin535b beam2','Muon with Hyperball projection. The matrix returns to a fixed Frobenius norm after each update.'],
  ].map(([axis,key,label,ids,description])=>({axis,key,label,ids:new Set(ids.split(' ')),description}));
  // Parallel branches read the same incoming state, even with separate norms.
  const parallelMixers=new Set(['phi1','phi2','ayaexpanse']);
  const serialBlocks=new Set(['transformer','gshard','lamda','pangusigma','pangupi','hunyuanlarge','pangu718','pangupro','qwen3next',
    'pangur','trinitylarge','pangu2pro','dsv41','beam','inkling2','qwen4max','inkling2mini','glm54','kimik3','kimik31','dsv4']);
  function mixerLayout(m,p,add){
    if(p?.topology==='parallel'||parallelMixers.has(m.id)){
      add('layout','parallel','Parallel','The token mixer and channel mixer read the same incoming state before their outputs merge.');
    }else if(p?.topology==='sequential'||serialBlocks.has(m.id)||releaseReviews.has(m.id)){
      add('layout','sequential','Sequential','The channel mixer reads the state updated by the token mixer. Hybrid stacks can run several token mixers first.');
    }
  }
  // A router or an attention gate does not imply a gated FFN.
  const classicFFNs=new Set(['glm1','pangualpha','chatglm','phi1','phi2','nemotronnano2','nemotron3nano']);
  const gatedFFNs=new Set(['cpmant','cpmbee','chatglm2','chatglm3','qwen1','phi3','qwen2','mistral2','minicpm3','ayaexpanse',
    'minicpm4','glm46','mistral3','glm47','glm51','minicpm5','glm52','hy3','glm53','hy4preview','minicpm5_2b','llama4']);
  function mlpType(m,p){
    if(m.id==='pangupi')return 'SwiGLU base with SIAF. Figure 2 omits the gate wiring.';
    if(m.id==='glam')return 'GLU in dense layers, Standard FFN in experts';
    const functions=[p?.activation,p?.denseActivation];
    if(gatedFFNs.has(m.id)||functions.some(a=>a?.includes('GLU')))return 'GLU';
    if(p?.activation==='ReLU²')return 'Standard FFN · ReLU² (ungated)';
    if(classicFFNs.has(m.id)||functions.some(a=>['ReLU','GELU','ReLU²','FastGELU','SIAF'].includes(a)))return 'Standard FFN';
    return '';
  }
  // Keep reported families separate from editorial inferences in the UI.
  const families={
    sp:['SP','Standard parameterization. Includes fixed base initialization scales such as 0.02 and 0.006.'],
    mup:['μP','Maximal update parameterization, including inferred cases with similar width scaling.'],
    metap:['MetaP','Meta’s parameterization for transferring training settings across scales.'],
    unknown:['Unknown','The available training details do not identify a parameterization.']
  };
  const recipes=new Map();
  function recipe(ids,key,detail,inferred=false){
    for(const id of ids.split(' '))recipes.set(id,{key,detail,inferred});
  }
  recipe('gpt2 mai1','sp','The notes specify SP with a base standard deviation of 0.02.');
  recipe('gpt1 megatron turing gptneo','sp','The reported base initialization uses a standard deviation of 0.02.',true);
  recipe('opt dsv1 dsv2 dsv3','sp','The reported base initialization uses a standard deviation of 0.006.',true);
  recipe('mtnlg','sp','The hidden weights use a fixed initialization standard deviation of 0.004.',true);
  recipe('minicpm1 commanda','mup','The report describes μP transfer.');
  recipe('palm','mup','Unit-scale embeddings, fan-in initialization, width-scaled logits and tensor-relative updates suggest a similar scaling philosophy.',true);
  recipe('grok1 grok2','mup','The embedding and readout multipliers together suggest μP-style scaling. The training rule is undisclosed.',true);
  recipe('trinitylarge','mup','Embedding scaling and learning-rate transfer across widths suggest μP. The readout rule remains uncertain.',true);
  recipe('minicpm3 minicpm4','mup','The code scales embeddings and divides the readout input by the target-to-base width ratio.',true);
  recipe('llama4','metap','Meta describes the transfer of per-layer learning rates and initialization scales.');
  recipe('muse','metap','NeMo implements the readout scale under MetaP. The full training recipe is undisclosed.',true);
  recipe('museglimmer','metap','The width-dependent multiplier resembles Muse Spark’s MetaP readout. The training rule is unconfirmed.',true);
  recipe('commandr commandrplus commandr7b','unknown','A fixed logit multiplier alone cannot establish μP.');
  function parameterization(m,add){
    const {key,detail,inferred}=recipes.get(m.id)||{key:'unknown'};
    const tag=add('parameterization',key,...families[key]);
    tag.detail=detail;
    tag.inferred=!!inferred;
  }
  // The schedule alone misses fixed local windows inside a sparse layer.
  // Only count local attention reads, never a pooling kernel or ShortConv.
  const localReads={
    dsv4:'CSA and HCA both keep a 128-token window alongside compressed KV.',
    glm54:'Pass 2 adds a 128-token sliding window to the sparse prefix from pass 1.',
    dsv41:'Layers 1–2 use SWA alone. Later layers keep a local window alongside CSA2.',
    minimaxm4:'MSA2 keeps local blocks alongside the blocks chosen by the indexer.'
  };
  const headDescriptions={
    MHA:'Each query head has its own key and value heads.',
    GQA:'Each group of query heads shares a key and value head.',
    MQA:'All query heads share one key and value head.',
    MLA:'Multi-head latent attention compresses KV into a latent vector.'
  };
  function softmaxMixer(add){
    add('attention','softmax','Softmax Attn','Softmax attention is the only primary token mixer. It can use dense or sparse attention.');
  }
  function attentionKeywords(m,p,r,add){
    const heads=releaseReviews.get(m.id)?.heads||Object.keys(headsByFamily).find(k=>headsByFamily[k].includes(m.id))||p?.attention;
    const types=attentionTypes(m);
    const content=['content_sparse','linear_sparse'].includes(r.attention);
    const local=['local','interleaved'].includes(r.attention)||types.includes('SWA')||!!localReads[m.id];
    const hasHeads=Object.hasOwn(headDescriptions,heads);
    if(r.attention==='state_space'){
      const group=groups.attention.find(g=>g.id==='state_space');
      const tag=add('attention','ssm',group.label,group.description);
      tag.variant='Mamba-2';
      tag.pair='Mamba-2 + '+(hasHeads?heads:'softmax attention');
      tag.detail=tag.pair+'. Mamba-2 updates a recurrent state in its own sublayer. Attention runs in separate sublayers.';
      tag.reference=m.sources?.[0]?.url;
    }else if(['linear','linear_sparse'].includes(r.attention)){
      const names={KDA:'KDA',DeltaNet:'Gated DeltaNet',Lightning:'Lightning Attention'};
      const variant=names[types.find(t=>linear.has(t))];
      const tag=add('attention','linear','Linear + Softmax Attn','Linear attention layers share the stack with softmax attention layers. Use Attention sparsity to distinguish dense and sparse softmax.');
      tag.variant=variant;
      const softmax=types.includes('QSA')?'Qwen Sparse Attention':m.id==='kimik3'?'gated MLA':
        m.id==='kimik31'?'gated DSA (sparse MLA)':m.id==='glm53flash'?'MLA with KPool DSA':hasHeads?heads:'softmax attention';
      tag.pair=(variant||'Linear attention')+' + '+softmax;
      tag.detail=tag.pair+'.';
      if(m.id==='kimik3')tag.detail+=' Each of 23 groups has three KDA layers and one gated MLA layer. A final gated MLA layer brings the totals to 69 KDA and 24 MLA layers.';
      if(m.id==='kimik31')tag.detail+=' K3.1 Pro keeps all 69 KDA layers. A DSA indexer selects positions for each of K3’s 24 gated MLA layers.';
      if(m.id==='glm53flash')tag.detail+=' The stack has 34 KDA layers and 11 sparse softmax layers. MLA compresses KV channels. KPool DSA selects which token positions to read.';
      if(variant==='KDA'){
        tag.detail+=' Kimi Delta Attention uses a channel-wise decay gate where Gated DeltaNet uses a scalar per head.';
        tag.reference='https://arxiv.org/pdf/2510.26692#page=4';
      }
    }else softmaxMixer(add);
    // In hybrids the projection family describes only the softmax layers.
    if(hasHeads)add('heads',heads,heads,headDescriptions[heads]);
    // Classify the schedule once. Local reads inside indexed attention are
    // distinct from alternating local windows and full attention.
    if(content&&types.some(t=>full.has(t))){
      const tag=add('sparsity','dense-content','Dense + content-based','Some layers read the full prefix and others select positions or blocks by content.');
      tag.detail=m.id==='minimaxm3'?'Layers 1–3 use dense global GQA. Layers 4–60 use MSA, which keeps the current block alongside content-selected blocks.':r.attentionNote;
    }else if(content&&types.includes('SWA')&&types.some(t=>contentSparse.has(t))&&
             (m.stack?.attentionCycle||types.filter((t,i)=>i>0&&(t==='SWA')!==(types[i-1]==='SWA')).length>=2)){
      const tag=add('sparsity','interleaved-local-content','Interleaved local + content-based','Separate sliding-window and content-selected attention layers alternate through the stack.');
      tag.detail=r.attentionNote;
    }else if(content&&local){
      const tag=add('sparsity','local-content','Local + content-based','A single attention layer reads both a local window and content-selected context.');
      tag.detail=localReads[m.id]||r.attentionNote;
    }else if(content){
      const tag=add('sparsity','content','Content-based','An indexer selects positions or blocks by content.');
      if(m.id==='kimik31'){
        tag.detail='Each gated DSA layer selects up to 2,048 positions per query from its compressed KV cache. KDA layers skip the indexer.';
        tag.reference='https://huggingface.co/moonshotai/Kimi-K3.1-Pro/blob/main/config.json';
      }else if(heads==='MLA')tag.detail='Here the indexer selects from the compressed KV cache.';
    }else if(r.attention==='interleaved'){
      const tag=add('sparsity','local-dense','Interleaved local + dense','Local-window and dense global attention run in different layers.');
      if(m.id==='beam2')tag.detail=r.attentionNote;
    }else if(local){
      add('sparsity','local','Locality-based','All attention layers use a fixed local window or neighboring blocks.').detail=r.attentionNote;
    }else if(r.attention==='global'||types.some(t=>full.has(t))||releaseReviews.get(m.id)?.attention==='state_space'){
      add('sparsity','dense','Dense attention','Softmax attention reads the full causal prefix. In hybrids this describes only the softmax layers.');
    }
  }
  // Classify text Q/K across the whole stack. A profile may illustrate only
  // the recurrent branch. Count channels within a head, not layers with RoPE.
  const positionTypes={
    absolute:['Absolute','An absolute position indexes a fixed sinusoid or a learned position vector.'],
    relative:['Relative bias','Add a distance-dependent term to the attention logits before softmax.'],
    rope:['RoPE','Multiplicative relative position. Rotating Q and K gives (Rᵢq)ᵀ(Rⱼk) = qᵀRⱼ₋ᵢk. All channels in a rotary head participate.'],
    partial:['Partial RoPE','The relative rotation acts on part of each Q/K head. This includes a separate rotary subspace in MLA.'],
    mixed:['RoPE + NoPE','Rotary attention and attention without explicit positional encoding occur in separate layers.']
  };
  const profilePositions={
    sinusoidal:'sinusoidal',learned:'learned','relative-t5':'relative','relative-xl':'relative',
    relative:'relative','relative-input':'relative',rope:'rope','decoupled-rope':'partial',
    'mixed-lerope-nope':'partial none','local-rope-global-nope':'rope none',none:'none',NoPE:'none'
  };
  const positionReviews=new Map();
  function positions(ids,types,detail){
    for(const id of ids.split(' '))positionReviews.set(id,{types,detail});
  }
  positions('glm1 pangualpha','learned');
  positions('cpm1 cpm2 cpmant cpmbee','relative','The released implementation uses relative position buckets.');
  positions('inkling1 inkling2 inkling2mini','relative','Input-dependent relative bias supplies positional information in text attention.');
  positions('chatglm','rope','Two position axes rotate separate halves of the same head.');
  positions('phi1 chatglm2 chatglm3 glm4 glm46 glm47','partial','Rotary channels cover half of each Q/K head.');
  positions('phi2','partial','The released config rotates 40% of each Q/K head.');
  positions('qwen1 qwen2 phi3 pangupi nemotron4_15b nemotron4_340b mistral2 ayaexpanse minicpm4 minicpm5 minicpm5_2b hy3','rope');
  positions('minicpm3 mistral3 glm51 glm52 glm53','partial','MLA concatenates content channels with a separate rotary subspace.');
  positions('glm54','partial','Inferred from the GLM-5 base. The 5.4 announcement does not specify rotary width.');
  positions('hy4preview hy4 hy4flash','partial','Sparse MLA applies interleaved MRoPE to 64 of 256 Q/K channels.');
  positions('pangur pangu2pro','partial','64 of 192 Q/K channels rotate.');
  positions('mai2','rope none','The diagram assumes MAI-Base-1’s local RoPE and global NoPE. The MAI-Base-2 report does not confirm this choice.');
  positions('dsv4 dsv41','partial','The final 64 of 512 channels rotate.');
  positions('qwen3next','partial','Global attention rotates 64 of 256 Q/K channels. Gated DeltaNet uses a recurrent state without RoPE.');
  positions('minimax01','partial','Softmax attention rotates 64 of 128 Q/K channels. Lightning Attention uses no RoPE.');
  positions('muse museglimmer beam','rope none','Local attention uses RoPE and global attention uses NoPE.');
  positions('llama4','rope none','iRoPE interleaves rotary and NoPE layers.');
  positions('mistral4','partial none','LeRoPE rotates 64 of 128 Q/K channels in rotary layers. Every fourth layer uses NoPE.');
  positions('marin535b','partial none','Local attention rotates half of each Q/K head. Global attention uses NoPE.');
  positions('nemotronnano2 nemotron3nano','none');
  const positionPattern=(m,p)=>positionReviews.get(m.id)?.types??profilePositions[p?.position];
  function positionKeywords(m,p,add){
    const review=positionReviews.get(m.id);
    const rotated=p?.ropeDims||p?.qkRopeDim;
    const width=p?.qkNopeDim?p.qkNopeDim+rotated:p?.headDim;
    const partial=rotated>0&&rotated<width&&['rope','decoupled-rope'].includes(p?.position);
    const pattern=partial&&!review?'partial':positionPattern(m,p);
    if(!pattern)return;
    if(pattern==='none'){
      add('position','none','No explicit encoding','The attention layers use no explicit positional encoding (NoPE).');
      return;
    }
    const absolute=pattern==='sinusoidal'||pattern==='learned';
    // The mixed schedule takes precedence over rotary width within a head.
    const key=absolute?'absolute':pattern.endsWith(' none')?'mixed':pattern;
    const tag=add('position',key,...positionTypes[key]);
    tag.detail=review?.detail||(!review&&partial?`${rotated} of ${width} Q/K channels rotate.`:
      p?.position==='local-rope-global-nope'?'Local attention uses RoPE and global attention uses NoPE.':'');
    if(absolute)tag.detail=pattern==='sinusoidal'?'The position vector is a fixed sinusoid.':'The model learns one vector per absolute position.';
    tag.inferred=!!p?.inferredBody||m.id==='glm54';
    tag.reference=p?.reviewedInheritance?.url||m.modelCode?.url||m.sources?.find(s=>s.url.includes('arxiv.org/abs/'))?.url;
  }
  // Local token IDs address a separate table of vectors. Expert dispatch
  // tables, training-data filters and attention caches do not qualify.
  const ngramMemory={
    dsv41:'Engram looks up hashed 2-, 3- and 4-grams before layers 2 and 15. Context gates the retrieved features.',
    hy4flash:'Engram adds bigram and trigram features before attention in layers 2, 12, 22 and 32.',
    qwen4max:'N-gram Embedding adds local token-pattern features in layer 2 only. Qwen does not specify whether the lookup matches Engram.'
  };
  function keywords(m,p,r,mlp){
    const tags=[];
    function add(axis,key,label,description,section=axis){
      const tag={axis,key:axis+'-'+key,label,description,section};
      tags.push(tag);
      return tag;
    }
    // Keep the reported MQA and MoE searchable with the same caveat on
    // the softmax mixer. Appendix A still excludes unconfirmed details.
    if(m.id==='gpt4'){
      softmaxMixer(add);
      add('heads','MQA','MQA',headDescriptions.MQA);
      add('ffn','moe','MoE',groups.ffn.find(g=>g.id==='moe').description);
      const leak=m.sources?.find(s=>s.label.startsWith('Leaked page'));
      for(const t of tags){t.unverified=true;t.reference=leak?.url;}
    }
    for(const [axis,options] of Object.entries(groups)){
      const group=options.find(g=>g.id===r[axis]);
      if(!group)continue;
      if(axis==='attention')attentionKeywords(m,p,r,add);
      else if(axis==='residual')residualKeywords(r,group,add);
      else add(axis,group.id,group.label,group.description);
    }
    positionKeywords(m,p,add);
    const noAux=assumeNoAuxiliary.has(m.id);
    if(shortConv.has(m.id)){
      const tag=add('method','shortconv','ShortConv','A short causal convolution mixes nearby tokens channel by channel, giving local context a direct path through the layer.','mixers');
      if(r.attention==='state_space'){
        tag.detail='Mamba-2 is the primary mixer. Its internal width-4 convolution mixes the current token with the previous three before the state update.';
        tag.reference='https://arxiv.org/html/2512.17351v1#S6.SS2';
      }else if(m.id==='marin535b'){
        tag.detail='Marin applies ShortConv to keys and both sublayer outputs. Mixing the preceding token into a key lets a single attention layer learn to recall what followed that token.';
        tag.reference='https://openathena.ai/blog/marin-535b-architecture/';
      }
    }else if(noAux||(r.attention!=='unknown'&&!m.stack?.attentionAssumption)){
      add('mixers','none','None','No auxiliary local token mixer is counted.');
    }
    if(ngramMemory[m.id]){
      const tag=add('memory','ngram','Engram / N-gram lookup','Local token sequences retrieve learned vectors from an auxiliary table.');
      tag.detail=ngramMemory[m.id];
      tag.reference=m.sources?.[0]?.url;
    }else if(noAux||(m.stack&&!m.stack.attentionAssumption)){
      add('memory','none','None','No auxiliary lookup for local token sequences is counted.');
    }
    if(mlp){
      const gated=mlp.includes('GLU');
      const tag=gated?add('mlp','gated','GLU','At least one FFN or expert uses a Gated Linear Unit (GLU) or a variant such as SwiGLU.'):
        add('mlp','classic','Standard FFN','Two projections with an activation in between and no separate gate.');
      if(mlp.startsWith('Standard FFN ·'))tag.modelLabel=mlp;
      tag.detail=mlp==='GLU'?(p?.activation?.includes('GLU')?p.activation:'GLU'):mlp;
    }
    if(looped.has(m.id))add('execution','looped','Looped','The same group of layers runs multiple times with shared weights within one forward pass.');
    else if(singlePass.has(m.id))add('execution','single','Single pass','Each layer runs once per forward pass. Repeated layer patterns use distinct weights.');
    mixerLayout(m,p,add);
    for(const t of trainingTags)if(t.ids.has(m.id)){
      const tag=add(t.axis,t.key,t.label,t.description||'Used for the main matrices in pre-training.');
      if(m.id==='beam'){
        tag.detail='Beam uses AdamC. The per-step weight decay follows the squared learning-rate schedule.';
        tag.reference='https://reflection.ai/documents/beam-model-tech-report.pdf#page=8';
      }
      if(m.id==='nemotronh'){
        tag.detail='NVIDIA reports Adam betas of 0.9 and 0.95 and weight decay of 0.1. The report does not specify whether decay was decoupled.';
        tag.reference='https://arxiv.org/pdf/2504.03624#page=11';
      }
      if(t.key==='muonw'&&['trinitylarge','pangu2pro'].includes(m.id)){
        tag.inferred=true;
        tag.detail='Muon is documented. Weight decay on the Muon matrices is inferred.';
      }
    }
    parameterization(m,add);
    // Missing information is selectable in its own row. Keep these fallback
    // tags separate from the reviewed classifications used by Appendix A.
    const assigned=new Set(tags.map(t=>t.section));
    for(const section of Object.keys(keywordRows)){
      if(assigned.has(section))continue;
      const tag=add(section,'unknown','Unknown',unknownLabels[section]+'.');
      if(section==='optimizer'){
        const optim=m.trainingNotes?.find(n=>n.category&&n.text==='optim');
        tag.detail=m.id==='kimik31'?'K3.1 Pro builds on K3. The release does not identify a separate optimizer for the conversion to gated DSA.':
          optim?.children?.length?'The optimization notes do not establish the main pre-training optimizer.':
          'This entry has no pre-training optimization notes.';
      }else if(section==='heads'&&m.id==='qwen4max'){
        tag.detail='QSA selects context by micro-block. The announcement does not specify how its heads share keys and values.';
      }else if(m.id==='beam2'){
        tag.detail={
          heads:'Reflection describes the attention pattern but does not identify the head or KV projection type.',
          position:'Reflection does not specify the positional encoding.',
          layout:'The attention and MoE execution order is unconfirmed.'
        }[section]||r[section+'Note'];
      }
    }
    return tags;
  }
  function collect(data,inputs={}){
    const labs=new Map(data.labs.map(l=>[l.id,l.label]));
    // Use the same population as the regional effective counts. Missing fields
    // on a covered model can be Unknown. Timeline-only entries never get tags.
    const included=[],excluded=[];
    for(const m of data.models){
      if(hasCoverage(m,data.profiles))included.push(m);
      else excluded.push(m);
    }
    const records=included.map(m=>{
      const profile=data.profiles[m.profile],record=classify(m,profile),mlp=mlpType(m,profile);
      const tags=keywords(m,profile,record,mlp);
      const pair=tags.find(t=>t.section==='attention')?.pair;
      if(pair)record.attentionNote=pair;
      return {id:m.id,label:m.label,date:m.date,dateLabel:m.dateLabel||m.date,
        lab:m.labLabel||(m.jointLabs||[m.lab]).map(id=>labs.get(id)||id).join(' / '),
        ...record,mlpType:mlp,nopeOnly:positionPattern(m,profile)==='none',keywords:tags};
    }).sort(chronological);
    const firstYear=Number(records[0]?.date.slice(0,4)),lastYear=Number(records.at(-1)?.date.slice(0,4));
    const years=records.length?Array.from({length:lastYear-firstYear+1},(_,i)=>String(firstYear+i)):[];
    const summarize=key=>{
      const known=records.filter(m=>m[key]!=='unknown');
      const classifiedGroups=groups[key].map(g=>{
        const models=known.filter(m=>m[key]===g.id);
        return {...g,models,count:models.length,percent:known.length?models.length/known.length*100:0};
      });
      const unknown=records.filter(m=>m[key]==='unknown');
      return {known:known.length,unknown,groups:classifiedGroups,yearly:years.map(year=>({
        year,total:known.filter(m=>m.date.startsWith(year+'-')).length,
        unclassified:unknown.filter(m=>m.date.startsWith(year+'-')).length,
        groups:classifiedGroups.map(({id,label,color,models})=>({id,label,color,count:models.filter(m=>m.date.startsWith(year+'-')).length}))
      }))};
    };
    return {records,excluded,...Object.fromEntries(Object.keys(groups).map(key=>[key,summarize(key)]))};
  }
  function modelList(models,key){
    if(!models.length)return '<p class="stats-empty">No models in this category.</p>';
    let year='';
    return '<ul class="stats-model-list">'+models.map(m=>{
      const next=m.date.slice(0,4),heading=next!==year?`<li class="stats-year">${esc(next)}</li>`:'';year=next;
      return heading+`<li><a href="#/models/${esc(m.id)}/" data-stat-model="${esc(m.id)}" data-atlas-jump="selected"><strong>${esc(m.label)}</strong><span><time datetime="${esc(m.date)}">${esc(m.dateLabel)}</time> · ${esc(m.lab)}</span>${m[key]==='unknown'||(key==='attention'&&['content_sparse','linear','linear_sparse','state_space'].includes(m.attention))||(key==='ffn'&&m.ffnNote==='Dense + MoE')||(['normalization','residual'].includes(key)&&m[key+'Note'])?`<small>${esc(m[key+'Note'])}</small>`:''}</a></li>`;
    }).join('')+'</ul>';
  }
  const scaleMode=mode=>mode==='percent'?'percent':'count';
  const shareLabel=value=>value.toFixed(1).replace(/\.0$/,'')+'%';
  const chartMaximum=stats=>Math.max(4,Math.ceil(Math.max(0,...Object.keys(groups).flatMap(key=>stats[key].yearly.map(row=>row.total)))/4)*4);
  const scaleStatus=mode=>mode==='percent'?'Share (%) · each year totals 100% of classified models; unclassified models are excluded.':'Model count · all charts use the same count scale.';
  function countChart(summary,maximum,mode='count'){
    const percent=scaleMode(mode)==='percent',axisMaximum=percent?100:maximum;
    const ticks=Array.from({length:5},(_,i)=>`<span style="left:${i*25}%">${axisMaximum*i/4}${percent?'%':''}</span>`).join('');
    const legend=summary.groups.map(g=>`<li><i style="background:${g.color}" aria-hidden="true"></i>${esc(g.label)}</li>`).join('');
    const rows=summary.yearly.map(row=>{
      const share=g=>row.total?100*g.count/row.total:0;
      const label=`${row.year}: ${row.total} classified models. ${row.groups.map(g=>`${g.label}: ${g.count}${percent&&row.total?' ('+shareLabel(share(g))+')':''}`).join('; ')}. ${row.unclassified} unclassified, excluded from the bar.${percent?' Percentage denominator: '+row.total+' classified models.'+(row.total?'':' No percentage available.'):''}`;
      const segments=row.groups.filter(g=>g.count>0).map(g=>{
        const percentage=share(g),width=percent?percentage:100*g.count/maximum;
        return `<span class="stats-segment" data-category="${g.id}" data-count="${g.count}" style="width:${width}%;background:${g.color}" title="${esc(`${row.year} · ${g.label}: ${g.count} / ${row.total} classified models (${shareLabel(percentage)})`)}"><b${percent&&percentage<20?' class="stats-small-share"':''}>${percent?shareLabel(percentage):g.count}</b></span>`;
      }).join('');
      return `<div class="stats-chart-row" data-year="${row.year}" role="img" aria-label="${esc(label)}"><span class="stats-chart-year" aria-hidden="true">${row.year}</span><div class="stats-year-track" aria-hidden="true">${segments||'<span class="stats-no-data">No classified models</span>'}</div><strong class="stats-year-total" aria-hidden="true">${row.total}</strong><span class="stats-year-unknown" aria-hidden="true">${row.unclassified}</span></div>`;
    }).join('');
    return `<div class="stats-chart" data-scale="${scaleMode(mode)}"><ul class="stats-chart-legend" aria-label="Chart categories">${legend}</ul><div class="stats-chart-head stats-chart-columns" aria-hidden="true"><span>Year</span><span>${percent?'Share of this year’s classified models':'Announced in this year'}</span><span title="Classified model count; the percentage denominator">Total</span><span>Unclassified</span></div>${rows}<div class="stats-chart-columns stats-chart-axis" aria-hidden="true"><div class="stats-count-axis">${ticks}<span class="stats-axis-title">${percent?'Share (%)':'Model count'}</span></div></div><p class="stats-chart-caption">${percent?'Each nonempty year totals 100%. Denominator = classified models in that year; unclassified entries are excluded. Years with no classified models have no percentage bar.':'Segments stack within each year; counts do not accumulate across years. Unclassified entries are shown separately.'}</p></div>`;
  }
  function streamBreakdown(summary){
    const streams=summary.groups.find(g=>g.id==='multistream');
    if(!streams?.count)return '';
    const counts=Object.entries(streamVariants).map(([key,[label]])=>
      label+' × '+streams.models.filter(m=>m.streamVariant===key).length);
    const unit=streams.models.filter(m=>m.unitL2);
    const names=unit.map(m=>`<a href="#/models/${esc(m.id)}/" data-stat-model="${esc(m.id)}" data-atlas-jump="selected">${esc(m.label)}</a>`).join(', ');
    return `<p class="stats-variants"><strong>Multi-stream · ${streams.count}</strong> ${counts.join(' · ')}${names?`<br><strong>nGPT-style unit L2</strong> ${names} · counted once under mHC. The L2 constraint applies to each stream’s activations.`:''}</p>`;
  }
  const normScope='<p class="stats-norm-scope"><strong>Why include postnorm under sublayer read/write norm?</strong> We follow the usual convention of comparing where normalization happens. Prenorm normalizes the sublayer input, sandwichnorm also normalizes the branch output, and postnorm normalizes the merged residual stream after addition.</p>';
  function panel(key,title,subtitle,summary,maximum,mode){
    const kicker={attention:'01 / TOKEN MIXING',ffn:'02 / FFN',normalization:'03 / NORMALIZATION',residual:'04 / RESIDUAL STREAM DYNAMICS'}[key];
    return `<article class="stats-panel" style="--stats-columns:${key==='residual'?3:Math.min(4,summary.groups.length)}" aria-labelledby="stats-${key}-title">
      <header><p class="stats-kicker">${kicker}</p><h3 id="stats-${key}-title">${title}</h3><p>${subtitle}</p>${key==='normalization'?normScope:''}</header>
      <p class="stats-denominator"><strong>${summary.known} classified models</strong> · ${summary.unknown.length} unclassified, excluded from percentages</p>
      <div data-stats-chart="${key}">${countChart(summary,maximum,mode)}</div>
      ${key==='residual'?streamBreakdown(summary):''}
      <div class="stats-groups">${summary.groups.map(g=>`<details class="stats-group" style="--stats-color:${g.color}"><summary><span>${esc(g.label)}</span><strong>${g.count}&nbsp;<small>(${g.percent.toFixed(1)}%)</small></strong></summary><p>${g.description}</p><div class="stats-list-scroll" tabindex="0" role="region" aria-label="${esc(g.label)} models, oldest first">${modelList(g.models,key)}</div></details>`).join('')}</div>
      <details class="stats-unknown"><summary>Unclassified · ${summary.unknown.length} models</summary><p>Undisclosed, unresolved, assumed or unreviewed settings are not assigned to a category.${key==='normalization'?' Partial placement evidence and residual rules outside these three categories are also kept here.':''}</p><div class="stats-list-scroll" tabindex="0" role="region" aria-label="Unclassified ${key} models, oldest first">${modelList(summary.unknown,key)}</div></details>
    </article>`;
  }
  function render(stats,mode='count'){
    // All panels use the same year range and horizontal model-count scale.
    mode=scaleMode(mode);const maximum=chartMaximum(stats);
    return `<header class="stats-header"><p class="eyebrow">PATTERNS ACROSS MODELS</p><h2 id="statistics-heading">Appendix A. Architecture statistics</h2><p>Annual trends across the ${stats.records.length} models in the effective count. Horizontal stacked bars show model counts or within-year shares. Each model counts once per chart. Category lists run from oldest to newest.</p></header><div class="stats-scale-toolbar"><div class="stats-scale-toggle" role="group" aria-label="Chart scale for all statistics"><button type="button" data-stats-scale="count" aria-pressed="${mode==='count'}">Model count</button><button type="button" data-stats-scale="percent" aria-pressed="${mode==='percent'}">Share (%)</button></div><p data-stats-scale-status role="status" aria-live="polite">${scaleStatus(mode)}</p></div><div class="stats-panels">
      ${panel('attention','Attention patterns and hybrid stacks','Softmax attention can be global, local or content-based. Hybrid stacks pair it with linear attention (e.g. KDA) or a state-space model (e.g. Mamba-2).',stats.attention,maximum,mode)}
      ${panel('ffn','Dense vs MoE','A model counts as MoE if even one FFN layer uses experts.',stats.ffn,maximum,mode)}
      ${panel('normalization','prenorm / postnorm / sandwichnorm','Where does normalization happen around a sublayer? Both LayerNorm and rmsnorm count.',stats.normalization,maximum,mode)}
      ${panel('residual','How the residual stream updates','Each model counts once. Scaled addition includes DSSN’s depth-scaled initial gain. A gate inside attention or at a pass boundary does not gate every residual update.',stats.residual,maximum,mode)}
    </div><details class="stats-scope"><summary>Counting rules &amp; scope</summary><ul><li>The filters and charts use the same ${stats.records.length} models as Model history’s effective count. The other ${stats.excluded.length} entries are timeline-only releases or milestones.</li><li>Each row counts every model exactly once, including Unknown when the evidence is insufficient. The charts exclude unclassified entries from percentages. Select a keyword under the model to see its specific implementation. The filters separate sublayer norm placement, stream count, residual stream control and layer execution. A loop reuses the same layers within a forward pass. A depth read alone does not imply a loop. Hyper-Connections covers HC, mHC and iHC. Gated addition includes Qwen4-Max’s GR. Panel 04 counts each multi-stream model once. Mixer layout compares how attention and the FFN read the residual stream. The GLU category includes models that use a Gated Linear Unit or one of its variants in at least one FFN or expert. GPT-4, Llama 4 and Reflection Beam 2 count as None for both auxiliary features because the available sources do not document them. Use the MLP sparsity row to filter by Dense or MoE. Token mixer describes the whole stack. Attention type describes the softmax layers, including those in hybrid stacks. Attention sparsity describes which positions those layers can read.</li><li>Absolute includes fixed sinusoidal and learned positions. Partial RoPE rotates a subset of Q/K channels in a head. RoPE + NoPE takes precedence over Partial RoPE when a stack includes unencoded layers. No explicit encoding covers models that use NoPE throughout. A linear mixer can coexist with rotary softmax attention.</li><li>AdamW and AdamC have separate keywords. Unknown marks an unclassified optimizer. Hybrid Muon runs count once under their Muon variant. Muon(W) includes MuonClip and denotes weight decay. MuonH uses Hyperball projection. An inferred Muon(W) tag means the decay setting is uncertain.</li><li>Locality-based covers local-only stacks. Interleaved local + dense covers SWA with global layers. Local + content-based covers indexers combined with local reads, even when the stack also has dense layers. Panel 01 counts each model once. GPT-4’s unverified MQA and MoE tags are searchable and excluded from these counts. Dense prefixes and alternating dense/MoE layers still count as MoE.</li><li>Text backbones only; vision encoders and draft/MTP heads are excluded. The historical encoder–decoder entries are included, using their text self-attention patterns.</li><li>Global MLA counts as GA; MLA with sparse selection does not. Mistral Large 4 uses its final MLA + DSA architecture, not its initial SWA experiments. Reflection confirms interleaved local and global attention for Beam 2. The 5:1 ratio in the diagram is illustrative.</li><li>Content-based sparse attention includes DSA, MSA/MSA2, CSA/CSA2 and QSA. DeepSeek-V4 qualifies through CSA’s indexer; HCA compression alone is not content-based selection. Global or local layers may coexist with these sparse layers.</li><li>Linear + Softmax Attn groups KDA, Gated DeltaNet and Lightning Attention paired with softmax attention. Panel 01 splits these hybrids by dense or content-based sparse softmax. SSM + Softmax Attn groups state-space and softmax layers. Each model counts once. The Auxiliary local token mixer row counts ShortConv wherever it appears, including inside KDA and Mamba-2.</li><li>Panel 03 tracks normalization around sublayer reads and writes. It excludes Q/K, embedding, final and expert-internal norms. Postnorm acts on the sum. DeepNorm counts as postnorm in 03 and depth-scaled addition in 04.</li><li>Panel 04 includes DSSN under scaled addition. Its learned output gain starts at c/√L. Beam applies explicit depth scaling at every update. Muse Spark learns residual gates, while Glimmer adds the normalized branch output directly.</li><li>For models with several mechanisms, count the stream structure first. Multi-stream groups mHC, iHC and GR by their parallel streams. mHC constrains the learned skip matrix. iHC fixes it to the identity. Qwen4-Max does not specify the GR skip matrix. Inkling 2 Mini uses attention residuals with cross-loop messages. Beam 2 uses mHC with unit-L2 updates. GLM-5.4 uses additive sublayers and a separate gate at each pass boundary.</li><li>The original Transformer counts as postnorm, before the later Tensor2Tensor default change. GShard, MAI-Base-2 and Beam 2 remain unclassified for norm placement. MiniMax-M4’s MSA2 diagram shows prenorm on both branches.</li><li>Classifications follow the model details, figure/code reviews and layer inventories recorded here. Qwen 4 Max’s official figure leaves exact norm placement unresolved.</li><li>Chinchilla counts as a distinct pre-trained model. Auxiliary memory groups Engram and N-gram Embedding by their local token lookups. Attention caches and expert routing tables are separate.</li></ul></details>`;
  }
  // Pick from the same 15 rows used for filtering. Prefer distinctive paths,
  // then fill the space with the model's attention, FFN and training choices.
  function featuredSections(tags){
    const order=['execution-looped','merge-attnres','merge-hc','merge-gated','merge-scaled',
      'attention-linear','attention-ssm','memory-ngram','heads','sparsity','ffn-moe','layout-parallel',
      'method-shortconv','normalization-sandwich','normalization-post','optimizer-muonh','optimizer-muonw',
      'optimizer-adamc','parameterization-mup','parameterization-metap','position','mlp','normalization',
      'ffn','optimizer','attention'];
    const sections=new Set();
    for(const key of order){
      const tag=tags.find(t=>(t.key===key||t.section===key)&&!t.key.endsWith('-unknown')&&t.key!=='sparsity-dense');
      if(tag)sections.add(tag.section);
      if(sections.size===5)break;
    }
    return sections;
  }
  function tagRows(idPrefix,tags,button,featured){
    function row(section,label){
      const body=tags.filter(t=>t.section===section).map(button).join('');
      if(!body)return '';
      return `<div class="keyword-row" data-keyword-group="${section}" id="${idPrefix}-${section}" role="group" aria-label="${label}"${featured?.has(section)?' data-featured':''}><strong>${label}</strong><div class="keyword-list">${body}</div></div>`;
    }
    const panels=keywordPanels.map(([title,sections])=>{
      const rows=Object.entries(sections).map(([section,label])=>row(section,label)).join('');
      return rows?`<div class="keyword-panel" role="group" aria-label="${title}"><div class="keyword-panel-title">${title}</div>${rows}</div>`:'';
    }).join('');
    return `<div class="keyword-panels" id="${idPrefix}-panels">${panels}${row('execution',keywordRows.execution)}</div>`;
  }
  function keywordIndex(records){
    const index=new Map();
    for(const record of records)for(const tag of record.keywords){
      if(!index.has(tag.key)){
        const {key,label,description,section}=tag;
        index.set(key,{key,label,description,section,ids:new Set()});
      }
      index.get(tag.key).ids.add(record.id);
    }
    return index;
  }
  // Alternatives within a row, intersection across rows. Use the same
  // grouping to describe the query in both plots and the model panel.
  function keywordGroups(index,keys){
    const grouped=new Map();
    for(const key of keys){
      const t=index.get(key);
      if(!t)return [[]];
      if(!grouped.has(t.section))grouped.set(t.section,[]);
      grouped.get(t.section).push(t);
    }
    return [...grouped.values()];
  }
  function matchingRecords(records,index,keys){
    return matchRows(records,keywordGroups(index,keys));
  }
  function matchRows(records,rows){
    return records.filter(r=>rows.every(row=>row.some(t=>t.ids.has(r.id))));
  }
  function keywordFilter(records,highlight){
    const index=keywordIndex(records),chosen=new Set(),listeners=[];
    function apply(source){
      const rows=keywordGroups(index,chosen);
      const labels=rows.map(row=>{
        const text=row.map(t=>{
          if(t.key.endsWith('-unknown'))return unknownLabels[t.section];
          if(t.key==='mixers-none'||t.key==='memory-none')return keywordRows[t.section]+' (None)';
          return t.label;
        }).join(' OR ');
        return row.length>1?'('+text+')':text;
      });
      const matches=chosen.size?matchRows(records,rows):[];
      const uncertain=new Map();
      for(const model of matches){
        const active=model.keywords.filter(t=>chosen.has(t.key));
        if(active.some(t=>t.unverified))uncertain.set(model.id,'unverified');
        else if(active.some(t=>t.inferred))uncertain.set(model.id,'inferred');
      }
      const summary=labels.join(' AND ');
      for(const fn of listeners)fn({source,summary,matches,uncertain});
      highlight?.(chosen.size?new Set(matches.map(r=>r.id)):null,labels,reset);
    }
    function replace(keys){
      chosen.clear();
      for(const key of keys)if(index.has(key))chosen.add(key);
      apply();
    }
    function reset(){replace([]);}
    function choose(key,only,source){
      if(!index.has(key))return;
      if(only){
        if(chosen.size===1&&chosen.has(key))return;
        chosen.clear();
        chosen.add(key);
      }else if(chosen.has(key))chosen.delete(key);
      else chosen.add(key);
      apply(source);
    }
    return {index,chosen,choose,replace,reset,subscribe(fn){listeners.push(fn);}};
  }
  const keywordHint='Double-click or double-tap to keep only this keyword.';
  function bindKeywordClicks(host,selector,choose,fallback){
    let lastTap;
    function press(event){
      const button=event.target.closest(selector);
      const key=button?.dataset.keyword||button?.dataset.filterKey;
      if(!key){
        if(event.type!=='dblclick')fallback(event);
        return;
      }
      // Some touch browsers emit two single clicks and no dblclick.
      const tap=event.detail===1&&event.timeStamp>0;
      const twice=tap&&lastTap?.button===button&&event.timeStamp-lastTap.time<330;
      lastTap=tap&&!twice?{button,time:event.timeStamp}:null;
      const only=event.type==='dblclick'||event.detail===2||twice;
      const view=button.ownerDocument?.defaultView;
      const before=view&&button.getBoundingClientRect().top;
      choose(key,only);
      // Results above the button can change height after the first click.
      // Keep the same target under the pointer for the second click.
      if(view){
        const delta=button.getBoundingClientRect().top-before;
        if(Math.abs(delta)<1)return;
        if(view.parent!==view)view.parent.postMessage({type:'model-evolution-keyword-shift',delta},'*');
        else view.scrollBy({top:delta,behavior:'instant'});
      }
    }
    host.addEventListener('click',press);
    host.addEventListener('dblclick',press);
  }
  function matchLink(m,uncertain,selected){
    return `<a href="#/models/${esc(m.id)}/" data-stat-model="${esc(m.id)}" data-atlas-jump="selected"${selected?' aria-current="true"':''}><time datetime="${esc(m.date)}">${esc(m.date.slice(0,4))}</time> ${esc(m.label)}${uncertain.has(m.id)?' ('+uncertain.get(m.id)+')':''}</a>`;
  }
  // A link to a particular row should reveal it even if the reader folded
  // the group earlier. Leave unrelated links and the model route untouched.
  function watchKeywordLinks(host,prefix,reveal){
    const view=host.ownerDocument?.defaultView;
    const linked=()=>Object.keys(keywordRows).some(section=>view?.location?.hash==='#'+prefix+'-'+section);
    view?.addEventListener?.('hashchange',()=>{
      if(!linked())return;
      reveal();
      host.querySelector(view.location.hash)?.scrollIntoView({block:'nearest'});
    });
    return linked();
  }
  function mountFilters(host,filter,modelCount){
    const {index,chosen}=filter;
    const view=host.ownerDocument?.defaultView;
    // Remember each layout independently, including when a phone rotates.
    const mobile=view?.matchMedia?.('(max-width: 760px), (max-width: 950px) and (pointer: coarse)');
    const layout=()=>mobile?.matches?'mobile':'desktop';
    // Keep common comparisons together at the start of each scrollable row.
    const first=['normalization-pre','normalization-post','normalization-sandwich',
      'residual-single','residual-multistream','merge-additive','merge-scaled','merge-gated','merge-attnres',
      'merge-hc',
      'execution-single','execution-looped','position-absolute','position-relative',
      'position-rope','position-partial','position-mixed','position-none','mlp-classic','mlp-gated','method-shortconv','mixers-none','memory-ngram','memory-none',
      'attention-softmax','attention-linear','attention-ssm','heads-MHA','heads-GQA','heads-MQA','heads-MLA',
      'sparsity-dense','sparsity-local','sparsity-content','sparsity-local-dense','sparsity-interleaved-local-content','sparsity-local-content','sparsity-dense-content',
      'layout-sequential','layout-parallel','ffn-dense','ffn-moe',
      'optimizer-adam','optimizer-adamw','optimizer-adamc','optimizer-adafactor','optimizer-muonw','optimizer-muonh','optimizer-unknown',
      'parameterization-sp','parameterization-mup','parameterization-metap','parameterization-unknown'];
    const priority=t=>t.key.endsWith('-unknown')?first.length+1:first.includes(t.key)?first.indexOf(t.key):first.length;
    const tags=[...index.values()].sort((a,b)=>priority(a)-priority(b)||b.ids.size-a.ids.size||a.label.localeCompare(b.label));
    const linkedRow=watchKeywordLinks(host,'keyword',()=>{
      foldedByLayout[layout()]=false;
      syncFold();
    });
    const foldedByLayout={mobile:!linkedRow,desktop:!linkedRow};
    const folded=foldedByLayout[layout()];
    host.hidden=false;
    host.innerHTML=`<div class="keyword-toolbar">
      <button type="button" class="keyword-toggle" aria-expanded="${!folded}" aria-controls="history-keyword-options">Sort by keyword</button>
      <span class="keyword-model" aria-live="polite"></span>
      <button type="button" class="keyword-use-model" title="Replace the filters with the selected model’s keywords" disabled>Use model keywords</button>
      <button type="button" class="keyword-clear" disabled>Clear</button>
      <button type="button" data-atlas-jump="history">↑ History</button>
    </div>
    <div class="keyword-status" role="status" aria-live="polite"${folded?' hidden':''}>${modelCount} models · Outlines show the selected model. Filled keywords filter both charts. OR within a row, AND across rows. Double-click or double-tap to keep one keyword.</div>
    <div id="history-keyword-options"${folded?' hidden':''}>${tagRows('keyword',tags,t=>
      `<button type="button" data-filter-key="${esc(t.key)}" aria-pressed="false" title="${esc(t.description)} ${keywordHint}">${esc(t.label)} <small>${t.ids.size}</small></button>`)}
      ${normScope}
      <p class="stats-norm-scope"><strong>“+ Softmax Attn”</strong> reflects how DeltaNet variants (Kimi K3’s KDA) and SSMs (Nemotron’s Mamba-2) typically pair with global softmax attention, though some hybrids use sparse attention.</p></div>`;
    const options=host.querySelector('#history-keyword-options');
    const toggle=host.querySelector('.keyword-toggle'),clear=host.querySelector('.keyword-clear');
    const modelLabel=host.querySelector('.keyword-model'),useModel=host.querySelector('.keyword-use-model');
    let modelKeys=new Set();
    // On narrow screens reveal the outlined chip inside its own scrollable row.
    // Scrolling the document here would move readers away from the model.
    function revealModelKeys(){
      if(options.hidden)return;
      for(const chip of options.querySelectorAll('[data-model-keyword="true"]')){
        const row=chip.parentElement;
        if(!row||row.scrollWidth<=row.clientWidth)continue;
        const left=chip.offsetLeft-3,right=chip.offsetLeft+chip.offsetWidth+3;
        if(left<row.scrollLeft)row.scrollLeft=left;
        else if(right>row.scrollLeft+row.clientWidth)row.scrollLeft=right-row.clientWidth;
      }
    }
    const status=host.querySelector('.keyword-status'),prompt=status.textContent;
    filter.subscribe(({summary,matches,uncertain})=>{
      for(const b of options.querySelectorAll('[data-filter-key]')){
        b.setAttribute('aria-pressed',String(chosen.has(b.dataset.filterKey)));
      }
      clear.disabled=!chosen.size;
      status.hidden=options.hidden&&!chosen.size;
      const total=matches.length===1?'1 match':matches.length?matches.length+' matches':'No matches. Remove a keyword or clear the filter.';
      const caveats=['unverified','inferred'].map(kind=>{
        const count=[...uncertain.values()].filter(s=>s===kind).length;
        return count?count+' '+kind:'';
      }).filter(Boolean);
      status.textContent=chosen.size?summary+' · '+total+(caveats.length?' ('+caveats.join(', ')+')':''):prompt;
      if(!chosen.size)revealModelKeys();
    });
    function syncFold(){
      options.hidden=foldedByLayout[layout()];
      toggle.setAttribute('aria-expanded',String(!options.hidden));
      status.hidden=options.hidden&&!chosen.size;
      if(!chosen.size)revealModelKeys();
    }
    mobile?.addEventListener?.('change',syncFold);
    bindKeywordClicks(host,'[data-filter-key]',filter.choose,event=>{
      const button=event.target.closest('button');
      if(button===toggle){
        foldedByLayout[layout()]=!options.hidden;
        syncFold();
      }else if(button===clear)filter.reset();
      else if(button===useModel&&modelKeys.size){
        filter.replace(modelKeys);
        revealModelKeys();
      }
    });
    // Preview the current model without changing a comparison the reader started.
    return model=>{
      modelKeys=new Set(model?.keywords.map(t=>t.key));
      modelLabel.textContent=model?.label||'No keywords for this entry';
      useModel.disabled=!modelKeys.size;
      for(const b of options.querySelectorAll('[data-filter-key]')){
        const present=modelKeys.has(b.dataset.filterKey);
        b.setAttribute('data-model-keyword',String(present));
        b.setAttribute('aria-description',present?'Keyword for '+model.label:'');
      }
      if(!chosen.size)revealModelKeys();
    };
  }
  function mountKeywords(host,filter,followLink){
    let current,expanded;
    let showAll=watchKeywordLinks(host,'model-keyword',()=>{
      showAll=true;
      host.querySelector('.model-keyword-toggle')?.setAttribute('aria-expanded','true');
    });
    bindKeywordClicks(host,'[data-keyword]',(key,only)=>{
      if(current?.keywords.some(t=>t.key===key))filter.choose(key,only,key);
    },event=>{
      const toggle=event.target.closest('.model-keyword-toggle');
      if(!toggle)return followLink(event);
      showAll=!showAll;
      toggle.setAttribute('aria-expanded',String(showAll));
    });
    filter.subscribe(({source,summary,matches,uncertain})=>{
      if(!current?.keywords.length)return;
      expanded=source||expanded;
      if(!filter.chosen.has(expanded))expanded=null;
      for(const b of host.querySelectorAll('[data-keyword]')){
        b.setAttribute('aria-pressed',String(filter.chosen.has(b.dataset.keyword)));
        b.setAttribute('aria-expanded',String(b.dataset.keyword===expanded));
      }
      const panel=host.querySelector('#keyword-peers');
      if(!panel)return;
      const tag=current.keywords.find(t=>t.key===expanded);
      panel.hidden=!tag;
      if(!tag){panel.innerHTML='';return;}
      const detail=tag.unverified?'Unverified leak. OpenAI has not confirmed this architecture.':tag.detail??current[tag.axis+'Note'];
      const url=tag.reference||(['optimizer','parameterization','layout','position'].includes(tag.section)?null:current.reference);
      const sourceLink=url?.startsWith('https://')?` <a href="${esc(url)}" target="_blank" rel="noopener noreferrer">${tag.unverified?'Leak discussion':tag.variant==='KDA'?'Kimi Linear §3':'Source for '+esc(current.label)} ↗</a>`:'';
      panel.innerHTML=`<p><strong>${esc(summary)} · ${matches.length} ${matches.length===1?'model':'models'}</strong> ${esc(tag.description)}${detail?' '+esc(detail):''}${sourceLink}</p>
        <div class="keyword-results" tabindex="0" role="region" aria-label="Matching models by announcement date">${matches.map(m=>matchLink(m,uncertain,m===current)).join('')}</div>`;
    });
    return model=>{
      current=model;
      expanded=null;
      host.hidden=!current;
      if(!current){host.innerHTML='';return;}
      const rows=tagRows('model-keyword',current.keywords,t=>
        `<button type="button" data-keyword="${esc(t.key)}" data-axis="${esc(t.axis)}" aria-pressed="${filter.chosen.has(t.key)}" aria-controls="keyword-peers" aria-expanded="false" title="${esc(t.detail||t.description)} ${keywordHint}">${esc(t.modelLabel||t.label)}${t.unverified?' (unverified)':t.inferred?' (inferred)':''}</button>`,
        featuredSections(current.keywords));
      host.innerHTML=`<div class="model-keyword-picker">
        <button type="button" class="model-keyword-toggle" aria-expanded="${showAll}" aria-controls="model-keyword-panels">All keywords</button>
        ${rows}</div><div id="keyword-peers" hidden></div>`;
    };
  }
  function mount(section,data,inputs,onSelect,keywordHost,filterHost,highlight){
    const stats=collect(data,inputs),maximum=chartMaximum(stats);let mode='count';
    section.innerHTML=render(stats,mode);
    const byId=new Map(stats.records.map(r=>[r.id,r]));
    function followLink(event){
      const link=event.target.closest('[data-stat-model]');
      if(!link||!byId.has(link.dataset.statModel)||event.metaKey||event.ctrlKey||event.shiftKey||event.altKey)return;
      event.preventDefault();onSelect?.(link.dataset.statModel);
    }
    const filter=keywordFilter(stats.records,highlight);
    const updateKeywords=keywordHost&&mountKeywords(keywordHost,filter,followLink);
    const preview=filterHost&&mountFilters(filterHost,filter,stats.records.length);
    section.addEventListener('click',event=>{
      const toggle=event.target.closest('[data-stats-scale]');
      if(toggle&&['count','percent'].includes(toggle.dataset.statsScale)){
        event.preventDefault();
        if(mode===toggle.dataset.statsScale)return;
        mode=toggle.dataset.statsScale;
        // Keep model lists, open details, scroll positions and focus intact.
        for(const chart of section.querySelectorAll('[data-stats-chart]')){
          const summary=stats[chart.dataset.statsChart];
          if(summary)chart.innerHTML=countChart(summary,maximum,mode);
        }
        for(const button of section.querySelectorAll('[data-stats-scale]'))button.setAttribute('aria-pressed',String(button.dataset.statsScale===mode));
        const status=section.querySelector('[data-stats-scale-status]');if(status)status.textContent=scaleStatus(mode);
        return;
      }
      followLink(event);
    });
    return {stats,select(id){
      const model=byId.get(id);
      updateKeywords?.(model);
      preview?.(model);
      for(const link of section.querySelectorAll('[data-stat-model]')){
        if(link.dataset.statModel===id)link.setAttribute('aria-current','true');else link.removeAttribute('aria-current');
      }
    }};
  }
  return {classify,collect,modelList,countChart,render,mount,keywordIndex,matchingRecords};
});
