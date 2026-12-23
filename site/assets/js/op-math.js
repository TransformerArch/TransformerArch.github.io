// Appendix B. Each key corresponds to an existing canvas node.
// x = residual state, X = sublayer input. Project rows on the right.
(() => {
  'use strict';
  const m=String.raw;
  const unit=x=>m`${x}/\lVert ${x}\rVert_2`;
  // Keep the producer's symbol identical to the next operation's input.
  const filtered=s=>['after','both'].includes(s.auxLocal);
  const writeInput=(s,i)=>['attnres','split'].includes(s.residual)?(i?'y_M':'y_A'):'h';
  const mixerOutput=(s,i)=>s.residual==='dca'?(i?'m':'a'):
    s.residual==='ngpt'||s.norm==='sandwich'||filtered(s)?'y':writeInput(s,i);
  function ffn(id,s) {
    const shared=id.startsWith('shared-experts'), op=id.replace(/^(?:shared-experts|mixer1)-?/,'');
    const routed=s.channel==='moe'&&!shared, latent=routed&&s.latent==='on';
    const glu=s.ffn==='glu',gpt=s.activation==='gptoss',situ=s.activation==='situ';
    const ng=s.residual==='ngpt'&&glu&&s.activation==='silu';
    const X=latent?'z':s.residual==='ngpt'?'h':['postnorm','deepnorm'].includes(s.norm)?'x':'X', a=glu?'g':'u';
    const experts=shared?'Shared experts run for every token.':routed?'Each selected expert uses its own weights.':'';
    const task=shared?'Shared':routed?'Routed':'';
    const title=t=>task?task+' · '+t:t;
    switch(op){
      case '':if(ng) return ['Down projection',m`y=pW_{\rm down}`];
        // The empty frame around a whole FFN is a container, not an operation.
        return null;
      case 'gate':return [title('Gate projection'),m`g=${X}W_g${gpt?'+b_g':''}`,experts];
      case 'up':return [title('Up projection'),m`u=${X}W_u${gpt?'+b_u':''}`,experts];
      case 'gate-scale':return ['Learned gate scale',m`g'=s_v\odot g`];
      case 'up-scale':return ['Learned up scale',m`u'=s_u\odot u`];
      case 'fixed-scale':return ['Fixed gate scale',m`g''=\sqrt{C}\,g'`];
      case 'gate-cap':return [title('Soft cap on gate'),m`\bar g=4\tanh(g/4)`,'The sigmoid still reads the uncapped gate.'];
      case 'up-cap':return [title('Soft cap on up branch'),m`\bar u=25\tanh(u/25)`];
      case 'gate-clamp':return [title('Upper bound on gate'),m`\bar g=\min(g,7)`];
      case 'up-clamp':return [title('Clip up branch'),m`\bar u=\max(-7,\min(u,7))`];
      case 'up-bias':return [title('Shift up branch'),m`u'=\bar u+1`];
      case 'activation': {
        const inp=ng?"g''":a;
        const [name,expr]={
          relu:['ReLU',m`\max(0,${a})`],relu2:['ReLU²',m`\max(0,${a})^2`],
          gelu:['GELU',m`${a}\,\Phi(${a})`],silu:['SiLU',m`${inp}\odot\sigma(${inp})`],
          gptoss:['Scaled sigmoid gate',m`\bar g\odot\sigma(1.702\bar g)`],
          situ:['Sigmoid of raw gate',m`\sigma(g)`]
        }[s.activation]||['Activation',m`\phi(${a})`];
        return [title(name),m`a=${expr}`,s.activation==='gelu'?'Φ is the standard normal CDF.':s.activation==='relu2'?'Nonpositive inputs give exact zeros. Positive values are squared.':''];
      }
      case 'gate-product':return [title('SiTU gate'),m`v=\bar g\odot a`];
      case 'product':return [title('Channelwise product'),situ?m`p=v\odot\bar u`:m`p=a\odot ${gpt||ng?"u'":'u'}`];
      case 'down':return [title('Down projection'),m`${shared?'E_s('+X+')':routed?'E_i('+X+')':mixerOutput(s,1)}=${glu?'p':'a'}W_{\rm down}${gpt?'+b_d':''}`,latent?'The routed outputs still have width L.':experts];
    }
    return null;
  }

  function annotation(id,s,label='',sub=''){
    const r=s.residual,ng=r==='ngpt',gr=r==='gr',hc=r==='hc',multi=['mhc','ihc','gr'].includes(r);
    const depth=r==='attnres'||r==='split',split=r==='split',cross=s.execution==='cross-loop';
    const post=['deepnorm','postnorm'].includes(s.norm),mla=s.heads==='mla', sparse=s.sparsity==='content';
    const local=s.sparsity==='local', latent=s.latent==='on',i=/1(?:-|$)/.test(id)?1:0, branch=i?'M':'A';
    const x=ng?'h':post?'x':'X';
    const separate=split||cross&&s.token==='attention'&&!mla;
    const fbt=s.feedback==='fbt',e=s.embeddingNorm==='rms'?m`\widehat e`:'e';
    const numLayers=s.execution==='untied'?2:4;
    const act=(title,expr,detail='')=>[title,expr,detail];
    const mask=sparse?m`\mathcal J_i=\operatorname{TopK}_{j\le i}(I_{ij})`:local?m`\mathcal J_i=\{j:i-w<j\le i\}`:m`\mathcal J_i=\{j:j\le i\}`;
    const normalized=split||cross,readIndex=split&&!i?'_u':'';
    // Block AttnRes uses raw values. The Inkling-style reader uses z_j for both K and V.
    const depthRead=normalized
      ?m`h${readIndex}=\sum_j\mathrm{softmax}_j\!\left(\frac{w${readIndex}^\top z_j}{\sqrt C}\right)z_j`
      :m`r=\sum_j\mathrm{softmax}_j(w^\top k_j)v_j`;
    const suffix=i?'channel mixer':'token mixer';
    const t=Number.isFinite(s.edm2Balance)?Math.max(0,Math.min(1,s.edm2Balance)):.3;
    const den=Math.hypot(1-t,t);
    const gate=s.attentionGate, mamba=s.token==='mamba',kda=s.token==='kda';
    const routedOut=s.shared==='on'?'y_r':mixerOutput(s,1);
    const qk=p=>s.qkScale==='clip'?m`\widehat ${p}`:s.qkScale==='rms'||s.qkScale==='ngpt'?p+"'":p;
    if(/^(mixer1|shared-experts)(-|$)/.test(id))return ffn(id,s);
    let match=/^([qkv])-(projection|reshape|norm|l2|scale|rope|shortconv)$/.exec(id);
    if(match){
      const p=match[1].toUpperCase(),u=p==='V'&&s.value==='ripple'?"X'_V":separate?'X_'+p:x;
      const H=p==='Q'||!['mqa','gqa'].includes(s.heads)?'H':s.heads==='mqa'?'1':m`H_{KV}`;
      switch(match[2]){
        case 'projection':
          if(mla) return act(p+' up projection',p==='Q'?m`[Q^C,Q^R]=c_QW_Q^U`:m`${p==='K'?'K^C':'V'}=c_{KV}W_${p}^U`,'The cached latent supplies both content keys and values.');
          return act(p+' projection',m`${p}=${u}W_${p}`,p==='Q'?'Queries specify what to look for.':p==='K'?'Keys determine which queries match.':'Values supply the content to combine.');
        case 'reshape':return act('Split '+p+' heads',m`${p}\longrightarrow [B,${H},T,${mla?(p==='Q'?192:128):'d'}]`,H==='1'?'All query heads share this head.':H!=='H'?'Each group of query heads shares one KV head.':'Split channels, then move heads before positions.');
        case 'rope':return mla?act('Rotate shared key',m`\widetilde K_t^R=R_t K_t^R`):act('Rotate '+p,m`\tilde ${p}_t=R_t ${p}_t`,'Each position has its own rotation.');
        case 'norm':case 'l2':{
          const b=ng?m`\tilde ${p}`:p;
          if(s.qkScale==='clip'){
            const v=p==='Q'?"Q'":p;
            return act(p+' · L2 clip',m`\widehat ${p}=\frac{${v}}{\max(1,\lVert ${v}\rVert_2/c)}`,'Vectors below the cap c pass through unchanged.');
          }
          if(s.qkScale==='ngpt'||ng)return act(p+' · unit L2',m`\widehat ${p}=${unit(b)}`,'Normalize each head separately.');
          return act(p+' · normalize RMS',m`\widehat ${p}=\frac{${p}}{\sqrt{\operatorname{mean}(${p}^2)+\epsilon}}`,'Take the mean over the channels of one head.');
        }
        case 'scale':
          if(s.qkScale==='clip')return act('Scale before clipping',m`Q'=Q\odot g_Q`,'A channelwise gain can change direction as well as length.');
          return act(p+' · learned gain',m`${p}'=\widehat ${p}\odot ${s.qkScale==='ngpt'?m`s_{qk}`:'g_'+p}`,s.qkScale==='ngpt'?'A head pair shares the same feature scales.':'Gain follows normalization.');
        case 'shortconv':return s.conv==='dynamic'?act(p+' · dynamic ShortConv',m`${p}\gets\frac{1}{3}(${p}+S(${p})+D(${p}))`,'The divisor is √9 for one skip and four static plus four input-dependent taps.'):act(p+' · static ShortConv',m`${p}\gets\frac{1}{\sqrt{5}}(${p}+S(${p}))`,'One skip and four causal taps.');
      }
    }
    match=/^dca-(read|norm|proj|heads)-([QKV])$/.exec(id);
    if(match){
      const p=match[2];
      switch(match[1]){
        case 'read':return act('History read for '+p,m`r_${p}=\mathrm{GRN}_${p}(G_t)`,'A separate reader combines earlier states without a depth softmax.');
        case 'norm':return act('Normalize '+p+' input',m`X_${p}=\operatorname{Norm}(r_${p})`);
        case 'proj':return act(p+' projection',m`${p}=X_${p}W_${p}`);
        case 'heads':return act('Split '+p+' heads',m`${p}\longrightarrow [B,H,T,d]`);
      }
    }
    switch(id){
      case 'embedding':return ng?act('Unit token vectors',m`e_t=E[\mathrm{token}_t],\quad\lVert e_t\rVert_2=1`):act('Look up the token',m`e_t=E[\mathrm{token}_t]\in\mathbb R^C`,'One row of the embedding table per token.');
      case 'embedding-norm':return act('Normalize the embedding',m`\widehat e=\frac{e}{\sqrt{\operatorname{mean}(e^2)+\epsilon}}`,'This sets the initial RMS. Later writes can change it.');
      case 'initial-embedding':return act('Save the initial state',m`e_0=${e}`);
      case 'embedding-skip-gain':return act('Learned skip strength',m`\Delta_\ell=s_\ell e_0`,'One learned scalar at each layer.');
      case 'embedding-skip-add':return act('Inject the saved embedding',m`x'=x_{\rm after\ M}+s_\ell e_0`,'Applied after the attention and FFN updates.');
      case 'feedback-hidden':return act('Carry the previous token',m`h_{t-1}=\mathrm{Decoder}(u_{t-1})`,'The continuous state is taken before the lmhead.');
      case 'feedback-gate-proj':return act('Project the new embedding',m`a_t=${e}_t W_G`);
      case 'feedback-sigmoid':return act('Gate the feedback',m`g_t=\sigma(a_t)`);
      case 'feedback-projection':return act('Project the previous state',m`p_t=h_{t-1}W_H`);
      case 'feedback-product':return act('Fuse the two paths',m`u_t=g_t\odot p_t`);
      case 'feedback-current-hidden':return act('Save for the next token',m`h_t=\mathrm{Decoder}(u_t)`);
      case 'feedback-sampled-token':return act('Sample and look up',m`k\sim p(\cdot\mid k_{\le t}),\quad e_{t+1}=E[k]`);
      case 'feedback-next-gate':return act('Gate from the new token',m`g_{t+1}=\sigma(${e}_{t+1}W_G)`);
      case 'feedback-next-proj':return act('One-token delay',m`p_{t+1}=h_tW_H`);
      case 'feedback-next-product':return act('Form the next input',m`u_{t+1}=p_{t+1}\odot g_{t+1}`);
      case 'feedback-next-input':return act('Advance one token',m`h_{t+1}=\mathrm{Decoder}(u_{t+1})`);
      case 'q-down':return act('Compress queries',m`u_Q=${x} W_Q^D\in\mathbb R^{1536}`,'Per token. This latent is temporary.');
      case 'kv-down':return act('Compress K and V together',m`u_{KV}=${x} W_{KV}^D\in\mathbb R^{512}`,'Per token. Keys and values share the same bottleneck.');
      case 'q-latent-norm':return act('Normalize Q latent',m`c_Q=\operatorname{rmsnorm}(u_Q)`);
      case 'kv-latent-norm':return act('Normalize KV latent',m`c_{KV}=\operatorname{rmsnorm}(u_{KV})`);
      case 'q-latent':return act('Keep the query latent',m`c_Q\in\mathbb R^{1536}`,'Used only for the current query.');
      case 'kv-latent':return act('Store the KV latent',m`c_{KV}\in\mathbb R^{512}`,'One normalized vector per cached token.');
      case 'k-rope-projection':return act('Shared positional key',m`K^R=${x}W_K^R`);
      case 'k-rope-cache':return act('Cache the rotated key',m`\widetilde K_t^R=R_t K_t^R\in\mathbb R^{64}`,'All heads reuse this 64-channel key.');
      case 'mla-q-concat':return act('Concatenate query parts',m`q_{t,h}=[q^C_{t,h},R_t q^R_{t,h}]`,'128 content channels and 64 positional channels.');
      case 'mla-k-concat':return act('Concatenate key parts',m`k_{t,h}=[k^C_{t,h},\widetilde k^R_t]`,'Only the positional part is shared across heads.');
      case 'mla-value-head':return act('Per-head values',m`v_{t,h}\in\mathbb R^{128}`,'The value path bypasses RoPE.');
      case 'value-input-blend':return act('Blend before V projection',m`X'_V=\operatorname{Blend}(${separate?'X_V':x},e_0)`,'The saved embedding enters before this layer’s V projection.');
      case 'kv-conv-or-value':return act('Blend projected values',m`V_\ell\gets a_\ell V_1+b_\ell V_\ell`,'Use the first layer’s projected values at subsequent layers.');
      case 'dsa-indexer-projections':return act('Build index features',m`(Q_I,K_I,w)=\mathrm{Proj}_I(${separate?'X_Q':x})`,'A small indexer ranks positions for the main heads.');
      case 'dsa-relu':return act('Headwise index scores',m`r_{ijh}=\max(0,q^I_{ih}\cdot k^I_j)`);
      case 'dsa-scores':return act('Pool indexer heads',m`I_{ij}=\sum_h w_{ih}r_{ijh}`);
      case 'dsa-topk':return act('Choose causal keys',mask,'Use one selected set per query across attention heads.');
      case 'dsa-gather':return act('Gather selected rows',m`(K_i^*,V_i^*)=(${qk('K')}[\mathcal J_i],V[\mathcal J_i])`);
      case 'mixer0':{
        if(kda)return act('Decay memory and correct the prediction error',m`S_t=(I-\beta_t k_t k_t^\top)D_t S_{t-1}+\beta_t k_t v_t^\top`,'Predict the value from decayed memory, then write the difference between the target and prediction.');
        if(mamba)return act('Update and read the selective state',m`S_t=\bar A_t S_{t-1}+\bar B_t x_t,\quad y_t=C_t S_t+D x_t`,'The time step controls decay. D carries the current input directly to the readout.');
        if(s.token==='lightning')return act('Accumulate key–value pairs',m`S_t=\lambda S_{t-1}+k_t v_t^\top,\quad y_t=S_t^\top q_t`,'The query reads the decayed memory as Sₜᵀqₜ.');
        if(ng)return act('Query–key products',m`D=Q'(K')^{\mathsf T}`);
        const scale=mla?m`/\sqrt{192}`:s.qkScale==='ngpt'?m`\sqrt d\,\cdot\,`:'';
        const key=qk('K');
        const dot=sparse?m`${qk('q')}_i(K_i^*)^{\mathsf T}`:m`${qk('Q')}${key==='K'?key:'('+key+')'}^{\mathsf T}`;
        return act('Measure query–key similarity with a scaled dot product',m`${sparse?'S_i':'S'}=${s.qkScale==='ngpt'?scale+dot:dot+(scale||m`/\sqrt d`)}`,'Q and K denote the current head vectors after any scale controls.');
      }
      case 'attention-score-scale':return act('Scale unit-vector scores',m`S=\sqrt d\,D`,'The fixed multiplier follows unit-L2 normalization and learned scales.');
      case 'mask-pattern':return act('Visible keys',mask);
      case 'attention-mask':case 'masked-scores':case 'dca-causal-mask':return act(local?'Windowed causal mask':sparse?'Selected causal mask':'Causal mask',m`S'_{ij}=\begin{cases}S_{ij}&${local?'i-w<j\\le i':sparse?'j\\in\\mathcal J_i':'j\\le i'}\\-\infty&\text{otherwise}\end{cases}`,local?'Only the current token and the preceding w − 1 positions are visible.':sparse?'Only the top-k causal positions remain.':'Only keys at or before this query are visible.');
      case 'attention-softmax':case 'dca-softmax':return act('Normalize each query row',m`a_{ij}=\frac{\exp(S'_{ij})}{\sum_k\exp(S'_{ik})}`,'Each row sums to one across visible keys.');
      case 'attention-values':case 'dca-context':return act('Sum token values using the attention weights from QKᵀ',sparse?m`y_i=\sum_{j\in\mathcal J_i}a_{ij}v_j`:local?m`y_i=\sum_{i-w<j\le i}a_{ij}v_j`:m`y_i=\sum_{j\le i}a_{ij}v_j`,'Each query receives a weighted sum of value vectors.');
      case 'xsa-self-value':return act('Current token’s value',m`v_t=V[t]`,'Read before gathering sparse positions.');
      case 'xsa':return act('Remove the self-value direction',m`z_t=y_t-\frac{y_t^\top v_t}{v_t^\top v_t+10^{-6}}v_t`,'The attention probabilities stay unchanged.');
      case 'gate-projection':return act('Project the gate input',m`U_g=${separate?'X_Q':x}W_g`,separate?'This illustration takes the gate input from the Q read.':'This path starts at the mixer input.');
      case 'sigmoid':return act('Sigmoid gate',m`G=\sigma(U_g)`,gate==='headwise'?'One scalar per head.':gate==='shared'?'One feature vector shared across heads.':'One value per head and channel.');
      case 'gate-product':return act('Gate the context',m`Y'_{bthc}=${s.xsa==='on'?'Z':'Y'}_{bhtc}\,G_{${gate==='headwise'?'bth1':gate==='shared'?'bt1c':'bthc'}}`,'Align the time and head axes. Broadcast the gate across singleton dimensions before merging heads.');
      case 'attention-output':case 'dca-attention-output': {
        const out=gate&&gate!=='off'?"Y'":s.xsa==='on'?'Z':'Y';
        return act('Merge and project',m`${mixerOutput(s,0)}=\operatorname{Concat}_h(${out}_h)W_O`,'Join the heads and restore the stream width.');
      }
      case 'recurrent-projections':return act('Input projections',mamba?m`(X,B,C,\Delta)=\mathrm{Proj}(u)`:m`(Q,K,V)=\mathrm{Proj}(u)`,'u denotes this mixer’s input.');
      case 'recurrent-conv':return act('Local convolution',mamba?m`(X',B',C')=\mathrm{Conv}(X,B,C)`:m`(Q',K',V')=\mathrm{Conv}(Q,K,V)`);
      case 'recurrent-activation':return act('SiLU',m`\phi(z)=z\odot\sigma(z)`,'Applied feature by feature.');
      case 'recurrent-qk-norm':return act('Unit Q and K',m`q\gets ${unit('q')},\quad k\gets ${unit('k')}`,'The value vector is unchanged.');
      case 'recurrent-output-norm':return act(mamba?'Normalize after gating':kda?'Per-head rmsnorm':'Merge and normalize',mamba?m`z=\operatorname{rmsnorm}(y')`:kda?m`z_h=\operatorname{rmsnorm}(S_{t,h}^\top q_{t,h})`:m`z=\operatorname{rmsnorm}(\mathrm{Concat}_h(y_h))`);
      case 'recurrent-gate-projection':return kda?act('Low-rank gate projection',m`u_g=uW_g^\downarrow W_g^\uparrow`):act('Gate projection',m`u_g=uW_g`);
      case 'recurrent-gate-activation':return mamba?act('SiLU gate',m`g=u_g\odot\sigma(u_g)`):act('Sigmoid gate',m`g=\sigma(u_g)`);
      case 'recurrent-gate-product':return act('Gate the readout',mamba?m`y'=y\odot g`:m`z'=z\odot g`);
      case 'recurrent-output-projection':return act('Output projection',m`${mixerOutput(s,0)}=${mamba?'z':"z'"} W_O`);
      case 'kda-control':return act('Control decay and correction',m`D_t=\operatorname{diag}(\alpha_t),\quad\beta_t=\sigma(u_t W_\beta)`,'A low-rank projection controls decay per channel. A scalar sigmoid gate controls the corrective write per head.');
      case 'moe-router':return act('Select experts per token',m`\mathcal I=\operatorname{TopK}(\mathrm{Router}(${x}))`,'The router also supplies a mixing weight for each selected expert.');
      case 'expert-latent-down':return act('Compress routed input',m`z=${x}W_D,\quad L<C`,'Only the routed path is compressed.');
      case 'moe-weighted-sum':return act('Combine selected experts',m`${latent?m`z_{\mathrm{mix}}`:routedOut}=\sum_{i\in\mathcal I}w_i E_i(${latent?'z':x})`,latent?'Mix at width L before expanding once.':'Each selected expert contributes its output times its own routing weight.');
      case 'expert-latent-up':return act('Expand routed output',m`${routedOut}=z_{\mathrm{mix}} W_U\in\mathbb R^C`);
      case 'expert-sum':return act('Add the shared path',m`${mixerOutput(s,1)}=y_r+\sum_{s\in\mathcal S}E_s(${x})`,'Shared experts contribute at every token.');
      case 'aux-local-output0':case 'aux-local-output1':return act('Filter the '+suffix+' output',m`S_t=\sum_{j=0}^{3}w_j\odot y_{t-j}`,'Current token and three predecessors. Each channel has its own taps.');
      case 'aux-local-output0-sum':case 'aux-local-output1-sum':return act('Add the local skip',m`u_t=y_t+S_t`,'The original sublayer output bypasses the convolution.');
      case 'aux-local-output0-scale':case 'aux-local-output1-scale':return act('Scale the local sum',m`(${s.norm==='sandwich'?m`\widetilde y`:writeInput(s,i)})_t=\frac{1}{\sqrt{5}}(y_t+S_t)`,'One skip and four filter taps.');
      case 'execution-prelude':return act('Run the prelude once',m`x_0=\mathrm{Prelude}(${fbt?'u_t':e})`,cross?'Both passes start from this saved state.':'The prelude sits outside the shared core.');
      case 'execution-group-b':return act('Complete the sharing group',m`h_p=B_{\theta_B}(A_{\theta_A}(x_{p-1}))`,'Repeat A then B with the same two parameter sets.');
      case 'execution-second':return act('Complete the shared core',cross?m`B_{2p}=a_{2p}+m_{2p}`:m`h_p=L_2(L_1(x_{p-1}))`,cross?'The second A/M pair saves its own block sum on each pass.':'Parameters are shared across passes. Each layer has its own parameters.');
      case 'execution-damp':return act('Write once per pass',m`x_p=x_{p-1}+\beta_p(h_p-x_{p-1})`,'The gate blends the completed core output with its saved input.');
      case 'execution-damp-input':return act('Gate from the saved input',m`\beta_p=\sigma(\mathrm{Linear}_p(\mathrm{rmsnorm}(x_{p-1})))`,'One scalar per token and pass.');
      case 'execution-messages':return act('Read the first pass',m`m=\sum_{j=1}^2 \mathrm{softmax}_j\!\left(\frac{v^\top z_j}{\sqrt C}\right)z_j`,'Here zⱼ = rms(Bⱼ). Each message query v scores only the two saved sums.');
      case 'execution-coda':return cross?act('Read the second pass',m`\mathcal V=\{${fbt?'u_t':e},x_0,B_3,B_4\}`,'After its first write, the coda also reads its own partial sum.'):act('Leave the shared core',m`h=\mathrm{Coda}(x_2)`,'The coda runs once after both passes.');
      case 'execution-rest':return act('Complete this token',m`h_t=L_N\circ\ldots\circ L_1(u_t)`);
      case 'message-gate0':case 'message-gate1':return act('Blend the saved message',separate&&!i?m`h'_u=(1-f_u)\odot ${split?'h_u':'h'}+g_u\odot m_u`:m`h'=(1-f)\odot h+g\odot m`,separate&&!i?'Pass 2 applies separate gates for Q, K and V.':'Pass 2 gates a saved message into the current read.');
      case 'bank':return act('Keep the depth sources',cross?m`\mathcal V_0=\{${fbt?'u_t':e},x_0\}`:m`\mathcal V_b=\{${fbt?'u_t':e},B_1,\ldots,B_{b-1}\}`,'Keep completed sums available as separate vectors.');
      case 'block-start':return act('Start a fresh block',m`P\gets 0`,'The empty sum is excluded from attention.');
      case 'depth-read0':case 'depth-read1':return act(split&&!i?'Three depth reads':'Read across depth',depthRead,
        (normalized?'zⱼ = rms(Sⱼ) supplies both the key and the value. ':'kⱼ = rmsnorm(vⱼ). The value is the original source. ')+
        (split&&!i?'Q, K and V each have a learned query.':i?'The MLP also reads the current partial sum P.':'A learned query weights the available sources for each token.'));
      case 'expand-streams':return act('Open parallel streams',hc?m`x_1=x_2=x`:m`R=\mathrm{Expand}(x)\in\mathbb R^{4\times C}`,hc?'The two streams begin with identical values.':'This schematic shows four streams per token.');
      case 'gr-norm0':case 'gr-norm1':return act('Normalize each stream',m`\widehat R_j=\mathrm{rmsnorm}(R_j;\gamma_j)`,'Both gates read the four normalized streams flattened into z.');
      case 'stream-read0':case 'stream-read1':
        if(gr)return act('Read by channel',m`X=\tfrac14\sum_{j=1}^4G_j\odot\widehat R_j`,'Each stream has a distinct gate for each channel. Average the four gated vectors.');
        return act('Read across streams',hc?m`z=A_m^\top R`:m`z=H_{\rm pre}R`,'Mix parallel streams into a single sublayer input.');
      case 'stream-write0':case 'stream-write1':
        if(gr)return act('Write by stream',m`s=2\sigma(W_w z/4),\quad U_j=s_jh`,'One scalar scales the entire output for each stream.');
        return act('Distribute the branch output',m`U=H_{\rm post}h`,'Each stream receives a scaled copy.');
      case 'stream-mix0':case 'stream-mix1':
        if(gr||r==='ihc')return act('Keep the original streams',m`Y=I R=R`,'Each stream carries its own state to the write.');
        return act('Mix the carried streams',hc?m`Y=A_r^\top R`:m`Y=H_{\rm res}R`,hc?'Both streams can contribute to either destination.':'Sinkhorn normalization brings row and column sums close to one.');
      case 'stream-write0-lane0':case 'stream-write1-lane0':case 'stream-write0-lane1':case 'stream-write1-lane1':{
        const j=id.endsWith('1')?2:1;
        return act('Scale the write to stream '+j,m`U_${j}=\beta_${j}h`);
      }
      case 'write0-lane0':case 'write1-lane0':case 'write0-lane1':case 'write1-lane1':{
        const j=id.endsWith('1')?2:1;
        return act('Update stream '+j,m`R'_${j}=Y_${j}+\beta_${j}h`);
      }
      case 'read0':case 'read1':{
        if(separate&&!i)return act('Normalize Q, K and V inputs',m`X_u=\operatorname{Norm}(${cross?"h'_u":"h_u"}),\ u\in\{Q,K,V\}`,cross&&!split?'Use the shared gain on each gate output.':'Normalize each depth read separately.');
        return act('Read for the '+suffix,m`X=\operatorname{Norm}_{\rm in}(${depth?(cross?"h'":split?'h':'r'):multi||hc?'z':'x'})`,'The skip path bypasses this normalization.');
      }
      case 'branch0':case 'branch1':return ng?act('Normalize branch direction',m`b=${unit('y')}`):act('Normalize before writing',m`${writeInput(s,i)}=\operatorname{Norm}_{\rm out}(${filtered(s)?m`\widetilde y`:'y'})`,'Sandwichnorm normalizes the branch before addition.');
      case 'skip-scale0':case 'skip-scale1':
        if(s.norm==='deepnorm')return act('Amplify the skip',m`\alpha x,\quad\alpha=(2L)^{1/4}`,'DeepNorm also scales initialization for selected matrices.');
        if(r==='edm2')return act('Weight the carry',m`\alpha=\frac{1-t}{\sqrt{(1-t)^2+t^2}}\approx${((1-t)/den).toFixed(3)}`);
        if(r==='gated')return act('Derive the carry gate',m`\alpha=\sqrt{\max(1-\beta^2,0.001)}`,'The Muse-style example derives both gains from one learned vector.');
        return act('Scale the carry by depth',m`\alpha_n=\frac{\sqrt{n-1}}{\sqrt{n}}`,'n counts sublayer updates with the embedding as the first state.');
      case 'output-scale0':case 'output-scale1':
        if(r==='depthscale')return act('Use total depth',m`\frac{1}{L}\,h=\frac{1}{${numLayers}}\,h`,'The denominator counts all executed layers in this example.');
        if(r==='edm2')return act('Weight the update',m`\beta=\frac{t}{\sqrt{(1-t)^2+t^2}}\approx${(t/den).toFixed(3)}`);
        if(r==='gated')return act('Learn the write strength',m`\beta=\sigma\!\left(\frac{u_${branch}}{0.3}\right)`,'One learned vector per branch, shared across tokens.');
        return act('Scale the branch by depth',m`\beta_n=\frac{1}{\sqrt{n}}`);
      case 'write0':case 'write1':{
        if(ng)return act('Move toward the branch',m`u=h+\alpha_${branch}\odot(b-h)`,'One learned step per channel. A separate normalization follows.');
        if(depth)return i?act('Complete the block sum',m`B=P+y_M,\quad P\gets0`,'Save the sum as a new depth source.'):act('Accumulate the partial sum',m`P\gets P+y_A`,'Only the branch output enters the sum. The next depth read can use it.');
        if(multi)return act('Add to each stream',gr?m`R'_j=R_j+s_jh`:m`R'=Y+U`,'The original stream width is preserved.');
        const expr=s.norm==='deepnorm'?m`\alpha x+h`:r==='depthscale'?m`x+\frac{1}{L}\,h`:r==='gated'?m`\alpha\odot x+\beta\odot h`:r==='edm2'?m`\alpha x+\beta h`:r==='dsres'?m`\frac{\sqrt{n-1}}{\sqrt{n}}\,x+\frac{1}{\sqrt{n}}\,h`:'x+h';
        return act('Add the '+suffix+' update',m`${post?'u':"x'"}=${expr}`,post?'Normalization follows this merge.':'h is the branch output after any local filtering and write normalization.');
      }
      case 'postnorm0':case 'postnorm1':return ng?act('Return to the unit sphere',m`h'=${unit('u')}`):act('Normalize the merged state',m`x'=\operatorname{Norm}(u)`);
      case 'final-read':
        if(depth)return act('Final read across depth',m`h=\sum_j\alpha_j^{\rm final}${normalized?'z':'v'}_j`,'Use the completed sources, including the last block.');
        if(gr)return act('Final GR read',m`h=\tfrac14\sum_jG_j^{\rm final}\odot\widehat R_j`);
        if(hc)return act('Sum the streams',m`h=x_1+x_2`);
        return act('Read the final streams',m`h=\mathrm{Read}_{\rm final}(R)`);
      case 'output':return act('Final normalization',m`h_{\rm top}=\operatorname{Norm}(${depth||multi||hc?'h':'x'})`);
      case 'head':return act('Read vocabulary logits',m`\ell=${ng||gr?'h':post?'x':m`h_{\rm top}`}W_{\rm vocab}`,ng?'The vocabulary vectors have unit L2 norm.':'One score for each token in the vocabulary.');
      case 'weight-constraint':return act('Project after each optimizer step',m`w\gets ${unit('w')}`,'Normalize each constrained weight vector over C. This acts in weight space.');
      case 'logit-scale':return act('Learn vocabulary scales',m`\ell'=\ell\odot s_z`);
      case 'dca-history-embedding':return act('First history entry',m`G_1=[e]`);
      case 'dca-history-outputs':case 'dca-retained-history':return act('Keep all previous outputs',m`G_t=[e,f_1,\ldots,f_{t-1}]`);
      case 'dca-ffn-input':return act('Skip from the Q read',m`u=r_Q+a`,'Use the unnormalized query read as the skip.');
      case 'dca-ffn-norm':return act('Normalize the FFN input',m`X=\mathrm{Norm}(r_Q+a)`);
      case 'dca-layer-output':return act('Form the decoder output',m`f_t=a+m`,'Add the attention and FFN outputs.');
      case 'dca-append':return act('Append to the history',m`G_{t+1}=[G_t,f_t]`);
      case 'dca-final-read':return act('Read the full history',m`h_{\rm top}=\mathrm{GRN}_{\rm final}(G_{N+1})`);
    }
    return null;
  }
  window.opMath=annotation;
})();
