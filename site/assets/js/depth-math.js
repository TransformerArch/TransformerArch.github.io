// Preview equations for depth reads, residual updates and local token mixing.
// Each X is one token's matrix of streams (streams × channels), vectors are rows.
// P[source,destination] is the matrix returned by mHC. Carry = Pᵀ X.
(function(root,build){
  if(typeof module==='object')module.exports=build;
  else root.depthMath=build;
})(globalThis,function depthMath(ctx){
  'use strict';
  const {m,p,view,add,has,T}=ctx;
  const id=m.id;
  const rms=T`\operatorname{rms}`, norm=T`\operatorname{rmsnorm}`;
  const sm=T`\operatorname{softmax}`, silu=T`\operatorname{SiLU}`;
  const D=p.hiddenSize||'d';
  const F=T`F_\ell`;
  const stack=T`X=[x_1;x_2;x_3;x_4]\in\mathbb R^{4\times `+D+'}';
  const clip=T`\min\!\left(1,\frac{\sqrt{512}}{\|z\|_2+10^{-6}}\right)`;
  if(view==='mhc'||(view==='residual-gate'&&id==='dsv41')){
    const pangu=id==='pangu2pro', glm=id==='glm53flash', delay=id==='dsv41';
    add('input streams','Four streams at one token',stack);
    if(glm){
      add('flatten','Keep one row per token',T`v=\operatorname{vec}(X)\in\mathbb R^{16384}`);
      add('map-norm','One RMS across all streams',T`\hat v=\frac{v}{\sqrt{\operatorname{mean}(v^2)+10^{-5}}}`);
      add('maps','Predict the mixing coefficients',T`z=\hat v W,\quad W\in\mathbb R^{16384\times24}`);
      add('split','Read, write and carry groups',T`z=[z_r^{(4)},z_w^{(4)},z_b^{(16)}]`);
      add('affine','Learn a scale per group',T`\ell_j=s_j z_j+b_j,\quad j\in\{r,w,b\}`);
    }else if(pangu){
      add('map','Project the normalized streams',T`[\ell_r,\ell_w,\ell_b]=${norm}(\operatorname{vec}X)W`);
      add('logits','One score per source and destination',T`L=\operatorname{reshape}_{4\times4}(\ell_b)`);
      add('row','Normalize each source row',T`R_{ij}=\frac{\exp L_{ij}}{\sum_k\exp L_{ik}}`);
      add('col','Normalize each destination column',T`P^{(1)}_{ij}=\frac{R_{ij}}{\sum_k R_{kj}}`);
      add('repeat','Repeat row and column normalization',T`P^{(t+1)}=\operatorname{ColNorm}(\operatorname{RowNorm}(P^{(t)}))`);
      add('balanced','Approximate balance after 20 rounds',T`P=P^{(20)},\quad \sum_iP_{ij}\approx\sum_jP_{ij}\approx1`);
    }else{
      add('maps predict','Map four streams to 24 coefficients',T`z=${rms}(\operatorname{vec}X)W\in\mathbb R^{24}`);
      add('maps predict','Scale and bias each group',T`\ell_j=s_j z_j+b_j,\quad j\in\{r,w,b\}`);
    }
    if(!pangu){
      add(delay?'mix':'resmix','Balance the carry matrix',T`P=\operatorname{Sinkhorn}_{20}(\operatorname{reshape}_{4\times4}(\ell_b))`);
    }
    if(delay){
      add('previous','Read weights from the preceding sublayer',T`a_{\rm in}=a_{\ell-1}`);
      add('read','Read current streams with saved gates',T`z_{\rm in}=a_{\rm in}X_\ell`);
      add('next','Pass only the new read gates forward',T`a_\ell=\sigma(\ell_r)+\epsilon`);
    }else{
      add('read','Gate the four inputs independently',T`a=\sigma(\ell_r)`+(pangu?'':T`+\epsilon`));
      add('read-sum reduce','Collapse four streams to one',T`z_{\rm in}=aX=\sum_i a_i x_i`);
    }
    add('norm pre','Normalize the sublayer input',T`u=${norm}(z_{\rm in})`);
    add('branch sublayer','Run attention or FFN once',T`h=${F}(u)`);
    add('post','Normalize the update before writing',T`v=${norm}_{\rm out}(h)`);
    add('write','One write gate per destination',T`c=2\sigma(\ell_w)`);
    add('mix','Mix incoming streams into each destination',T`Y=P^{\mathsf T}X,\quad y_j=\sum_i P_{ij}x_i`);
    add('gated broadcast','Scale the same update four ways',pangu?T`\Delta_j=c_j v`:T`\Delta_j=c_j h`);
    add(pangu?'next':'output','Write to each stream',T`x'_j=y_j+c_j ${pangu?'v':'h'}`);
    return;
  }
  if(view==='ihc'){
    add('x','Four streams at one token',stack);
    add('flat','Normalize the concatenated channels',T`v=${rms}(\operatorname{vec}X)`);
    add('logits','Predict eight gates',T`[r_0,w_0]=vW,\quad W\in\mathbb R^{4d\times8}`);
    add('split','Calibrate read and write separately',T`r=s_r r_0+b_r,\quad w=s_w w_0+b_w`);
    add('read','Gate each input',T`a=\sigma(r)+\epsilon`);
    add('read-sum','Read a single vector',T`z=\sum_{i=1}^4 a_i x_i`);
    add('branch','Compute the branch update',id==='hy4flash'?T`h=${norm}_{\rm out}(F(${norm}_{\rm in}(z)))`:T`h=F(${norm}(z))`);
    add('write','Gate each destination',T`c=2\sigma(w)+\epsilon`);
    add('scale','Broadcast one update',T`\Delta_i=c_i h`);
    add('sum','Keep the identity path',T`x'_i=x_i+c_i h`);
    return;
  }
  if(view==='trinity-norm'){
    add('input','Residual state',T`x\in\mathbb R^{${D}}`);
    add('pre','Learned input gain starts at one',T`u=g_{\rm in}\odot ${rms}(x),\quad g_{\rm in}^{(0)}=1`);
    add('module','Transform normalized features',T`h=F(u)`);
    add('post','Initialize the learned output gain by depth',T`v=g_{\rm out}\odot ${rms}(h),\quad g_{\rm out}^{(0)}=\frac{1}{\sqrt{60}}`);
    add('output','Add the scaled branch',T`x'=x+g_{\rm out}\odot ${rms}(h)`);
    return;
  }
  if(view==='depth-residual'||(id==='beam'&&view==='overview')){
    // Beam technical report, p. 8, Eq. (2.5). The embedding is state 1.
    // https://reflection.ai/documents/beam-model-tech-report#page=8
    const carry=T`\frac{\sqrt{n-1}}{\sqrt{n}}`,write=T`\frac{1}{\sqrt{n}}`;
    if(view==='overview'){
      add('norm0','Read the stream before attention',T`n=2\ell,\quad r_n=x_{n-1},\quad X=${norm}_{\rm in}(r_n)`);
      add('attention','Mix tokens',T`u_n=\operatorname{Attn}(X)`);
      add('norm1','Read the stream before the channel mixer',T`n=2\ell+1,\quad r_n=x_{n-1},\quad X=${norm}_{\rm in}(r_n)`);
      add('ffn','Mix channels',T`u_n=\operatorname{${p.moe?'MoE':'FFN'}}(X)`);
    }else{
      add('skip','Read the previous stream',T`r_n=x_{n-1},\quad n=2\ell\ \text{(attention)},\ 2\ell+1\ \text{(FFN)}`);
      add('branch','Compute the branch output',T`u_n=F_n(${norm}_{\rm in}(r_n))`);
    }
    add('postnorm0 postnorm1 postnorm','Normalize the update with a learned gain',
        T`\Delta_n=${norm}_{\rm out}(u_n),\quad g_{\rm out}^{(0)}=\frac{1}{\sqrt{52}}`);
    add('skip-scale stream-scale0 stream-scale1','Weight the previous stream',T`a_n r_n=${carry}\,r_n`);
    add('branch-scale branch-scale0 branch-scale1','Weight the new update',T`b_n\Delta_n=${write}\,\Delta_n`);
    add(view==='overview'?'*0 *1':'output','Combine the weighted stream and update',
        T`x_n=\left(${carry}\right)r_n+\left(${write}\right)\Delta_n`);
    return;
  }
  if(view==='residual-gate'){
    if(id==='talkie1930'){
      add('attn','Learn a scalar per attention branch',T`x_1=x+a_\ell\,\operatorname{Attn}(${rms}(x))`);
      add('mlp','Use a separate FFN gain',T`x_2=x_1+b_\ell\,\operatorname{FFN}(${rms}(x_1))`);
      add('reuse','Reintroduce the normalized embedding',T`x'=x_2+s_\ell e_0`);
      add('gains','Constructor values',T`a_\ell=b_\ell=\frac{1}{\sqrt{80}},\quad s_\ell=0`);
    }else if(id==='muse'){
      add('parameter','Learn a vector per branch',T`u_\ell\in\mathbb R^{8192}`);
      add('temperature','Use a fixed temperature',T`s=\frac{u_\ell}{0.3}`);
      add('sigmoid beta','Compute the write coefficient',T`\beta=\sigma(s)`);
      add('alpha','Derive the carry coefficient',T`\alpha=\sqrt{\max(1-\beta^2,10^{-3})}`);
      add('stream-input stream-scale','Scale the incoming stream',T`r=\alpha\odot x`);
      add('branch-input branch-scale','Scale the normalized branch',T`\Delta=\beta\odot h`);
      add('output','Mix each channel independently',T`x'=\alpha\odot x+\beta\odot h`);
    }else if(id==='glm54'){
      add('gate-input','Take the state entering this pass',T`x=x_{p-1},\quad p\in\{1,2\}`);
      add('candidate','Run the entire shared core',T`h_p=F_{27:54}(x)`);
      add('gate-norm','Normalize the pass input',T`u=${norm}_p(x)`);
      add('gate-linear','Each pass has its own gate',T`z=\operatorname{Linear}_p(u)`);
      add('gate-sigmoid','Choose a step size for each token',T`\beta_p=\sigma(z)`);
      add('state-delta','Measure the proposed change',T`d=h_p-x`);
      add('damp-update','Scale the change',T`\Delta=\beta_p d`);
      add('damp-merge gate-output','Write once at the end of the pass',T`x_p=x+\beta_p(h_p-x)`);
    }
    return;
  }
  if(view==='beam2-residual'){
    add('r0 r1 r2 r3 streams','Four unit states in activation space',T`\|r_i\|_2=1,\quad i=1,\ldots,4`);
    add('read','Illustrative read with scalar weights',T`x=\sum_i a_i r_i`);
    add('sublayer','Propose a branch update',T`y=F(x)`);
    add('write','Rotation geometry · unit tangent example',T`u_i\perp r_i,\quad \|u_i\|_2=1`);
    add('write','Illustrative angle in the tangent plane',T`r'_i=\cos(\theta_i)r_i+\sin(\theta_i)u_i`);
    add('output','Keep each stream on the unit sphere',T`\|r'_i\|_2^2=\cos^2\theta_i+\sin^2\theta_i=1`);
    return;
  }
  if(view==='qwen-gr'){
    add('stream0 stream1 stream2 stream3','GR reference · normalize each branch',T`\hat R_i=${norm}_i(R_i),\quad v=\frac{1}{4}\operatorname{vec}(\hat R)`);
    add('read','Gate channels using all four streams',T`G=\operatorname{reshape}_{4\times d}(\sigma(${silu}(vW_d)W_u))`);
    add('read','Average the gated reads',T`x=\frac14\sum_{i=1}^4 G_i\odot\hat R_i`);
    add('sublayer','Run one mixer or expert layer',T`y=F(x)`);
    add('write','One write coefficient per stream',T`s=2\sigma(vW_w)`);
    add('output','Keep each original skip path',T`R'_i=R_i+s_i y`);
    return;
  }
  if(view==='attnres'||view==='attnres-mlp'||view==='attnres-final'){
    const kimi=id==='kimik3'||id==='kimik31',final=view==='attnres-final',mlp=view==='attnres-mlp';
    const split=has('depth-query-q'),prev=has('past')||has('past-q');
    const keys=name=>split?['q','k','v'].map(r=>name+'-'+r).join(' '):name;
    const branch=split?'r':final?T`\rm out`:mlp?'M':'A';
    add('source0','First depth source',kimi?T`S_0=e`:T`S_0=e_{\rm norm}`);
    add('source1','Completed blocks sum sublayer writes',T`b_i=\sum_{s\in\mathcal B_i}\Delta_s`);
    add('source2',final?'Last sum':'Include a partial sum only when nonempty',final?T`b_n=\sum_{s\in\mathcal B_n}\Delta_s`:T`P=\sum_{s\in\mathcal B_n,\ s<\ell}\Delta_s`);
    add('sources','Stack the available sources at this token',final?T`S=[S_0;b_1;\ldots;b_n]`:T`S=[S_0;b_1;\ldots;b_{n-1};P_{\rm optional}]`);
    if(kimi){
      add('keys','Normalize depth keys with learned gain',T`K_i=g_{${branch}}\odot ${rms}(S_i)`);
      add('values','Keep raw sums as depth values',T`V_i=S_i`);
      add('query','Score with this read’s learned query',T`s_i=w_{${branch}}K_i^{\mathsf T}`);
      add('weights','Normalize over depth without a √d divisor',T`\alpha_i=\frac{\exp s_i}{\sum_j\exp s_j}`);
      add('mixture','Combine the original vectors',T`h=\sum_i \alpha_i V_i`);
      add('pre-norm','Normalize after mixing',T`u=${norm}(h)`);
      add('sublayer',final?'Project to vocabulary logits':mlp?'Compute the channel update':'Share the same read across Q, K and V',final?T`z=uW_{\rm vocab}`:mlp?T`\Delta_M=\operatorname{FFN}(u)`:T`u_Q=u_K=u_V=u`);
      return;
    }
    add('source-norm values','Normalize both keys and values',T`K_i=V_i=${rms}(S_i)`);
    add(keys('depth-query'),split?'Learn distinct Q, K and V depth queries':'Learn one input-independent depth query',T`w_{${branch}}\in\mathbb R^{${D}}`+(split?T`,\quad r\in\{Q,K,V\}`:''));
    add(keys('scores'),'Score the sources for this token',T`s_{${branch},i}=w_{${branch}}K_i^{\mathsf T}`);
    add(keys('scale'),'Scale by the residual width',T`l_{${branch},i}=s_{${branch},i}/\sqrt{${D}}`);
    add(keys('weights'),'Softmax over depth at fixed token position',T`\alpha_{${branch},i}=\frac{\exp l_{${branch},i}}{\sum_j\exp l_{${branch},j}}`);
    add(keys('mixture'),'Mix normalized source values',T`h_{${branch}}=\sum_i \alpha_{${branch},i}V_i`);
    if(prev){
      const r=mlp?'M':'r';
      add(keys('past'),'Read the prior pass’s two core sums',T`U=${rms}([A_{p-1};B_{p-1}])`);
      add(keys('past'),'Retrieve a separate message per path',T`m_{${r}}=${sm}(v_{${r}}U^{\mathsf T}/\sqrt{${D}})\,U`);
      add(keys('message'),'Mix via two independent tanh gates',T`h'_{${r}}=(1-f_{${r}})\odot h_{${branch}}+g_{${r}}\odot m_{${r}}`);
    }
    const u=prev&&!mlp?'r':branch;
    add(keys('read'),split?'Apply separate learned channel gains':'Apply the learned gain after mixing',T`u_{${u}}=${norm}_{${branch}}(h${prev?"'":''}_{${u}})`);
    add(keys('destination'),final?'Feed the final read to the lmhead':mlp?'Compute the MoE update':'Feed the attention projections',final?T`z_{\rm raw}=u_{\rm out}W_{\rm vocab}`:mlp?T`y_M=\operatorname{MoE}(u_M)`:split||prev?T`r=u_r W_r,\quad r\in\{Q,K,V\}`:T`[Q,K,V]=u_A[W_Q,W_K,W_V]`);
    return;
  }
  if(view==='loop-message'){
    add('h','Read the current pass at this token',T`h=\operatorname{AttnRes}(S_p)`);
    add('previous-a previous-b','Use only the prior core’s block sums',T`U=${rms}([A_{p-1};B_{p-1}])`);
    add('message-query','Four learned queries per core layer',T`v_{\ell,r}\in\mathbb R^{2304},\quad r\in\{Q,K,V,M\}`);
    add('message-read','Attend over the two blocks',T`a_r=${sm}(v_{\ell,r}U^{\mathsf T}/\sqrt{2304})`);
    add('message','Retrieve one message per path',T`m_r=a_{r,A}U_A+a_{r,B}U_B`);
    add('hnorm mnorm','Normalize inputs for gate prediction',T`\hat h=${rms}(h),\quad \hat m=${rms}(m_r)`);
    add('concat','Concatenate the two normalized vectors',T`u=[\hat h,\hat m]\in\mathbb R^{4608}`);
    add('rank','Compress the gate input',T`z=uW_d\in\mathbb R^{64}`);
    add('forget','Project the forget signal',T`a_f=zW_f`);
    add('message-gain','Project the message signal',T`a_g=zW_g`);
    add('forget-activation','Allow a signed forget coefficient',T`f=\tanh(a_f)`);
    add('message-gain-activation','Allow a signed message coefficient',T`g=\tanh(a_g)`);
    add('mix','Mix the original vectors',T`h'_r=(1-f)\odot h+g\odot m_r`);
    add('norm','Normalize the result for the sublayer',T`u_r=${norm}(h'_r)`);
    return;
  }
  if(view==='loop-schedule'){
    if(id==='inkling2mini'){
      add('prelude','Save the embedding and prelude once',T`S_0=[e;b_{1:6}]`);
      add('pass0','Run the shared core without messages',T`[A_1;B_1]=F_{7:18}(S_0,\varnothing)`);
      for(const i of [1,2]){
        add('message'+i,'Read only the preceding core sums',T`M_{${i+1}}=\operatorname{Read}_{Q,K,V,M}([A_{${i}};B_{${i}}])`);
        add('pass'+i,'Restart the shared core from the prelude',T`[A_{${i+1}};B_{${i+1}}]=F_{7:18}(S_0,M_{${i+1}})`);
      }
      add('coda','Keep only the last pass’s core sums',T`S_3=[S_0;A_3;B_3],\quad b_C=F_{19:24}(S_3)`);
      add('output','Read across all final blocks',T`h=\operatorname{AttnRes}_{\rm out}([S_3;b_C])`);
      add('output','Project and cap the logits',T`z=30\tanh(${norm}(h)W_{\rm vocab}/30)`);
    }else if(id==='glm54'){
      add('input','Embed the input sequence',T`e=\operatorname{Embed}(\mathrm{tokens},\mathrm{vision})`);
      add('prelude','Compute the state entering the loop',T`x_0=F_{1:26}(e)`);
      add('core-pass1','First pass over the shared core',T`(h_1,\mathcal C)=F_{27:54}(x_0)`);
      add('core-cache','Retain per-layer latents and positions',T`\mathcal C_\ell=(KV^{(1)}_\ell,I_\ell),\quad |I_\ell|\le2048`);
      add('core-pass2','Reuse the sparse prefix plus local KV',T`h_2=F_{27:54}(x_1,\mathcal C;\ W=128)`);
      for(const i of [1,2]){
        add('gate'+i,'Gate the entire pass from its input',T`\beta_{${i}}=\sigma(\operatorname{Linear}_{${i}}(${norm}(x_{${i-1}})))`);
        add('gate'+i,'Interpolate once after 28 layers',T`x_{${i}}=x_{${i-1}}+\beta_{${i}}(h_{${i}}-x_{${i-1}})`);
      }
      add('coda','Run the remaining layers once',T`u=F_{55:78}(x_2)`);
      add('final-norm','Normalize the last state',T`h=${norm}(u)`);
      add('lm-head','Read out vocabulary logits',T`z=hW_{\rm vocab}`);
    }
    return;
  }
  if(view==='glm-pass1'){
    add('input','Read the normalized stream',T`X=${norm}(R)`);
    add('down-q','Compress the query',T`c_Q=XW_{DQ}`);
    add('q-norm','Normalize the query latent',T`\hat c_Q=${norm}(c_Q)`);
    add('up-q','Expand to all query heads',T`Q=\hat c_QW_{UQ}`);
    add('down-kv','Separate content and rotary key',T`[c_{KV},k_R]=XW_{DKV}`);
    add('kv-norm','Normalize content and rotate position',T`\hat c=${norm}(c_{KV}),\quad k'_R=\operatorname{RoPE}(k_R)`);
    add('cache','Store one latent per token',T`\mathcal C_j=[\hat c_j,k'_{R,j}]`);
    add('index','Rank causal positions',T`I_{ij}=\operatorname{Indexer}(i,j),\quad j\le i`);
    add('ids','Keep at most 2,048 indices',T`J_i=\operatorname{TopK}_{j\le i}(I_{ij},2048)`);
    add('gather','Read the selected cache entries',T`\mathcal C[J_i]=\{\mathcal C_j:j\in J_i\}`);
    add('expand','Recover content keys and values',T`[k_C,v]=\hat c[J_i]W_{UKV}`);
    add('q','Split each projected query',T`q_h=[q_{C,h},q_{R,h}]`);
    add('split-kv','Keep the values unrotated',T`k_h=[k_{C,h},k'_R],\quad v_h=v_{C,h}`);
    add('q-rope','Rotate only the positional channels',T`q'_h=[q_{C,h},\operatorname{RoPE}(q_{R,h})]`);
    add('score','Recompute attention on selected keys',T`s_{ij,h}=q'_{i,h}k_{j,h}^{\mathsf T}/\mathrm{scale},\quad j\in J_i`);
    add('prob','Normalize over selected positions',T`a_{ij,h}=\frac{\exp s_{ij,h}}{\sum_{t\in J_i}\exp s_{it,h}}`);
    add('sum','Weight each value by attention',T`z_{i,h}=\sum_{j\in J_i}a_{ij,h}v_{j,h}`);
    add('merge','Merge head channels',T`Z_i=[z_{i,1},\ldots,z_{i,H}]`);
    add('output','Project the merged context',T`y_i=Z_i W_O`);
    return;
  }
  if(view==='qk-clip'){
    const global=has('q-tau');
    add('q-input','Project one query head',T`q_i=x_{Q,i}W_Q`);
    add('q-gain','Apply a learned gain per channel',T`z=g_{Q,h}\odot q_i,\quad g_{Q,h}\in\mathbb R^{128}`);
    add('q-clip','Clip only above the cap',T`C(z)=z\,${clip}`);
    add('q-bounded','Bound the scaled query',T`\bar q_i=C(z),\quad\|\bar q_i\|_2\le\sqrt{512}`);
    add('q-tau','Global queries only · after clipping',T`\tau_i=1+0.1\log\max(1,(i+1)/8192)`);
    add('k-input','Convolve the projected key',T`k_j=\operatorname{ShortConv}(X_KW_K)_j`);
    add('k-clip','Clip K without a learned gain',T`\bar k_j=C(k_j)`);
    add('k-bounded','Bound the key',T`\|\bar k_j\|_2\le\sqrt{512}`);
    add('scores','Compare Q and K before relative bias',global?T`s_{ij}=\tau_i\bar q_i\bar k_j^{\mathsf T}/\sqrt{128}`:T`s_{ij}=\bar q_i\bar k_j^{\mathsf T}/\sqrt{128}`);
    return;
  }
  if(view==='dynamic-shortconv'||view==='static-shortconv'){
    const dyn=view==='dynamic-shortconv';
    if(dyn){
      add('conditioning','Read the normalized K or V input',T`z_t\in\mathbb R^{${D}}`);
      add('kv-projection projected','Project the token features',T`x_t=z_t W_{K\ \rm or\ V}\in\mathbb R^{1024}`);
      add('tap-projection','Predict four taps per KV head',T`d_t=\operatorname{reshape}_{8\times4}(z_t W_d)`);
      add('dynamic-taps','Share taps within the current head',T`d_{t,h,r},\quad h=1,\ldots,8,\quad r=0,\ldots,3`);
      add('static-taps','Keep a learned kernel per channel',T`s_{c,r},\quad r=0,\ldots,3`);
      add('weights','Combine static and dynamic taps',T`w_{t,c,r}=s_{c,r}+d_{t,h(c),r}`);
    }else{
      add('input','Read the projected features',T`x_t\in\mathbb R^C`);
      add('weights','Share each channel’s kernel across tokens',T`w_{c}=[w_{c,0},w_{c,1},w_{c,2},w_{c,3}]`);
    }
    add('window','Current token and three predecessors',T`[x_{t,c},x_{t-1,c},x_{t-2,c},x_{t-3,c}]`);
    add('sum','Sum within each channel',dyn?T`u_{t,c}=\sum_{r=0}^3 w_{t,c,r}x_{t-r,c}`:T`u_{t,c}=\sum_{r=0}^3 w_{c,r}x_{t-r,c}`);
    add('scale',dyn?'Count the skip and both sets of taps':'Count the skip and four taps',dyn?T`s=\frac{1}{\sqrt{1+4+4}}=\frac{1}{3}`:T`s=\frac{1}{\sqrt{1+4}}=\frac{1}{\sqrt{5}}`);
    add('output','Scale the complete residual sum',T`y_{t,c}=\frac{1}{${dyn?'3':T`\sqrt{5}`}}(x_{t,c}+u_{t,c})`);
    return;
  }
  if(view==='shortconv'){
    const kimi=id==='kimik3'||id==='kimik31',marin=id==='marin535b';
    const x=kimi?'z':'x';
    add(marin?'token0 token1 token2 token3':'tap0 tap1 tap2 tap3','Use a causal four-token window',T`${x}_{t-r,c},\quad r\in\{0,1,2,3\}`);
    add(marin?'tap0 tap1 tap2 tap3':'weight0 weight1 weight2 weight3',marin?'Identity initialization':'Weight channels independently',marin?T`w^{(0)}_{\cdot,c}=[1,0,0,0]`:T`a_{r,c}=w_{r,c}\,${x}_{t-r,c}`);
    add('conv sum','Sum the four contributions',T`u_{t,c}=\sum_{r=0}^3 w_{r,c}\,${x}_{t-r,c}`);
    if(kimi){
      add('silu','Activate each projected path',T`a=${silu}(u)`);
      add('output','L2-normalize only Q and K',T`q=a_Q/\|a_Q\|_2,\quad k=a_K/\|a_K\|_2,\quad v=a_V`);
    }else{
      add('output',marin?'The current tap includes the identity at initialization':'Add the explicit skip',marin?T`y_{t,c}=u_{t,c}`:T`y_{t,c}=x_{t,c}+u_{t,c}`);
      add('buffer','Keep three preceding inputs',T`\mathcal H_t=[x_{t-3},x_{t-2},x_{t-1}]`);
    }
    return;
  }
  if(view==='xsa'){
    add('context','Read the attention context per head',T`y_t=\sum_{j\in\mathcal S_t}a_{tj}v_j`);
    add('self-value','Use the current token’s own value',T`v_t=x_t W_V`);
    add('coefficient','Measure alignment with the self value',T`c_t=\frac{y_t v_t^{\mathsf T}}{v_t v_t^{\mathsf T}+10^{-6}}`);
    add('parallel','Find the parallel component',T`p_t=c_t v_t`);
    add('output','Subtract before headwise gating',T`z_t=y_t-p_t`);
    return;
  }
  if(view==='gated-norm'){
    add('input','Input from the preceding rmsnorm',T`u=${norm}(x)`);
    add('gate-down','Bottleneck the gate path',T`z=uW_d\in\mathbb R^{128}`);
    add('silu','Activate the narrow path',T`a=${silu}(z)`);
    add('gate-up','Restore all channel logits',T`l=aW_u\in\mathbb R^{6144}`);
    add('sigmoid','Compute a gate per channel',T`g=\sigma(l)`);
    add('output','Gate the original normalized features',T`y=u\odot g`);
  }
});
