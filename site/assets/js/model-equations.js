// Supplemental operation equations. The graph and its actual execution plan are authoritative.
(function(root,factory){
 const load=(name,key)=>typeof module==='object'?require('./'+name):root[key];
 const build=factory(load('ffn-math','ffnMath'),load('moe-math','moeMath'),load('depth-math','depthMath'),load('special-math','specialMath'));
 if(typeof module==='object')module.exports=build;else root.modelEquations=build;
})(globalThis,function(ffn,moe,depth,special){
'use strict';
const T=String.raw;
function build({p,m,view,g,plan}){
 const nodes=new Map(g.nodes.filter(n=>!n.inactive&&!n.maskThumbnail&&!n.playbackExcluded).map(n=>[n.id,n]));
 const has=id=>nodes.has(id),desc=id=>has(id)?[nodes.get(id).label,nodes.get(id).sub].filter(Boolean).join(' '):'';
 const stageById=new Map(),rows=[];
 plan.steps.forEach((step,i)=>step.items.forEach(op=>stageById.set(op.node??'*'+op.junction,i)));
 function add(ids,label,tex){
  const keys=ids.split(/\s+/).filter(id=>has(id)||id[0]==='*'&&stageById.has(id));
  if(!keys.length||!tex)return;
  const indices=[...new Set(keys.map(k=>stageById.get(k)).filter(Number.isInteger))].sort((a,b)=>a-b);
  rows.push({keys,label,tex,indices,step:indices[0]??-1});
 }
 const ctx={m,p,view,g,plan,add,has,desc,T,id:m.id};
 if(['mlp','expert','shared-expert','lm-head','norm','parallel-block'].includes(view))ffn(ctx);
 else if(view==='moe'||view==='msa2-visual-moe')moe(ctx);
 else if(view==='overview')overview(ctx);
 else if(['attention','cross-attention','encoder-attention','beam2-local-attention'].includes(view))attention(ctx);
 else {depth(ctx); if(!rows.length)special(ctx)}
 if(view==='attention'||view==='beam2-local-attention'){
  const a=(keys,l,t)=>{const available=keys.split(' ').filter(k=>!rows.some(r=>r.keys.includes(k)));if(available.length)add(available.join(' '),l,t)};
  if(has('input')&&m.id!=='inkling2mini')a('input','Sublayer input',T`X\in\mathbb R^{B\times T\times `+(p.hiddenSize||'d')+'}');
  a('start','Sublayer input',T`X\in\mathbb R^{B\times T\times `+(p.hiddenSize||'d')+'}');
  a('output-proj-merge merge merge-heads head-merge out-merge group result','Merge the head outputs',T`Z=[Z_1|\cdots|Z_H]`);
  a('q-silu-shape-0 k-silu-shape-0 v-silu-shape-0 reshape q-split','Split into heads',T`Q=[Q_1|\cdots|Q_H]`);
  if(m.id.startsWith('kimik3'))a('output','Add the update to the partial sum',T`P'=P+Y`);
  if(m.id==='hunyuanlarge'){
   a('transition','Normalize the preceding block output',T`X_2=N_A(x_1)`);
   a('expert-norm1 expert-norm2','Prepare the expert input',T`X_M=N_M(x_A)`);
   a('moe1 moe2','Apply the expert layer',T`M=\operatorname{MoE}(X_M)`);
   a('*0 *2','Add the attention update',T`x_A=x+A`);
   a('*1 *3','Add the MoE update',T`x'=x_A+M`);
  }
  if(m.id==='minimax01'&&has('state'))a('*0','Modulate the read',T`H=N(Z)\odot\sigma(G)`);
  if(m.id==='pangur'){
   a('v k q sink-keys sink-values','Split token and memory pairs',T`(K,V),\ (K^s,V^s)`);
   a('*0','Combine both sets of values',T`Z=AV+A^sV^s`);
  }
  if(m.id==='pangu2pro'){
   a('global','Rank key positions',T`I_{ij}=\operatorname{Indexer}(q_i,k_j)`);
   a('gather','Gather visible entries',T`(K',V')=(K[\mathcal S_i],V[\mathcal S_i])`);
   a('mod-out','Modulate the merged output',T`Z'=Z+\operatorname{Conv}_{\rm causal}(Z)`);
  }
  if(m.id==='glm53flash'){
   a('split-kv','Separate key and value features',T`U_h=[K_h,V_h]`);
   a('mask','Keep only selected positions',T`s_{ij}=-\infty\quad(j\notin\mathcal S_i)`);
  }
  if(m.id==='glm54'){
   a('query2','Make a fresh query',T`Q_2=C_2^Q W_{UQ}`);
   a('bank-logits','Concatenate before softmax',T`S=[S_1,S_2]`);
   a('prefix-mix local-mix','Read both banks',T`Z_1=A_1V_1,\quad Z_2=A_2V_2`);
  }
  if(m.id==='qwen4max')a('output','Send the result to GR Write',T`X'_r=X_r+w_r y`);
  if(m.id==='beam2')a('return','Return to the residual write',T`X'=\operatorname{Write}(X,Y)`);
 }
 // Inputs, selections and residual writes have their own instants on the player.
 function extra(keys,label,tex){
  const pending=keys.split(' ').filter(k=>stageById.has(k)&&!rows.some(r=>r.keys.includes(k)));
  if(pending.length)add(pending.join(' '),label,tex);
 }
 const d=p.hiddenSize||'d',id=m.id;
 if(view==='moe'){
  extra('input x',id==='commandaplus'?'One shared prenorm token':'One token at the router',T`${id==='commandaplus'?'z':'x'}\in\mathbb R^{${d}}`);
  extra('expert-bias-table','Read the stored expert offsets',T`b=(b_1,\ldots,b_{${p.moe?.experts||'E'}})`);
  extra('residual-input','Keep the incoming residual',T`r\in\mathbb R^{${d}}`);
  extra('output',id==='grok2'?'Return the updated stream':'Return to model width',id==='grok2'?T`r'=r+\operatorname{rmsnorm}\!\left(\frac{D+M}{\sqrt{2}}\right)`:T`y_t\in\mathbb R^{${d}}`);
 }
 if(view==='mla-cache'){
  extra('input','Current hidden state',T`h_t\in\mathbb R^{${d}}`);
  extra('attend','Read cached positions with the current query',T`z_{th}=\sum_{j\in\mathcal S_t}a_{tjh}(c^{KV}_j W_{UV,h})`);
  extra('merge-heads','Merge the expanded values',T`Z=[Z_1|\cdots|Z_H]`);
 }
 if(view==='smebu')extra('load','Count assignments for each expert',T`n_i=\sum_t\mathbf1[i\in I_t],\quad\bar n=\tfrac1E\sum_i n_i`);
 if(view==='mtp-training')extra('source-0 source-1','Pair the current state with the next token',T`(h_t,E[x_{t+1}])`);
 if(view==='embedding-gradient'){
  extra('input','Look up the token',T`e=E[x_t]`);
  extra('*0','Combine live and detached branches',T`e'=0.1e+0.9\operatorname{stopgrad}(e)`);
 }
 if(view==='mamba')extra('input','Read the normalized channels',T`H\in\mathbb R^{B\times T\times ${d}}`);
 if(view==='shortconv'&&id==='inkling1')extra('*0','Add the unfiltered center tap',T`y_t=x_t+\sum_{j=0}^3 w_j\odot x_{t-j}`);
 if(view==='static-shortconv'||view==='dynamic-shortconv'){
  const dyn=view==='dynamic-shortconv';
  extra(dyn?'*1':'*0','Weight each lag independently',dyn?T`p_r=w_{t,c,r}x_{t-r,c}`:T`p_r=w_{c,r}x_{t-r,c}`);
  extra(dyn?'*2':'*1','Add the original channel before scaling',T`v_{t,c}=x_{t,c}+u_{t,c}`);
 }
 if(view==='dsa-indexer'||view==='kpool'){
  extra('input','Hidden states for indexing',id==='mistral4'?T`X\in\mathbb R^{1\times4096\times6144}`:T`X\in\mathbb R^{B\times T\times ${d}}`);
  if(id==='mistral4'){
   extra('q-heads k-head weight-row','32 queries share a single index key',T`Q_i^I\in\mathbb R^{32\times128},\ k_j^I\in\mathbb R^{128}`);
   extra('squeeze','Keep one score per token pair',T`I\in\mathbb R^{1\times4096\times4096}`);
   extra('causal','Exclude future keys before ranking',T`I_{ij}\leftarrow-\infty\quad(j>i)`);
   extra('positions','Map selected IDs to the main attention mask',T`M_{ij}= \begin{cases}0&j\in\mathcal S_i\\-\infty&j\notin\mathcal S_i\end{cases}`);
  }
  extra('relu index-relu','Remove negative dot products',T`\operatorname{ReLU}(d)=\max(0,d)`);
  extra('idx-heads','Split the index queries',T`Q_i^I=[q_{i1}^I|\dots|q_{iH_I}^I]`);
  extra('selected-keys','Gather rows for main attention',T`[K',V']=[K,V][\mathcal S_i]`);
  if(view==='kpool')extra('cache','One pooled key per complete group',T`\bar K\in\mathbb R^{\lfloor T/4\rfloor\times128}`);
 }
 if(view==='dsa-selection'){
  extra('selection-query','Example query at position 9',T`t=9,\quad\mathcal C_t=\{0,\ldots,9\}`);
  extra('ranking','Score the visible positions',T`I_{tj}=\operatorname{Indexer}(x_t,x_j)`);
  extra(g.nodes.filter(n=>n.id.startsWith('candidate-')).map(n=>n.id).join(' '),'Mask later positions',T`I_{9,10}=I_{9,11}=-\infty`);
  extra('gathered-0 gathered-3 gathered-6 gathered-9','Gather four rows for both K and V',T`[K',V']=[K,V][\{0,3,6,9\}]`);
  extra('selection-out','Merge all head outputs',T`Z=[Z_1|\cdots|Z_{64}]`);
 }
 if(view==='qsa'){
  extra('input','Read the four branches',T`h=\operatorname{GRRead}(X)`);
  extra('qkv','Form the query, keys and values',T`(Q,K,V)=\operatorname{Project}(h)`);
  extra('index kv','Rank blocks of the visible context',T`I_{ib}=\operatorname{Indexer}(h_i,b)`);
  extra('output','Send the token update to the write gate',T`X'=\operatorname{GRWrite}(X,Y)`);
 }
 if(/^qwen-(qsa|gdn)-block$/.test(view)){
  extra('input','Four incoming branches',T`X=[x_1;x_2;x_3;x_4]`);
  extra('output','Keep all four updated branches',T`X'=[x'_1;x'_2;x'_3;x'_4]`);
 }
 if(view==='overview'){
  extra('tokens','One ID for each token position',T`(t_1,\ldots,t_T)`);
  if(id==='dsv41'){
   extra('expand','Start four residual streams per token',T`X_t\in\mathbb R^{4\times5120}`);
   extra('decoder-start','Start from the causal encoder state',T`X_{20}=H`);
   extra('decoder-rest','Reuse or recompute the selected indices',T`X_\ell=F_\ell(X_{\ell-1},H),\quad22\le\ell\le40`);
   extra('collapse','Use the last saved read gates',T`h=a_{\rm last}X_{40}`);
  }
 }
 if(view==='msa2-lookahead'){
  extra('*0','Keep the post-attention state for indexing',T`h_n^A=x_n+\Delta_n^A`);
  extra('early-ffn','Continue the main branch',T`\Delta_n^M=F_n^M(N(h_n^A))`);
  extra('*1','Finish layer n',T`x_{n+1}=h_n^A+\Delta_n^M`);
  extra('mid-attn','Mix tokens at the intervening layer',T`\Delta_{n+1}^A=F_{n+1}^A(N(x_{n+1}))`);
  extra('*2','Add the attention result',T`h_{n+1}^A=x_{n+1}+\Delta_{n+1}^A`);
  extra('mid-ffn','Mix channels at the intervening layer',T`\Delta_{n+1}^M=F_{n+1}^M(N(h_{n+1}^A))`);
  extra('*3','Reach the target layer',T`x_{n+2}=h_{n+1}^A+\Delta_{n+1}^M`);
  extra('*4','Write the target attention output',T`h_{n+2}^A=x_{n+2}+\Delta_{n+2}^A`);
 }
 if(view==='beam2-mtp'){
  extra('final main-token','Start from the main model’s four streams',T`(X_{\rm main},t_0),\quad X_{\rm main}\in\mathbb R^{4\times d}`);
  extra('fresh1 fresh2','Reset the streams for each draft step',T`X_j^{(0)}=X_{\rm main}`);
  extra('kv','Retain the first draft keys and values',T`(K_j,V_j)=(K_1,V_1)\quad(j>1)`);
  extra('mlp1 mlp2','Apply the shared draft FFN',T`\Delta_j^M=\operatorname{FFN}_{\rm SiTU\text{-}GLU}(u_j)`);
  extra('readout1 readout2','Read and normalize the draft state',T`h_j=N(\operatorname{Read}(X_j^{\rm out}))`);
  extra('later','Repeat with fresh streams and the latest carry',T`c_j=h_{j-1}W_{\rm carry}\quad(j\ge 3)`);
 }

 if(view==='moe'&&id==='pangusigma')extra('mixer expert-id','Keep the expert lookup independent of the attention result',T`x_t=\operatorname{Attn}_\ell(X)_t,\quad i=T[d,\ell,v_t]`);
 if(['trinity-norm','depth-residual','gated-norm','residual-gate'].includes(view)){
  const k=rows.find(r=>r.keys.includes('output'));
  if(k&&stageById.has('*0')&&!rows.some(r=>r.keys.includes('*0'))){
   k.keys.push('*0');k.indices.push(stageById.get('*0'));k.step=Math.min(...k.indices);
  }
 }
 if(/^(kv-compressor|index-compressor|csa-full)$/.test(view))extra('input','Read normalized hidden states',T`X=N(H)\in\mathbb R^{B\times T\times ${d}}`);
 if(/^csa-(full|reuse|reindex)$/.test(view))extra('group','Regroup the 64 outputs',T`64\times512\longrightarrow8\times4096`);
 if(view==='csa-sharing')extra('layers0 layers1 layers2 layers3 layers4 layers5','Separate encoder and decoder layers',T`\mathcal E=\{1,\ldots,20\},\quad\mathcal D=\{21,\ldots,40\}`);
 if(view==='overview'){
  extra('slots vision-detail','Insert projected patches at image positions',T`X[\mathcal I_{\rm image}]=X_v`);
  extra('block-norm','Normalize streams after the block',T`x'_r=\operatorname{rmsnorm}(x_r)`);
  extra('moe-norm','Normalize before the channel gate',T`u=\operatorname{rmsnorm}(x_A)`);
  if(id==='hy4flash'){
   const on=desc('ngram-add').includes('Add Engram');
   extra('ngram-add',on?'Apply the retrieved update to each stream':'Pass the incoming streams through this layer’s memory slot',on?T`x'_i=x_i+(g_i+b_i)\odot v`:T`X'=X`);
  }
  if(id==='inkling2mini'){
   extra('attnres0-shape-0','Gate each message independently',T`z_r=(1-\tanh f_r)\odot h_r+\tanh(g_r)\odot m_r,\ r\in\{Q,K,V\}`);
   extra('attnres1-shape-0','Gate the previous pass’s FFN message',T`z_M=(1-\tanh f_M)\odot h_M+\tanh(g_M)\odot m_M`);
  }
 }
 if(view==='ngram'){
  if(id==='dsv41'){
   extra('qknorm','Normalize the streams and keys separately',T`\hat q_i=N_i^Q(x_i),\quad\hat k_i=N_i^K(k_i)`);
   extra('block','Pass the updated streams to the next read',T`r=a_{\rm in}X'`);
  }else if(id==='qwen4max'){
   extra('memory','Represent local context with a lookup',T`m_t=E_n[x_{t-n+1:t}]`);
   extra('layer2','Supply memory at the second layer only',T`X_2=F_2(X_1,m)`);
  }
 }
 if(view==='hy-engram')extra('v k-i','One value and a separate key for each stream',T`v=mW_V+b_V,\quad k_i=mW_{K,i}+b_{K,i}`);
 if(view==='kpool')extra('result','Mask nonselected token positions',T`s_{ij}=-\infty\quad(j\notin\mathcal S_i)`);
 if(view==='dsa-indexer'){
  extra('past current','Context tokens and the current query token',T`X_{\le t}=[x_1;\ldots;x_t]`);
  extra('key-cache','Keep one index key per token',T`K^I\in\mathbb R^{B\times S\times128}`);
  extra('output sparse','Compute fresh main attention weights',T`a_{ij}=\operatorname{softmax}_{j\in\mathcal S_i}(s^{\rm main}_{ij})`);
 }
 if(view==='msa2-indexer'){
  extra('index-q-heads index-k-heads','Share the key across 16 heads',T`Q_i^I\in\mathbb R^{16\times128},\quad k_j^I\in\mathbb R^{128}`);
  extra('output','Gather uncompressed main KV rows',T`\mathcal S_i=\bigcup_{b\in\mathcal B_i}\{j\in b:j\le i\}`);
 }
 if(view==='msa2-pooling'){
  extra('keys query','Compare four keys to one learned probe',T`K_b\in\mathbb R^{4\times128},\quad u_\ell\in\mathbb R^{128}`);
  extra('output','Keep one index key per full group',T`4\times128\longrightarrow1\times128`);
 }
 if(view==='msa-training'||view==='msa2-training'){
  extra('input','Read normalized hidden states',T`U=N(X)`);
  extra('updated updates','Use the auxiliary loss to train the indexer',T`g_I=\nabla_{\theta_I}\mathcal L_{\rm index}`);
 }

 // A reused equation occupies its own row at each depth. A parallel operation
 // stays on one row, even when several nodes contribute to it.
 const ordered=view!=='overview'?rows:rows.flatMap(row=>{
   if(row.indices.length<2)return [row];
   return row.indices.map(step=>({...row,step,indices:[step],keys:row.keys.filter(k=>stageById.get(k)===step)}));
 });
 return ordered.sort((a,b)=>a.step-b.step);
}
function attention(x){
 const {m,p,g,view,add,has,desc,id}=x;
 const cross=view==='cross-attention',enc=view==='encoder-attention',ink=id.startsWith('inkling2'),k3=id.startsWith('kimik3');
 const H=p.heads,D=p.headDim||'d_k',G=p.kvHeads||p.numKeyValueHeads||(p.attention==='MQA'?1:H);
 const isMLA=has('qcompress'),ml4=id==='mistral4';
 if(has('delta')||has('recurrence')||has('state')&&has('retention'))return delta(x);
 if(['dsv4','dsv41','pangu2pro','pangur','glm54','hunyuanlarge','glm53flash','hy4','hy4flash','minimaxm4','qwen4max','pangusigma','pangupi'].includes(id))return special(x);
 if(id==='minimax01'&&has('state'))return special(x);
 if(ink){
  const first=desc('input').includes('Direct embedding'), msg=has('message-q');
  add('input',first?'Use the embedding directly':'Share one depth read across Q, K and V',first?T`x=e_t`:T`x=\operatorname{AttnRes}(\mathcal B)`);
  add('input0 input1 input2','Read depth separately for Q, K and V',T`x_r=\operatorname{AttnRes}_r(\mathcal B),\quad r\in\{Q,K,V\}`);
  add('past-q past-k past-v','Read previous-pass messages for Q, K and V',T`m_r=\operatorname{Read}_r(\mathcal B_{\rm prev})`);
  add('message-q message-k message-v','Apply separate forget and message gates',has('input0')?T`x'_r=(1-\tanh f_r)\odot x_r+\tanh(g_r)\odot m_r`:T`x'_r=(1-\tanh f_r)\odot x+\tanh(g_r)\odot m_r`);
  add('input-norm0 input-norm1 input-norm2','Normalize each branch',msg?T`X_r=\operatorname{rmsnorm}_r(x'_r)`:T`X_r=\operatorname{rmsnorm}_r(x_r)`);
  add('input-norm','Normalize the shared input',T`X_Q=X_K=X_V=\operatorname{rmsnorm}(x)`);
 }else if(cross)add('input memory','Read keys and values from the encoder',T`X_Q=X_{\rm dec},\quad X_K=X_V=H_{\rm enc}`);
 else if(p.norm&&!['transformer','gpt1','glm130b','minimax01','talkie1930'].includes(id)&&!p.focusModule&&!p.topology?.includes('block-attnres')&&!['glm53flash','marin535b','qwen3next','muse','museglimmer'].includes(id))add('input','Attention input',p.norm==='RMSNorm'?T`X=\operatorname{rmsnorm}(R)`:T`X=\operatorname{LN}(R)`);
 else add('input','Input at the module boundary',T`X\in\mathbb R^{B\times T\times `+(p.hiddenSize||'d')+'}');
 if(isMLA||k3||ml4)mla(x);
 else {
  const separated=cross||ink;
  const proj=separated?T`Q=X_QW_Q,\ K=X_KW_K,\ V=X_VW_V`:T`Q=XW_Q,\ K=XW_K,\ V=XW_V`;
  add('q k v q-proj k-proj v-proj q-projection k-projection v-projection','Project queries, keys and values',['gpt1','gpt2','opt','glm45','gptoss'].includes(id)?T`[Q,K,V]=XW_{QKV}+b_{QKV}`:proj);
  if(id==='marin535b')add('k-conv','Mix nearby keys',T`K'_{t,c}=\sum_{r=0}^{3}w_{r,c}K_{t-r,c}`);
  if(ink||id==='inkling1'){
   const dyn=desc('kv-conv1').includes('Dynamic');
   add('kv-conv1 kv-conv2 kvconv1 kvconv2','Local mixing on K and V',dyn?
      T`y_t=\frac{1}{3}\left(x_t+\sum_{r=0}^3(w_r+d_{t,r})\odot x_{t-r}\right)`:
      T`y_t=${ink?T`\frac{1}{\sqrt{5}}`:''}\left(x_t+\sum_{r=0}^3w_r\odot x_{t-r}\right)`);
  }
  add('q-shape-0 k-shape-0 v-shape-0 q-split k-split v-split q-projection-shape k-projection-shape v-projection-shape kv-conv1-shape-0 kv-conv2-shape-0','Split projections into heads',id==='inkling1'?T`H_Q=64,\quad H_{KV}^{\rm SWA}=16,\quad H_{KV}^{\rm GA}=8`:H&&G&&H%G===0?T`h=1,\dots,`+H+T`,\quad g(h)=`+(H===G?'h':G===1?'1':T`\lceil h/`+(H/G)+T`\rceil`):T`Q=[Q_1|\cdots|Q_H]`);
  let normName=id==='commandrplus'?'LN':/gain-free|no gain/i.test(desc('q-norm'))?'rms':'rmsnorm';
  let normids='q-norm k-norm qknorm0 qknorm1'+(/norm/i.test(desc('q-shape-1'))?' q-shape-1 k-shape-1':'');
  add(normids, id==='minimaxm2'?'Normalize across the projection width':(id==='beam'||id==='qwen3')?'Per-head rmsnorm · gains shared across heads':'Normalize Q and K',T`Q\leftarrow\operatorname{`+normName+T`}_Q(Q),\ K\leftarrow\operatorname{`+normName+T`}_K(K)`);
  if(id==='grok1'||id==='grok2')add('rope0 rope1','Set the rotary base from the released model',T`\omega_r=\theta^{-2r/128},\quad\theta=`+(id==='grok1'?'10{,}000':'208{,}533{,}496'));
  add('rope0 rope1 q-rope k-rope q-rot k-rot q-position k-position','Rotate the positional channels',T`q_i\leftarrow R_iq_i,\qquad k_j\leftarrow R_jk_j`);
  add('q-gain','Learn one scale per query head',T`q_{i,h}\leftarrow g_h q_{i,h}`);
  if(ink){
   add('q-clip k-clip','Clip Q after scaling and K directly',T`q'=C(g_h\odot q),\quad k'=C(k)`);
   add('q-clip k-clip','Cap each head at √512',T`C(u)=u\min\!\left(1,\frac{\sqrt{512}}{\|u\|_2+10^{-6}}\right)`);
   add('v-norm','Normalize V without a gain',T`v'=\frac{v}{\sqrt{\operatorname{mean}(v^2)+\epsilon}}`);
   add('q-scale relative-scale','Compute the global position scale',T`\tau_i=1+0.1\ln\max\!\left(1,\frac{i+1}{8192}\right)`);
   add('q-scale','Scale Q after clipping',T`q_i\leftarrow \tau_iq'_i`);
   add('relative-scale','Scale the relative features after clipping',T`c_i\leftarrow \tau_i c_i`);
   add('relative-proj','Project 16 relative coefficients per head',T`u_i=(X_Q W_r)_i`);
   add('relative-clip','Apply a learned scale before the cap',T`v=g\odot u_i,\quad c_i=v\min\!\left(1,\frac{8}{\|v\|_2+10^{-6}}\right)`);
  }
  const qFactor={muse:'5.473006',museglimmer:'3.87',beam:T`\left(1+\frac{i+1}{2048}\right)^{0.1}`,marin535b:T`s,\ s\in\{1.3,1.48,1.66\}`}[id];
  if(qFactor)add('q-scale','Rescale the query',T`q_i\leftarrow q_i\cdot `+qFactor);
  if(id==='beam2'){
   add('qk','Compare query and key',T`L_h=Q_hK_g^{\mathsf T}`);
   add('scale','Score scale undisclosed',T`S_h=L_h/s`);
  }else{
   let score=T`S_h=Q_h K_g^{\mathsf T}`;
   if(id==='chinchilla'||id==='gopher')score=T`s_{ij}\propto(q_i+u)^\top k_j+(q_i+v)^\top W_R r_{i-j}`;
   else if(['glam','lamda','gshard'].includes(id))score=T`s_{ij}=c\,q_i^\top k_j`+(id==='gshard'?'':T`+b_{i-j}`);
   else if(id==='switch')score+=cross?'':T`+B_{\rm rel}`;
   else if(id==='inkling1')score=p.inkGlobal?T`S_{i,h}=\tau_i q_{i,h}K_g^{\mathsf T}/128`:score+'/128';
   else if(id!=='gptneo')score+=T`/\sqrt{`+D+'}';
   add('scores','Measure query–key similarity',score);
   if(id==='inkling1'&&p.inkGlobal)add('scores','Scale Q and bias for long contexts',T`\tau_i=1+0.1\ln\max(1,(i+1)/128000)`);
   add('relative-bank','Mix the learned profiles for this query',T`b_{i,\delta}=\sum_{r=1}^{16}c_{i,r}B_{r,\delta}`);
   if(id==='inkling1')add('relative','Mix the learned profiles for this query',T`b_{i,\delta}=\sum_{r=1}^{16}c_{i,r}B_{r,\delta}`);
   const L=id==='inkling1'&&!p.inkGlobal?512:1024;
   add('relative','Add bias over '+L.toLocaleString('en-US')+' distances',T`s_{ij}\leftarrow s_{ij}+\mathbf1[0\le i-j<${L}]\,`+(id==='inkling1'&&p.inkGlobal?T`\tau_i `:'')+T`b_{i,i-j}`);
   add('softcap','Bound the logits',T`S\leftarrow30\tanh\!\left(\frac{S}{30}\right)`);
   add('temperature','Scale by context length',T`S_i\leftarrow S_i\max(1,\ln(\max(i,1))/\ln 1024)`);
  }
 }
 const sink=has('sink');
 const local=p.window||p.attentionWindow;
 const dynamic=/select|sparse|index/i.test(desc('mask'))||has('indexer');
 const mask=enc||cross?T`j\in\mathcal S_{\rm source}`:dynamic?T`j\in\mathcal S_i,\quad j\le i`:id==='glm130b'?T`j\in\mathcal S_{\rm context}\cup\mathcal S_{\rm prefix}`:has('mask-choice')||id==='inkling1'||id==='gptneo'?T`j\le i\quad\text{(local layers also require }i-j<w\text{)}`:local&&Number.isFinite(local)?T`0\le i-j<`+local:T`j\le i`;
 add('mask mask-choice mask-ga mask-swa','Visible keys · mask the rest with −∞',mask);
 add('indexer topk selected gather-kv','Select causal positions',T`\mathcal S_i=\operatorname{TopK}_{j\le i}(I_{ij})`);
 add('sink','Include one logit with no value',ink?T`b_{i,h}=(X_Q W_{\rm sink})_{i,h}`:T`b_{i,h}=b_h`);
 add('softmax',sink?'Normalize with the sink in the denominator':'Normalize each query row',sink?T`a_{ij}=\frac{\exp s_{ij}}{\exp b_{i,h}+\sum_{t\in\mathcal S_i}\exp s_{it}}`:T`A_h=\operatorname{softmax}_{\rm row}(S_h+M)`);
 add('av values weighted','Weight token values by query–key affinity',T`Z_h=A_hV_g,\quad z_{i,h}=\sum_{j\in\mathcal S_i}a_{ij,h}v_{j,g}`);
 add('output-norm','Normalize each context head',T`Z_h\leftarrow\operatorname{rms}(Z_h)`);
 add('k-select v-select','Select half of the stored KV heads',T`K'=K_{\mathcal H},\quad V'=V_{\mathcal H},\quad |\mathcal H|=6`);
 add('gate-proj gate-projection head-gate-proj'+(ink?' gate':''),'Project the gating signal',ink?T`G=X_Q W_G`:id==='beam'?T`G_h=XW_{G,h}+b_h`:T`G=XW_G`);
 add('sigmoid gate-activation gate-sigmoid'+(ink?'':' gate'),'Open each gate with a sigmoid',T`P=\sigma(G)`);
 add('xsa','Remove the component along the current value',T`z'_i=z_i-\frac{z_i^\top v_i}{\|v_i\|^2+10^{-6}}v_i`);
 if(has('gate-scale'))add('gate-scale','Scale the head gate',T`P\leftarrow 2P`);
  if(['gate','gate-activation','gate-sigmoid','sigmoid'].some(has))add('*0 gated','Apply the output gate',T`Z\leftarrow Z\odot P`);
 add('out-merge output-proj-merge context-merge merge','Merge the context heads',T`Z=\operatorname{Concat}_h(Z_h)`);
 add('out output-proj o-projection','Project back to the stream',['gpt1','gpt2','opt','gptneo','gptoss'].includes(id)?T`Y=ZW_O+b_O`:T`Y=ZW_O`);
 if(k3)add('output','Accumulate the new update',T`P'\leftarrow P+Y`);
}

function mla({id,add,has,desc,p}){
 const k3=id.startsWith('kimik3'),ml4=id==='mistral4';
 if(ml4){
  add('q-heads','Split the query projection',T`Q=[Q_1|\cdots|Q_{64}]`);
  add('q','Project queries directly',T`Q=XW_Q`);
  add('ssmax index-ssmax','Learn separate position scales per head',T`q_{i,h}\leftarrow (a_h\ln(i+1)+b_h)\,q_{i,h}`);
  add('q-position k-position','Rotate positional channels with learned frequencies',T`(q_i^R,k_j^R)\leftarrow(R_i q_i^R,R_j k_j^R)`);
  add('q-nope','Skip the rotary transform',T`R_i=I`);
  add('index-reuse','Reuse positions, not attention weights',T`\mathcal S_i^{(\ell)}=\mathcal S_i^{(s)}`);
  add('yoco-read','Read the earlier KV cache',T`(C^{KV},K^R)_\ell\leftarrow(C^{KV},K^R)_s`);
  add('index-q index-kw','Build the indexer separately',T`Q^I=\operatorname{LN}(X)W^I_Q,\quad K^I=\operatorname{LN}(XW^I_K)`);
  add('qk','Score the selected keys',T`S_h=\gamma_{\rm YaRN}Q_hK_h^\top/\sqrt{128}`);
 }else{
  add('qcompress q-down','Compress the query',T`C^Q=XW_{DQ}`);
  add('qnorm q-norm','Normalize the query bottleneck',T`C^Q\leftarrow\operatorname{rmsnorm}(C^Q)`);
  add('qup q-up','Expand queries per head',k3?T`Q_h=C^QW_{UQ,h}`:T`[Q^C_h,Q^R_h]=C^QW_{UQ,h}`);
  add('kpos','Share a positional key across heads',T`K^R=XW_{KR}`);
  add('krope','Rotate the shared positional key',T`k_j^R\leftarrow R_j k_j^R`);
  add('qrope','Rotate the query position channels',T`q_i^R\leftarrow R_i q_i^R`);
  add('qconcat kconcat','Join content and position',T`Q_h=[Q^C_h,Q^R_h],\ K_h=[K^C_h,K^R]`);
  let y={dsv2:'0.0707\\ln40',dsv3:'0.1\\ln40',kimik2:'0.1\\ln32'}[id];
  if(y)add('scores','Long-context YaRN scale · released config',T`s=(1+`+y+T`)^2/\sqrt{192}`);
  add('scores','Compare queries and keys',k3?T`S_h=Q_hK_h^\top/\sqrt{192}`:'S_h='+(y?'s':'')+T`(Q_h^C K_h^{C\top}+Q_h^R K^{R\top})`+(y?'':T`/\sqrt{`+((p.qkNopeDim||128)+(p.qkRopeDim||64))+'}'));
 }
 add('kvcompress kv-down','Compress keys and values jointly',k3?T`[C^{KV},K^S]=XW_{DKV}`:ml4?T`[C^{KV},K^R]=XW_{DKV}`:T`C^{KV}=XW_{DKV}`);
 add('kvnorm kv-norm','Normalize the KV bottleneck',T`C^{KV}\leftarrow\operatorname{rmsnorm}(C^{KV})`);
 add('kvup-shape-0 kv-up-shape-0 kv-heads','Unpack the multi-head projection',T`U=[U_1|\dots|U_H]`);
 add('kvup-shape-1 kv-up-shape-1 split-kv k-content','Separate content keys from values',T`U_h=[K_h^C|V_h]`);
 add('kvup kv-up','Recover key content and values',T`[K_h^C,V_h]=C^{KV}W_{UKV,h}`);
 add('k','Append the shared key channels',k3?T`K_h=[K_h^C,K^S]`:T`K_h=[K_h^C,K^R]`);
}
function delta({add,id,has}){
 const gdn=id==='qwen3next';
 add('qkvz','Pack projections before splitting',T`[Q,K,V,Z]=XW_{QKVZ}`);
 add('ba','Compute write and decay logits',T`[b,a]=XW_{ba}`);
 add('proj-Q proj-K proj-V q-proj k-proj v-proj','Project token features',T`Q=XW_Q,\ K=XW_K,\ V=XW_V`);
 add('conv q-conv k-conv v-conv','Filter each channel over time',T`u'_{t,c}=\sum_{j=0}^3 w_{j,c}u_{t-j,c}`);
 add('silu q-silu k-silu v-silu','Activate the filtered projections',T`\operatorname{SiLU}(u)=u\odot\sigma(u)`);
 add('qk-norm qk-unit q-l2 k-l2','Normalize each query and key',T`\hat u=u/\|u\|_2,\quad u\in\{q,k\}`);
 add('beta-act write-sigmoid'+(id.startsWith('kimi')?' beta':''),'Set the write strength per head',T`\beta_t=\sigma(b_t)`);
 add('decay decay-scale bound',gdn?'Scalar log decay per head':'Bound log decay per key channel',gdn?T`g_t=-e^A\operatorname{softplus}(a_t+b_{\rm dt})`:T`g_t=-5\sigma(e^A\odot z_t)`);
 add('state delta recurrence','Decay the previous memory',gdn?T`\bar S_t=e^{g_t}S_{t-1}`:T`\bar S_t=\operatorname{diag}(e^{g_t})S_{t-1}`);
 add('state delta recurrence','Correct its prediction and read the updated state',T`S_t=\bar S_t+\beta_t\hat k_t(v_t-\bar S_t^\top\hat k_t)^\top`);
 add('state delta recurrence','Query the new state',T`o_t=S_t^\top\hat q_t/\sqrt{128}`);
 add('gated output-norm','Normalize each output head',T`u_t=\operatorname{rmsnorm}(o_t)`);
 add('z-gate gate-sigmoid output-gate','Compute the output gate',gdn?T`P=\operatorname{SiLU}(Z)`:T`P=\sigma(G)`);
 add('*0','Modulate the normalized state read',T`H=U\odot P`);
 add('output-proj d-out','Project back to the stream',T`Y=\operatorname{Concat}_h(H_h)W_O`);
}
function overview({m,p,g,id,add,has,desc,plan}){
 if(p.kind==='unknown'||has('unknown'))return;
 const parallel=p.topology==='parallel',mhc=has('attn-mix')||has('merge-0')||has('carry'),attnres=has('attnres0'),n=id==='talkie1930'?'rms':p.norm==='RMSNorm'?'rmsnorm':p.norm==='LayerNorm'?'LN':'Norm';
 const norm=x=>T`\operatorname{`+n+'}('+x+')';
 const embedScale={grok1:T`\sqrt{6144}`,grok2:T`\sqrt{8192}`,trinitylarge:T`\sqrt{3072}`,minicpm1:'12'};
 const logitScale={palm:T`\frac{1}{\sqrt{18432}}`,grok1:T`\frac{1}{\sqrt{3}}`,grok2:T`\frac{1}{2}`,
  commandr:T`\frac{1}{16}`,commandrplus:T`\frac{5}{6}`,commandr7b:T`\frac{1}{4}`,commanda:T`\frac{1}{4}`,
  commandaplus:'1',muse:T`\frac{1}{\sqrt{32}}`,museglimmer:T`\frac{1}{\sqrt{26}}`};
 const lookup=T`e_t=E[\mathrm{id}_t]`,A=T`A=\operatorname{Attn}(X_A)`,M=T`M=\operatorname{`+(/MoE|expert/i.test(desc('ffn'))?'MoE':'FFN')+'}(X_M)';
 const residual=(i,title,expr)=>add('*'+i,title,expr);
 add('embedding embed','Look up each token',lookup);
 if(has('position')){
  add('position','Look up absolute positions',T`p_t=P[t]`);
  residual(0,'Combine the two embeddings',T`x_t=e_t+p_t`);
 }
 if(embedScale[id])add('embedding-scale','Scale the embedding','x_0=e\\cdot '+embedScale[id]);
 add('embedding-norm embed-norm','Normalize only the initial embedding',/gain-free/i.test(desc('embed-norm'))||id==='talkie1930'?T`x_0=\operatorname{rms}(e)`:T`x_0=\operatorname{rmsnorm}_{\rm emb}(e)`);
 add('egs','Reduce embedding gradients',T`x=0.1e+0.9\operatorname{stopgrad}(e)`);
 if(has('enc-attn')){
  add('input targets','Embed source and shifted targets',id==='transformer'?T`x_i=\sqrt{512}\,E[t_i]+\operatorname{PE}(i)`:lookup);
  add('enc-attn','Read across the source sequence',T`Z=\operatorname{Attn}(Q_X,K_X,V_X)`);
  add('dec-attn','Restrict the decoder to its prefix',T`Z_i=\operatorname{Attn}(q_i,K_{\le i},V_{\le i})`);
  add('cross','Read the encoder memory',T`Z=\operatorname{Attn}(Q_{\rm dec},K_{\rm enc},V_{\rm enc})`);
  add('enc-ffn dec-ffn','Transform each position',T`Y_t=\operatorname{FFN}(X_t)`);
  add('memory','Pass the encoder output to the decoder',T`H_{\rm enc}=X_L^{\rm enc}`);
  if(id==='transformer')add('enc-norm dec-norm cross-norm enc-out dec-out','Normalize after the merge',T`y=\operatorname{LN}(x+F(x))`);
  if(id==='switch')add('enc-attn-norm dec-attn-norm enc-ffn-norm cross-norm dec-ffn-norm enc-final-norm dec-final-norm','Scale each token before reading',T`u=\operatorname{rmsnorm}(x)`);
  add('*0 *1 *2 *3 *4','Add the branch update',T`z=x+\Delta`);
 }else if(id==='glm54'){
  add('prelude','Run the first 26 layers',T`x_0=F_{1:26}(e)`);
  for(const i of [1,2]){
   const a=i-1;
   add('pass-input'+i,'Enter the same 28-layer core',T`h_`+i+'=F_{27:54}(x_'+a+')');
   add('attn-norm'+i+' attention'+i+' *'+2*a,'Update the token representation',T`z=x+\operatorname{MLA}(N_A(x))`);
   add('mlp-norm'+i+' mlp'+i+' *'+(2*a+1),'Write the channel update',T`x'=z+\operatorname{MoE}(N_M(z))`);
   add('gate-norm'+i+' gate-linear'+i+' gate-sigmoid'+i,'Compute a gate from the pass input',T`\beta_`+i+T`=\sigma(\operatorname{Linear}_`+i+'('+norm('x_'+a)+'))');
   add('gate'+i,'Damp the complete pass '+i,'x_'+i+'=x_'+a+'+\\beta_'+i+'(h_'+i+'-x_'+a+')');
  }
  add('coda','Run the final 24 layers',T`x_L=F_{55:78}(x_2)`);
 }else if(id==='qwen4max'){
  add('layer1 layer2 layer3','Update the recurrent state',T`S_t=\operatorname{GDN}(S_{t-1},x_t)`);
  add('layer4','Read selected micro-blocks',T`z_i=\sum_{j\in\mathcal S_i} a_{ij}v_j`);
  add('ngram','Look up a local pattern at layer 2',T`m_t=E_n[x_{t-n+1:t}]`);
  add('repeat','Repeat three GDN layers and one QSA layer',T`X'=F_{\rm QSA}\circ F_3\circ F_2\circ F_1(X)`);
  add('read-head','Read four streams for prediction',T`h=\tfrac14\sum_{r=1}^{4}G_r\odot \hat X_r`);
 }else if(id==='dsv41'){
  add('swa swa-2 enc enc-last','Build a causal encoder representation',T`X_\ell=F_{\ell,\rm causal}(X_{\ell-1})`);
  add('engram engram-15','Retrieve a local pattern',T`m_t=E[\operatorname{hash}(x_{t-n+1:t})]`);
  add('encoder-out','Make the final encoder state available',T`H=\operatorname{Enc}_{\rm causal}(X)`);
  add('full','Generate the main cache from encoder states',T`C_\ell=\operatorname{KV}_\ell(H)`);
  add('sharing','Keep main KV across a sharing group',T`C_\ell=C_{\rm source}`);
 }else if(attnres){
  const kimi=id.startsWith('kimik'),first=/read embedding/i.test(desc('attnres0'));
  const split=!kimi&&/global/i.test(desc('attention')),gate=has('attnres0-shape-0');
  add('depth-bank','Keep the embedding and completed blocks',T`\mathcal B_b=[x_0;B_1;\ldots;B_{b-1}]`);
  add('block-input','Start at zero or carry a partial block',T`P_b=\sum_{s\in b,\ s<r}\Delta_s`);
  if(first)add('attnres0','Use the first embedding directly',T`h_A=x_0`);
  else add('attnres0','Include a partial sum only when nonempty',T`S_A=[\mathcal B_b;P_{\rm optional}]`);
  add('attnres1','Let the FFN read the attention write',T`S_M=[\mathcal B_b;P']`);
  const readKeys=first?'attnres1':'attnres0 attnres1';
  add(readKeys,kimi?'Normalize keys and keep raw values':'Normalize both keys and values',kimi?T`K_j=g_r\odot\operatorname{rms}(S_j),\ V_j=S_j`:T`K_j=V_j=\operatorname{rms}(S_j)`);
  add(readKeys,split?'Separate Q, K, V and FFN depth queries':'One learned query per sublayer read',kimi?T`h_r=\operatorname{softmax}(w_rK^\top)V`:T`h_r=\operatorname{softmax}(w_rK^\top/\sqrt{${p.hiddenSize}})V`);
  add('norm0',gate?'Normalize after message gating':split?'Normalize each depth read':'Normalize the shared attention read',gate?T`X_r=\operatorname{rmsnorm}_r(z_r)`:split?T`X_r=\operatorname{rmsnorm}_r(h_r)`:T`X_A=\operatorname{rmsnorm}_A(h_A)`);
  add('norm1','Normalize the channel mixer read',gate?T`X_M=\operatorname{rmsnorm}_M(z_M)`:T`X_M=\operatorname{rmsnorm}_M(h_M)`);
  add('attention','Compute the token update',split||gate?T`A=\operatorname{Attn}(X_Q,X_K,X_V)`:/delta/i.test(desc('attention'))?T`A=\operatorname{KDA}(X_A)`:A);
  add('ffn','Compute the channel update',M);
  add('output-conv0 output-conv1','Filter the branch before writing',T`\Delta_t=\frac{1}{\sqrt{5}}\left(u_t+\sum_{r=0}^3w_r\odot u_{t-r}\right)`);
  residual(0,'Accumulate the attention write',kimi?T`P'=P+A`:T`P'=P+\Delta_A`);
  residual(1,'Accumulate the FFN write',kimi?T`P''=P'+M`:T`P''=P'+\Delta_M`);
  add('block-end boundary','Store a sum only at the block boundary',T`B_b=\sum_{\ell\in b}(\Delta_\ell^A+\Delta_\ell^M)`);
  add('all-sources','Read the embedding and completed blocks',T`\mathcal B=[x_0;B_1;\dots;B_N]`);
  add('final-attnres','Use a separate final query over completed sources',kimi?T`x_L=\operatorname{softmax}(w_{\rm out}K^\top)V`:T`x_L=\operatorname{softmax}(w_{\rm out}K^\top/\sqrt{${p.hiddenSize}})V`);
  add('previous-messages','Read messages from the preceding pass',T`m_r=\operatorname{Read}_r(B_A^{p-1},B_B^{p-1})`);
 }else if(mhc){
  add('expand streams','Carry four streams per token',T`X\in\mathbb R^{4\times d}`);
  add('attn-read ffn-read read-0 read-1 read','Read a mixture of streams',T`h=\sum_j a_j X_j`);
  add('attn-norm ffn-norm pre ffn-pre norm1 norm2','Normalize the read','u='+norm('h'));
  add('attention','Mix token information',A);
  add('ffn','Mix channels',M);
  add('post ffn-post post-0 post-1','Normalize the update','u='+norm('F(h)'));
  add('write ffn-write write-0 write-1 attn-write','Broadcast the sublayer output',T`\Delta_i=c_i u`);
  add('attn-merge ffn-merge merge-0 merge-1 add ffn-add','Mix the carry paths and write the update',T`X'_i=\sum_j B_{ij}X_j+c_i u`);
  add('head-read readout merge','Combine the final streams',T`x_L=\sum_j w_j X_j`);
 }else if(parallel){
  add('norm1','Read the same incoming state',id==='gptneox'?T`X_A=\operatorname{LN}_A(x),\ X_M=\operatorname{LN}_M(x)`:'X_A=X_M='+norm('x'));
  add('attention-ffn attention ffn','Run both branches in parallel',T`A=\operatorname{Attn}(X_A),\ M=\operatorname{FFN}(X_M)`);
  if(has('attention-ffn'))residual(0,'Write both branches together',T`y=x+A+M`);
  else {residual(0,'Combine the branch updates',T`u=A+M`);residual(1,'Add the incoming stream',T`y=x+u`)}
 }else if(id==='beam'){
  depth({m,p,view:'overview',add,has,T});
 }else if(id==='beam2'){
  add('init final-streams','Keep four unit-length streams',T`\|x_r\|_2=1,\ r=1,\dots,4`);
  add('attention','Interleave local and global attention',T`Z_i=\sum_{j\in\mathcal S_i}a_{ij}v_j`);
  add('attn-read moe-read','Read across streams',T`h=\operatorname{Read}(X)`);
  add('attn-write moe-write','Rotate each stream · schematic',T`x'_r=\mathcal R_r(x_r,h),\quad\|x'_r\|_2=\|x_r\|_2`);
  add('ffn','Channel mixer · exact MoE locations unpublished',T`M=\operatorname{FFN}(X_M)`);
 }else if(id.startsWith('nemotron')){
  for(const node of g.nodes){
   if(node.id.startsWith('norm-'))add(node.id,'Read the current state','X='+norm('x'));
   if(node.id.startsWith('mamba'))add(node.id,'Update and read a recurrent state',T`s_t=\bar A_t s_{t-1}+\bar B_t u_t`);
   if(/^(moe|ffn)/.test(node.id))add(node.id,'Transform one token at a time',T`M_i=F(X_i)`);
   if(/^(run|pair)-/.test(node.id))add(node.id,'Execute the indicated sublayers in order',T`x_{k+1}=x_k+F_k(N_k(x_k))`);
  }
  add('attention','Read the causal context',A);
  add('*0 *1 *2 *3 *4','Merge a single mixer update',T`x'=x+F(X)`);
 }else if(id==='minimax01'){
  add('attention-norm ffn-norm','Normalize the stream',T`X=\operatorname{rmsnorm}(x)`);
  add('attention ffn','Apply this sublayer',T`u=F(X)`);
  add('attention-scale ffn-scale','Scale the skip connection',T`\alpha=(2\cdot80)^{\frac{1}{4}}\approx3.5566`);
  add('*0 *1','Combine the paths',T`y=(2\cdot80)^{\frac{1}{4}}X+u`);
 }else{
  const post=['gpt1','glm130b'].includes(id),sandwich=p.normPlacement==='sandwich';
  if(!post){
   add('attn-pre attention-norm attn-norm attn-norm-in prenorm0 norm1','Read the attention input',id==='muse'||id==='museglimmer'?T`X_A=(1+g_A)\odot\operatorname{rms}(x)`:'X_A='+norm('x'));
   add('moe-pre mlp-pre ffn-norm mlp-norm moe-norm-in prenorm1 expert-norm1 norm2','Read the channel mixer input',id==='muse'||id==='museglimmer'?T`X_M=(1+g_M)\odot\operatorname{rms}(x_A)`:'X_M='+norm('x_A'));
  }
  add('attention attn1 attn2','Mix tokens',post?T`A=\operatorname{Attn}(x)`:A);
  add('ffn moe1 moe2','Mix channels',post?T`M=\operatorname{FFN}(x_A)`:M);
  add('sconv0 sconv1 attn-conv moe-conv','Filter the update locally',(id==='marin535b'?'y_t=':'y_t=u_t+')+T`\sum_{j=0}^{3} w_j\odot u_{t-j}`);
  add('embed-gate attn-gate moe-gate final-gate','Gate the normalized channels',T`u'=u\odot\sigma(\operatorname{SiLU}(uW_d)W_u)`);
  if(sandwich&&id!=='muse')add('postnorm0 postnorm1 attn-post mlp-post moe-post attn-norm-out moe-norm-out','Normalize the update before merging','u='+norm('F(X)'));
  const i=has('position')?1:0;
  if(post){
   add('skip-0 skip-1','Scale the skip path',T`\alpha=\sqrt{2N}`);
   residual(i,'Merge the attention update',id==='glm130b'?'z_A=\\alpha x+A':'z_A=x+A');
   residual(i+1,'Merge the FFN update',id==='glm130b'?'z_M=\\alpha x_A+M':'z_M=x_A+M');
   add('norm1','Normalize the sum','x_A='+norm('z_A'));add('norm2','Normalize after the FFN','y='+norm('z_M'));
  }else if(id==='muse'){
    add('attn-post','Use a gain-free attention write',T`h_A=\operatorname{rms}(A)`);
    add('moe-post','Apply gain before the output norm',T`h_M=\operatorname{rms}((1+g)\odot M)`);
    add('attn-beta moe-beta','Learn the write coefficient',T`\beta=\sigma\!\left(\frac{u}{0.3}\right)`);
    add('attn-alpha moe-alpha','Derive the carry coefficient',T`\alpha=\sqrt{\max(1-\beta^2,10^{-3})}`);
    add('*0 *1','Mix the two branches by channel',T`x'=\alpha\odot x+\beta\odot h`);
  }else if(id==='talkie1930'){
    add('attn-gain *0','Scale the attention write',T`x_A=x+a_\ell A`);
    add('mlp-gain *1','Scale the FFN write',T`x_M=x_A+b_\ell M`);
    add('embed-skip *2','Reinject the initial embedding',T`y=x_M+s_\ell e_0`);
  }else if(id==='trinitylarge'){
    residual(i,'Write the normalized attention output',T`x_A=x+g_A\odot\operatorname{rms}(A)`);
    residual(i+1,'Write the normalized MoE output',T`y=x_A+g_M\odot\operatorname{rms}(M)`);
  }else if(id==='minicpm1'){
    add('attention-scale ffn-scale','Scale each branch',T`s=\frac{1.4}{\sqrt{40}}`);
    add('*0 *1','Add the scaled update',T`x'=x+\frac{1.4}{\sqrt{40}}\,F(X)`);
  }else if(id==='pangupi'){
    residual(0,'Include the augmented shortcut',T`x_A=x+A+\sum_j T_j(X_A)`);residual(1,'Add the SIAF update',T`y=x_A+M`);
  }else if(id==='hunyuanlarge'){
    add('*0 *2','Write the attention result',T`x_A=x+A`);
    add('*1 *3','Write the expert output',T`y=x_A+M`);
    add('expert-norm2','Normalize before routing','X_M='+norm('x_A'));
  }else{
    const filtered=id==='inkling1'||id==='marin535b';
    residual(i,'Add the token update',filtered?T`x_A=x+\operatorname{ShortConv}(A)`:sandwich?'x_A=x+u_A':'x_A=x+A');
    residual(i+1,'Add the channel update',filtered?T`y=x_A+\operatorname{ShortConv}(M)`:sandwich?'y=x_A+u_M':'y=x_A+M');
  }
 }
 add('finalnorm final-norm','Normalize the final read','H='+norm('x_L'));
 add('head-weight head-gain','Scale the readout weight',T`W'_{\rm out}=g W_{\rm out}`);
 add('head-scale','Scale the readout input',id==='inkling1'?T`H\leftarrow \frac{1}{24}H`:T`H\leftarrow \frac{1}{9}H`);
 add('head lm-head','Project to vocabulary logits',id==='talkie1930'?T`L=H W'_{\rm out}{}^{\mathsf T}`:T`L=HW_{\rm out}`);
 if(logitScale[id])add('logit-scale','Apply a fixed logit multiplier','L\\leftarrow L\\cdot('+logitScale[id]+')');
 const cap=id==='grok2'?50:id.startsWith('muse')?20:30;
 add('softcap final-softcap','Bound output logits',T`L\leftarrow ${cap}\tanh\!\left(\frac{L}{${cap}}\right)`);
}
return build;
});
