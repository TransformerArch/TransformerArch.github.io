(function(root,fn){if(typeof module==='object')module.exports=fn;else root.specialMath=fn})(globalThis,function(ctx){
'use strict';
const {add,id,p,view,desc,has,T}=ctx;
const sparse=T`\mathcal S_i=\operatorname{TopK}_{j\le i}(I_{ij})`;
const read=T`z_{i,h}=\sum_{j\in\mathcal S_i}a_{ij,h}v_{j,h}`;
const prob=T`A=\operatorname{softmax}_{\rm row}(S+M)`;
const out=T`Y=\operatorname{Concat}_h(Z_h)W_O`;
const latent=T`C^Q=\operatorname{rmsnorm}(XW_{DQ})`;
const ss=T`q^I_{i,h}\leftarrow(a_h\ln(i+1)+b_h)q^I_{i,h}`;
if(view==='attention'||/^csa-(full|reuse|reindex)$/.test(view)){
 switch(id){
 case 'pangusigma':
  add('path-Q path-K path-V','Project token features',T`Q=XW_Q,\quad K=XW_K,\quad V=XW_V`);
  add('score','Compare each query with its keys',T`S\propto QK^\top`);
  add('prob','Mask and normalize',prob);
  add('values','Mix values',T`Z=AV`);add('out','Project the context',out);break;
 case 'pangupi':
  add('mix','Project Q, K and V',T`Q=XW_Q,\quad K=XW_K,\quad V=XW_V`);
  add('scores','Apply rotary positions before scoring',T`s_{ij}\propto(R_iq_i)^\top (R_j k_j)`);
  add('value','Mix token values',T`Z=\operatorname{softmax}(S+M)V`);
  add('project','Project the attention context',T`\operatorname{MSA}(X)=\operatorname{Concat}_h(Z_h)W_O`);
  add('shortcut expand','Learn bottleneck shortcuts per token',T`T_r(x)=\phi(xW_{r,\rm down})W_{r,\rm up}`);
  add('sum','Combine the paths · Eq. 4',T`y=x+\operatorname{MSA}(x)+\sum_r T_r(x)`);break;
 case 'hunyuanlarge':
  for(let i of [1,2]){
   add('q'+i+' k'+i+' v'+i,i===1?'Project all three inputs':'Reuse the previous KV projections',i===1?T`[Q_1,K_1,V_1]=X_1W_{QKV}`:T`Q_2=X_2W_Q,\quad (K,V)=(K_1,V_1)`);
   add('qrot'+i+' krot'+i,'Rotate Q and K',T`(q_t,k_j)\leftarrow(R_t q_t,R_j k_j)`);
   add('norm'+i,'Normalize per head',T`Q,K\leftarrow N_Q(Q),N_K(K)`);
   add('score'+i,'Measure similarity',T`S=QK^\top/\sqrt{80}`);
   add('prob'+i,'Mask and normalize',prob);
   add('value'+i,'Use the first layer’s values',T`Z=AV_1`);
   add('out'+i,'Project the context',out);
  } break;
 case 'minimax01':
  add('q k v','Project the current input',T`[Q,K,V]=XW_{QKV}`);
  add('q-act k-act v-act','Activate the projections',T`f(u)=u\odot\sigma(u)`);
  add('state','Decay the state and write a rank-one update',T`S_t=\gamma_h S_{t-1}+k_t^\top v_t`);
  add('read','Read the state with the current query',T`z_t=q_t S_t`);
  add('out-norm gate','Gate the normalized read',T`H=\operatorname{rmsnorm}(Z)\odot\sigma(XW_G)`);
  add('out','Project the result',T`Y=HW_O`);break;
 case 'pangur':case 'pangu2pro':
  add('x','Project token queries, keys and values',T`[Q,K,V]=XW_{QKV}`);
  add('latent-q latent-kv','Compress query and KV separately',T`C^Q=XW_{DQ},\ C^{KV}=XW_{DKV}`);
  add('mod-q mod-kv','Mix nearby tokens before normalization',T`C'=\operatorname{rmsnorm}(C+\operatorname{Conv}_{\rm causal}(C))`);
  add('pick','Choose real tokens',sparse);
  add('local','Keep only the causal window',T`\mathcal S_i=\{j:0\le i-j<512\}`);
  add('expand-q','Split content and positional query channels',T`[Q_h^C,Q_h^R]=C^{Q\prime}W_{UQ,h},\quad192=128+64`);
  add('expand-kv','Expand key content and value channels',T`[K_h^C,V_h]=C^{KV\prime}W_{UKV,h},\quad256=128+128`);
  add('k-norm sink-norm','Normalize token and sink keys',T`K\leftarrow N_K(K),\quad K^s\leftarrow N_K(K^s)`);
  add('q-rot k-rot','Rotate token features only',T`q_i\leftarrow R_i q_i,\quad k_j\leftarrow R_j k_j`);
  add('bank','Append learned key–value pairs',T`\{(k_r^s,v_r^s)\}_{r=1}^{128}`);
  add('scores sink','Score real keys and learned keys',id==='pangur'?T`[S,S^s]=Q[K;K^s]^\top/\sqrt{192}`:T`[S,S^s]\propto Q[K;K^s]^\top`);
  add('prob','Use one common denominator',T`[A,A^s]=\operatorname{softmax}([S,S^s])`);
  add('sink-mix token-mix mix','Both sets contribute values',T`Z=AV+A^sV^s`);
  add('project','Project the context',out);
  add('projection','Project the modulated output',T`Y=\operatorname{ModAttn}(Z)W_O`);break;
 case 'dsv4':case 'dsv41':
  add('q-down q-latent-norm','Normalize the query bottleneck',latent);
  add('q-up','Expand per query head',T`Q_h=C^Q W_{UQ,h}`);
  add('q-norm','Normalize without a learned gain',T`q_h\leftarrow q_h/\sqrt{\operatorname{mean}(q_h^2)+\epsilon}`);
  add('q-rope','Rotate query channels at position i',T`q_i\leftarrow R_iq_i`);
  add('local-kv','Use one vector as both key and value',T`c=XW_{KV},\quad K=V`);
  add('local-rope kv-rope','Rotate shared KV at its source position',T`k_j=v_j=R_j\,\operatorname{rmsnorm}(c_j)`);
  add('local-window','Keep the current token and 127 predecessors',T`\mathcal W_i=\{j:0\le i-j<128\}`);
  if(id==='dsv41'){
   const reuse=view==='csa-reuse'||/Reuse/i.test(desc('index'));
   const full=!reuse&&view!=='csa-reindex'&&!/shared main/i.test(desc('main-kv'));
   add('main-kv',full?'Build the main KV bank':'Reuse the last Full layer’s bank',full?T`c_b^{\rm main}=R_{\min b}N(\operatorname{Compress}_r(X)_b),\quad r\in\{1,2\}`:T`C_{\rm main}^\ell=C_{\rm main}^{\rm Full}`);
   add('index',reuse?'Reuse IDs without rescoring':'Rank visible main entries',reuse?T`\mathcal J_i^\ell=\mathcal J_i^{\rm source}`:T`\mathcal J_i=\operatorname{Top512}_{j\ \rm visible}(I_{ij})`);
   add('selected','Gather by ID',T`C_{\rm long}=C_{\rm main}[\mathcal J_i]`);
  }else{
   add('indexer','Rank the completed compressed entries',T`\mathcal J_i=\operatorname{Top1024}_{j\le\lfloor i/4\rfloor}(I_{ij})`);
   add('selection','Read the long-range bank',has('indexer')?T`C_{\rm long}=C_{\rm compressed}[\mathcal J_i]`:T`C_{\rm long}=C_{\rm compressed}[1{:}\lfloor i/128\rfloor]`);
  }
  add('kv concat-kv','Join local and long-range entries',T`C_i=[C_{\rm local}[\mathcal W_i];C_{\rm long}],\quad\mathcal S_i=\{1,\ldots,|C_i|\}`);
  add('scores attention-core','Score shared vectors',T`s_{ij,h}=q_{i,h}^\top c_j/\sqrt{512}`);
  add('sink denominator attention-core','The sink has no value',T`D_{i,h}=e^{b_h}+\sum_{j\in\mathcal S_i}e^{s_{ij,h}}`);
  add('softmax weighted attention-core','Use the same cache as values',T`z_{i,h}=\sum_{j\in\mathcal S_i}\frac{e^{s_{ij,h}}}{D_{i,h}}c_j`);
  add('inverse-rope','Subtract the query position',T`z_i\leftarrow R_i^\top z_i,\quad R_i^\top R_j=R_{j-i}`);
  add('group-out grouped-out','Compress each group',T`u_g=\operatorname{Concat}_{h\in g}(z_h)W_{D,g}`);
  add('out output-proj','Combine the groups',T`Y=\operatorname{Concat}_g(U_g)W_U`);break;
 case 'glm54':
  add('ids gather','Read the first pass at the stored indices',T`C_1'=C_1[\mathcal S_i^{(1)}]`);
  add('q-project q-norm','Make a fresh query latent',latent);
  add('q-up','Expand the pass 2 query',T`Q_2=C^Q W_{UQ}`);
  add('query2','Rotate only the query’s position channels',T`q_{2,i}=[q_{2,i}^C,R_iq_{2,i}^R]`);
  add('kv-project','Project local KV from the new state',T`[U_2,K_2^R]=X_2 W_{DKV}`);
  add('local-bank','Keep a separate local window',T`\mathcal W_i=\{j:0\le i-j<128\}`);
  add('prefix-kv local-kv','Expand the latent in each bank',T`[K_b^C,V_b]=C_b^{KV}W_{UKV},\quad b\in\{1,2\}`);
  add('prefix-score local-score','Score both banks with that query',T`S_b=Q_2K_b^\top/s,\quad b\in\{1,2\}`);
  add('joint-softmax','Normalize both banks together',T`[A_1,A_2]=\operatorname{softmax}([S_1,S_2])`);
  add('bank-context','Combine first-pass context and local updates',T`Z=A_1V_1+A_2V_2`);
  add('layer-context','Project back to the stream',out);break;
 case 'hy4':case 'hy4flash':case 'glm53flash':{
  const noPos=id==='glm53flash', selector=desc('selector');
  add('main q-down qnorm q-norm','Compress and normalize the query',latent);
  add('query q-up',noPos?'Expand into 64 unrotated query heads':'Expand and rotate the positional channels',noPos?T`Q_h=C^QW_{UQ,h}\in\mathbb R^{T\times256}`:T`[Q_h^C,Q_h^R]=C^QW_{UQ,h},\quad q_{t,h}=[q_{t,h}^C,R_t q_{t,h}^R]`);
  add('kv kv-down',noPos?'Project to 512 latent channels':'Split content and positional channels',noPos?T`U=XW_{DKV}`:T`[U,K^R]=XW_{DKV},\quad 576=512+64`);
  add('kvnorm kv-norm cache',noPos?'Cache normalized content only':'Cache one latent and one rotated key per token',noPos?T`C=\operatorname{rmsnorm}(U)`:T`C=\operatorname{rmsnorm}(U),\quad c_t^{\rm cache}=[c_t,R_t k_t^R]`);
  if(/Reuse/i.test(selector))add('selector','Reuse positions with this layer’s KV',T`\mathcal S_i^\ell=\mathcal S_i^{\rm source}`);
  else if(/Sliding/i.test(selector))add('selector','Keep the last 512 positions',T`\mathcal S_i=\{j:0\le i-j<512\}`);
  else if(noPos)add('selector indices','Expand selected groups and include the unfinished tail',T`\mathcal S_i=\bigcup_{b\in\mathcal B_i}b\ \cup\ \mathcal T_i,\quad |\mathcal S_i|\le2051`);
  else if(id==='hy4flash')add('selector','Include the current group and up to 511 earlier groups',T`\mathcal B_i=\{b_i\}\cup\operatorname{Top511}_{b<b_i}(I_{ib})`);
  else add('selector','Rank causal token positions',sparse);
  add('kv-up expand-kv','Expand 512 latent channels per token and head',noPos?T`[K_h,V_h]=CW_{UKV,h},\quad512=256+256`:T`[K_h^C,V_h]=CW_{UKV,h},\quad448=192+256`);
  if(!noPos)add('split-kv','Attach the shared positional key',T`k_{t,h}=[k^C_{t,h},R_t k_t^R],\quad256=192+64`);
  add('read','Compare the selected keys',T`s_{ij,h}=q_{i,h}k_{j,h}^{\top}/16,\quad j\in\mathcal S_i`);
  add('sink probs','Include the learned sink logit',T`a_{ij,h}=\frac{e^{s_{ij,h}}}{e^{b_h}+\sum_{k\in\mathcal S_i}e^{s_{ik,h}}}`);
  add('softmax','Normalize over selected positions',T`a_{ij,h}=\operatorname{softmax}_{j\in\mathcal S_i}(s_{ij,h})`);
  add('context value','Weight the selected values',read);
  add('gate','Gate each channel',T`Z\leftarrow Z\odot\sigma(XW_G)`);
  add('out output-proj','Project back to the stream',out);break;
 }
 case 'minimaxm4':
  add('main-q shared-kv','Project 128 queries and one KV head',T`Q=XW_Q,\quad C=XW_{KV}`);
  add('q-head-norm kv-head-norm','Normalize query heads and shared KV',T`q_h\leftarrow N_Q(q_h),\quad c\leftarrow N_K(c)`);
  add('main-q-rope main-k','Rotate 64 of 256 channels',T`q_i=[R_i q_i^R,q_i^C],\quad k_j=[R_j c_j^R,c_j^C]`);
  add('main-v','Keep only the 192 content channels',T`v_j=c_j^C\in\mathbb R^{192}`);
  add('indexer','Select blocks using earlier activations',T`\mathcal S_i=\{j\le i:b(j)\in\mathcal B_i\}`);
  add('main-scores','Score selected tokens individually',T`S_h=Q_hK^\top/16`);
  add('main-softmax','Normalize each query',prob);
  add('value-mix','Use a shared value head',T`Z_h=A_h V`);
  add('main-output','Project the merged contexts',out);break;
 case 'qwen4max':
  add('project','Form the recurrent controls',T`(q_t,k_t,v_t,\alpha_t,\beta_t)=F(x_t)`);
  add('state','Gated delta rule · schematic',T`\bar S_t=\alpha_t S_{t-1},\quad S_t=\bar S_t+\beta_t k_t(v_t-\bar S_t^\top k_t)^\top`);
  add('attention','Read the updated state',T`o_t=S_t^\top q_t`);break;
 }
 return;
}
switch(view){
case 'dsa-indexer':case 'csa-indexer':case 'kpool':{
 const hy=id.startsWith('hy4'), flash=id==='hy4flash', glm=id==='glm54', ds=id==='dsv4', pool=view==='kpool';
 const n=flash?16:ds?64:glm?'H_I':32;
 if(hy&&has('source')){
  add('source ids','Reuse token IDs from the source layer',T`\mathcal S_i^\ell=\mathcal S_i^{(2)},\quad \ell\in\{3,4,5\}`);
  add('gather','Gather this layer’s own KV rows',T`[K',V']=[K_\ell,V_\ell][\mathcal S_i^\ell]`);
  add('sparse','Rescore the same IDs with a fresh query',T`s_{ij,h}^\ell=q_{i,h}^\ell(k_{j,h}^\ell)^\top/16`);
  break;
 }
 add(hy?'idx-q':'q-latent latent q-norm','Reuse the normalized query latent',latent);
 add('q-input-norm','Normalize the input for index queries',T`U=\operatorname{LN}(X)`);
 add(hy?'q-exp':'q idx-q index-q','Project index queries',id==='mistral4'?T`Q^I=UW_Q^I`:T`Q^I=C^QW_Q^I`);
 add('k idx-k index-k keys','Compute shared index keys',ds?T`K^I=\operatorname{Compress}_4(X)`:T`K^I=X W_K^I`);
 add('ssmax','Scale each index head by position',ss);
 add('q-nope k-nope','Bypass rotation on this layer',T`R_i=I_{128}`);
 add('index-key-norm key-norm k-norm knorm','Normalize index keys',flash?T`K^I\leftarrow\operatorname{rmsnorm}(K^I)`:T`K^I\leftarrow\operatorname{LN}(K^I)`);
 if(flash){
  add('key','Pool four index keys per channel',T`\bar k_b=N\!\left(\sum_{j\in b}\operatorname{softmax}_{j\in b}(k_jW_G+B_j)\odot(k_jW_V)\right)`);
  add('queries','Rotate the pooled key at the first position',T`q_i^I\leftarrow R_iq_i^I,\quad k_b^I=R_{\min b}\bar k_b`);
 }else if(ds){
  add('q-rotate k-rotate','Rotate index features before scoring',T`q_i^I\leftarrow H R_i q_i^I,\quad k_b^I\leftarrow H R_{\min b}N(k_b^I)`);
 }else add('idx-q-rope idx-k-rope q-rope k-rope rope queries','Rotate the positional slice',T`q_i^I\leftarrow R_iq_i^I,\quad k_j^I\leftarrow R_j k_j^I`);
 add('pool-softmax pool','Pool four keys channel by channel',T`\bar k_{b,c}=\sum_{t\in b}\operatorname{softmax}_{t\in b}(g_{t,c}+B_{t,c})k_{t,c}`);
 if(has('weight-scale')){
  add('head-weights','Project one signed weight per head',T`u_{i,:}=x_i W_w`);
  add('weight-scale','Scale the head weights',T`w_{i,:}=u_{i,:}/\sqrt{`+n+'}');
 }else add('idx-weights idx-w head-weights weights index-weights idx-scale','Scale input-dependent head weights',T`w_{i,:}=x_i W_w/\sqrt{`+n+'}');
 if(hy){
  add('rank','Rank by signed, scaled head contributions',T`I_{ij}=\sum_h w_{ih}\operatorname{ReLU}(q_{ih}^I(k^I_j)^\top/\sqrt{128})`);
 }else{
  add('index-score scores dot dots score','Measure index similarity',glm?T`d_{ijh}=q_{ih}^I(k^I_j)^\top/\sqrt{d_I}`:pool?T`d_{ibh}=q_{ih}^I\bar k_b^\top/\sqrt{128}`:T`d_{ijh}=q_{ih}^I(k^I_j)^\top/\sqrt{128}`);
  add('rank reduce sum index-sum weighted','Sum rectified matches with signed weights',pool?T`I_{ib}=\sum_h w_{ih}\operatorname{ReLU}(d_{ibh})`:T`I_{ij}=\sum_h w_{ih}\operatorname{ReLU}(d_{ijh})`);
 }
 if(flash){
  add('topk','Reserve one group for the current token',T`\mathcal B_i=\{b_i\}\cup\operatorname{Top511}_{b<b_i}(I_{ib})`);
  add('selected','Recover token rows and enforce causality',T`\mathcal S_i=\{j\le i:b(j)\in\mathcal B_i\},\quad |\mathcal S_i|\le2048`);
 }else if(pool){
  add('expand','Select up to 512 completed groups',T`\mathcal B_i=\operatorname{Top512}_{\max b\le i}(I_{ib})`);
  add('tail selected','Append at most three unfinished positions',T`\mathcal S_i=\bigcup_{b\in\mathcal B_i}b\ \cup\ \mathcal T_i,\quad|\mathcal T_i|\le3`);
 }else if(ds){
  add('select','Select completed compressed positions',T`\mathcal S_i=\operatorname{Top1024}_{j\le \lfloor i/4\rfloor}(I_{ij})`);
 }else{
  add('topk pick select index-select top-k top','Return up to 2,048 visible positions',T`\mathcal S_i=\operatorname{Top2048}_{j\le i}(I_{ij})`);
  add('selected gather sparse','Read actual KV rows',T`C_{\rm selected}=C[\mathcal S_i]`);
 }
 add('ids source group','Reuse the selected positions',T`\mathcal S_i^\ell=\mathcal S_i^{\rm source}`);
 break;
}
case 'relative-bias':{
 const {legacy,global,L,H,D}=ctx.g.biasSpec;
 const clipped=legacy?'u':'c',scale=global?T`\tau_i`:'';
 const coeff=!legacy&&global?T`\tau_i c`:clipped;
 add('bias-input','Use the normalized input before Q projection',T`x_i^{Q}\in\mathbb R^{${D}}`);
 add('bias-proj','Predict signed coefficients, without softmax',T`u_i=\operatorname{reshape}_{${H}\times16}(x_i^QW_R)`);
 add('bias-clip','Learn a gain for each head and channel',T`v_{i,h}=g_h\odot u_{i,h}`);
 add('bias-clip','Cap the coefficient vector before position scaling',T`c_{i,h}=v_{i,h}\min\!\left(1,\frac{8}{\|v_{i,h}\|_2+10^{-6}}\right)`);
 add('bias-tau',legacy?'Scale the bias after mixing':'Scale each head’s coefficients',T`\tau_i=1+0.1\ln\max(1,(i+1)/${legacy?128000:8192})`);
 add('bias-bank','Learn one profile bank per layer, shared across heads',T`P\in\mathbb R^{16\times ${L}}`);
 add('bias-mix','Mix a distance profile for each query and head',T`r_{i,h,\delta}=\sum_{a=1}^{16}${coeff}_{i,h,a}P_{a,\delta}`);
 add('bias-distance','Count how far back the key is',T`\delta=i-j`);
 add('bias-gather','Use zero bias outside the profile',T`b_{ij,h}=\begin{cases}r_{i,h,\delta}&0\le\delta<${L}\\0&\text{otherwise}\end{cases}`);
 add('bias-content','Measure query–key similarity',T`s_{ij,h}=${scale}q_{i,h}^{\top}k_{j,g(h)}/${legacy?'128':T`\sqrt{128}`}`);
 add('bias-add','Add position evidence to content evidence',T`z_{ij,h}=s_{ij,h}+${legacy?scale:''}b_{ij,h}`);
 add('bias-probs',legacy?'Normalize the allowed keys':'Normalize over allowed keys and the sink',legacy?T`a_{i,h}=\operatorname{softmax}(z_{i,:,h}+M_i)`:T`a_{i,h}=\operatorname{softmax}([z_{i,:,h}+M_i;\,s^{\rm sink}_{i,h}])`);
 break;
}


case 'dsa-selection':
 add('top-selection','Select four positions in this example',T`\mathcal S_9=\operatorname{Top4}_{j\le9}(I_{9j})=\{0,3,6,9\}`);
 add('selected-attention','Rescore the chosen tokens',T`S=QK_{\mathcal S}^\top/16`);
 add('selected-softmax','Normalize the new attention scores',T`A=\operatorname{softmax}(S)`);
 add('selected-values','Weight the selected values',T`Z=AV_{\mathcal S}`);break;
case 'embedding-gradient':
 add('live stop','Scale the gradient without changing the lookup',T`e'=0.1e+0.9\operatorname{stopgrad}(e)`);
 add('result','Pass one tenth of the gradient',T`e'=e,\quad\nabla_e L=0.1\nabla_{e'}L`);break;
case 'mla-cache':
 if(id==='glm5'){
  add('q-down q-latent-norm','Compress the current query to 2,048 channels',latent);
  add('kv-down','Split the 576-channel projection',T`[U,K^R]=XW_{DKV},\quad U\in\mathbb R^{T\times512}`);
  add('cache-entry','Normalize content and rotate position',T`c_t=[\operatorname{rmsnorm}(u_t),R_t k_t^R]`);
  add('latent-cache','Cache one row per token for all 64 heads',T`C_{1:t}=[C_{1:t-1};c_t],\quad c_t\in\mathbb R^{576}`);
  add('q-absorb','Move key expansion to the query',T`\tilde q_{t,h}=[q^C_{t,h}W_{UK,h}^{\top},R_t q^R_{t,h}]`);
  add('latent-read','Read the visible cache rows',T`C_{\rm vis}=C[\mathcal S_t],\quad\mathcal S_t\subseteq\{1,\ldots,t\}`);
  add('latent-scores','Retain the original 256-channel scale',T`s_{t,h}=\tilde q_{t,h}C_{\rm vis}^{\top}/16`);
  add('latent-softmax','Normalize visible entries',T`a_{t,h}=\operatorname{softmax}(s_{t,h})`);
  add('latent-context','Mix the 512 content channels',T`u_{t,h}=a_{t,h}C_{\rm vis}^{KV}`);
  add('value-up','Expand the mixed latent to 256 channels',T`z_{t,h}=u_{t,h}W_{UV,h}`);
  add('latent-out','Project merged head outputs',out);
  break;
 }
 add('latent position','Keep latent and positional key',T`c_t=[c_t^{KV},k_t^R]`);
 add('append','Append one row per position',T`C_{1:t}=[C_{1:t-1};c_t]`);
 add('history size','Count cached scalars per layer',T`B T(d_c+d_R)=BT(512+64)`);break;
case 'kda-state':
 add('alpha','Bound the log decay channel by channel',T`\alpha_t=\exp\big(-5\sigma(e^A\odot z_t)\big)`);
 add('decayed','Forget by key channel',T`\bar S_t=\operatorname{diag}(\alpha_t)S_{t-1}`);
 add('prediction','Predict the current value',T`\hat v_t=\bar S_t^\top k_t`);
 add('delta','Write the prediction error',T`\delta_t=\beta_t(v_t-\hat v_t)`);
 add('update','Update the state',T`S_t=\bar S_t+k_t\delta_t^\top`);
 add('read','Read after writing',T`o_t=S_t^\top q_t`);break;
case 'mamba':
 add('in','Project state and gate features',T`[X,Z,\ldots]=HW_{\rm in}`);
 add('conv','Mix locally',T`U=\operatorname{SiLU}(\operatorname{Conv}(X))`);
 add('state','Discretized state update',T`s_t=\bar A_t s_{t-1}+\bar B_t u_t`);
 add('skip','Read state with a direct path',T`y_t=C_t s_t+D u_t`);
 add('gate','Activate the gate',T`G=\operatorname{SiLU}(Z)`);
 add('*0','Modulate each output channel',T`U_{\rm gated}=Y\odot G`);
 add('norm','Normalize each of eight channel groups',T`H_{{\rm gated},g}=\operatorname{rmsnorm}(U_{{\rm gated},g}),\quad g=1,\ldots,8`);
 add('out','Project the gated normalized read',T`Y=H_{\rm gated}W_{\rm out}`);break;
case 'kv-compressor':case 'index-compressor':
 add('values logits','Project content and pooling logits',T`V=XW_V,\quad G=XW_G+B`);
 add('softmax','Normalize within each channel',T`a_{j,c}=\operatorname{softmax}_{j\in b}(G_{j,c})`);
 add('pool','Store one vector per group',T`C_{b,c}=\sum_{j\in b}a_{j,c} V_{j,c}`);
 add('norm','Normalize each compressed row',T`C\leftarrow\operatorname{rmsnorm}(C)`);
 add('rope','Rotate at the group start',view==='index-compressor'?T`k_b=H R_{\min b}c_b`:T`k_b=R_{\min b}c_b`);break;
case 'smebu':{
 let real=id==='trinitylarge';
 add('violation',real?'Compare each expert with mean load':'Reported method · constants undisclosed',T`v_i=(\bar n-n_i)/\bar n`);
 add('tanh center','Bound and center the correction',real?T`u_i=0.0005\tanh(2v_i),\quad u'_i=u_i-\bar u`:T`u_i=\lambda\tanh(\kappa v_i),\quad u'_i=u_i-\bar u`);
 add('momentum bias','Smooth the correction before updating biases',real?T`m\leftarrow(m+u')/2,\quad b\leftarrow b+m`:T`m\leftarrow\beta m+(1-\beta)u',\quad b\leftarrow b+m`);break;
}
case 'mtp-training':
 add('norm-0 norm-1 concat','Fuse the hidden state and next embedding',T`u_t=[N_h(h_t),N_e(e_{t+1})]W`);
 add('block shared-head','Reuse the vocabulary head',T`L_t=\operatorname{Block}(u_t)W_{\rm out}`);
 add('ce loss','Predict one more token ahead',T`\mathcal L_t=-\ln\operatorname{softmax}(L_t)_{x_{t+2}}`);break;
case 'beam2-mtp':
 add('fusion1 fusion2','Write the latest token into fresh streams',T`e_t=E[x_t]W_{\rm in}`);
 add('carry','Carry the preceding draft state',T`c_2=h_1 W_{\rm carry}`);
 add('attn1 attn2','Keep the first draft step’s KV',T`O_j=\operatorname{Attn}(Q_j,K_1,V_1)`);
 add('head1 head2','Reuse the draft vocabulary head',T`p_j=\operatorname{softmax}(h_j W_{\rm out})`);break;
case 'hy-engram':case 'ngram':
 add('ids hash tokens lookup','Look up local token patterns',T`m_t=E_n[\operatorname{index}(x_{t-n+1:t})]`);
 if(view==='hy-engram'){
  add('embed concat','Normalize each hash head and concatenate',T`m=\operatorname{Concat}_{a=1}^{16}N_a(e_a)\in\mathbb R^{1536}`);
  add('main','Normalize the shared value',T`v=\gamma\odot\operatorname{rms}(mW_V+b_V)`);
  add('key query','Normalize each branch and its key',T`q_i=N_i^Q(x_i),\quad k_i=N_i^K(mW_{K,i}+b_{K,i})`);
  add('score','Score the retrieval for each stream',T`s_i=q_i k_i^\top/\sqrt{3072}`);
  add('sigmoid','Compress the magnitude before gating',T`g_i=\sigma\!\left(\operatorname{sgn}(s_i)\sqrt{\max(|s_i|,10^{-6})}\right)`);
  add('addition','Add the learned channel scale to the gate',T`x_i\leftarrow x_i+(g_i+b_i)\odot v`);
 }else if(id==='dsv41'){
  add('memory-proj split','Project one key per stream and one shared value',T`[k_1,k_2,k_3,k_4,v]=m_tW_{KV}`);
  add('match','Compare each stream to its key',T`s_i=N_i^Q(x_i)N_i^K(k_i)^\top/\sqrt{5120}`);
  add('signed-root','Compress the match magnitude',T`r_i=\operatorname{copysign}\!\left(\sqrt{\max(|s_i|,10^{-6})},s_i\right)`);
  add('sigmoid gate-value','Gate the retrieved value',T`u_i=\sigma(r_i)v`);
  add('write','Write memory into the stream',T`x_i\leftarrow x_i+u_i`);
 }
 break;
case 'qsa':
 add('select','Select micro-blocks',T`\mathcal S_i=\bigcup_{b\in\operatorname{TopK}(I_i)} b`);
 add('attention','Attend to visible selected tokens',read);break;
case 'qwen-gdn-block':case 'qwen-qsa-block':
 add('token-read moe-read','GR reference · mix four normalized streams',T`h=\tfrac14\sum_{i=1}^4 G_i\odot N_i(X_i)`);
 add('attention ffn','Apply the selected sublayer',T`u=F(h)`);
 add('token-write moe-write','Gate the write to each branch',T`X_i'\leftarrow X_i+w_i u`);break;
case 'msa-indexer':case 'msa2-indexer':
 if(id==='minimaxm4'){
  add('input','Use earlier post-attention states after layer 2',T`u_n=\operatorname{stopgrad}(h_{n-2}^{A})\quad(n>2),\quad u_{1,2}=x_{1,2}`);
  add('idx-prenorm','Use the target layer’s input normalization',T`U=N_n(u_n)`);
 }else add('input','Start from normalized hidden states',T`U=N(X)`);
 add('idx-q idx-k index-q index-k','Project lightweight features',T`Q^I=UW_Q^I,\ K^I=UW_K^I`);
 add('idx-q-norm idx-k-norm index-q-norm index-k-norm','Normalize per head',T`Q^I\leftarrow N_Q(Q^I),\quad K^I\leftarrow N_K(K^I)`);
 add('idx-q-rope idx-k-rope index-q-rope index-k-rope','Rotate the positional channels',T`q_i^I\leftarrow R_iq_i^I,\quad k_j^I\leftarrow R_jk_j^I`);
 add('key-pool','Pool each four-key window',T`\bar k_{\mathcal W}=\sum_{j\in\mathcal W}a_j k_j^I`);
 if(id==='minimaxm4'){
  add('index-scores','Score compressed windows',T`D_{i\mathcal W h}=q_{ih}^I\bar k_{\mathcal W}^{\top}/\sqrt{128}`);
  add('block-score','Maximize across 16 heads and four windows',T`I_{ib}=\max_{h\le16}\max_{\mathcal W\subseteq b}D_{i\mathcal W h}`);
  add('selection','Retain first and local blocks within the budget',T`\mathcal B_i=\operatorname{Top128}_b(I_{ib}),\quad\mathcal B_{\rm required}\subseteq\mathcal B_i`);
 }else{
  add('index-scores','Score all visible token keys per group',T`D_h=Q_h^I(K^I)^\top+M_{\rm causal}`);
  add('pool','Take the highest score in each 128-token block',T`I_{ibh}=\max_{j\in b}D_{ijh}`);
  add('local','Prioritize the current block',T`I_{i,b(i),h}\leftarrow+\infty`);
  add('topk selection','Keep up to 16 blocks per group',T`\mathcal B_{ih}=\operatorname{Top16}_b(I_{ibh})`);
 }
 break;
case 'msa2-pooling':
 add('scores','Use one learned pooling query',T`s_j=q_{\rm pool}^\top k_j/\sqrt{128}`);
 add('softmax weighted','Compress four index keys into one',T`\bar k_b=\sum_{j\in b}\operatorname{softmax}_j(s) k_j`);break;
case 'msa-training':case 'msa2-training':
 add('main teacher-softmax','Use the main attention as teacher',T`P=\operatorname{softmax}(S_{\rm main})`);
 add('target','Average main heads within each GQA group',T`P_g=\frac1{|g|}\sum_{h\in g}P_h`);
 add('student','Normalize the index scores',T`Q_g=\operatorname{softmax}(D_g)`);
 add('teacher-group teacher-pool','Pool teacher probabilities after softmax',T`P_{g,b}=\frac18\sum_{h\in g}\sum_{j\in b}P_{hj}`);
 add('student-lse student-exp','Share the student normalizer',T`\bar L=\ln\left(\frac1{16}\sum_h e^{L_h}\right),\ Q_{hj}=e^{s_{hj}-\bar L}`);
 add('kl loss','Train index scores against detached targets',T`\mathcal L_{\rm index}\propto\sum P\ln(P/Q)`);break;
case 'msa2-lookahead':
 add('early-attn','Compute the current attention update',T`\Delta_n^A=F_n^A(N(x_n))`);
 add('indexer','Prepare an index two layers ahead',T`\mathcal S_{n+2}=I_{n+2}(N_{n+2}(\operatorname{stopgrad}(h_n^A)))`);
 add('attention','Use these positions with fresh main KV',T`Z=\operatorname{Attn}(Q,K_{\mathcal S},V_{\mathcal S})`);break;
case 'vision':
 add('image','Extract patches at native aspect ratio',T`I_p\in\mathbb R^{14\times14\times3}`);
 add('encoder vision','Encode image patches',T`H_v=\operatorname{Vision}(I)`);
 if(id==='commandaplus'){
  add('pack','Pack every 2 × 2 neighborhood',T`p=[h_1|h_2|h_3|h_4]\in\mathbb R^{4608}`);
  add('in','Project the value and gate together',T`[u,g]=pW_{\rm in}\in\mathbb R^{12288}`);
  add('up activation','Activate the gate branch',T`a=\operatorname{SiLU}(g),\quad a,u\in\mathbb R^{6144}`);
  add('*0','Gate each channel',T`v=a\odot u`);
  add('adapter','Project to text width',T`X_v=vW_{\rm down}\in\mathbb R^{4096}`);
  add('output','Replace the image placeholders',T`X[\mathcal I_{\rm image}]=X_v`);
 }else if(id==='mistral4'){
  add('merge','Project each 2 × 2 patch group',T`4\times2048\rightarrow8192\rightarrow2048`);
  add('projector','Adapt merged features to the text width',T`X_v=\operatorname{GELU}(H_{\rm merged}W_1)W_2`);
  add('interleave','Interleave image and text features',T`X[\mathcal I_{\rm image}]=X_v`);
 }else add('adapter projector output','Map features into text width',T`X_v=\operatorname{Adapter}(H_v)`);
 break;

case 'pruning':
 add('rank kept','Retain the most used experts',T`\mathcal E'=\operatorname{Top128}_i(n_i)`);
 add('removed','Remove the remaining experts',T`384-128=256`);break;
case 'csa-sharing':
 add('kv0 ids0','Only local KV in the first two layers',T`\mathcal S_i=\{j:0\le i-j<128\}`);
 add('kv1 kv2 kv3 kv4','Use the most recent Full layer’s main KV',T`C_\ell=C_{\rm Full}`);
 add('ids1 ids2 ids3 ids4','Carry IDs from the Full layer',T`\mathcal S_\ell=\mathcal S_{\rm Full}`);
 add('kv5','Keep the same main KV throughout layers 25–40',T`C_\ell=C_{21}`);
 add('ids5','Refresh IDs once per four layers',T`\mathcal S_{\ell+r}=\mathcal S_\ell,\quad \ell\in\{25,29,33,37\},\ r=1,2,3`);break;
case 'ced-block':
 add('input','Read four streams per token',T`X_\ell\in\mathbb R^{4\times5120}`);
 add('previous','Use the preceding sublayer’s read gate',T`a_{\rm in}=a_{\ell-1}`);
 add('attn-read moe-read','Reduce four streams with the saved gate',T`r_\ell=a_{\ell-1}X_\ell`);
 add('attn-maps moe-maps','Compute new gates and the carry matrix in parallel',T`(a_\ell,P_\ell,c_\ell)=\operatorname{Maps}_\ell(X_\ell)`);
 add('attn-norm moe-norm','Normalize the read',T`x=\operatorname{rmsnorm}_\ell(r_\ell)`);
 add('attn-write','Carry the streams and write attention',T`X_{\ell+1}=P_\ell^\top X_\ell+c_\ell Z`);
 add('moe-write','Carry the streams and write the channel update',T`X_{\ell+1}=P_\ell^\top X_\ell+c_\ell M`);
 add('output next','Pass on the streams and next read gate',T`(X_{\ell+1},a_\ell)`);
 add('attention','Read the local and main caches',T`Z=\operatorname{Attn}(Q,[C_{\rm local};C_{\rm main}])`);
 add('ffn','Route the channel update',T`M=F_{\rm shared}(x)+\sum_{j\in\mathcal E}w_j E_j(x)`);break;
}
});
