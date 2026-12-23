// Per-token MoE equations. x is a row vector at the input of the FFN branch.
// Selection indices, output weights and any shared path are separate operations.
// The atlas supplies model-specific references through diagramReviews and modelCode.
(function (factory) {
  if (typeof module === 'object' && module.exports) module.exports = factory;
  else window.moeMath = factory;
})(function moeMath(ctx) {
  'use strict';
  const {m,p,view,add,has,T} = ctx;
  if (view !== 'moe' && view !== 'msa2-visual-moe') return;
  const id = m.id;
  const is = (...ids) => ids.includes(id);
  const top = p.moe?.active || 'k';
  const latent = has('latent-down') || has('down');
  const shared = has('shared');
  const x = latent ? 'u' : 'x';
  const visual = view === 'msa2-visual-moe';
  const topIds = (k,score) => T`I=\operatorname{Top}_{${k}}(${score})`;
  const mixture = (w,expr) => T`\sum_{i\in I}${w}_i\,${expr}`;
  const norm = (s,scale='',eps='') => T`w_i=${scale}\frac{${s}_i}{\sum_{j\in I}${s}_j${eps}}`;
  const sharedSum = p.moe?.shared === 2 ? T`S_1(x)+S_2(x)` : 'S(x)';
  if (id === 'pangusigma') {
    add('domain','Read the domain and vocabulary ID',T`(d,v_t)`);
    add('lookup','Look up one expert for this layer',T`i=T[d,\ell,v_t]`);
    add('expert','Transform the contextual token',T`y_t=E_{\ell,i}(x_t)`);
    add('next','Write the FFN update',T`h'_t=h_t+y_t`);
    return;
  }
  if (id === 'qwen4max') {
    add('input','Read the residual branches',T`x=\operatorname{GRRead}(X)`);
    add('router','Route the token · rule undisclosed',T`(I,w)=\operatorname{Router}(x)`);
    add('expert0 expert1 expert2','Run the selected experts',T`e_i=E_i(x),\quad i\in I`);
    add('combine','Send the mixture to GR Write',T`y=\sum_{i\in I}w_i e_i`);
    return;
  }
  if (id === 'hunyuanlarge') {
    add('x','Read the post-attention stream',T`x=\operatorname{rmsnorm}(r)`);
    add('router','Score all 16 specialists',T`p=\operatorname{softmax}(xW_r)`);
    add('choose','First choice for token D',T`j=\arg\max_i p_i=1`);
    add('full','Both slots are occupied',T`n_1=C=2`);
    add('recycle','Reuse a vacant slot during training',T`j'=4,\quad n_4<C`);
    add('expert','Keep the new specialist’s probability',T`r_D=p_4E_4(x)`);
    add('result','Include the shared branch',T`y=S(x)+r_D`);
    return;
  }
  if (id === 'pangupro') {
    add('router','Normalize across all 64 experts',T`p=\operatorname{softmax}(xW_r)`);
    add('grid','Pick one winner in each group',T`i_g=\arg\max_{i\in G_g} p_i,\quad g=1,\ldots,8`);
    add('winner0 winner1 winner2 winner3 winner4 winner5 winner6 winner7','Apply each expert’s learned scale',T`w_{i_g}=p_{i_g}\,a_{i_g}`);
    add('weighted','Sum all eight winners',T`r=\sum_{g=1}^8 w_{i_g}E_{i_g}(x)`);
    add('result','Add the four shared experts',T`y=r+\sum_{j=1}^{4}S_j(x)`);
    return;
  }
  if (id === 'commandaplus') {
    add('router','Score the common prenorm input',T`a=zW_r`);
    add('select','Select by logit',topIds(8,'a'));
    add('sigmoid','Transform the selected logits',T`s_i=\sigma(a_i),\quad i\in I`);
    add('weights','Normalize over the selected set',norm('s'));
    add('weighted','Weight each routed output',T`r_i=w_i E_i(z)`);
    add('combine','Sum the eight routed outputs',T`r=\sum_{i\in I}r_i`);
    add('*0','Include the shared branch',T`v=r+S(z)`);
    add('average','Average both branches',T`y=v/2`);
    return;
  }
  if (visual) {
    // MiniMax-M4, Eq. 10. The selection axis is tokens inside the visual block.
    add('input','Set the per-expert token budget',T`c=\min(\lceil 4|B|/384\rceil,|B|)`);
    add('router','Project each visual token',T`z_t=x_tW_r`);
    add('score','Use unbiased affinities',T`s_{ti}=\sigma(z_{ti})`);
    add('choice','Each expert picks tokens in this block',T`A_i=\operatorname{Top}_{c}(s_{ti}:t\in B)`);
    add('weights','Find the experts accepting token t',T`I_t=\{i:t\in A_i\}`);
    add('expert-weight0 expert-weight1 expert-weight2','Normalize within this token',T`w_{ti}=s_{ti}/\sum_{j\in I_t}s_{tj},\ i\in I_t`);
    add('combine','Unselected pairs contribute zero',T`r_t=\sum_{i\in I_t} w_{ti} E_i(x_t)`);
    add('routed-scale','Apply the undisclosed routed scale',T`v_t=\gamma r_t`);
    add('*0','Add the shared branch',T`y_t=v_t+S(x_t)`);
    return;
  }

  // I always denotes expert IDs. For group-limited routing, J contains group IDs.
  const grouped = is('dsv3','beam');
  const ink2 = is('inkling2','inkling2mini');
  const kimi = is('kimik3','kimik31');
  const gpt = id === 'gptoss';
  const muse = id === 'muse';
  const marin = id === 'marin535b';
  const ds4 = is('dsv4','dsv41');
  const hash = id === 'dsv4' && has('token-id');
  const unknown = is('mai1','mai2','beam2');
  const firstSoftmax = is('gshard','switch','glam','grok1','mixtral','qwen3','mistral4');
  if (id === 'grok2') add('input','Normalize the FFN input',T`x=\operatorname{rmsnorm}_{\rm in}(r)`);
  if (id === 'inkling1') add('input','H holds both shared experts',T`|H|=2,\quad |I|=6`);
  if (hash) add('token-id','Look up six IDs independently of scores',T`I=T_{\ell}[v_t]`);
  if (firstSoftmax) {
    add('router','Score all experts before selection',T`p=\operatorname{softmax}(xW_r)`);
    add('select','Choose the highest probabilities',topIds(top,'p'));
  } else if (gpt) {
    add('router','Compute biased router logits',T`z=xW_r+b_r`);
    add('select','Select four logits before softmax',topIds(4,'z'));
  } else if (unknown) {
    add('router',latent?'Route at full width and compress separately':'Score the full-width token',latent?T`s=\operatorname{Router}(x),\ u=xW_D`:T`s=\operatorname{Router}(x)`);
    add('expert-bias-add','Use quantile bias for selection',T`a_i=s_i+b_i`);
    add('select','Select routed experts',topIds(top,id==='beam2'?'a':'s'));
    if (id==='beam2') add('weights','Mixing rule undisclosed',T`w_i=\operatorname{Weight}(s,I,i)`);
  } else if (id === 'grok2') {
    add('token','Send the same normalized token to both branches',T`x_{\rm dense}=x_{\rm routed}=x`);
    add('shared','Run the dense GeGLU branch',T`S(x)=\operatorname{GeGLU}_{\rm dense}(x)`);
    add('router','Project to eight logits',T`z=xW_r`);
    add('router-cap','Soft-cap each logit',T`\bar z=30\tanh\!\left(\frac{z}{30}\right)`);
    add('router-softmax','Normalize over all eight experts',T`p=\operatorname{softmax}(\bar z)`);
    add('select','Keep the original probabilities',topIds(2,'p'));
  } else {
    const pan = is('pangu718','pangu2pro','pangur');
    if (id === 'pangu2pro') add('score','Score transform undisclosed',T`s=\operatorname{Router}(x)`);
    else if (id === 'dsv41') add('router','Compute nonnegative affinity',T`s=\sqrt{\operatorname{softplus}(xW_r)}`);
    else if (latent && !marin && !muse) add('router','Route at full width and compress in parallel',T`z=xW_r,\quad u=xW_D`);
    else add(pan?'score':'router','Project to router logits',id==='inkling1'?T`z=xW_r\in\mathbb R^{258}`:T`z=xW_r`);
    if (ds4) {
      add('router-shape-0','Compute nonnegative affinity',T`s=\sqrt{\operatorname{softplus}(z)}`);
    } else if (is('dsv2','minimax01','qwen3next')) {
      add('softmax score router-activation','Normalize over all routed experts',T`s=\operatorname{softmax}(z)`);
    } else if (marin) {
      add('quantile','Add the bias to logits for selection only',T`a_i=z_i+b_i`);
      add('sigmoid','Gather the original logits',T`s_i=\sigma(z_i),\quad i\in I`);
    } else if (id !== 'pangu2pro') {
      add('router-scale','Apply the fixed router multiplier',T`\tilde z=\frac{1}{\sqrt{32}}\,z`);
      add(pan?'sigmoid':'router-activation sigmoid scores score','Score each expert independently',muse?T`s=\sigma(\tilde z)`:T`s=\sigma(z)`);
    }
    const biased = has('expert-bias-table');
    if (biased && !marin) {
      const biasNode = (grouped||ink2)?'bias selection':'expert-bias-add bias-add';
      const bias = id === 'dsv41' ? T`a_i=s_i+b_i^{(\rm modality)}` : id==='inkling1' ? T`a_i=s_i+b_i,\quad i\notin H` : T`a_i=s_i+b_i`;
      add(biasNode,'Bias changes selection only',bias);
    }
    if (id==='dsv2' || grouped) {
      add('groups',id==='dsv2'?'Rank groups by their largest probability':'Rank groups by their best two scores',
        id==='dsv2' ? T`J=\operatorname{Top}_3((\max_{i\in G_g}s_i)_g)` : T`J=\operatorname{Top}_4((\operatorname{SumTop}_2(a_{G_g}))_g)`);
      add('select','Rank experts within retained groups',T`I=\operatorname{Top}_{${top}}(${id==='dsv2'?'s':'a'}_i:i\in\cup_{g\in J}G_g)`);
    } else if (ink2) {
      add('groups','Choose eight routed experts',topIds(8,'a'));
      add('select','Recover the scores without bias',T`s_I=(s_i)_{i\in I}`);
    } else if (!hash) {
      add(pan?'pick':kimi?'selection':has('choice')?'choice':'select','Select routed experts',topIds(top,biased?'a':'s'));
    }
    if (id === 'inkling1') {
      add('weights','Normalize routed and shared scores together',T`q_i=s_i/\sum_{j\in I\cup H}s_j`);
      add('route-scale','Scale both groups',T`v_i=8q_i`);
      add('scaled-weights','Apply the learned scalar',T`w_i=g v_i`);
    } else if (id === 'pangu718') {
      add('weights','Optional renormalization before scaling',T`w_i=2.5s_i/D,\quad D\in\{1,\textstyle\sum_{j\in I}s_j\}`);
    } else {
      // The graph has a separate output scaling operator for DS-V2/V3, MiniMax-M3/M4,
      // Beam and Inkling 2. Apply their multiplier only there.
      const scale = {kimik2:'2.827',glm45:'2.5',glm5:'2.5',glm53flash:'2.5',glm54:T`\gamma`,
        dsv4:'2.5',dsv41:'1.5',pangur:'2.5',pangu2pro:'2.5',trinitylarge:'2.448',
        hy4:'2.827',hy4flash:'3.998',nemotron3super:'5',nemotron3ultra:'5',marin535b:'2.5'}[id] || '';
      add('weights',scale?'Normalize then scale the original scores':'Normalize the original scores',
        norm('s',scale,muse?'+10^{-15}':marin?'+10^{-9}':''));
    }
  }

  // Weights are attached to the matching expert outputs. Jointly weighted shared
  // experts in Inkling 1 and the sigmoid-gated shared branch in Qwen3-Next differ.
  if (muse || marin) {
    add('latent-down','Compress only the expert input',T`u_0=xW_D`);
    add('latent-norm','Normalize the latent token',
      muse ? T`u=\operatorname{rms}(u_0)\odot(1+g_{\rm in})` : T`u=\operatorname{rmsnorm}(u_0)`);
  }
  if (id === 'qwen3next') {
    add('shared-gate-activation','Gate the shared output separately',T`S'=\sigma(xw_s)S(x)`);
  }
  if (gpt) add('expert0 expert1 expert2','Normalize over four logits',T`w=\operatorname{softmax}(z_I)`);
  else if (is('mixtral','qwen3','mistral4','gshard','qwen3next')) {
    add('expert0 expert1 expert2','Normalize the selected scores',norm(id==='qwen3next'?'s':'p'));
  } else if (id==='glam') {
    add('expert0 expert1','Gate rescaling unspecified',T`w_i=\operatorname{Gate}_i(p,I)`);
  } else if (muse) {
    add('expert-norm0 expert-norm1 expert-norm2','Apply gain before normalizing each expert',T`e_i=\operatorname{rms}(E_i(u)\odot(1+g))`);
  } else if (is('mai1','mai2')) add('expert0 expert1 expert2','Mixing rule undisclosed',T`w_i=\operatorname{Weight}(s,I,i)`);
  else if (!has('weights') || is('nemotron3super','nemotron3ultra','dsv41','dsv4','glm45','glm5','glm53flash','kimik2','trinitylarge','beam2')) {
    const expr = id === 'beam2' ? T`E_i(x)=\operatorname{SiTU\!-\!GLU}_i(x)W_{d,i}` :
      T`e_i=E_i(${x}),\quad i\in I`;
    add('expert0 expert1 expert2','Run selected experts',expr);
  }
  const gate = is('grok1','grok2','switch')?'p':id==='dsv2'?'s':'w';
  const expertValue = muse?'e_i':T`E_i(${x})`;
  const routedExpr = mixture(gate,expertValue);
  const weightNodes = 'expert-weight0 expert-weight1 expert-weight2 weight0 weight1 weight2';
  if (id==='gshard') {
    add(weightNodes,'Capacity and sampling can skip an expert',T`r_i=m_i w_i E_i(x),\quad m_i\in\{0,1\}`);
    add('combine','Add accepted outputs',T`y=\sum_{i\in I}r_i`);
    return;
  }
  if (id==='switch') {
    add(weightNodes,'Keep the winning softmax probability',T`j=\arg\max_i p_i,\quad w_j=p_j`);
    add('combine','Skip if the expert is full',T`y=m_j p_j E_j(x),\quad m_j\in\{0,1\}`);
    return;
  }
  if (id==='inkling1') {
    add(weightNodes+' shared-weights','Use a separate weight for each expert',T`r_i=w_iE_i(x),\quad i\in I\cup H`);
    add('combine','Combine all eight expert outputs',T`y=\sum_{i\in I}r_i+\sum_{i\in H}r_i`);
    return;
  }
  add(weightNodes,'Weight each selected output',T`r_i=${gate}_i\,${expertValue}`);
  if (id==='grok2') {
    add('combine','Sum both routed outputs',T`v=${routedExpr}`);
    add('branch-sum','Add the dense GeGLU branch',T`a=S(x)+v`);
    add('branch-scale','Scale the combined branch',T`b=\frac{1}{\sqrt{2}}\,a`);
    add('output-norm','Normalize before writing',T`y=\operatorname{rmsnorm}_{\rm out}(b)`);
    add('residual-add','Add to the post-attention stream',T`r'=r+\operatorname{rmsnorm}_{\rm out}\!\left(\frac{S(x)+v}{\sqrt{2}}\right)`);
    return;
  }
  if (id==='glm54') {
    add('weighted-sum','Sum the routed outputs',T`r=${routedExpr}`);
    add('output','Add the shared branch',T`y=r+S(x)`);
    return;
  }
  const afterScale={dsv2:'16',dsv3:'2.5',beam:'2.5',inkling2:'8',inkling2mini:'8',minimaxm3:'2',minimaxm4:T`\gamma`}[id];
  const middle = latent || shared || afterScale;
  add(kimi?'weighted':is('pangu718','pangur','pangu2pro')?'routed':'combine',
      latent?'Sum at latent width':'Sum weighted expert outputs',
      T`${middle?'r':'y'}=${routedExpr}`);
  if (afterScale) add('routed-scale scale',shared?'Scale only the routed branch':'Scale the routed sum',T`${shared?'v':'y'}=${afterScale}\,r`);
  if (latent) {
    if (kimi) add('latent-norm','Normalize after summing',T`\tilde r=\operatorname{rmsnorm}(r)`);
    add('latent-up up','Expand back to model width',T`${shared?'v':'y'}=${kimi?T`\tilde r`:'r'}W_U`);
  }
  if (shared) {
    const branch = id === 'qwen3next' ? "S'" : sharedSum;
    const lhs = id === 'hy4flash' ? T`v_{\rm sum}` : 'y';
    const rhs = latent||afterScale?'v':'r';
    const sharedAdd = is('pangu718','pangu2pro','pangur')?'out':is('hy4','hy4flash')?'sum':'*0';
    add(sharedAdd,'Add the shared branch',T`${lhs}=${rhs}+${branch}`);
    if (id==='hy4flash') add('postnorm','Normalize the combined output',T`y=\operatorname{rmsnorm}(v_{\rm sum})`);
  }
});
