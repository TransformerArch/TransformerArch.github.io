// Read the operations present in the selected layer. All feature vectors are rows.
(function (root, ffnMath) {
  if (typeof module === 'object' && module.exports) module.exports = ffnMath;
  else root.ffnMath = ffnMath;
})(globalThis, function ffnMath(ctx) {
  'use strict';
  const {m, p, view, add, has, desc, T} = ctx;
  const id = m.id;
  const rms = T`\operatorname{rms}`;
  const gelu = T`\operatorname{GELU}`;

  if (view === 'norm') {
    if (id === 'muse') {
      // These columns represent three distinct sites and execute side by side.
      add('input0 input1 input2', 'Normalize each token across channels',
          T`r(x)=\frac{x}{\sqrt{\operatorname{mean}(x^2)+\epsilon}}`);
      add('op0-0 op0-1 output0', 'Read with a zero-centered gain', T`y=r(x)\odot(1+W_g)`);
      add('op1-0 op1-1 output1', 'Write attention without a gain', T`y=r(x)`);
      add('op2-0 op2-1 output2', 'Scale expert and MoE writes first', T`y=r(x\odot(1+W_g))`);
      return;
    }
    if (id === 'museglimmer') {
      add('embed-input branch-input final-input', 'Scale by the root mean square',
          T`r_\epsilon(x)=\frac{x}{\sqrt{\operatorname{mean}(x^2)+\epsilon}}`);
      add('embed-norm embed-output', 'Normalize the embedding without a gain', T`x_0=r_{10^{-5}}(e)`);
      add('branch-norm branch-output', 'Use a zero-centered channel gain', T`y=r_\epsilon(x)\odot(1+W_g)`);
      add('branch-norm', 'Read and write with different epsilons', T`\epsilon_{\rm read}=10^{-5},\quad\epsilon_{\rm write}=10^{-8}`);
      add('final-norm final-output', 'Apply the final learned gain', T`y=r_{10^{-5}}(x)\odot W_g`);
      return;
    }
    if (!p.norm) {
      add('input operation scale out', 'Normalization rule unspecified', T`y=\operatorname{Norm}(x)`);
      return;
    }
    const centered = p.norm === 'LayerNorm';
    const x = id === 'panguultra' ? 'z' : 'x';
    const normalized = centered ? T`\widehat{x}` : rms+'('+x+')';
    const gainFree = id === 'talkie1930';
    // Keep the input and the normalization step on the same equation during playback.
    add(gainFree ? 'input norm output' : 'input operation norm',
        centered ? 'Center and normalize across channels' :
        gainFree ? 'Normalize without a gain' : 'Normalize across channels',
        centered ? T`\widehat{x}=\dfrac{x-\operatorname{mean}(x)}{\sqrt{\operatorname{var}(x)+\epsilon}}` :
        normalized+T`=\dfrac{${x}}{\sqrt{\operatorname{mean}(${x}^2)+\epsilon}}`);
    if (gainFree) return;
    const centeredGain = /1\s*\+\s*W/.test(desc('scale'));
    const bias = /channel gain and bias|\+\s*b\b/.test(desc('scale'));
    const gain = centeredGain ? '(1+W_g)' : id === 'panguultra' ? T`\gamma` : 'W_g';
    add('scale gain out output', centeredGain ? 'Learn an offset from unit gain' :
        bias ? 'Apply channel gain and bias' : 'Apply the learned channel gain',
        (id === 'marin535b' ? 'u=' : 'y=')+normalized+T`\odot `+gain+(bias?'+b':''));
    return;
  }

  if (view === 'lm-head') {
    if (id === 'minicpm1') {
      add('input scale', 'Divide by the width multiplier', T`u=\frac{1}{9}x_{\rm final}`);
      add('head logits', 'Reuse the embedding matrix', T`\ell=uE^{\mathsf T}`);
    } else if (id === 'talkie1930') {
      add('input norm', 'Normalize without a learned gain', T`u=\frac{x}{\sqrt{\operatorname{mean}(x^2)+\epsilon}}`);
      add('weight weight-gain', 'Scale the untied weight by one learned scalar', T`W_{\rm eff}=gW_{\rm out}`);
      add('head output', 'Read out vocabulary logits', T`\ell=uW_{\rm eff}^{\mathsf T}`);
    } else if (id === 'inkling1') {
      add('input norm', 'Normalize the final residual', 'u='+rms+T`(x)\odot W_g`);
      add('head-scale', 'Scale the hidden state before readout', T`u'=\frac{1}{24}u`);
      add('head', 'Project to the padded vocabulary', T`z=u'W_{\rm out}\in\mathbb R^{201024}`);
      add('trim', 'Remove the extra logits', T`\ell=z_{1:200058}`);
    } else if (id === 'inkling2' || id === 'inkling2mini') {
      const count = id === 'inkling2' ? 9 : 5;
      add('head0', 'Normalize the embedding and block sums', 'v_j='+rms+T`(s_j),\quad j=1,\ldots,`+count);
      add('head0', 'Mix the sources with the final depth query',
          T`h=\operatorname{softmax}(q_{\rm out}V^{\mathsf T}/\sqrt{`+p.hiddenSize+T`})V`);
      add('head1', 'Apply the final learned gain', 'u='+rms+T`(h)\odot W_g`);
      add('head2', 'Project directly to the unpadded vocabulary', T`z=uW_{\rm out}\in\mathbb R^{200058}`);
      add('head3 head4', 'Bound the vocabulary logits', T`\ell=30\tanh\!\left(\frac{z}{30}\right)`);
    } else if (id === 'marin535b') {
      add('input norm', 'Apply the final rmsnorm', 'u='+rms+T`(x)\odot W_g`);
      add('transform', 'Predict a channel gate via 128 features', T`g=\sigma(\operatorname{SiLU}(uW_d)W_u)`);
      add('head', 'Gate then project to vocabulary logits', T`\ell=(u\odot g)W_{\rm out}`);
      add('output', 'Penalize large log normalizers', T`\mathcal L=\operatorname{CE}(\ell,t)+10^{-4}(\log\sum_j e^{\ell_j})^2`);
    } else if (id === 'muse' || id === 'museglimmer') {
      add('input norm', 'Apply the final learned gain', 'u='+rms+T`(x)\odot W_g`);
      add('head', 'Project to vocabulary logits', T`z=uW_{\rm out}`);
      add('scale', 'Apply the fixed output multiplier', T`s=\frac{1}{\sqrt{${id === 'muse' ? 32 : 26}}}z`);
      add('softcap output', 'Soft-cap the scaled logits', T`\ell=20\tanh\!\left(\frac{s}{20}\right)`);
    }
    return;
  }

  if (view === 'parallel-block') {
    const split = id === 'gptneox', mqa = id === 'palm';
    if (split) {
      add('input attn-norm mlp-norm', 'Read the same state with two independent norms',
          T`X_A=\operatorname{LN}_1(x),\quad X_M=\operatorname{LN}_2(x)`);
      add('fused-in', 'Group the two projections without mixing inputs',
          T`U=[X_A\mid X_M]\operatorname{diag}(W_{QKV},W_u)+b`);
    } else {
      add('input', 'Share the normalized input', T`X=\operatorname{LN}(x)`);
      add('fused-in', 'Project both paths together', mqa ?
          T`U=X[W_Q\mid W_K\mid W_V\mid W_u\mid W_g]` :
          T`U=X[W_Q\mid W_K\mid W_V\mid W_u]+[0\mid b_u]`);
    }
    add('split-input', 'Separate attention and FFN channels', mqa ?
        T`[Q\mid K\mid V\mid u\mid g]=U` : T`[Q\mid K\mid V\mid u]=U`);
    add('q-reshape k-reshape v-reshape', mqa ? 'Share one KV pair across query heads' : 'Pair each query with its own KV head',
        T`h=1,\ldots,`+p.heads+T`,\quad j(h)=`+(mqa?'1':'h'));
    add('q-rope k-rope', mqa ? 'Rotate all query and key channels' : 'Rotate the first '+p.ropeDims+' query and key channels',
        mqa ? T`w'_t=w_tR_t^{\mathsf T},\quad w\in\{q,k\}` :
        T`w'_t=[w_{t,r}R_t^{\mathsf T}\mid w_{t,\rm rest}],\quad w\in\{q,k\}`);
    if (mqa) {
      add('silu', 'Activate the gate', T`a=g\odot\sigma(g)`);
      add('*0 ffn', 'Gate the FFN features', T`f=a\odot u`);
    } else {
      add('gelu ffn', 'Activate the FFN branch', 'f='+gelu+'(u)');
    }
    add('attention', 'Mix values using causal query–key scores',
        T`Z_h=\operatorname{softmax}(Q'_h{K'_{j(h)}}^{\mathsf T}/\sqrt{`+p.headDim+T`}+M)V_{j(h)}`);
    add('head-merge', 'Merge the attention heads', T`Z=[Z_1\mid\cdots\mid Z_{`+p.heads+'}]');
    add('concat', 'Join attention and FFN channels', T`C=[Z\mid f]`);
    add('fused-out', 'Project both branches and sum', T`y=ZW_O+fW_d`+(mqa?'':split?'+b_O+b_d':'+b_d'));
    add('output', 'Add both updates in one residual write', T`x_{\rm next}=x+y`);
    return;
  }

  const dense = view === 'mlp', shared = view === 'shared-expert';
  const out = dense ? 'y' : shared ? 'E_s(X)' : 'E_i(X)';
  const name = dense ? 'FFN' : shared ? 'Shared expert' : 'Routed expert';
  if (has('unmapped')) {
    add('input unmapped output', name+' · internal operations unverified',
        dense ? T`y=\operatorname{FFN}(X)` : 'y='+out);
    return;
  }
  if (id === 'pangupi') {
    add('start project', 'Project the input separately for each response',
        T`u_i=XW_{1,i},\quad i\in\{1,2\}`);
    add('term1 term2', 'Apply both nonlinear responses', T`a_1=\phi_1(u_1),\quad a_2=\phi_2(u_2)`);
    add('combine', 'Sum across the two paths', T`p=a_1+a_2`);
    add('out', 'Project back to the model width', T`y=pW_2`);
    return;
  }
  const gated = has('gate') || has('gate-proj');
  const upBias = ['transformer','gpt1','gpt2','gpt3','gptneo','gptj','gptneox','opt','glm130b','gptoss'].includes(id);
  const inlineCap = id === 'dsv4' || id === 'dsv41';
  const me = id === 'muse';
  const kind = desc('activation');
  const x = gated ? 'g' : 'u';

  // Routing may reduce the width before the expert. Use the selected graph's input.
  const shape = desc('input').replace(/,(?=\d{3}\b)/g,'');
  const width = shape.match(/(?:width\s+|,\s*)(\d+)(?:\]|$)/i)?.[1] ||
                shape.match(/(\d+)\s+channels/i)?.[1] || 'd';
  const axes = view === 'expert' ? 'N_i' : T`B\times T`;
  add('input', view === 'expert' ? 'Tokens assigned to this expert' : 'All token positions',
      T`X\in\mathbb R^{`+axes+T`\times `+width+'}');
  add('up up-proj', name+' · up projection',
      inlineCap ? T`u=\operatorname{clip}(XW_u,-10,10)` : 'u=XW_u'+(upBias?'+b_u':''));
  add('gate gate-proj', 'Gate projection',
      inlineCap ? T`g=\min(XW_g,10)` : 'g=XW_g'+(upBias?'+b_g':''));

  const hidden = gated ? 'p' : 'a';
  if (id === 'beam2') {
    add('gate-cap', 'Bound the linear gate factor', T`\bar g=a\tanh(g/a)`);
    add('gate-sigmoid', 'Apply sigmoid to the raw gate', T`s=\sigma(g)`);
    add('up-cap', 'Bound the up branch', T`\bar u=b\tanh(u/b)`);
    add('gate-product', 'Combine the two gate factors', T`v=\bar g\odot s`);
    add('product', 'Bound the joint response', T`p=v\odot\bar u,\quad |p_j|\le ab`);
  } else if (has('situ') || has('gate-factor')) {
    add('situ gate-factor', 'Keep the raw gate inside the sigmoid', T`a=4\tanh\!\left(\frac{g}{4}\right)\odot\sigma(g)`);
    add('up-softcap up-cap', 'Soft-cap the up branch', T`\bar u=25\tanh\!\left(\frac{u}{25}\right)`);
    add('*0 product', 'Multiply the bounded features', T`p=a\odot\bar u,\quad |p_j|\le100`);
  } else if (has('offset')) {
    add('up-clamp', 'Clip the up branch on both sides', T`\bar u=\operatorname{clip}(u,-7,7)`);
    add('gate-clamp', 'Cap only the positive gate tail', T`\bar g=\min(g,7)`);
    add('offset', 'Shift the clipped features', T`u'=\bar u+1`);
    add('activation', 'Use the capped gate in both factors', T`a=\bar g\odot\sigma(1.702\bar g)`);
    add('*0', 'Gate the shifted features', T`p=a\odot u'`);
  } else {
    const clamped = has('up-clamp') || has('clamp-up');
    if (clamped) {
      add('up-clamp clamp-up', 'Clip the up branch on both sides', T`\bar u=\operatorname{clip}(u,-10,10)`);
      add('gate-clamp clamp-gate', 'Limit the gate from above', T`\bar g=\min(g,10)`);
    }
    if (/ReLU²|ReLU\^2/i.test(kind)) {
      add('activation', 'Square the positive responses', T`a=\max(0,u)^2`);
    } else if (/ReLU/i.test(kind)) {
      add('activation', 'Zero the negative channels', T`a=\max(0,u)`);
    } else if (/FastGELU/i.test(kind)) {
      add('activation', 'FastGELU response', T`a=u\odot\sigma(1.702u)`);
    } else if (/GELU/i.test(kind)) {
      if (['gpt1','gpt2','gptneo'].includes(id)) {
        add('activation', 'GELU · tanh approximation', T`a=\tfrac12u[1+\tanh(\sqrt{2/\pi}(u+0.044715u^3))]`);
      } else {
        add('activation', gated ? 'Apply GELU to the gate' : 'Apply GELU', 'a='+gelu+'('+x+')');
      }
    } else if (/SiLU/i.test(kind)) {
      add('activation', 'Apply SiLU to the gate',
          clamped ? T`a=\bar g\odot\sigma(\bar g)` : T`a=g\odot\sigma(g)`);
    }
    if (gated) add('*0', 'Multiply channels elementwise', clamped ? T`p=a\odot\bar u` : T`p=a\odot u`);
  }
  const bias = upBias ? '+b_d' : '';
  const finalIds = me ? 'down' : 'down down-proj output';
  add(finalIds, 'Project back to the input width', (me?'y':out)+'='+hidden+'W_d'+bias);
  if (me) {
    add('gain', 'Scale channels before normalizing', T`v=y\odot(1+W_g)`);
    add('norm', 'Normalize the expert output', T`E_i(X)=\frac{v}{\sqrt{\operatorname{mean}(v^2)+10^{-8}}}`);
    add('weight output', 'Weight this expert in latent space', T`z\leftarrow z+\alpha_i E_i(X)`);
  }
});
