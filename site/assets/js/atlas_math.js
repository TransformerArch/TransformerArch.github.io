/* Shared LaTeX presentation for HTML notes and SVG labels. The authored data stays unchanged. */
(function(root,factory){
  const api=factory();
  if(typeof module==='object'&&module.exports)module.exports=api;
  else {root.AtlasMath=api;api.runtime=api.install(root);}
})(typeof globalThis!=='undefined'?globalThis:this,function(){
  'use strict';
  const greek={alpha:'alpha',beta:'beta',gamma:'gamma',delta:'delta',epsilon:'epsilon',eps:'varepsilon',theta:'theta',lambda:'lambda',mu:'mu',sigma:'sigma',phi:'phi',tau:'tau',rho:'rho',eta:'eta',Delta:'Delta',Phi:'Phi',Sigma:'Sigma',α:'alpha',β:'beta',γ:'gamma',δ:'delta',ε:'varepsilon',θ:'theta',λ:'lambda',μ:'mu',σ:'sigma',φ:'phi',τ:'tau',ρ:'rho',η:'eta',Δ:'Delta',Σ:'Sigma'};
  const functions=new Set('sqrt rms RMS RMSNorm LayerNorm Norm norm N N_in N_out Norm_in Norm_out F f h L2 C_c C_R GRN GRN_Q GRN_K GRN_V softmax softmax_row sigmoid SiLU GELU ReLU tanh exp log ln max min mean std diag transpose clip Conv conv RoPE Attention MHA FFN SDPA merge_heads final_norm LMHead lmhead softplus Phi'.split(' '));
  const words=new Set('head_dim d_model d_base dim d_h d_c d_R H_KV L_base base_N depth_scores source embedding output logits scaled_logits content position decay prediction delta gate up gate_input value score sum count scale multiplier latent state residual hidden beta1 beta2 alpha1 alpha2 x0 x1 x2 h0 h1 h2 c1 c2 r1 r2 dt_bias A_log attn logit P_next S_bar S_prev'.split(' '));
  const escape=s=>String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
  const textTex=s=>String(s).replace(/\\/g,'\\textbackslash{}').replace(/([{}%$#&_])/g,'\\$1').replace(/\^/g,'\\textasciicircum{}').replace(/~/g,'\\textasciitilde{}');
  const literal=s=>'\\text{'+textTex(s)+'}';
  function name(s){
    if(greek[s])return '\\'+greek[s];
    if(s==='∞')return '\\infty';
    if(s==='T')return 'T';
    if(s.includes('_')){const [a,...b]=s.split('_');return name(a)+'_{'+b.map(x=>greek[x]?'\\'+greek[x]:x.length===1||/^\d+$/.test(x)?x:'\\mathrm{'+x+'}').join(',')+'}';}
    const numbered=s.match(/^([a-zA-Z]|alpha|beta)(\d+)$/);if(numbered)return name(numbered[1])+'_{'+numbered[2]+'}';
    return s.length===1||/^[A-Z]{1,3}$/.test(s)?s:'\\mathrm{'+s+'}';
  }
  function allowed(s){return s in greek||s==='∞'||functions.has(s)||words.has(s)||/^[A-Za-z]$|^[A-Z]{1,5}$/.test(s)||/^(?:[a-zA-Z]|alpha|beta|gamma|lambda|sigma|softmax|Norm|GRN)_[A-Za-z0-9_]+$/.test(s);}
  function tokenize(source){
    const tokens=[],re=/\s+|(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:e[+-]?\d+)?|\.\d+(?:e[+-]?\d+)?|[A-Za-z][A-Za-z0-9]*(?:_[A-Za-z0-9]+)*|[αβγδεθλμσφτρηΔΣ∞]|\|\||<=|>=|!=|->|≈|≤|≥|ᵀ|[+\-*/^=(),\[\]{}'_]|\S/g;
    for(const m of source.matchAll(re)){if(/^\s+$/.test(m[0]))continue;tokens.push({v:m[0],start:m.index,end:m.index+m[0].length});}return tokens;
  }
  const precedence={'=':1,'≈':1,'<=':1,'>=':1,'≤':1,'≥':1,'<':1,'>':1,'!=':1,'+':2,'-':2,'*':3,'/':3,'@':3};
  const relation={'=':'=','≈':'\\approx','<=':'\\le','>=':'\\ge','≤':'\\le','≥':'\\ge','<':'<','>':'>','!=':'\\ne'};
  function parseAt(tokens,start){
    let i=start;const here=()=>tokens[i]?.v,take=()=>tokens[i++].v;
    const atom=()=>{
      let t=here(),n;
      if(t==null)throw Error('operand');
      if(t==='-'||t==='+'){take();const child=atom();return {tex:t+child.tex,strong:child.strong};}
      if(t==='('){take();n=expr(1);if(take()!==')')throw Error('parenthesis');n={tex:'\\left('+n.tex+'\\right)',strong:n.strong};}
      else if(t==='||'){
        take();n=expr(1);if(take()!=='||')throw Error('norm');if(here()==='_'){take();if(here()==='2')take();}
        n={tex:'\\left\\lVert '+n.tex+'\\right\\rVert_2',strong:true};
      }else if(/^(?:\d|\.\d)/.test(t)){
        take();const parts=t.split(/e/i);n={tex:parts[0].replace(/,/g,'{,}')+(parts.length>1?'\\cdot 10^{'+Number(parts[1])+'}':''),strong:parts.length>1};
      }else if(allowed(t)){
        take();let id=t;n={tex:name(id),strong:!!greek[id]};
        if(functions.has(id)&&here()==='('){
          take();const args=[];if(here()!==')')do{args.push(expr(1));if(here()!==',')break;take();}while(true);
          if(take()!==')')throw Error('function');const a=args.map(x=>x.tex);
          n={tex:id==='sqrt'?'\\sqrt{'+a[0]+'}':id==='transpose'?'\\left('+a[0]+'\\right)^{\\mathsf T}':id==='Phi'?'\\Phi\\left('+a.join(',')+'\\right)':'\\operatorname{'+id.replace(/_/g,'\\_')+'}\\left('+a.join(',\\,')+'\\right)',strong:true};
        }
      }else throw Error('not math');
      while(true){
        if(here()==='^'){
          take();let power;
          if(here()==='{'){take();const a=[];while(here()&&here()!=='}')a.push(take());if(take()!=='}')throw Error('power');power=a.join('');}
          else{const a=atom();power=a.tex;}
          n={tex:n.tex+'^{'+(power==='T'?'\\mathsf T':power)+'}',strong:true};
        }else if(here()==='ᵀ'){take();n={tex:n.tex+'^{\\mathsf T}',strong:true};}
        else if(here()==="'"){take();n={tex:n.tex+'^{\\prime}',strong:n.strong};}
        else if(here()==='['){
          // Indices are only accepted when tightly attached; shape annotations stay ordinary text.
          if(tokens[i-1].end!==tokens[i].start)break;
          take();const a=[];do{a.push(expr(1).tex);if(here()!==',')break;take();}while(true);
          if(take()!==']')throw Error('index');n={tex:n.tex+'\\left['+a.join(',')+'\\right]',strong:n.strong};
        }else break;
      }
      return n;
    };
    const expr=(min)=>{
      let left=atom();
      while(i<tokens.length){
        let op=here(),prec=precedence[op],implicit=false;
        // Products such as QK^T V, 2L and sigmoid(x) V have no written multiplication sign.
        if(prec==null&&min<=3&&op!==')'&&op!==']'&&op!=='}'&&op!==','&&op!=='||'&&op!=='_'&&(allowed(op)||op==='(')){
          if(op==='x'&&/^\d/.test(tokens[i+1]?.v||'')){op='*';prec=3;}
          else {op='*';prec=3;implicit=true;}
        }
        if(prec==null||prec<min)break;
        const before=i;if(!implicit)take();let right;
        try{right=expr(prec+1);}catch{i=before;break;}
        left={tex:op==='/'?'\\frac{'+left.tex+'}{'+right.tex+'}':left.tex+(implicit||op==='@'?'\\,':op==='*'?'\\mathbin{*}':(relation[op]?' '+relation[op]+' ':op))+right.tex,strong:left.strong||right.strong||(!implicit&&op!=='+'&&op!=='-')};
      }return left;
    };
    let prefix='';if(here()==='*'||here()==='/')prefix=take();
    const n=expr(1);
    if(prefix)n.tex=(prefix==='*'?'\\mathbin{*}\\,':'\\mathbin{/}\\,')+n.tex;
    return {...n,strong:n.strong||!!prefix,end:i};
  }
  // Cases with sums, compound matrix indices or prose in an operator need explicit notation.
  const exact=new Map([
    ['f(u) = max(0, u)^2',String.raw`f(u)=\max(0,u)^2`],
    // Residual streams are rows. The previous A in Single-Pass mHC is intentional.
    ['l_g = s_g * p_g + b_g',String.raw`\ell_g=s_g p_g+b_g`],
    ['B = Sinkhorn(l_mix)^T',String.raw`B=\operatorname{Sinkhorn}(\ell_{\mathrm{mix}})^{\mathsf T}`],
    ['A = sigmoid(l_read) + eps',String.raw`A=\sigma(\ell_{\mathrm{read}})+\varepsilon`],
    ['C = 2 * sigmoid(l_write)',String.raw`C=2\sigma(\ell_{\mathrm{write}})`],
    ['z = A_l X_l',String.raw`z=A_\ell X_\ell`],
    ['z = A_(l-1) X_l',String.raw`z=A_{\ell-1}X_\ell`],
    ['Y = B_l X_l',String.raw`Y=B_\ell X_\ell`],
    ['U = C_l h',String.raw`U=C_\ell h`],
    ['X_next = Y + U',String.raw`X_{\ell+1}=Y+U`],
    ['X_next = B_l X_l + C_l h',String.raw`X_{\ell+1}=B_\ell X_\ell+C_\ell h`],
    ['z = sum_i a_i X_i',String.raw`z=\sum_{i=1}^{4}a_i X_i`],
    ['U_i = c_i h',String.raw`U_i=c_i h,\quad i=1,\ldots,4`],
    ['z = A_head X',String.raw`z=A_{\mathrm{head}} X`],
    ['z = A_last X',String.raw`z=A_{\mathrm{last}} X`],
    ['z = mean_i X_i',String.raw`z=\tfrac{1}{4}\sum_{i=1}^{4}X_i`],
    ['z = a^T R = sum_i a_i r_i',String.raw`z=a^{\mathsf T}R=\sum_{i=1}^{4} a_i r_i`],
    ["r_i' = cos(θ_i) r_i + sin(θ_i) u_i",String.raw`r'_i=\cos\theta_i\,r_i+\sin\theta_i\,u_i`],
    ["||r_i'||_2^2 = cos²(θ_i) + sin²(θ_i) = 1",String.raw`\lVert r'_i\rVert_2^2=\cos^2\theta_i+\sin^2\theta_i=1`],
    ['z = H_pre X',String.raw`z=H_{\mathrm{pre}}X`],
    ['Y = H_res X',String.raw`Y=H_{\mathrm{res}}X`],
    ['U = H_post h',String.raw`U=H_{\mathrm{post}}h`],
    ['Weights * cached latent',String.raw`P\,c_{KV}`],
    ['z = scaled logits',String.raw`z=\text{scaled logits}`],
    ['z = scaled LM logits',String.raw`z=\text{scaled LM logits}`],
    ['Gate * expert output',String.raw`g_i*e_i`],
    ['Σ α = 1',String.raw`\sum_i\alpha_i=1`],
    ['W_Q,abs[h] = (W^UK[h])^T * W^UQ,C[h]',String.raw`W_{Q,\mathrm{abs}}^{(h)}=(W^{UK}_{h})^{\mathsf T}W^{UQ,C}_{h}`],
    ['W_O,abs = [ W^O[h] * W^UV[h] ] over heads',String.raw`W_{O,\mathrm{abs}}=\left[W^O_h W^{UV}_h\right]_{h=1}^{H}`],
    ['W_Q,abs = W_UK^T * W_Q,C',String.raw`W_{Q,\mathrm{abs}}=W_{UK}^{\mathsf T}W_{Q,C}`],
    ['W_O,abs,h = W_O,h * W_UV,h',String.raw`W_{O,\mathrm{abs},h}=W_{O,h}W_{UV,h}`],
    ['z[h] = sum_j p[h,j] * c_KV[j]',String.raw`z_h=\sum_j p_{h,j}\,c_{KV,j}`],
    ['h_read = sum_i softmax(depth_scores)_i * source_i',String.raw`h_{\mathrm{read}}=\sum_i\operatorname{softmax}(s^{\mathrm{depth}})_i\,v_i`],
    ['h = sum_i alpha_i * V_i',String.raw`h=\sum_i\alpha_i V_i`],
    ['r = Σ α_i * value_i',String.raw`r=\sum_i\alpha_i v_i`],
    ['r = sum_i softmax(depth scores)_i * value_i',String.raw`r=\sum_i\operatorname{softmax}(s^{\mathrm{depth}})_i v_i`],
    ['x_next = alpha_A/M * x + beta_A/M * h',String.raw`x_{\mathrm{next}}=\alpha_{A/M}*x+\beta_{A/M}*h`],
    ['alpha_A/M',String.raw`\alpha_{A/M}`],['beta_A/M',String.raw`\beta_{A/M}`],
    ['r_Q, r_K, r_V = GRN_Q/K/V(G)',String.raw`r_Q,r_K,r_V=\operatorname{GRN}_{Q/K/V}(G)`],
    ['r_Q, r_K, r_V',String.raw`r_Q,\ r_K,\ r_V`],
    ['(e + sum_i h_i) / sqrt(k + 1)',String.raw`\frac{e+\sum_{i=1}^{k}h_i}{\sqrt{k+1}}`],
    ['e + sum_i h_i / L',String.raw`e+\frac{1}{L}\sum_{i=1}^{k}h_i`],
    ['(dense + top-2 of 8) / sqrt(2)',String.raw`\frac{h_{\mathrm{dense}}+h_{\mathrm{top}\text{-}2}}{\sqrt{2}}`],
    ['Attention weights * V',String.raw`P V`],['Weights * V',String.raw`P V`],
    ['W^UK',String.raw`W^{UK}`],['W^UV',String.raw`W^{UV}`],['W^UQ,C',String.raw`W^{UQ,C}`],['W^DKV',String.raw`W^{DKV}`],['W^DQ',String.raw`W^{DQ}`],['W^KR',String.raw`W^{KR}`],
  ]);
  const exactKeys=[...exact.keys()].sort((a,b)=>b.length-a.length);
  function segments(source){
    source=String(source);const result=[];let cursor=0;
    const pushText=t=>{if(!t)return;const p=result.at(-1);if(p&&p.text!=null)p.text+=t;else result.push({text:t});};
    while(cursor<source.length){
      // Explicit LaTeX is never reparsed as legacy notation.
      const tail=source.slice(cursor),delim=tail.match(/^(\$\$|\\\(|\\\[|\$)/);
      if(delim){const start=delim[0],end=start==='\\('? '\\)':start==='\\['?'\\]':start,stop=source.indexOf(end,cursor+start.length);if(stop>cursor+start.length){result.push({tex:source.slice(cursor+start.length,stop),source:source.slice(cursor,stop+end.length)});cursor=stop+end.length;continue;}}
      const key=exactKeys.find(k=>source.startsWith(k,cursor)&&(cursor===0||!/[\w]/.test(source[cursor-1]))&&!/[\w]/.test(source[cursor+k.length]||''));
      if(key){result.push({tex:exact.get(key),source:key});cursor+=key.length;continue;}
      // Q/K names a pair of tensors, even before a math-like label such as RMSNorm.
      // Treat it like SWA/GA, not a quotient of Q by K and the following label.
      const protectedSpan=tail.match(/^(?:Q\s*\/\s*K(?:\s*\/\s*V)?|K\s*\/\s*V|(?:SWA|GA|MLA|MHA|GQA|MQA)\s*\/\s*(?:SWA|GA|MLA|MHA|GQA|MQA)|\[B,\s*[^\]\n]+\]|\d+(?:\.\d+)?[BMKT](?:\s*\/\s*\d+(?:\.\d+)?[BMKT])?)(?![A-Za-z0-9_])/);
      if(protectedSpan){pushText(protectedSpan[0]);cursor+=protectedSpan[0].length;continue;}
      const candidate=tail.match(/^(?:[A-Za-zαβγδεθλμσφτρηΔΣ∞]|\d|[(*|]|\.\d|\/\s*sqrt\()/);
      if(candidate&&(cursor===0||!/[\w]/.test(source[cursor-1]))){
        const ts=tokenize(tail);try{
          const p=parseAt(ts,0),end=ts[p.end-1]?.end,raw=tail.slice(0,end);
          // A bare Greek letter is useful in SVG/inline prose too. Plain variables and shapes are not reformatted.
          if(end&&p.strong&&!/^\s*(?:[A-Z][A-Za-z]*\s*\/\s*[A-Z])\s*$/.test(raw)){
            result.push({tex:p.tex,source:raw});cursor+=end;continue;
          }
        }catch{ /* Prose or incomplete expression: keep the authored text. */ }
      }
      pushText(source[cursor++]);
    }
    return result;
  }
  function toTex(source){const parts=segments(source);return parts.some(p=>p.tex)?parts.map(p=>p.tex||literal(p.text)).join(''):null;}
  function isEquation(source){
    if(source.includes('=')&&exact.has(source.trim()))return true;
    return /\b(?:rms|RMS|RMSNorm|LayerNorm|sqrt|softmax|sigmoid|tanh|clip|C_c|L2)\s*\(/.test(source)||/^(?:[A-Za-z](?:_[A-Za-z0-9,]+)?(?:\[[^\]]+\])?(?:\([^)]*\))?|alpha|beta|gamma|delta|logits|output|S_bar|S_prev|P_next)\s*(?:'|\^\d+)?\s*=/.test(source.trim());
  }
  function equationHTML(source){
    return segments(source).map(p=>p.tex&&isEquation(p.source)?`<span class="atlas-math" data-latex="${escape(p.tex)}" aria-label="${escape(p.source)}">${escape(p.source)}</span>`:escape(p.source??p.text)).join('');
  }
  function html(source){return segments(source).map(p=>p.tex?`<span class="atlas-math" data-latex="${escape(p.tex)}" aria-label="${escape(p.source)}">${escape(p.source)}</span>`:escape(p.text)).join('');}
  function install(win){
    if(!win.document)return;
    win.MathJax={loader:{load:[]},tex:{packages:['base','ams'],maxBuffer:15000},svg:{fontCache:'none'},startup:{typeset:false},options:{enableMenu:false}};
    const cache=new Map(),processed=new WeakSet();let observer,busy=false,scheduled=false,ready=false,frame=0,disposed=false;const dirty=new Set();
    const svgNS='http://www.w3.org/2000/svg';
    function converted(tex){
      if(cache.has(tex))return cache.get(tex).cloneNode(true);
      const node=win.MathJax.tex2svg(tex,{display:false}).querySelector('svg');
      if(node.querySelector('[data-mml-node="merror"]'))throw Error('Invalid LaTeX: '+tex);
      node.removeAttribute('aria-hidden');node.setAttribute('role','img');node.setAttribute('aria-label',tex);node.style.color='inherit';node.style.width=node.getAttribute('width');node.style.height=node.getAttribute('height');node.style.maxWidth='none';
      if(cache.size>2000)cache.delete(cache.keys().next().value);cache.set(tex,node.cloneNode(true));return node;
    }
    function paintHTML(el){
      try{const svg=converted(el.dataset.latex);el.replaceChildren(svg);el.dataset.mathReady='true';}catch(e){el.dataset.mathError='true';win.console?.warn(e.message);}
    }
    function paintSVG(el){
      if(!el.matches('.norm-formula,[data-math-equation]')||processed.has(el)||el.closest('[data-latex-rendered],.atlas-math,defs,title'))return;
      processed.add(el);const source=el.textContent,labelTex=el.dataset.labelTex;
      if(!source||el.children.length||(!labelTex&&!isEquation(source))||el.closest('[data-node="scores"],[data-node="qk"]'))return;
      // Layer counters are updated directly by the animation controller.
      if(el.hasAttribute('data-forward-block')||el.closest('.forward-counter'))return;
      const tex=labelTex||toTex(source);if(!tex)return;
      try{
        const svg=converted(tex),style=win.getComputedStyle(el),font=parseFloat(style.fontSize)||parseFloat(el.getAttribute('font-size'))||12;
        const vb=svg.getAttribute('viewBox').split(/\s+/).map(Number),exWidth=parseFloat(svg.getAttribute('width')),exHeight=parseFloat(svg.getAttribute('height'));
        const group=el.closest('[data-node],[data-map-node]'),shape=group?.querySelector('rect:not(.extrusion),polygon.projection-shape');
        let limit=Number(el.dataset.mathWidth)|| (shape?.tagName==='rect'?Number(shape.getAttribute('width'))-14:0);
        if(!limit&&group){const texts=[...group.querySelectorAll(':scope > text')],xs=texts.map(n=>Number(n.getAttribute('x')));if(xs.length)limit=Number(el.dataset.mathWidth)||400;}
        if(!limit){const root=el.ownerSVGElement,v=root?.getAttribute('viewBox')?.split(/\s+/).map(Number),x=Number(el.getAttribute('x'));const anchor=el.getAttribute('text-anchor')||style.textAnchor;limit=v?anchor==='middle'?Math.max(35,2*Math.min(x,v[2]-x)-12):anchor==='end'?Math.max(35,x-8):Math.max(35,v[2]-x-8):400;}
        // Preserve the existing baseline/row spacing. Fractions are bounded by the label's available height.
        const naturalW=exWidth*font*.5,naturalH=exHeight*font*.5;
        const siblingTexts=group?[...group.querySelectorAll(':scope > text')]:[],shapeH=Number(shape?.getAttribute('height'));
        const loneLabel=siblingTexts.length===1&&!group?.querySelector('.atlas-svg-math');
        const maxH=Number(el.dataset.mathHeight)||(loneLabel&&shapeH?Math.min(shapeH-10,font*2.6):font*1.65);
        const scale=Math.min(1,limit/naturalW,maxH/naturalH),w=naturalW*scale,h=naturalH*scale;
        const x=Number(el.getAttribute('x'))||0,y=Number(el.getAttribute('y'))||0,anchor=el.getAttribute('text-anchor')||style.textAnchor;
        const baseline=(vb[1]+vb[3])/vb[3]*h;
        svg.setAttribute('x',String(anchor==='middle'?x-w/2:anchor==='end'?x-w:x));svg.setAttribute('y',String(labelTex?y-font*.4-h/2:y-h+baseline));
        svg.setAttribute('width',String(w));svg.setAttribute('height',String(h));svg.style.width=w+'px';svg.style.height=h+'px';svg.style.verticalAlign='';svg.style.color=style.fill||'currentColor';svg.style.overflow='visible';
        const wrapper=win.document.createElementNS(svgNS,'g');wrapper.setAttribute('data-latex-rendered','true');wrapper.setAttribute('data-latex',tex);wrapper.setAttribute('class','atlas-svg-math');wrapper.setAttribute('aria-label',source);
        if(el.hasAttribute('transform'))wrapper.setAttribute('transform',el.getAttribute('transform'));
        wrapper.appendChild(svg);el.replaceWith(wrapper);
      }catch(e){win.console?.warn(e.message);}
    }
    const skip='script,style,pre,textarea,select,button,title,defs,svg,.atlas-math,[data-math-skip],.model-search-panel,.model-finder,#forward-controls,#forward-guide,.forward-counter';
    function collectHTML(scope){
      const walker=win.document.createTreeWalker(scope,win.NodeFilter.SHOW_TEXT),found=[];let node;
      while(node=walker.nextNode()){
        const p=node.parentElement;if(!p||p.closest(skip)||processed.has(node))continue;
        const equationPanel=p.closest('.rsm-formula,.df-rule-formula,.rsm-demo-formula,.rsm-norm-equations,.rsm-scale-order,[data-math-equation]');
        const modelNotes=p.closest('#model-notes,#training-notes,#compute-notes,#infra-notes');
        if(!equationPanel&&!modelNotes)continue;
        if(p.closest('code')&&!p.closest('.rsm-formula,.rsm-norm-equations,.rsm-demo-formula,.df-rule-formula'))continue;
        processed.add(node);const parts=segments(node.nodeValue).map(p=>modelNotes&&p.tex&&!isEquation(p.source)?{text:p.source}:p);if(!parts.some(p=>p.tex))continue;found.push([node,parts]);
      }
      for(const [node,parts] of found){if(!node.isConnected)continue;const frag=win.document.createDocumentFragment();for(const p of parts){if(p.text!=null)frag.appendChild(win.document.createTextNode(p.text));else{const span=win.document.createElement('span');span.className='atlas-math';span.dataset.latex=p.tex;span.setAttribute('aria-label',p.source);span.textContent=p.source;frag.appendChild(span);}}node.replaceWith(frag);}
    }
    function scan(){
      scheduled=false;if(!ready||busy||disposed)return;busy=true;observer?.disconnect();
      const scopes=dirty.size?[...dirty].filter(n=>n.isConnected):[win.document.body];dirty.clear();
      try{for(const scope of scopes){
        if(scope.namespaceURI!==svgNS)collectHTML(scope);
        const hosts=[...(scope.matches?.('.atlas-math[data-latex]')?[scope]:[]),...scope.querySelectorAll('.atlas-math[data-latex]:not([data-math-ready]):not([data-math-error])')];hosts.forEach(paintHTML);
        if(scope.matches?.('text')&&scope.namespaceURI===svgNS)paintSVG(scope);
        scope.querySelectorAll('svg text').forEach(paintSVG);
      }}finally{busy=false;observer?.observe(win.document.body,{childList:true,characterData:true,subtree:true});}
      win.dispatchEvent(new win.Event('atlas-math-rendered'));
    }
    function schedule(mutations){
      for(const m of mutations||[]){
        const target=m.target.nodeType===3?m.target.parentElement:m.target;
        if(!target||target.closest?.('.atlas-math,.atlas-svg-math,script,style,#forward-controls,#forward-guide,.forward-counter,[data-forward-block]'))continue;
        if(m.type==='characterData')processed.delete(m.target);
        for(const n of m.addedNodes||[]){if(n.nodeType===1)dirty.add(n);else if(n.nodeType===3)dirty.add(target);}
        if(m.type==='characterData')dirty.add(target);
      }
      if(dirty.size&&!scheduled&&!disposed){scheduled=true;frame=(win.requestAnimationFrame||win.setTimeout)(scan);}
    }
    let startupAttempts=0;
    function start(){
      if(disposed)return;const mj=win.MathJax;if(!mj.startup?.promise){if(++startupAttempts<100)win.setTimeout(start,50);return;}
      mj.startup.promise.then(()=>{ready=true;observer=new win.MutationObserver(schedule);scan();}).catch(e=>win.console?.warn('Math rendering unavailable; original formulas remain readable.',e));
    }
    if(win.document.readyState==='loading')win.document.addEventListener('DOMContentLoaded',start,{once:true});else start();
    return {scan,cache,destroy(){disposed=true;observer?.disconnect();if(frame)(win.cancelAnimationFrame||win.clearTimeout)(frame);}};
  }
  return {segments,toTex,html,equationHTML,isEquation,install};
});
