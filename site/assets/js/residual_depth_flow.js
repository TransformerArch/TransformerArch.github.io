/* Compact depth views. Arrows show availability, never invented attention weights. */
(function(root,factory){const api=factory();if(typeof module==='object'&&module.exports)module.exports=api;else root.ResidualDepthFlow=api;})(typeof globalThis!=='undefined'?globalThis:this,function(){
  'use strict';
  const esc=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
  // Figure 2's decoder-only recipe, for the two-layer illustration.
  function deepNorm(config){
    const L=branchDepthScale(config).layers;
    return {L,alpha:(2*L)**.25,beta:(8*L)**(-.25)};
  }
  function drawing(width,height,label,id,top=0){
    const parts=[],text=(s,x,y,cls='',anchor='middle')=>parts.push(`<text x="${x}" y="${y}" class="${cls}" text-anchor="${anchor}">${esc(s)}</text>`);
    const wire=(d,cls='',arrow=id)=>parts.push(`<path d="${d}" class="df-wire ${cls}" marker-end="url(#${arrow})"/>`);
    const box=(s,x,y,w,h,cls='',sub='')=>{
      parts.push(`<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="5" class="df-box ${cls}"/>`);
      text(s,x+w/2,y+h/2+(sub?-3:4));
      if(sub.formula)parts.push(`<text x="${x+w/2}" y="${y+h/2+13}" text-anchor="middle" data-math-equation="true" data-math-width="${w-16}">${esc(sub.formula)}</text>`);
      else if(sub)text(sub,x+w/2,y+h/2+12,'df-small');
    };
    const sum=(x,y,label='+',cls='')=>{parts.push(`<circle cx="${x}" cy="${y}" r="12" class="df-sum ${cls}"/>`);text(label,x,y+4);};
    return {parts,text,wire,box,sum,finish:()=>`<svg class="depth-flow-svg"${width>760?` style="min-width:${width}px"`:''} xmlns="http://www.w3.org/2000/svg" viewBox="0 ${top} ${width} ${height-top}" role="${parts.some(p=>p.includes('role="button"'))?'group':'img'}" aria-label="${esc(label)}"><title>${esc(label)}</title><defs><marker id="${id}" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="4" markerHeight="4" orient="auto"><path d="M0 0 L8 4 L0 8 Z" fill="context-stroke"/></marker></defs>${parts.join('')}</svg>`};
  }
  // AttnRes Eq. (6), p. 5. A singleton softmax is constant for every score.
  function directDepthRead(feedback){
    const input=feedback?'fused input':'embedding';
    return 'First attention reads the '+input+' directly. With one source, softmax always returns 1, so a depth query would get zero gradient from this read.';
  }
  // The read and the write use different paths. The query generates coefficients,
  // while the source vectors feed the weighted sum directly.
  function queryFlow(spec){
    const {sources,final,normalizedValues:ink,operation,queries:q,direct}=spec;
    const triple=q===3,partial=sources.findIndex(v=>v.partial),n=sources.length;
    const d=drawing(720,spec.canvasHeight===408?408:300,'Depth attention at one token. Read source values with learned query weights, then add the sublayer output to the block sum.',spec.id||'df-model-arrow');
    const {parts,wire,text,box,sum}=d;
    text(direct?(spec.feedback?'READ · fused input u_t directly':'READ · embedding only'):triple?'READ · Q, K and V choose independently':'READ · one token across depth',12,17,'df-section','start');
    const width=Math.min(124,636/n-6),x=i=>33+(i+.5)*640/n;
    sources.forEach((v,i)=>{
      parts.push(`<g data-depth-source="${esc(v.id)}"><title>${esc(v.label)}</title>`);
      box(v.short||v.label,x(i)-width/2,31,width,30,v.partial?'df-orange':'df-blue');
      if(direct)wire(`M${x(i)} 61 V202`,'df-read-wire');
      else wire(`M${x(i)} 61 V79 H350 V93`,'df-read-wire');
      parts.push('</g>');
    });
    if(!direct){
      box(ink?'K = V = rms(S)':'K = rmsnorm(V)',237,93,226,34,'df-green');
      parts.push('<g class="dq-node">');
      box(triple?'3 learned queries':'Learned query',12,139,180,44,'',triple?'wQ · wK · wV':spec.queryName);
      parts.push('</g>');
      wire('M192 161 H237','df-read-wire');
      wire('M350 127 V139','df-read-wire');
      box('Scores → depth softmax',237,139,226,44,'df-purple',ink?'α = softmax(w · K / √d)':'α = softmax(w · K)');
      wire(ink?'M463 110 H582 V139':'M422 79 H582 V139','df-read-wire');
      box(ink?'Normalized V':'Original V',504,139,156,44,'df-green');
      wire('M504 161 H485 V191 H424 V202','df-read-wire');
      wire('M350 183 V202','df-read-wire');
      box(triple?'3 weighted sums':'Weighted sum',249,202,214,38,'df-green',triple?'hQ · hK · hV':ink?'h = Σᵢ αᵢ Vᵢ':'r = Σᵢ αᵢ Vᵢ');
      wire('M463 221 H504','df-read-wire');
    }else{
      box('Direct read · '+(ink?'h':'r')+(spec.feedback?' = u_t':' = e'),249,202,214,38,'df-blue');
      wire('M463 221 H504','df-read-wire');
    }
    box(final?'Final norm → lmhead':operation,504,202,165,38,'df-blue',final?'No write':'Sublayer output');
    if(!final){
      wire('M562 240 V259','df-write-wire');
      sum(562,271,'+');
      wire('M550 271 H463','df-write-wire');
      box('WRITE · P′ = P + output',249,254,214,34,'df-orange');
      if(partial>=0)wire(`M${x(partial)} 61 V68 H695 V271 H574`,'df-carry-wire');
      else{box('P = 0',608,257,85,28,'df-orange');wire('M608 271 H574','df-carry-wire');}
    }
    const caption=direct?directDepthRead(spec.feedback):
      (triple?'Each query':'The query')+' is shared across tokens. Each token gets its own depth weights. '+(ink?'Keys and values both use gain-free rmsnorm.':'Only keys use rmsnorm.');
    return `<div class="depth-merge-flow${spec.reading?' is-reading':''}${spec.writing?' is-writing':''}" data-depth-read="${esc(spec.readName)}" data-source-count="${n}" data-depth-query-count="${direct?0:q}"><div class="depth-flow-scroll">${d.finish()}</div><p class="df-caption">${caption} ${final?'The final read uses all retained sums.':partial>=0?'Carry P unchanged and add only the sublayer output.':'The first output starts P in a new block.'}</p></div>`;
  }

  function blockReadWrite(spec){
    if(spec.queryName)return queryFlow(spec);
    const input=spec.feedback?'fused input u_t':'embedding';
    const sources=spec.sources,final=!!spec.final,inkling=!!spec.normalizedValues,queries=spec.direct?0:spec.queries||1;
    const d=drawing(720,spec.canvasHeight??(final?172:244),'Read available depth sources, compute a sublayer, and add its output to the current block sum',spec.id||'df-model-arrow'),{text,wire,box,sum,parts}=d;
    text(spec.direct?'READ · '+input+' directly':`READ · ${queries===3?'separate Q / K / V depth softmax':'softmax across available sources'}`,12,15,'df-section','start');
    const centers=sources.map((_,i)=>34+(i+.5)*652/sources.length);
    const partial=sources.findIndex(s=>s.partial);
    sources.forEach((s,i)=>{
      const x=centers[i],w=Math.min(92,640/sources.length-6);
      parts.push(`<g data-depth-source="${esc(s.id)}"><title>${esc(s.label)}</title>`);
      box(s.short||s.label,x-w/2,28,w,28,s.partial?'df-orange':'df-blue');
      wire(`M${x} 56 V69`,'df-read-wire');
      text(spec.direct?'1':queries===3?'αQ / αK / αV':'α'+i,x,81,'df-weight');
      wire(`M${x} 86 Q${x} 98 298 98 V110`,'df-read-wire');parts.push('</g>');
    });
    sum(298,122,'Σ','df-green');
    text(spec.direct?'r = '+input:queries===3?'r_Q, r_K, r_V':'r = Σ α_i * value_i',278,148,'df-small');
    wire('M310 122 H350','df-read-wire');
    box(final?'Final norm -> lmhead':spec.operation||'Attention / FFN',350,102,166,40,'df-blue',final?'No further block write':'Branch operations -> h');
    if(!final){
      wire('M516 122 H570 V170','df-write-wire');sum(570,182,'+');
      wire('M582 182 H612','df-write-wire');box("Updated P",612,166,96,32,'df-orange');
      if(partial>=0){wire(`M${centers[partial]} 56 V63 H712 V225 H570 V194`,'df-carry-wire');text('carry P unchanged',605,239,'df-small');}
      else{box('P = 0',414,202,92,30,'df-orange');wire('M506 217 H570 V194','df-carry-wire');}
      text('WRITE',350,184,'df-section','start');text("P' = P + h",350,199,'df-small','start');
    }
    const valueRule=inkling?'Keys and values are RMS-normalized before depth attention.':'Keys are RMS-normalized; values keep their original scale.';
    const formula=spec.direct?directDepthRead(spec.feedback):`${queries===3?'Three learned depth queries produce separate Q/K/V inputs. ':''}α = softmax(depth scores); Σ α = 1. ${valueRule}`;
    return `<div class="depth-merge-flow${spec.reading?' is-reading':''}${spec.writing?' is-writing':''}" data-depth-read="${esc(spec.readName||'Depth read')}" data-source-count="${sources.length}" data-depth-query-count="${queries}"><div class="depth-flow-scroll">${d.finish()}</div><p class="df-caption">${esc(formula)} ${final?'Final read only.':partial<0?'New block: its first branch output starts P.':'Only branch outputs accumulate in P; the weighted read r is not added back.'} Arrows show sources, not measured weights.</p></div>`;
  }
  // Mini has two independent depth readers. Previous-pass states never enter
  // the current-pass softmax or the current block's additive accumulator.
  function loopBlockReadWrite(spec){
    if(spec.final)return blockReadWrite(spec);
    const messages=spec.messages||[],hasMessage=messages.length>0,partial=spec.sources.some(s=>s.partial);
    const id=spec.id||'df-mini-arrow';
    const d=drawing(720,spec.canvasHeight??408,'Inkling Mini: current-pass depth read, previous-pass message read, gated input, and block-local write',id);
    const {parts,text,wire,box,sum}=d;
    // Explicit tips keep both paths readable in viewers without context-stroke.
    for(const kind of ['depth','loop']){
      parts.push(`<defs><marker id="${id}-${kind}" refX="3.5" refY="2" markerWidth="4" markerHeight="4" orient="auto"><path d="M0 0 L4 2 L0 4 Z" class="df-${kind}-label"/></marker></defs>`);
    }
    const readWire=(path,message=false)=>wire(path,message?'df-read-wire df-message-wire':'df-read-wire',id+(message?'-loop':'-depth'));
    const bank=(sources,left,width,message)=>{
      const center=left+width/2;
      text(message?'READ 2 · previous pass · Cross-loop attention':'READ 1 · current pass · Depth-wise AttnRes',left,17,'df-section '+(message?'df-loop-label':'df-depth-label'),'start');
      sources.forEach((s,i)=>{
        const w=Math.min(103,(width-12)/sources.length-5),x=left+(i+.5)*width/sources.length;
        parts.push(`<g ${message?'data-message-source':'data-depth-source'}="${esc(s.id)}"><title>${esc(s.label)}</title>`);
        box(s.short||s.label,x-w/2,31,w,30,message?'df-green':s.partial?'df-orange':'df-blue');
        readWire(`M${x} 61 V74 H${center} V86`,message);parts.push('</g>');
      });
      box('rmsnorm of each source',left+38,86,width-76,29,'df-green');
      readWire(`M${center} 115 V126`,message);
      const query=message?(spec.afterAttention?'MoE message query':'Separate Q / K / V message queries'):spec.queries===3?'Separate Q / K / V depth queries':'Learned depth query';
      if(spec.queryName)parts.push('<g class="dq-node">');
      box(spec.queryName?(message?(spec.afterAttention?'Learned MoE message query':'3 learned message queries · Q / K / V'):
        spec.queries===3?'3 learned depth queries · Q / K / V':'Learned depth query · '+spec.queryName):query,
        left+20,128,width-40,40,'df-purple','Score → softmax over sources');
      if(spec.queryName)parts.push('</g>');
      readWire(`M${center} 168 V185`,message);
      box(message?'m = weighted sum of past states':'h = weighted sum of current states',left+20,185,width-40,34,message?'df-green':'df-blue');
      // The values bypass scores and softmax; they are the same normalized bank.
      readWire(`M${left+38} 100 H${left+8} V202 H${left+20}`,message);
    };
    if(spec.direct){
      text('READ · first attention input',12,17,'df-section','start');
      box('Embedding directly',50,125,270,46,'df-blue');readWire('M185 171 V219');
    }else bank(spec.sources,12,338,false);
    if(hasMessage)bank(messages,370,338,true);
    else{
      text('No previous-pass read',539,84,'df-section');
      text(spec.pass===1?'Core pass 1 has no message.':'Prelude / coda runs once.',539,108,'df-small');
      text('Looping alone does not require this reader.',539,132,'df-small');
    }
    if(hasMessage){
      readWire('M181 219 V232 H280 V244');readWire('M539 219 V232 H440 V244',true);
      box("GATE · h' = (1 - f) * h + g * m",215,244,370,46,'df-green',
        spec.afterAttention?'Channel-wise tanh gates · MoE':'Channel-wise tanh gates · separate Q / K / V');
      wire('M400 290 V309','df-green-wire');
    }else readWire('M181 219 V264 H400 V309');
    box(spec.operation||'Attention / MoE',295,309,210,40,'df-blue','Input norm -> sublayer -> ShortConv');
    // Add only the computed branch output to P. Neither h nor m is carried here.
    box(partial?'Current block sum P':'New block · P = 0',12,365,220,33,'df-orange');
    wire('M232 382 H388','df-carry-wire');sum(400,382,'+');
    wire('M400 349 V370','df-write-wire');
    wire('M412 382 H523','df-write-wire');
    box("WRITE · P' = P + output",523,365,184,36,'df-orange');
    const phase=spec.reading?' is-reading':spec.mixing?' is-mixing':spec.writing?' is-writing':'';
    const readRule=spec.direct?directDepthRead(spec.feedback):spec.queries===3?'GA has separate current-pass Q/K/V readers.':'SWA shares one current-pass read across Q/K/V.';
    return `<div class="depth-merge-flow depth-loop-read${phase}" data-depth-read="${esc(spec.readName)}" data-source-count="${spec.sources.length}" data-message-count="${messages.length}"><div class="depth-flow-scroll">${d.finish()}</div><p class="df-caption">${esc(spec.afterAttention?'MoE uses its own depth reader.':readRule)} ${hasMessage?'Previous-pass Q/K/V/MoE messages and gates are separate, including in SWA. ':''}Each read stays at the same token position. Only the new sublayer output is added to P; the mixtures are inputs, not residual writes.</p></div>`;
  }
  // For this illustration L counts executed A/M pairs, with base depth 1.
  const isLoop=config=>['ut','moeut','glm-loop','cross-loop'].includes(config.execution);
  function branchDepthScale(config){const layers=isLoop(config)?4:2;return {layers,base:1,multiplier:1/layers};}
  function magnitudePreservingCoefficients(t=.3){t=Number.isFinite(Number(t))?Math.max(0,Math.min(1,Number(t))):.3;const q=Math.hypot(1-t,t);return {t,carry:(1-t)/q,write:t/q};}
  // Eq. 10–11, nGPT section 2.2.2, PDF p.3 (visually checked).
  // These are toy forward updates with channelwise alpha, not measured trajectories.
  function ngptSphere(id='df-ngpt-sphere'){
    const unit=v=>{const n=Math.hypot(...v);return v.map(x=>x/n);};
    const states=[unit([-.78,-.43,.45])],branches=[[-.2,.65,.73],[.65,.6,.47],[.95,-.15,.27]].map(unit);
    const alphas=[[.5,.55,.6],[.6,.55,.5],[.7,.65,.6]],paths=[];
    const cx=180,cy=146,r=108,project=v=>[cx+r*v[0],cy-r*v[1]],fmt=n=>n.toFixed(3);
    branches.forEach((b,i)=>{
      const h=states[i],delta=h.map((v,k)=>alphas[i][k]*(b[k]-v));
      const samples=Array.from({length:33},(_,j)=>unit(h.map((v,k)=>v+j/32*delta[k])));
      states.push(samples.at(-1));paths.push({samples,d:samples.map((v,j)=>(j?'L ':'M ')+project(v).map(fmt).join(' ')).join(' ')});
    });
    const text=(v,x,y,size=12)=>`<text x="${x}" y="${y}" text-anchor="middle" font-size="${size}" fill="#24425a">${esc(v)}</text>`;
    const offsets=[[-13,17],[-15,-11],[10,-13],[16,9]],colors=['#b77830','#1768a7','#247859','#7553a4'];
    const rays=states.map((v,i)=>{const [x,y]=project(v);return `<path d="M ${cx} ${cy} L ${fmt(x)} ${fmt(y)}" fill="none" stroke="${colors[i]}" stroke-dasharray="3 3"/><circle data-ngpt-state="${i}" cx="${fmt(x)}" cy="${fmt(y)}" r="4" fill="${colors[i]}" stroke="white"/>`+text('h'+i,x+offsets[i][0],y+offsets[i][1],14);}).join('');
    const lines=paths.map((p,i)=>`<path data-ngpt-update="${i+1}" d="${p.d}" fill="none" stroke="${colors[i+1]}" stroke-width="3" marker-end="url(#${id}-arrow-${i})"/>`).join('');
    const labels=['1 · A₁','2 · M₁','3 · A₂'].map((label,i)=>`<rect x="${26+i*105}" y="271" width="98" height="27" rx="5" fill="#eff5fa" stroke="${colors[i+1]}"/>`+text(label,75+i*105,289)).join('');
    const svg=`<svg xmlns="http://www.w3.org/2000/svg" class="df-ngpt-sphere" viewBox="0 0 360 343" role="img" aria-label="nGPT activation space: three sublayer updates on a unit sphere, A1 then M1 then A2" style="font-family:Arial,sans-serif"><defs><radialGradient id="${id}-fill" cx="30%" cy="22%" r="76%"><stop offset="0" stop-color="#fff"/><stop offset="1" stop-color="#dcebe5"/></radialGradient>${paths.map((_,i)=>`<marker id="${id}-arrow-${i}" markerUnits="userSpaceOnUse" markerWidth="7" markerHeight="7" refX="6" refY="3.5" orient="auto"><path d="M0 0 L7 3.5 L0 7 Z" fill="${colors[i+1]}"/></marker>`).join('')}</defs>${text('ACTIVATION SPACE · one token',180,17,13)}<circle cx="${cx}" cy="${cy}" r="${r}" fill="url(#${id}-fill)" stroke="#81a594"/><ellipse cx="${cx}" cy="${cy}" rx="${r}" ry="35" fill="none" stroke="#acc6b9" stroke-dasharray="3 3"/><ellipse cx="${cx}" cy="${cy}" rx="40" ry="${r}" fill="none" stroke="#acc6b9" transform="rotate(25 ${cx} ${cy})"/>${rays}${lines}${labels}${text('||h0|| = ||h1|| = ||h2|| = ||h3|| = 1',180,317,13)}${text('3D illustration of a C-dimensional state',180,336,11)}</svg>`;
    return {svg,states,branches,alphas,paths};
  }
  function ngptGeometry(id='df-ngpt-detail',includeSlerp=true){
    const eq=(tex,label)=>`<p class="df-ngpt-equation"><span class="atlas-math" data-latex="${esc(tex)}" aria-label="${esc(label)}">${esc(label)}</span></p>`;
    return `<div class="df-ngpt-geometry"><figure>${ngptSphere(id).svg}<figcaption class="df-caption">Three sublayer updates: Attention -> MLP -> Attention. Endpoints follow the nGPT update with illustrative channelwise steps; curves interpolate normalized intermediate states. Not measured activations. Weights stay fixed during this forward pass.</figcaption></figure><div class="df-ngpt-rules"><strong>Learn a direction update, then retract to the sphere</strong>${eq('b_k=\\mathcal N(F_k(h_k)),\\quad z_k=h_k+\\boldsymbol\\alpha_k\\odot(b_k-h_k)','b_k = N(F_k(h_k)); z_k = h_k + alpha_k * (b_k - h_k)')}${eq('h_{k+1}=\\mathcal N(z_k),\\quad\\mathcal N(z)=z/\\lVert z\\rVert_2','h_next = N(z); N(z) = z / ||z||_2')}<p class="df-caption">alpha_A, alpha_M: learned nonnegative [C] vectors, not sigmoid gates or scalar temperatures. They are not restricted to [0, 1]. Unit L2 is not unit RMS. This gradient-descent-like forward rule does not compute a loss gradient during inference.</p>${includeSlerp?`<details class="df-ngpt-slerp"><summary>SLERP inspiration vs. the implemented update</summary>${eq('\\operatorname{SLERP}(a,b;t)=\\frac{\\sin((1-t)\\theta)}{\\sin\\theta}a+\\frac{\\sin(t\\theta)}{\\sin\\theta}b','SLERP(a,b;t) = sin((1-t)theta)/sin(theta) * a + sin(t theta)/sin(theta) * b')}${eq('\\theta=\\arccos(a^\\top b),\\quad t\\in[0,1]','theta = arccos(a^T b); t in [0,1]')}<p class="df-caption">For unit a and b, SLERP follows the shortest spherical arc at constant angular speed (non-antipodal endpoints). The paper approximates it with linear interpolation, generalizes the scalar step to a channelwise vector, then L2-normalizes. The implemented update is not exact SLERP toward b and does not multiply h by an explicit orthogonal rotation matrix.</p></details>`:''}</div></div>${ngptTrainingNote()}`;
  }
  function ngptTrainingNote(){return `<p class="df-ngpt-training"><strong>WEIGHT SPACE · after optimizer.step()</strong><br>Original nGPT reprojects weight vectors to unit L2 along the embedding dimension after every optimizer step. This fixes their norm, so weight decay is not needed for norm control; its released recipe uses weight_decay = 0. In PyTorch notation, normalize rows of the embedding, lmhead, Q/K/V and MLP input matrices. Normalize columns of the attention output and MLP down projections. This is separate from activation normalization during forward.</p><details class="df-ngpt-slerp"><summary>Optimizer and backpropagation</summary><p class="df-caption">The public code uses ordinary autograd and AdamW with zero weight decay, then normalizes stored weights outside autograd. It does not implement a custom backward or Riemannian Adam. Forward L2 normalization is differentiable: for y = z / ||z||, its Jacobian is (I - y y^T) / ||z||, removing the radial component of the upstream gradient. Learned scales have a separate parameterization that controls their effective learning rate.</p><a href="https://github.com/NVIDIA/ngpt/blob/main/train.py#L358-L461" target="_blank" rel="noopener">Official training code</a> · <a href="https://github.com/NVIDIA/ngpt/blob/main/train.py#L98-L105" target="_blank" rel="noopener">Zero weight decay</a></details>`;}
  // CARRY only. For two streams every doubly stochastic matrix lies on
  // the segment between identity and swap. X has two orthogonal unit rows.
  function carryExample(value){
    const p=Math.max(0,Math.min(1,Number(value)||0)),a=1-p;
    return {p,matrix:[[a,p],[p,a]],length:Math.hypot(a,p)};
  }
  function carryPlot(value){
    const {matrix,length}=carryExample(value);
    const [[a,b]]=matrix;
    const x=t=>32+150*t,y=t=>174-150*t;
    const blue='#2366ab',orange='#bd5d14',unit='#7252a7';
    const cells=matrix.flat().map((v,i)=>{
      const u=28+(i%2)*62,w=41+Math.floor(i/2)*39;
      return `<rect x="${u}" y="${w}" width="58" height="35" rx="4" fill="${i<2?blue:orange}" fill-opacity="${.07+.30*v}"/>
        <text x="${u+29}" y="${w+23}" fill="${i<2?blue:orange}" font-weight="650">${v.toFixed(2)}</text>`;
    }).join('');
    const norm=length.toFixed(3);
    return `<svg viewBox="0 0 416 213" role="img" aria-label="Two orthogonal unit streams. Carried vectors have length ${norm}. The identity skip preserves both inputs.">
      <g font-family="system-ui, sans-serif" font-size="13" text-anchor="middle" fill="#506376">
        <path d="M32 24 V174 H182" stroke="#b5c3cf" fill="none"/>
        <path d="M32 24 A150 150 0 0 1 182 174" fill="none" stroke="${unit}" stroke-dasharray="4 4" stroke-width="1.8"/>
        <path d="M32 24 L182 174" stroke="#87a19b" stroke-width="2" fill="none"/>
        <path d="M32 174 L${x(a)} ${y(b)} L${x(a/length)} ${y(b/length)}" stroke="${unit}" stroke-dasharray="3 4" fill="none"/>
        <path d="M32 174 L${x(b)} ${y(a)}" stroke="${orange}" stroke-width="2.6" fill="none"/>
        <path d="M32 174 L${x(a)} ${y(b)}" stroke="${blue}" stroke-width="2.6" fill="none"/>
        <circle cx="${x(a/length)}" cy="${y(b/length)}" r="5" fill="white" stroke="${unit}" stroke-width="2.5"/>
        <path d="M23 15 h18 v18 H23 Z M173 165 h18 v18 h-18 Z" stroke="#217361" stroke-width="2" fill="none"/>
        <circle cx="${x(b)}" cy="${y(a)}" r="6" fill="white" stroke="${orange}" stroke-width="2.6"/>
        <circle cx="${x(a)}" cy="${y(b)}" r="3.7" fill="${blue}"/>
        <text x="13" y="28">x₂</text><text x="182" y="198">x₁</text><text x="19" y="189">0</text>
        <text x="135" y="30" fill="${unit}">Unit L2</text>
        <g transform="translate(216 2)">
          <text x="88" y="12" font-weight="650">mHC carry matrix</text>
          <text x="57" y="34">x₁</text><text x="119" y="34">x₂</text>
          <text x="11" y="64" fill="${blue}">y₁</text><text x="11" y="103" fill="${orange}">y₂</text>
          ${cells}
          <text x="169" y="64">Σ 1</text><text x="169" y="103">Σ 1</text>
          <text x="57" y="132">Σ 1</text><text x="119" y="132">Σ 1</text>
          <rect x="8" y="146" width="171" height="53" rx="5" fill="#f0f4f8"/>
          <text x="93" y="165" font-size="12">Length of each carry</text>
          <text x="93" y="190" font-size="19" font-weight="650" fill="#213d5c">${norm}</text>
        </g>
      </g></svg>`;
  }
  function carryGeometry(rule){
    const initial=rule==='ihc'?0:.30;
    return `<section class="df-carry-demo" data-carry-demo aria-label="Compare mHC and iHC skip paths">
      <div class="df-carry-head">What can move on the skip path?</div>
      <div class="df-carry-body"><div>
        <div data-carry-plot>${carryPlot(initial)}</div>
        <label>mHC · fraction from the other stream <output>${Math.round(100*initial)}%</output>
          <input type="range" min="0" max="100" step="1" value="${Math.round(100*initial)}" data-carry-mix aria-label="mHC cross-stream mixing percentage"></label>
        <div class="df-carry-axis"><span>Identity</span><span>Equal mix</span><span>Swap</span></div>
      </div><div class="df-carry-notes">
        <p>Two perpendicular unit inputs, before the branch writes. Each row and column of the matrix sums to 1.</p>
        <p><b class="df-id-color">□ iHC</b> stays at identity. Only the read and write gates change.</p>
        <p><b class="df-mix-color">mHC</b> moves <b class="df-mix-color">● y₁</b> and <b class="df-other-color">○ y₂</b> along the straight line. At 50% they coincide and each has length 1/√2.</p>
        <p><b class="df-unit-color">○ Unit L2</b> shows the same direction as y₁ at length 1. Beam 2 also constrains each stream’s length, inspired by nGPT.</p>
      </div></div>
      <details><summary>Why a line?</summary>For two streams, every doubly stochastic matrix is a blend of identity and swap. This line segment in matrix space is the two-stream Birkhoff polytope. iHC fixes one endpoint. With more streams, the same constraints allow more directions. The dashed arc illustrates unit length in activation space. Beam 2’s exact rotation rule is undisclosed. The slider isolates the skip path and omits the gated write.
      <div><a href="https://arxiv.org/pdf/2512.24880#page=8" target="_blank" rel="noopener">mHC · p. 8</a> · <a href="https://huggingface.co/tencent/Hy4-base" target="_blank" rel="noopener">Hy4 · iHC</a> · <a href="https://reflection.ai/blog/pretraining-beam2" target="_blank" rel="noopener">Beam 2 · rotation</a></div></details>
    </section>`;
  }
  function updateCarryGeometry(target){
    if(!target.matches?.('[data-carry-mix]'))return false;
    const demo=target.closest('[data-carry-demo]');
    const pct=Number(target.value);
    demo.querySelector('output').textContent=pct+'%';
    demo.querySelector('[data-carry-plot]').innerHTML=carryPlot(pct/100);
    return true;
  }

  function mergeRule(config,step){
    const rule=config.residual,n=step+2,op=step%2?'M':'A';
    if(rule==='gr')return gatedResidual(config,step);
    if(rule==='hc')return hcReadWrite(config,step);
    if(rule==='ngpt')return `<div class="depth-rule-detail"><strong>nGPT · unit hypersphere</strong>${ngptGeometry('df-ngpt-depth')}</div>`;
    const d=drawing(720,['mhc','ihc'].includes(rule)?225:223,'Selected '+op+' residual update','df-rule-arrow'),{text,wire,box,sum,parts}=d;
    text((isLoop(config)?'Pass '+(Math.floor(step/4)+1)+' · ':'')+'Layer '+(Math.floor(step/2)%2+1)+' · '+op+' · '+(op==='A'?'TOKEN MIXING':'CHANNEL MIXING'),12,18,'df-section','start');
    let formula='',explanation='';
    if(['mhc','ihc'].includes(rule)){
      const identity=rule==='ihc';
      box('Parallel states X',12,65,160,72,'df-orange','4 streams, each C');
      wire('M172 87 H203 V64 H235','df-read-wire');box('READ',235,40,210,48,'df-green',{formula:'z = H_pre X'});
      wire('M445 64 H490');box(op+' branch F',490,40,200,48,'df-blue',config.norm==='sandwich'?'Norm in + out':'Norm in');
      wire('M590 88 V117','df-green-wire');box('WRITE',490,117,200,48,'df-green',{formula:'U = H_post h'});
      wire('M172 116 H203 V144 H235','df-carry-wire');box(identity?'CARRY · identity':'CARRY · mix',235,120,210,48,'df-green',{formula:identity?'Y = X':'Y = H_res X'});
      wire('M340 168 V195 H518');wire('M590 165 V173 H530 V183','df-green-wire');sum(530,195);wire('M542 195 H610');box('X_next',610,179,85,32,'df-orange');
      formula=(config.norm==='sandwich'?'h = Norm_out(F(Norm_in(H_pre X)))':'h = F(Norm_in(H_pre X))')+'   ·   X_next = '+(identity?'X':'H_res X')+' + H_post h';
      explanation=identity?'Each skip stays separate. The sublayer reads across streams and writes one scaled copy of h to each.':'Sinkhorn makes the nonnegative carry matrix approximately doubly stochastic. Each output stream receives a weighted average, then a gated write.';
    }else{
      const gated=rule==='gated',scaled=rule==='dsres',fixed=rule==='depthscale',mp=rule==='edm2',mpc=magnitudePreservingCoefficients(config.edm2Balance),deep=config.norm==='deepnorm',post=['postnorm','deepnorm'].includes(config.norm);
      parts.push('<rect x="12" y="159" width="696" height="20" class="df-norm-band"/><path d="M12 169 H708" class="df-carry-wire df-norm-center"/>');
      box('Current x',12,152,90,34,'df-orange');wire('M102 169 H120');
      text('READ',88,129,'df-section');text('WRITE',672,145,'df-section');
      const start=post?284:144;wire(`M120 169 V71 H${start}`,'df-read-wire');
      if(!post){box('Norm_in',144,49,120,44,'df-green','Learned gain');wire('M264 71 H284','df-read-wire');}
      box(op,284,49,150,44,'df-blue',op==='A'?({attention:'Attention',kda:'KDA',lightning:'Lightning Attention',mamba:'Mamba'}[config.token]||'Token mixer'):config.channel==='moe'?'MoE':'MLP');
      const writeTarget=gated||scaled||fixed||mp?110:157;
      if(config.norm==='sandwich'){
        wire('M434 71 H508');box('Norm_out',508,49,120,44,'df-green','Learned gain');
        wire(`M568 93 V${writeTarget}`,'df-write-wire');
      }else wire(`M434 71 H568 V${writeTarget}`,'df-write-wire');
      if(gated||scaled||fixed||mp){box(gated?'beta_'+op+' * h':mp?mpc.write.toFixed(3)+' * h':fixed?'h / L = h / '+branchDepthScale(config).layers:'h / sqrt('+n+')',478,110,180,30,gated?'df-green':'df-purple');wire('M568 140 V157','df-write-wire');}
      else text('h',594,119,'df-small');
      wire('M120 169 H280','df-carry-wire');
      box(gated?'alpha_'+op+' * x':mp?mpc.carry.toFixed(3)+' * x':scaled?'sqrt('+ (n-1) +' / '+n+') * x':deep?'alpha * x':'x (unchanged)',280,152,220,34,gated?'df-green':scaled||deep||mp?'df-purple':'df-orange');
      wire('M500 169 H556','df-carry-wire');sum(568,169);wire('M580 169 H610');
      box(post?'Norm(sum)':'Next x',610,152,96,34,post?'df-green':'df-orange');
      text('RESIDUAL STREAM',12,208,'df-section','start');
      if(deep)text('Branch weights: beta-scaled initialization',440,36,'df-green-text');
      const update=expr=>'x_next = '+(post?'Norm('+expr+')':expr);
      if(gated){formula=update('alpha_A/M * x + beta_A/M * h')+'.';explanation='Example: Muse Spark directly learns one vector u [C] per branch / layer. beta = sigmoid(u / 0.3); alpha = sqrt(max(1 - beta^2, 0.001)). Alpha and beta are derived, not independently learned; temperature and floor are fixed. The vectors are shared across tokens. Squared coefficients sum to 1 unless the floor is active. Norm placement is a separate choice.';}
      else if(mp){formula=update('((1 - t) * x + t * h) / sqrt((1 - t)^2 + t^2)')+'; t = '+mpc.t.toFixed(2)+'.';explanation='EDM2 MP-Sum uses a fixed blend at every depth. Squared coefficients sum to 1. Equal input RMS and zero cross moment preserve expected RMS before any optional postnorm. The selected branch / stream normalization remains a separate illustrative choice. The original EDM2 is a diffusion U-Net with normalized weights, corrected SiLU and width-aware skip concatenation.';}
      else if(fixed){const L=branchDepthScale(config).layers;formula=post?'x_next = Norm(x + h / L).':'x_next = x + h / L.';explanation='L = '+L+' A/M pairs for this example. Every A and M write uses 1/'+L+'; the skip stays unchanged. The paper uses total depth, not the current update number. Code uses L_base/L; here L_base = 1. Optimizer scaling is not simulated.';}
      else if(scaled){formula=update('sqrt((n - 1) / n) * x + h / sqrt(n)')+'.';explanation='n counts sublayer additions, starting with the embedding. Squared coefficients sum to 1. Beam derives RMS(x_n) approximately c when writes have RMS c and negligible cross terms. It preserves their scale, not necessarily RMS 1. Gain and correlated writes matter.'+(post?' This example adds postnorm after the Beam merge.':'');}
      else if(deep){
        const {L,alpha,beta}=deepNorm(config);
        formula='x_next = Norm(alpha * x + F(x)).';
        explanation=`For L = ${L} decoder layers, alpha = (2 * L)^(1/4) ≈ ${alpha.toFixed(3)} and beta = (8 * L)^(-1/4) ≈ ${+beta.toFixed(3)}. Initialize FFN, V and O weights with beta. Q/K keep gain 1. The coupled recipe controls training-time model updates.`;
        if(isLoop(config))explanation+=' This illustration counts executed layers. DeepNorm was derived for distinct weights.';
      }
      else{formula=post?'x_next = Norm(x + F(x)).':config.norm==='sandwich'?'x_next = x + Norm_out(F(Norm_in(x))).':'x_next = x + F(Norm_in(x)).';explanation=post?'Postnorm normalizes the main stream after every addition.':'Carry the existing state unchanged and add one branch output. '+(config.norm==='sandwich'?'Sandwichnorm normalizes both the branch input and output.':'Prenorm normalizes the branch read, preserving the direct skip path.');}
    }
    return `<div class="depth-rule-detail${['mhc','ihc'].includes(rule)?'':' df-single-update'}"><div class="depth-flow-scroll">${d.finish()}</div><p class="df-rule-formula">${esc(formula)}</p><p class="df-caption">${esc(explanation)}</p>${['mhc','ihc'].includes(rule)?carryGeometry(rule):''}</div>`;
  }
  // Qwen3.8-Flash-Next, Fig. 1 (p. 2) and Eqs. 30–34 (p. 11).
  // Both gates use the pre-sublayer normalized state. Only the original
  // unnormalized R takes the identity path to the addition.
  function gatedResidual(config,step){
    const op=step%2?'M':'A',layer=Math.floor(step/2)%2+1;
    const d=drawing(724,248,'Gated Residual at '+op+' · four streams, channelwise read, scalar write per stream','df-gr-arrow');
    const {text,box,wire,sum,parts}=d;
    text((isLoop(config)?'Pass '+(Math.floor(step/4)+1)+' · ':'')+'Layer '+layer+' · '+op+' · '+(op==='A'?'TOKEN MIXING':'CHANNEL MIXING'),12,18,'df-section','start');
    box('Four streams R',10,108,112,54,'df-orange','4 × C per token');
    wire('M66 108 V70 H149','df-read-wire');
    box('rmsnorm',149,43,143,54,'df-green','one gain vector per row');
    wire('M292 70 H341','df-read-wire');
    wire('M316 70 V150 H341','df-green-wire');
    parts.push('<circle cx="316" cy="70" r="3" fill="#57916b"/>');
    text('z',316,59,'df-section');
    // Each row represents a stream. Width shows the number of gates, not a score.
    for(const [kind,y,columns] of [['read',70,6],['write',150,1]]){
      const read=kind==='read';
      parts.push('<g data-gr-gates="'+kind+'"><rect class="df-box df-green" x="341" y="'+(y-29)+'" width="190" height="58" rx="5"/>');
      text(read?'READ · 4 × C':'WRITE · 4 × 1',403,y-4,'df-section');
      text(read?'Gate, then average':'One scale per stream',403,y+12,'df-small');
      for(let i=0;i<4;i++)for(let j=0;j<columns;j++){
        parts.push('<rect x="'+(463+10*j)+'" y="'+(y-19+10*i)+'" width="'+(read?8:58)+'" height="8" rx="1" fill="#529978"/>');
      }
      parts.push('</g>');
    }
    wire('M531 70 H571','df-read-wire');text('x',550,61,'df-section');
    box(op+' sublayer',571,43,108,54,'df-blue','y = F(x)');
    wire('M625 97 V138');text('y',639,122,'df-section');
    wire('M531 150 H613','df-green-wire');text('sᵢ',571,141,'df-section');
    sum(625,150,'×','df-green');
    wire('M625 162 V205','df-green-wire');text('sᵢ y',648,188,'df-section');
    wire('M66 162 V217 H613','df-carry-wire');
    text('CARRY · keep each original stream Rᵢ',315,207,'df-section');
    sum(625,217);wire('M637 217 H660');box('R′ᵢ',660,199,54,36,'df-orange');
    const eq=(tex,plain)=>'<span class="atlas-math" data-latex="'+esc(tex)+'" aria-label="'+esc(plain)+'">'+esc(plain)+'</span>';
    return '<div class="depth-rule-detail" data-gr-step="'+step+'"><div class="depth-flow-scroll">'+d.finish()+'</div>'+
      '<p class="df-rule-formula">'+eq(String.raw`x=\tfrac14\sum_{i=1}^4G_i\odot\widehat R_i`,'x = ¼ Σᵢ Gᵢ ⊙ R̂ᵢ')+' &nbsp; '+eq(String.raw`R'_i=R_i+s_i F(x)`,'R′ᵢ = Rᵢ + sᵢ F(x)')+'</p>'+
      '<p class="df-caption">Each row represents a stream. A channel can read a different mix of streams, but a single scale controls the whole write to each stream. A and M have separate gates.</p>'+
      '<details class="df-toy-scope"><summary>How both gates use the same input</summary>'+
      '<p class="df-caption">Stack the four normalized rows into z. The read projection compresses 4C channels to C/8 and expands back to 4C. Reshape its gates into four rows. The write projection maps 4C directly to four scalars in (0, 2).</p>'+
      '<p class="df-rule-formula">'+eq(String.raw`\widehat R_i=\operatorname{rmsnorm}(R_i;\gamma_i),\quad z=\operatorname{vec}(\widehat R)`,'R̂ᵢ = rmsnorm(Rᵢ, γᵢ), z = vec(R̂)')+'<br>'+
        eq(String.raw`G=\operatorname{unvec}\,\sigma(W_u\operatorname{SiLU}(W_d z/4))`,'G = unvec σ(Wᵤ SiLU(W_d z / 4))')+'<br>'+
        eq(String.raw`s=2\sigma(W_w z/4)`,'s = 2σ(W_w z / 4)')+'</p></details></div>';
  }
  function hcReadWrite(config,step){
    const op=step%2?'M':'A',d=drawing(760,378,'HC: one branch writes separately to two carried streams','df-hc-arrow'),{text,box,wire,sum}=d;
    text('Layer '+(Math.floor(step/2)%2+1)+' · '+op+' · TWO STREAMS',12,18,'df-section','start');
    box('X = [x1; x2]',12,65,160,80,'df-orange','Each stream has width C');
    wire('M172 84 H235 V64','df-read-wire');box('READ: A_m^T * X',235,40,210,48,'df-green');
    wire('M445 64 H490');box(op+' branch -> h',490,40,200,48,'df-blue',config.norm==='sandwich'?'Norm in + out':'Norm in');
    wire('M172 125 H210 V156 H235','df-carry-wire');box('CARRY: A_r^T * X',235,132,210,50,'df-green','Two mixed states c1, c2');
    wire('M590 88 V110 H540 V132','df-green-wire');wire('M590 110 H650 V132','df-green-wire');
    box('beta_1 * h',495,132,90,34,'df-green');box('beta_2 * h',605,132,90,34,'df-green');
    wire('M285 182 V250 H528','df-carry-wire');wire('M400 182 V238 Q388 250 400 262 V310 H638','df-carry-wire');
    wire('M540 166 V238','df-green-wire');wire('M650 166 V192 H725 V280 H650 V298','df-green-wire');
    sum(540,250);sum(650,310);wire('M552 250 H575');box('x1_next',575,234,110,32,'df-orange');
    wire('M650 322 V340');box('x2_next',595,340,110,32,'df-orange');
    text('c1',303,236,'df-small');text('c2',433,297,'df-small');
    return `<div class="depth-rule-detail"><div class="depth-flow-scroll">${d.finish()}</div><p class="df-rule-formula">r = A_m^T * X; [c1; c2] = A_r^T * X; x1_next = c1 + beta_1 * h; x2_next = c2 + beta_2 * h.</p><p class="df-caption">One branch output, two separately weighted writes. Both streams survive the update; they are summed only at the stack exit. A_m, A_r and B are learned independently for A and M. Curved wire bridges indicate crossings without a junction.</p><details class="df-toy-scope"><summary>DYNAMIC HC · coefficient predictor</summary><p>Norm(X) -> projection -> <span class="df-purple-text">tanh</span> -> learned scale -> add static coefficients. Separate corrections for A_m, A_r and B; shared across channels. No doubly stochastic constraint.</p></details></div>`;
  }
  function dcaReadWrite(step){
    const layer=Math.floor(step/2)+1,isM=step%2;
    const d=drawing(760,330,'DCA independent Q K V reads and decoder output append','df-dca-arrow'),{text,wire,box,sum}=d;
    text('Layer '+layer+' · '+(isM?'M · CHANNEL MIXING':'A · TOKEN MIXING'),12,18,'df-section','start');
    box(layer===1?'G = [e]':'G = [e, f_1]',12,45,180,44,'df-blue','Stored decoder outputs');
    ['Q','K','V'].forEach((name,i)=>{
      const x=265+i*155;wire(`M192 61 H${x+60} V95`,'df-read-wire');box('GRN_'+name,x,95,120,34,'df-green');
      wire(`M${x+60} 129 V153`,'df-read-wire');box('Norm '+name,x,153,120,28,'df-green');
      wire(`M${x+60} 181 V202`,'df-read-wire');
    });
    box('A: causal token attention',265,202,430,36,isM?'':'df-blue');
    wire('M325 141 H220 V266 H426','df-read-wire');text('r_Q',243,251,'df-small');
    wire('M480 238 V244 H438 V254');sum(438,266);
    wire('M450 266 H495');box('Norm -> M',495,249,125,34,isM?'df-blue':'df-green');wire('M620 266 H675 V294');
    wire('M695 220 H735 V306 H687');sum(675,306);wire('M663 306 H192','df-write-wire');box('Append f_'+layer+' = a + m',12,284,180,40,'df-orange');
    return `<div class="depth-rule-detail"><div class="depth-flow-scroll">${d.finish()}</div><p class="df-rule-formula">a = Attention(N(r_Q), N(r_K), N(r_V)); m = FFN(N(r_Q + a)); f_t = a + m.</p><p class="df-caption">Q/K/V remain distinct. GRN_Q/K/V each read the same history; no depth softmax. The unnormalized r_Q skips into the FFN input, while only a + m is appended. Exact GRN coefficient ordering remains schematic because Fig. 3 and section 3.1 differ.</p></div>`;
  }
  function dcaFundamental(config,selected){
    const step=Math.max(0,Math.min(3,Number(selected)||0)),d=drawing(760,304,'DCA depth propagation: retained history plus one new entry per decoder','df-dca-depth-arrow'),{text,wire,box,parts}=d;
    for(let l=0;l<2;l++){
      const left=165+l*280;
      parts.push(`<rect class="df-block" x="${left}" y="24" width="200" height="112" rx="8"/>`);text('Layer '+(l+1),left+100,45,'df-section');
      for(let j=0;j<2;j++){
        const n=l*2+j,x=left+20+j*90;
        parts.push(`<g class="df-step${step===n?' is-selected':''}" data-depth-demo-step="${n}" role="button" tabindex="0" aria-label="Inspect DCA layer ${l+1} ${j?'M':'A'}" aria-pressed="${step===n}">`);box(j?'M':'A',x,62,54,30,step===n?'df-blue':'');parts.push('</g>');
      }
      wire(`M${left+74} 77 H${left+110}`,'df-order-wire');text('f'+(l+1)+' = a + m',left+100,121,'df-small');
      wire(`M${left+164} 77 H${left+181} V151 H${left+100} V211`,'df-write-wire');
    }
    box('Embedding e',10,185,130,40,'df-orange');
    [1,2].forEach(l=>{const x=205+(l-1)*280;parts.push(`<rect data-dca-depth-bank="${l}" class="df-block" x="${x}" y="170" width="160" height="100" rx="6"/>`);text('G'+(l+1)+' · retained history',x+80,189,'df-small');box(l===1?'e, f1':'e, f1, f2',x+10,211,140,34,'df-blue');});
    wire('M140 205 H151 V77 H185','df-read-wire');wire('M140 214 V257 H205','df-carry-wire');
    wire('M365 228 H415 V77 H465','df-read-wire');wire('M365 250 H485','df-carry-wire');
    wire('M645 228 H669 V187 H680','df-read-wire');box('GRN',680,170,68,34,'df-green');wire('M714 204 V231');box('LM head',680,231,68,34);
    text('Retain old entries; append one decoder output per A/M pair',380,296,'df-small');
    return `<section class="fundamental-depth"><div class="df-heading"><strong>Depth propagation</strong><span>DeepCrossAttention · growing history</span></div><p class="df-caption">A = Attention; M = FFN. Each decoder reads the available history, then appends f = a + m. Click A or M to inspect the decoder wiring.</p><div class="depth-flow-scroll">${d.finish()}</div>${dcaReadWrite(step)}</section>`;
  }
  // The slider varies one token's raw embedding, holding all sublayer writes fixed.
  // FBT starts from a fused state, DCA has a history bank and nGPT uses unit L2.
  function embeddingScale(config){
    if(config.feedback==='fbt'||['dca','ngpt'].includes(config.residual))return null;
    const raw=Number.isFinite(config.embeddingRms)&&config.embeddingRms>0?config.embeddingRms:1;
    return {raw,start:config.embeddingNorm==='rms'?1:raw};
  }
  function normTrajectory(config,branchRms=2,affine=true){
    // A small deterministic illustration, not measurements from a trained model.
    const rule=config.residual,post=['postnorm','deepnorm'].includes(config.norm),sphere=rule==='ngpt';
    const len=v=>Math.hypot(...v),unit=v=>v.map(x=>x/(len(v)||1)),rms=v=>v.map(x=>x/(len(v)/Math.sqrt(v.length)||1)),ln=v=>{const mean=v.reduce((s,x)=>s+x,0)/v.length;return rms(v.map(x=>x-mean));};
    const dimension=18,aligned=config.magnitudeScenario==='aligned',pair=c=>Math.floor(c/2)%3;
    const direction=i=>Array.from({length:dimension},(_,c)=>c===2*i?1:c===2*i+1?-1:0);
    const gains=[[1.2,.8,1.1],[1.1,1.35,.9],[1.3,1,.85],[.95,1.15,1.35]],steps=isLoop(config)?8:4;
    // Use a fixed reference. Dividing by the sampled embedding norm would hide its scale.
    const embedding=embeddingScale(config),start=embedding?.start??1;
    const reference=sphere?unit(direction(0)):rms(direction(0)),base=len(reference);
    const initial=reference.map(v=>v*start);
    let x=[...initial],partial=initial.map(()=>0),lanes=Array.from({length:rule==='hc'?2:4},()=>[...initial]);
    const states=[['attnres','split'].includes(rule)?0:start],merged=[],carried=[],readNorms=[],writes=[],normalized=[],gainVectors=[],completed=[],laneStates=lanes.map(()=>[start]),laneCarried=lanes.map(()=>[]);
    for(let i=0;i<steps;i++){
      const g=affine?gains[i%4]:[1,1,1],withGain=v=>v.map((a,c)=>a*g[pair(c)]);gainVectors.push([...g]);
      let h=rms(direction(aligned?0:i+1)).map(v=>v*branchRms),carry=[...x];
      if(config.norm==='sandwich')h=withGain(rms(h));
      writes.push(len(h)/Math.sqrt(h.length));
      if(['attnres','split'].includes(rule)){
        // Equal illustrative depth weights: actual alpha is learned and token-dependent.
        if(i>0&&i%2===0){completed.push([...partial]);partial=initial.map(()=>0);}
        const sources=[initial,...completed,...(i%2?[partial]:[])];
        // The first direct read bypasses depth attention. Later Inkling reads normalize both K and V.
        const values=sources.length>1&&(rule==='split'||config.execution==='cross-loop')?sources.map(rms):sources;
        const read=initial.map((_,c)=>values.reduce((s,v)=>s+v[c],0)/values.length);readNorms.push(len(read)/base);
        carry=[...partial];x=partial=partial.map((a,c)=>a+h[c]);
      }else if(['hc','mhc','ihc','gr'].includes(rule)){
        // Illustrative coefficients: unconstrained HC versus doubly stochastic mHC.
        const mixed=['ihc','gr'].includes(rule)?lanes:lanes.map((lane,k)=>lane.map((_,c)=>lanes.reduce((sum,v,j)=>sum+(j===k?(rule==='hc'?1.05:.7):(rule==='hc'?.15:.1))*v[c],0)));
        mixed.forEach((v,k)=>laneCarried[k].push(len(v)/base));
        // GR's data-dependent scalars can vary at every sublayer. Rotate
        // illustrative scales to avoid assigning fixed roles to the lanes.
        const scales=rule==='hc'?[.5,1]:[.25,.5,.75,1];
        lanes=mixed.map((v,k)=>v.map((a,c)=>a+scales[rule==='gr'?(i+k)%4:k]*h[c]));
        lanes.forEach((v,k)=>laneStates[k].push(len(v)/base));
        carry=mixed[0];x=lanes[0];
      }else if(rule==='ngpt'){
        const b=unit(h),alpha=[.2,.35,.15];x=x.map((v,c)=>v+alpha[pair(c)]*(b[c]-v));
      }else if(rule==='edm2'){const a=magnitudePreservingCoefficients(config.edm2Balance);carry=x.map(v=>a.carry*v);x=carry.map((v,j)=>v+a.write*h[j]);
      }else if(rule==='depthscale'){const c=branchDepthScale(config).multiplier;x=carry.map((v,j)=>v+c*h[j]);
      }else if(rule==='dsres'){const n=i+2;carry=x.map(v=>Math.sqrt((n-1)/n)*v);x=carry.map((v,c)=>v+h[c]/Math.sqrt(n));}
      else if(rule==='gated'){const alpha=[.8,.6,.9],beta=alpha.map(a=>Math.sqrt(1-a*a));carry=x.map((v,c)=>alpha[pair(c)]*v);x=carry.map((v,c)=>v+beta[pair(c)]*h[c]);}
      else{carry=x.map(v=>(config.norm==='deepnorm'?deepNorm(config).alpha:1)*v);x=carry.map((v,c)=>v+h[c]);}
      carried.push(len(carry)/base);
      merged.push(len(x)/base);
      if(post){x=ln(x);normalized.push(len(x)/base);x=withGain(x);}else normalized.push(null);
      if(sphere)x=unit(x);
      if(config.embeddingSkip==='talkie'&&i%2===1)x=x.map((v,c)=>v+.2*initial[c]);
      states.push(len(x)/base);
    }
    return {embedding,states,merged,carried,readNorms,writes,branchRms,normalized,gainVectors,steps,laneStates,laneCarried,dimension,scenario:aligned?'aligned':'orthogonal'};
  }
  function normFlow(config,step){
    if(config.residual==='dca')return '<p class="df-caption">History entries are retained independently; there is no single accumulated stream.</p>';
    if(['hc','mhc','ihc','gr'].includes(config.residual))return '<p class="df-caption">The expanded diagram shows the parallel residual streams separately.</p>';
    const t=normTrajectory(config),reset=['postnorm','deepnorm'].includes(config.norm)||config.residual==='ngpt',attnres=['attnres','split'].includes(config.residual);
    const normalizeInput=t.embedding&&!attnres&&config.embeddingNorm==='rms';
    const cy=t.steps>4?96:84, height=cy+(reset||attnres||normalizeInput?58:40);
    const width=760,pitch=640/t.steps,d=drawing(width,height,'Qualitative residual magnitude; no measured scale or numerical bound','df-norm-arrow'),{text,parts}=d,centers=Array.from({length:t.steps+1},(_,i)=>65+i*pitch);
    text(attnres?'BLOCK SUM · accumulate writes, then start a new block':'RESIDUAL STREAM · qualitative magnitude',12,18,'df-section','start');
    if(t.embedding){
      const label=attnres?'Stored embedding':'Stream input';
      text(label+' · RMS '+(config.embeddingNorm==='rms'?'≈ 1':t.embedding.start),width-12,18,'df-section','end');
    }
    const dx=pitch/160,points=normalizeInput?
      [{x:20,n:t.embedding.raw},{x:51,n:t.embedding.raw},{x:59,n:t.states[0]},{x:65,n:t.states[0]}]:
      [{x:20,n:t.states[0]},{x:65,n:t.states[0]}];
    for(let i=0;i<t.steps;i++){
      const x=centers[i+1];
      if(attnres&&i>0&&i%2===0)points.push({x:centers[i]+36*dx,n:t.states[i]},{x:centers[i]+40*dx,n:0},{x:centers[i]+56*dx,n:0});
      points.push({x:x-48*dx,n:t.merged[i]},{x:x-20*dx,n:t.merged[i]},{x:x-15*dx,n:t.states[i+1]},{x,n:t.states[i+1]});
    }
    points.push({x:width-22,n:t.states[t.steps]});
    const half=n=>Math.min(34,2.5*n),outline=points.map(p=>p.x+','+(cy-half(p.n))).concat(points.slice().reverse().map(p=>p.x+','+(cy+half(p.n)))).join(' ');
    parts.push(`<polygon points="${outline}" class="df-norm-band"/><path d="M20 ${cy} H${width-22}" class="df-carry-wire df-norm-center"/>`);
    if(normalizeInput){
      parts.push(`<rect data-embedding-normalization="" x="51" y="${cy-29}" width="8" height="58" class="df-norm-reset"/>`);
      text(reset&&t.steps>4?'RMSNorm':'Gain-free RMSNorm',55,cy+49,'df-green-text');
    }
    centers.forEach((x,i)=>{
      if(i===step+1)parts.push(`<rect class="df-magnitude-step" data-magnitude-step="${step}" x="${x-33}" y="${cy-56}" width="66" height="19" rx="5"/>`);
      text(i===0?(attnres?'New block':config.feedback==='fbt'?'Input u_t':'Embedding'):(i%2?'A':'M')+(Math.floor((i-1)%4/2)+1)+(t.steps>4?' · P'+(Math.floor((i-1)/4)+1):''),x,cy-42,i===step+1?'df-section df-active-label':'df-section');
      if(i>0&&reset){parts.push(`<rect x="${x-17*dx-4}" y="${cy-29}" width="8" height="58" class="df-norm-reset"/>`);text(config.residual==='ngpt'?'Unit L2':'Norm + gain',x-17*dx,cy+49,'df-green-text');}
    });
    if(attnres)for(let b=1;b<t.steps/2;b++){const x=centers[b*2]+40*dx;parts.push(`<path data-block-sum-reset="${b}" d="M${x} ${cy-28} V${cy+28}" class="df-sharing"/>`);text('Save B'+b+'; restart sum',x,cy+48,'df-small');}
    if(t.steps>4)text(attnres?'Pass 2 · keep B1 and B2':'Pass 2 · continue',centers[4]+pitch/2,29,'df-small');
    const note=attnres?'Writes accumulate within each block. Completed sums remain available for later depth-attention reads.':reset?(config.residual==='ngpt'?'Each update returns to the unit-L2 sphere.':'Normalization acts on the merged stream; learned gain sets its outgoing scale.'):config.norm==='sandwich'?'Normalizing branch outputs can temper accumulation, while the carried stream remains unnormalized.':config.residual==='dsres'?'Rescaling the carry and write counteracts depth-wise accumulation.':config.residual==='depthscale'?'Smaller branch writes temper accumulation; the carried stream is unchanged.':config.residual==='gated'?'Learned gates control how much of the old stream and new write is retained.':config.residual==='edm2'?'The weighted sum balances the carried state and the new write.':'Repeated additions can grow the stream; later writes must steer a larger vector.';
    return `<div class="depth-norm-detail"><div class="depth-flow-scroll">${d.finish()}</div><p class="df-caption"><strong>Qualitative illustration.</strong> ${note} Thickness is not a measured norm or a numerical bound.${t.steps>4&&!attnres?' Loop 2 reuses the weights and continues from the existing state.':''}</p></div>`;
  }

  // Closed-form norms of identical prescribed unit-RMS writes, including e as the first Beam term.
  // All pairwise inner products are either zero (orthogonal) or one (aligned).
  function scaleComparisonData(layers=32,scenario='orthogonal'){
    const L=Number.isInteger(layers)&&layers>0?layers:32,aligned=scenario==='aligned';
    const rows=Array.from({length:2*L+1},(_,k)=>({k,
      beam:aligned?Math.sqrt(1+k):1,
      fixed:aligned?1+k/L:Math.sqrt(1+k/(L*L)),
      additive:aligned?1+k:Math.sqrt(1+k)
    }));
    return {layers:L,scenario:aligned?'aligned':'orthogonal',rows};
  }
  function scaleComparison(config){
    if(!['dsres','depthscale'].includes(config.residual))return '';
    const t=scaleComparisonData(Number(config.comparisonDepth)||32,config.magnitudeScenario),L=t.layers,end=t.rows.at(-1),aligned=t.scenario==='aligned';
    const d=drawing(720,250,'Beam and fixed 1/L: identical embedding and sublayer outputs, all RMS 1','df-scale-compare-arrow'),{parts,text}=d;
    const left=58,right=654,top=30,bottom=198,max=Math.max(1.15,Math.ceil(Math.max(end.beam,end.fixed)*10)/10),X=k=>left+k/(2*L)*(right-left),Y=v=>bottom-v/max*(bottom-top);
    for(let i=0;i<=4;i++){const v=max*i/4,y=Y(v);parts.push(`<path d="M${left} ${y} H${right}" class="df-compare-grid"/>`);text(v.toFixed(2),left-9,y+4,'df-small','end');}
    for(const k of [0,L,2*L]){text(String(k),X(k),217,'df-small');parts.push(`<path d="M${X(k)} ${bottom} v4" class="df-compare-grid"/>`);}
    text('Stream RMS',left,16,'df-section','start');text('Completed sublayer writes k (A and M count separately)',360,242,'df-small');
    for(const key of ['fixed','beam']){
      parts.push(`<path data-comparison-curve="${key}" d="${t.rows.map((r,i)=>(i?'L':'M')+X(r.k).toFixed(2)+' '+Y(r[key]).toFixed(2)).join(' ')}" class="df-compare-${key}"/>`);
      parts.push(`<circle cx="${right}" cy="${Y(end[key])}" r="3" class="df-compare-dot df-compare-${key}"/>`);
      const close=Math.abs(Y(end.beam)-Y(end.fixed))<22,labelY=Y(end[key])+(close?(key==='beam'?10:-9):0);
      if(close)parts.push(`<path d="M${right+4} ${Y(end[key])} L${right+10} ${labelY}" class="df-compare-${key}" style="stroke-width:1"/>`);
      text(end[key].toFixed(3),right+13,labelY+4,'df-small','start');
    }
    const formulas=aligned?{beam:'sqrt(1 + k)',fixed:'1 + k/L',additive:'1 + k'}:{beam:'1',fixed:'sqrt(1 + k/L²)',additive:'sqrt(1 + k)'};
    return `<section class="df-scale-comparison" aria-label="Matched residual scaling comparison"><div class="df-heading"><strong>Beam vs 1/L · matched writes</strong><label>Writes <select data-magnitude-scenario aria-label="Comparison write directions"><option value="orthogonal"${!aligned?' selected':''}>Orthogonal</option><option value="aligned"${aligned?' selected':''}>Aligned</option></select></label><label>Total layers L <select data-depth-scale-l aria-label="Comparison depth">${[2,8,32,128].map(n=>`<option value="${n}"${L===n?' selected':''}>${n}</option>`).join('')}</select></label></div><p class="df-caption">Same e and h_i in both rules; RMS(e) = RMS(h_i) = 1. ${aligned?'All vectors point in the same direction.':'All vectors are mutually orthogonal.'} No post-add normalization. This separate comparison isolates the residual rule.</p><div class="df-compare-legend"><span class="df-compare-beam-text">Beam · rescale carry and write</span><span class="df-compare-fixed-text">1/L · scale writes only</span></div><div class="depth-flow-scroll">${d.finish()}</div><div class="depth-flow-scroll"><table class="df-compare-table"><thead><tr><th>Rule</th><th>RMS after k writes</th><th>At k = ${2*L}</th></tr></thead><tbody><tr><th class="df-compare-beam-text">Beam</th><td>${formulas.beam}</td><td>${end.beam.toFixed(3)}</td></tr><tr><th class="df-compare-fixed-text">1/L</th><td>${formulas.fixed}</td><td>${end.fixed.toFixed(3)}</td></tr><tr><th>Unscaled addition</th><td>${formulas.additive}</td><td>${end.additive.toFixed(3)}</td></tr></tbody></table></div><p class="df-rule-formula">Beam: b_k = sqrt(k/(k+1)) * b_(k-1) + h_k/sqrt(k+1)<br>1/L: u_k = u_(k-1) + h_k/L</p><p class="df-caption"><strong>Different objectives:</strong> Beam counteracts accumulation under negligible cross terms; aligned writes can still grow as sqrt(depth). Fixed 1/L preserves e and shrinks every write by the same total-depth factor. With bounded writes and 2L updates, their total contribution stays bounded; it does not target unit RMS.</p><details class="df-toy-scope"><summary>Derivation &amp; sources</summary><p>b_0 = u_0 = e. Beam unrolls to (e + sum_i h_i) / sqrt(k + 1); fixed 1/L unrolls to e + sum_i h_i / L. Beam's n counts accumulated terms here: n = k + 1, including e. L counts decoder layers, each with two writes. Orthogonal terms add squared norms; aligned terms add amplitudes. Treating e as the first term in the paper's sum makes its initial state match the other rules. An embedding treatment or gain change alters the result.</p><p>These are prescribed vectors, not measured activations or two trained networks. Orthogonality requires enough channels; this comparison assumes C &gt;= 2L + 1. Normalization, learned gains and optimizer updates are held outside the comparison. The chart uses base depth 1; the official code uses L_base/L, with L_base = 3 in the paper's depth sweep. For a general constant c = L_base/L, fixed-scale RMS is sqrt(1 + k*c²) (orthogonal) or 1 + k*c (aligned).</p><p><a href="https://reflection.ai/documents/beam-model-tech-report#page=7" target="_blank" rel="noopener">Beam · section 2.1.1, Eqs. 2.4–2.5, PDF pp.7–8</a>; <a href="https://arxiv.org/pdf/2512.05620v2#page=8" target="_blank" rel="noopener">1/L · section 3.3, Fig. 4, PDF p.8</a>; <a href="https://github.com/charliezchen/scaling-matrix-preconditioning/blob/main/model.py" target="_blank" rel="noopener">Official code · TransformerBlock</a>.</p></details></section>`;
  }
    // The model and Appendix B use the same group indices: prelude, A/B x 3, coda.
  function miniBanks(group,partial){
    const pass=group===0||group===7?0:Math.ceil(group/2);
    const groups=group===0?[]:group===7?[0,5,6]:group%2?[0]:[0,group-1];
    if(partial)groups.push(group);
    return {pass,groups,messages:pass>=2?[2*pass-3,2*pass-2]:[]};
  }
  // Two events per layer, then a final read. Default to Goodfire Fig. 2's L16.
  function miniStep(selected){
    const step=Number.isInteger(selected)&&selected>=0&&selected<=96?selected:54;
    const group=Math.min(7,Math.floor(step/12)),offset=Math.floor(step/2)%6,moe=!!(step%2),final=step===96;
    const layer=(group===0?0:group===7?18:group%2?6:12)+offset+1;
    const bank=miniBanks(group,final||offset>0||moe);
    return {...bank,group,step,offset,layer,moe,final};
  }
  // ResFormer Fig. 1(d), PDF p.2: https://arxiv.org/pdf/2410.17897v5#page=2
  // Ripple has no published wiring figure. Its model.forward saves the embedding
  // and attention.forward mixes it into the V input (see Appendix B sources).
  function valuePath(config){
    if(config.token!=='attention'||config.heads==='mla'||['ngpt','dca'].includes(config.residual))return '';
    return config.value==='value'?'resformer':config.value==='ripple'?'ripple':'';
  }

  // The short vertical legs end at A only. The long line carries one saved
  // tensor across depth, even when the schematic repeats a pair of layers.
  function drawValuePath(d,mode,step,{ports,edge,mid,pass,seedY}){
    const {parts,wire,box}=d,ripple=mode==='ripple',loop=pass!==undefined;
    const sign=loop?1:-1,rail=mid+sign*36;
    const sourceX=ripple?(loop?60:41):ports[0],tone=ripple?'df-green':'df-blue';
    const source=ripple?'embedding':'first-v',side=loop?-3:sourceX;
    parts.push(`<g data-value-path="${mode}" class="df-value-path df-value-${mode}">`);
    if(!pass&&ripple){
      parts.push(`<g data-value-source="embedding"><title>Initial token embedding e0</title>`);
      if(seedY===undefined)box('Token',sourceX-35,mid-17,70,34,tone,'embedding e0');
      parts.push(`<path class="df-wire" d="M${sourceX} ${seedY??mid+sign*17} V${rail}"/></g>`);
    }
    parts.push(`<path class="df-wire" d="M${side} ${rail} H${ports[1]}"/>`);
    if(loop&&!pass){
      parts.push('<g data-value-carry="pass-2">');
      wire(`M${side} ${rail} V${rail+passStride}`);
      parts.push('</g>');
    }
    ports.forEach((port,i)=>{
      const n=2*((pass||0)*2+i),save=!ripple&&n===0;
      const close=mid-sign*17,far=mid+sign*17;
      parts.push(`<g ${save?'data-value-source="first-v"':`data-value-to="${n}" data-value-from="${source}"`} class="df-value-op${n===step?' is-current':''}">`);
      if(save){
        wire(`M${port} ${edge} V${close}`);
        parts.push(`<path class="df-wire" d="M${port} ${far} V${rail}"/>`);
      }else{
        wire(`M${port} ${rail} V${far}`);
        wire(`M${port} ${close} V${edge}`);
      }
      if(i===0)parts.push(`<circle cx="${port}" cy="${rail}" r="2.8"/>`);
      box(save?'Save V₁':ripple?'Blend e0 with input':loop?'Mix local V with V₁':'Blend V₂ with V₁',port-(loop?23:65),mid-17,130,34,tone,ripple?'before V proj':'after V proj');
      parts.push('</g>');
    });
    parts.push('</g>');
  }

  function valueCaption(mode,loop){
    if(!mode)return '';
    const ripple=mode==='ripple';
    const note=ripple?'Each A blends the initial token embedding e0 with its current input before its own V projection, starting at layer 1.':'The first A saves its projected V₁. Every later A blends V₁ with its own projected V before applying the attention weights.';
    return `<p class="df-caption df-value-note"><strong>${ripple?'Ripple':'ResFormer'}</strong> · ${note}${loop?' In this two-pass example, both passes share the same '+(ripple?'embedding.':'saved V₁.'):''}</p>`;
  }
  const passValueHeight=64,passStride=170+passValueHeight;
  // A single two-pass layout keeps all eight selectable sublayers aligned.
  // Only the connections between passes and the pass-level gates vary.
  function repeatedCore(config,step){
    const damp=config.execution==='glm-loop',cross=config.execution==='cross-loop';
    const grouped=config.execution==='moeut',bank=cross||['attnres','split'].includes(config.residual);
    const streams=['hc','mhc','ihc','gr'].includes(config.residual);
    const value=valuePath(config),gap=value?passValueHeight:0;
    const d=drawing(value?582:570,315+2*gap,grouped?'A -> B -> A -> B with the same theta_A / theta_B on both passes':
      cross?'Both passes reuse the prelude. Each sublayer in pass 2 reads a separate message from B1 and B2.':
      damp?'Two passes through the same core, with one damp gate after each pass':'Two passes through one shared core at the same token','df-pass-arrow');
    const {parts,text,wire,box}=d;
    const carry=damp?'Pass 2 starts from the gated state x₁':bank?'Keep B1 and B2 for the next depth read':streams?'Carry every updated stream into pass 2':'Carry the updated state h₁ into pass 2';
    const input=config.feedback==='fbt'?'from u_t':config.embeddingNorm==='rms'?'from rms(e)':'from tokens';
    if(value)parts.push('<g transform="translate(10 0)">');
    for(let p=0;p<2;p++){
      const y=74+(value?passStride:170)*p,active=Math.floor(step/4)===p;
      parts.push(`<g data-loop-pass="${p+1}"><rect class="df-pass-frame${active?' is-current':''}" x="101" y="${y-41}" width="368" height="${88+gap}" rx="11"/>`);
      text('Pass '+(p+1),50,y+37,'df-section');
      const start=p?(cross?'Prelude':damp?'x₁':bank?'Read':streams?'Streams':'h₁'):'Prelude';
      const sub=p?(cross?'same input':bank?(config.feedback==='fbt'?'u_t, B1, B2':'e, B1, B2'):'same token'):damp?(config.feedback==='fbt'?'u_t to x₀':config.embeddingNorm==='rms'?'rms(e) to x₀':'input x₀'):input;
      box(start,6,y-17,87,36,'df-blue',sub);
      wire(`M93 ${y} H124`,'df-read-wire');
      for(let l=0;l<2;l++){
        const x=124+l*184,k=p*2+l,weights=grouped?['θA','θB'][l]:['W₁','W₂'][l];
        parts.push(`<g data-shared-layer="${weights}"${bank?' data-demo-block="'+k+'"':''}>`);
        text((grouped?'Layer '+(l?'B':'A'):'Layer '+(l+1))+' · '+weights,x+69,y-23,'df-section');
        for(let j=0;j<2;j++){
          const n=2*k+j,op=j?'M':'A',current=n===step;
          parts.push(`<g class="df-step${current?' is-selected':n%4===step%4?' is-twin':''}" data-depth-demo-step="${n}" role="button" tabindex="0" aria-label="Pass ${p+1}, layer ${l+1}, ${j?'channel':'token'} mixer" aria-pressed="${current}">`);
          box(op,x+j*84,y-16,54,32,current?'df-blue':l?'df-purple':'df-orange');
          parts.push('</g>');
        }
        wire(`M${x+54} ${y} h30`,'df-read-wire');
        wire(`M${x+138} ${y} H${l?479:308}`,'df-read-wire');
        text(bank?'Save B'+(k+1)+' = A out + M out':p?'Reuse '+weights:'Learned weights '+weights,x+(value?85:69),y+35,'df-small');
        parts.push('</g>');
      }
      if(value)drawValuePath(d,value,step,{ports:[136,320],edge:y+16,mid:y+66,pass:p});
      if(damp){
        const prev=p?'x₁':'x₀',h=p?'h₂':'h₁';
        parts.push(`<g data-pass-gate="${p+1}">`);
        wire(`M75 ${y-17} V${y-53} H522 V${y-17}`,'df-green-wire');
        text('Keep pass input '+prev,285,y-59,'df-weight');
        text(h,462,y-7,'df-section');
        box('Damp gate '+(p+1),479,y-17,85,36,'df-green','Mix '+prev+' and '+h);
        parts.push('</g>');
      }else if(cross&&p){
        // The coda has a regular depth read. Its own partial sum becomes
        // available only after the first coda write.
        const seed=config.feedback==='fbt'?'Input u_t':'Embedding';
        parts.push(`<g data-coda-read=""><rect x="479" y="${y-41}" width="85" height="88" rx="6" class="df-box df-blue"/>`);
        text('Coda reads',521.5,y-23,'df-section');
        [seed,'Prelude','B3, B4','Own partial sum'].forEach((label,i)=>text(label,521.5,y-6+i*14,'df-small'));
        parts.push('</g>');
      }else{
        box(p?'Coda':bank?'B1, B2':streams?'Streams':'h₁',479,y-17,85,36,p?'df-blue':'df-green',p?'then lmhead':bank?'two sums':'pass 1 out');
      }
      parts.push('</g>');
    }
    if(cross){
      // The prelude is shared. B1 and B2 enter a second softmax at each
      // sublayer in pass 2, never the ordinary pass-2 depth bank.
      // Leave a gap where the independent value shortcut crosses the prelude.
      wire(value?`M14 93 V172 M14 180 V${227+gap}`:'M14 93 V227','df-read-wire');
      parts.push('<g data-message-from="B1 B2">');
      wire(`M522 93 V${159+gap} H447`,'df-message-wire');
      box('Cross-loop attention (AttnRes)',123,139+gap,324,40,'df-green',
        config.token==='attention'&&config.heads!=='mla'?'Q, K, V and M each gate their own mix of B1 and B2':'Each A and M gates its own mix of B1 and B2');
      [138,248,322,432].forEach((x,j)=>{
        parts.push(`<g data-message-to="${4+j}">`);
        wire(`M${x} ${179+gap} V${228+gap}`,step===j+4?'df-transfer':'df-message-wire');
        parts.push('</g>');
      });
      parts.push('</g>');
      text('Reuse prelude',23,161+gap,'df-section','start');
    }else{
      wire(`M522 93 V${152+gap} H24 V${227+gap}`,'df-transfer');
      text(carry,285,145+gap,'df-section');
    }
    if(damp){
      wire(`M522 ${263+gap} V${278+gap}`,'df-green-wire');
      box('Coda · x₂',479,278+gap,85,26,'df-blue');
    }
    text('Select A or M. Its dashed twin uses the same weights.',285,308+2*gap,'df-small');
    if(value)parts.push('</g>');
    return d.finish();
  }

  // Z.ai's unnumbered GLM-5.4 diagram. Reduce the full core to two
  // illustrative layers, retaining the pass input and the end-of-pass gate.
  function glmGate(pass,damp){
    const p=pass===2?2:1,prev=p===1?'x₀':'x₁',out=p===1?'x₁':'x₂',candidate=p===1?'h₁':'h₂';
    const beta=damp?.[p-1]??.5;
    return `<section class="depth-rule-detail df-gate-demo" data-execution-scope="glm-loop">
      <div class="df-heading"><strong>Pass ${p} · damp gate after both layers</strong><span>One gate per token</span></div>
      <p class="df-caption">β = sigmoid(Linear${p}(rmsnorm(${prev})))</p>
      <p class="df-selection">${out} = ${prev} + β × (${candidate} − ${prev})</p>
      <label>Illustrative β <input type="range" data-damp-slider="${p}" min="0" max="1" step=".01" value="${beta}"><output data-damp-value>${beta.toFixed(2)}</output></label>
      <div class="df-damp-track"><span data-damp-point style="left:${100*beta}%">${out}</span></div>
      <div class="df-heading"><span>Keep input ${prev}</span><span>Accept candidate ${candidate}</span></div>
    </section>`;
  }

  // Goodfire Figs. 2–3, simplified to one A/M pair per block and two passes.
  // Mini looping diagram (Thinking Machines, HTML) and Goodfire Figs. 2–3.
  // This teaching example has two passes, one A/M pair per block and the same token on both paths.
  function crossLoopRead(config,step){
    const pass=step<4?1:2,layer=1+(step>>1)%2,m=step%2===1,block=(step>>1)+1;
    const compare=config.token==='attention'&&config.heads!=='mla';
    const lanes=compare&&!m,split=lanes&&config.residual==='split';
    const sources=[config.feedback==='fbt'?'u_t':'Embedding','Prelude'];
    if(layer===2)sources.push('B'+(block-1));
    if(m)sources.push('A output');
    const current=sources.map(s=>s==='A output'?'P = A output':s).join(' · ');
    const toggle=lanes?`<div class="cr-choose" role="group" aria-label="Compare current attention reads">
      ${[['dense','Global · 3 reads'],['local','SWA · 1 read']].map(([id,title])=>`<button type="button" data-cross-sparsity="${id}" aria-pressed="${config.sparsity===id}">${title}</button>`).join('')}
    </div>`:'<span>One current read</span>';
    const op=m?'M':'A',h=split?'hᵤ':'h',u=lanes?'ᵤ':'';
    const gate=lanes?'Q gate · K gate · V gate':op+' message gate';
    const msgQueries=lanes?'vQ · vK · vV':'v'+op;
    const depthQueries=split?'wQ · wK · wV':'w'+op;
    const inputs=lanes?'Q / K / V projections':m?(config.channel==='moe'?'MoE':'MLP'):'token mixer';
    const merge=pass===1?`<div class="cr-merge">${split?'hQ · hK · hV':lanes?'Shared h':'h'} → input rmsnorm → ${inputs}</div>`:
      `<div class="cr-merge" title="keep × depth + gain × message">
         <b>${gate}</b>${lanes?' · u ∈ {Q, K, V}':''}
         <div class="cr-expr">h′${u} = (1 − f${u}) ⊙ ${h} + g${u} ⊙ m${u}</div>
         h′${u} → input rmsnorm → ${inputs}
       </div>`;
    const write=m?`P′ = A output + M output → save B${block}`:'P = 0 → P′ = A output → M reads P′';
    const note=step===7?'Coda reads the input, prelude, B3 and B4, then includes its own partial sum after the first write.':
      m?'M reads the running sum P. Only the M output is added to it. Reset P after saving the block.':
      split?'Each projection chooses its own mixture of sources. The learned depth queries are separate from the Q projection used for token attention.':
      lanes?'One h feeds all three projections.'+(pass===2?' Each gate can still admit a different message.':''):'Only the sublayer output enters P.';
    return `<section class="depth-rule-detail cr-detail" data-math-skip data-cross-read="${step}" data-depth-query-count="${split?3:1}" data-message-query-count="${pass===1?0:lanes?3:1}">
      <div class="cr-header"><strong>Pass ${pass} · L${layer} · ${op}</strong>${toggle}</div>
      <div class="cr-pools">
        <div data-current-sources="${sources.join(',')}">
          <b>Current depth</b><span>${current}</span>
          <strong>${depthQueries} · ${split?'3 learned queries':'learned query'}</strong>
          <b>Softmax → ${split?'hQ · hK · hV':lanes?'shared h':'h'}</b>
        </div>
        ${pass===2?`<div data-message-sources="B1,B2">
          <b>Pass 1 messages</b><span>B1 · B2</span>
          <strong>${msgQueries} · ${lanes?'3 learned queries':'learned query'}</strong>
          <b>Softmax → ${lanes?'mQ · mK · mV':'m'}</b>
        </div>`:`<div class="cr-empty"><b>No previous pass</b><span>Save B1 and B2 for the next pass. No message gate runs yet.</span></div>`}
      </div>
      ${merge}
      <div class="cr-write"><b>Write</b> · ${write}</div>
      <div class="cr-math"><b>One token · softmax over sources</b>
        <div class="cr-expr"><span>Zᵢ = rms(Sᵢ)</span><span>αᵢ = softmaxᵢ(w · Zᵢ / √d)</span><span>h = Σᵢ αᵢ Zᵢ</span></div>
        ${pass===2?'For m, use v and a separate softmax over B1 and B2. ':''}${note}
      </div>
    </section>`;
  }

  function tokenFeedback(embeddingNorm){
    const d=drawing(570,142,'Previous token final hidden state and current token embedding produce the current input','df-time-arrow');
    const {box,parts,wire,text,sum}=d;
    parts.push('<g data-fbt-from="t-1" data-fbt-to="t"><path class="df-sharing" d="M211 6 V137"/>');
    text('Previous token · t − 1',102,18,'df-section');
    text('Current token · t',388,18,'df-section');
    box('Last hidden h(t−1)',6,34,184,44,'df-blue','after all N layers · before lmhead');
    wire('M190 56 H235','df-read-wire');
    box('W_H h(t−1)',235,37,128,38,'df-blue');
    wire('M363 56 H394','df-read-wire');
    box('Embedding e_t',235,97,128,36,'df-orange');
    wire('M363 115 H386','df-green-wire');
    box(embeddingNorm?'sigmoid(W_G rms(e_t))':'sigmoid(W_G e_t)',386,97,177,36,'df-purple');
    wire('M406 97 V68','df-green-wire');
    sum(406,56,'×','df-green');
    wire('M418 56 H452','df-green-wire');
    box('Input u_t',452,37,111,38,'df-green');
    parts.push('</g>');
    return `<div class="df-token-delay">${d.finish()}</div>`;
  }


  function fundamental(config,selected){
    if(selected===undefined)selected=2;
    if(config.residual==='dca')return dcaFundamental(config,selected);
    const grouped=config.execution==='moeut',loop=isLoop(config),pairs=loop?4:2,step=Math.max(0,Math.min(pairs*2-1,Number(selected)||0)),layer=Math.floor(step/2)%2,part=step%2,pass=Math.floor(step/4),extra=(config.embeddingSkip==='talkie'?pairs*50:0),width=760+extra;
    const attnres=['attnres','split'].includes(config.residual),scaled=config.residual==='dsres',fixed=config.residual==='depthscale',mp=config.residual==='edm2',gated=config.residual==='gated',complex=['hc','mhc','ihc','gr','dca','ngpt'].includes(config.residual),orderOnly=attnres||complex,post=['postnorm','deepnorm'].includes(config.norm);
    const title=mp?'Magnitude-preserving sum · EDM2':config.residual==='split'?'QKV-split Block AttnRes':attnres?'Block Attention Residuals':scaled?'Depth-scaled addition':fixed?'1/L branch scaling':gated?'Learned residual gates':config.residual==='hc'?'Hyper-Connections':config.residual==='dca'?'DeepCrossAttention':config.residual==='gr'?'Gated Residual · GR':config.residual==='ihc'?'Identity Hyper-Connections':config.residual==='mhc'?'Manifold-constrained Hyper-Connections':config.residual==='ngpt'?'nGPT · unit hypersphere':config.norm==='deepnorm'?'DeepNorm':config.norm==='postnorm'?'Additive + postnorm':config.norm==='sandwich'?'Additive + sandwichnorm':'Additive residual';
    const damp=config.execution==='glm-loop',cross=config.execution==='cross-loop',feedback=config.feedback==='fbt';
    const embeddingNorm=config.embeddingNorm==='rms',embeddingSkip=config.embeddingSkip==='talkie',value=valuePath(config);
    function distinctLayers(){
      const lift=value?(attnres?50:16):0,lowerSkip=embeddingSkip&&!!value;
      const top=value||embeddingSkip?0:attnres?12:42;
      const captionY=lowerSkip?253:post||attnres?203:orderOnly&&!['dca','gr'].includes(config.residual)?142:182;
      const d=drawing(width,captionY+11+lift,'Depth propagation: embedding, '+pairs+' A/M applications, LM head; '+title,'df-fund-arrow',top),{text,wire,box,sum,parts}=d;
      if(lift)parts.push(`<g transform="translate(0 ${lift})">`);
      if(attnres)for(let b=0;b<pairs;b++){
        parts.push(`<rect class="df-block" x="${112+b*310}" y="26" width="222" height="157" rx="7" data-demo-block="${b}"/>`);
        text('Block '+(b+1),223+b*310,45,'df-section');
      }
      const tokenLabel=embeddingNorm?'e0 = rms(e)':embeddingSkip?'raw e0':value==='ripple'?'embedding e0':'embedding';
      box(feedback?'Input u_t':'Token',6,orderOnly?76:125,70,38,feedback?'df-green':'df-orange',feedback?'token t':tokenLabel);let last=76;
      if(value)drawValuePath(d,value,step,{ports:[157,467+extra/2],edge:80,mid:50-lift,seedY:feedback?undefined:orderOnly?76:125});
      if(lowerSkip){
        parts.push('<path class="df-wire df-read-wire" d="M41 163 V232"/>');
      }else if(embeddingSkip){wire('M41 125 V18','df-read-wire');text('Saved initial embedding e0',190,13,'df-small');}
      for(let i=0;i<pairs;i++){
        const base=130+i*(embeddingSkip?360:310);text('Layer '+(i+1),base+90,66,'df-section');
        for(let j=0;j<2;j++){
          const n=i*2+j,x=base+j*130,read=x-12,write=x+62,current=n===step;
          wire(orderOnly?`M${last} 95 H${x}`:`M${last} 145 H${read}`,orderOnly?'df-order-wire':'');
          parts.push(`<g class="df-step${current?' is-selected':''}" data-depth-demo-step="${n}" role="button" tabindex="0" aria-label="Inspect layer ${i%2+1} ${j?'M channel mixer':'A token mixer'} read and write" aria-pressed="${current}">`);
          box(j?'M':'A',x,80,54,30,current?'df-blue':'');
          if(!orderOnly){wire(`M${read} 145 V95 H${x}`);wire(`M${x+54} 95 H${write} V133`);wire(`M${read} 145 H${write-12}`,'df-carry-wire');sum(write,145,'+',gated?'df-green':scaled||mp?'df-purple':'');
            if(fixed)text('1/'+branchDepthScale(config).layers,write+1,124,'df-coefficient');
            if(mp){const mc=magnitudePreservingCoefficients(config.edm2Balance);text(mc.carry.toFixed(3),x+18,136,'df-coefficient');text(mc.write.toFixed(3),write+1,124,'df-coefficient');}
            if(scaled||gated||config.norm==='deepnorm'){text(gated?'α':scaled?'a'+(n+2):'α',x+18,136,gated?'df-green-text':'df-coefficient');if(gated||scaled)text(gated?'β':'b'+(n+2),write+1,124,gated?'df-green-text':'df-coefficient');}
            if(post){wire(`M${write+12} 145 H${x+80}`);box('N',x+80,131,32,28,'df-green');text('stream norm',x+78,181,'df-small');}
          }
          parts.push('</g>');last=orderOnly?x+54:post?x+112:write+12;
        }
        if(embeddingSkip){
          const x=base+278;
          parts.push(`<g data-embedding-depth-write="${i}">`);
          wire(lowerSkip?`M41 232 H${x} V211`:`M41 18 H${x} V80`,'df-read-wire');
          box('s'+(i%2+1)+' * e0',x-35,lowerSkip?181:80,70,30,'df-green');
          wire(lowerSkip?`M${x} 181 V157`:`M${x} 110 V133`,'df-green-wire');
          wire(`M${last} 145 H${x-12}`);sum(x,145);parts.push('</g>');last=x+12;
        }
      }
      if(attnres){wire(`M${last} 95 H${652+extra}`,'df-order-wire');sum(664+extra,95,'Σ','df-green');wire(`M${676+extra} 95 H${690+extra}`,'df-order-wire');text('Final read',664+extra,143,'df-small');for(let b=0;b<pairs;b++)text('B'+(b+1)+' = A'+(b%2+1)+' output + M'+(b%2+1)+' output',223+b*310,169,'df-small');}
      else if(config.residual==='gr'){wire(`M${last} 95 H636`,'df-order-wire');box('GR',636,80,38,30,'df-green');wire('M674 95 H690','df-order-wire');text('Final read',655,143,'df-small');}
      else if(config.residual==='dca'){wire(`M${last} 95 H650`,'df-order-wire');box('GRN',650,80,36,30,'df-green');wire('M686 95 H690','df-order-wire');text('Final read',668,143,'df-small');}
      else wire(`M${last} ${orderOnly?95:145} H${690+extra}`,orderOnly?'df-order-wire':'');
      box('LM head',690+extra,orderOnly?76:125,64,38);
      text(orderOnly?'Execution order; selected update is expanded below.':post?'N normalizes the updated stream, then applies learned gain.':'Click A or M to inspect its READ / CARRY / WRITE rule.',width/2,captionY,'df-small');
      if(lift)parts.push('</g>');
      return d.finish();
    }
    const schedule=loop?repeatedCore(config,step):distinctLayers();
    const variant=damp?'Looped Transformer w/ damp gates':cross?'Cross-loop attention (AttnRes)':grouped?'MoEUT · grouped sharing':title;
    const intro=damp?'Each pass ends with one damp gate, as in GLM-5.4.':
      cross?'Both passes start from the saved prelude. Pass 2 reads B1 and B2 through a separate message softmax. Select A or M to follow a read.':
      grouped?'The two-layer loop is unchanged. The diagram keeps your mixers. In MoEUT, each pass routes the updated token state through the same V, O and FFN expert pools.':
      loop&&attnres?'In this example, pass 2 keeps B1 and B2 in the same depth softmax as the current sources. No separate message gates are needed.':'';
    const mixer=esc({attention:'Attention',kda:'KDA',lightning:'Lightning Attention',mamba:'Mamba'}[config.token]||'token mixer');
    let detail='';
    if(cross)detail=crossLoopRead(config,step);
    else if(attnres){
      const input=feedback?'fused input u_t':'embedding';
      const block=Math.floor(step/2),sources=[{id:'embedding',label:feedback?'Fused input u_t':'Token embedding',short:feedback?'Input u_t':'Embedding'}];for(let b=0;b<block;b++)sources.push({id:'block'+(b+1),label:'Completed Block '+(b+1)+' sum',short:'B'+(b+1)});if(part)sources.push({id:'partial',label:'Block '+(block+1)+' partial sum',short:'Current P',partial:true});
      detail=blockReadWrite({id:'df-fund-read-arrow',sources,feedback,queryName:'w'+(part?'M':'A')+(layer+1),direct:step===0,queries:config.residual==='split'&&!part?3:1,normalizedValues:config.residual==='split',operation:`${loop?'P'+(pass+1)+' ':''}L${layer+1} ${part?'M':'A'}`,readName:`${loop?'Pass '+(pass+1)+' ':''}Layer ${layer+1} ${part?'M':'A'}`,reading:true});
      const split=config.residual==='split',write=part?'P = A output → B'+(block+1)+' = P + M output':'P = 0 → P′ = A output';
      const rule=step===0?'The first MLP can then learn to mix the '+input+' and the attention output.':
        split&&!part?'Q, K and V each have a learned depth query. Each reads the same sources with its own softmax.':
        part?'For M, carry P unchanged into the addition. The weighted read '+(split?'h':'r')+' is not added back.':
        'The first read of a block omits the empty P.';
      detail+=`<p class="df-rule-formula" data-math-skip>${write}</p><p class="df-caption">${rule} One A/M pair forms a block. ${loop?'The two passes share each layer’s learned queries. ':''}The final read uses the ${input} and all completed sums.</p>`;
    }else detail=config.residual==='dca'?dcaReadWrite(step):mergeRule(config,step);
    if(damp)detail=glmGate(pass+1,config.damp)+detail;
    if(embeddingSkip)detail+='<p class="df-caption">Add s_l * e0 once after each A/M pair. Each layer learns a scalar s_l, initialized to 0 in Talkie’s public constructor. The illustration uses s_l = 0.2.</p>';
    const embeddingNote=embeddingNorm?'Gain-free RMSNorm · e0 = rms(Embedding(tokens))':embeddingSkip?'Raw input · e0 = Embedding(tokens)':'';
    return `<section class="fundamental-depth${loop?' df-loop-demo':''}" aria-label="${loop?'Two-pass':'Two-layer'} depth propagation">
      <div class="df-heading"><strong>Depth propagation</strong><span>${esc(variant)}${loop?' · 2 passes':''}</span></div>
      ${feedback?tokenFeedback(embeddingNorm):''}
      <p class="df-caption">A = ${mixer} · M = ${config.channel==='moe'?'MoE':'MLP'}. ${loop?'Two passes through one shared parameter set give eight sublayer updates.':'Two A/M pairs give four sublayer updates.'} ${intro}</p>
      ${embeddingNote?`<p class="df-caption">${embeddingNote}${embeddingSkip?' · Save e0 once and reuse it in every layer.':''}</p>`:''}
      <div class="depth-flow-scroll">${schedule}</div>${grouped?'<p class="df-caption" data-moeut-example><strong>Example · Layer A, one head, same token</strong><br>Pass 1 · V {1, 3} · O {2, 4}<br>Pass 2 · V {2, 3} · O {2, 4}<br>V and O route independently. Here only the V selection changes.</p>':''}${valueCaption(value,loop)}${damp||cross?'':normFlow(config,step)}${detail}</section>`;
  }
  return {carryExample,carryGeometry,updateCarryGeometry,miniBanks,miniStep,ngptSphere,ngptGeometry,magnitudePreservingCoefficients,blockReadWrite,loopBlockReadWrite,fundamental,embeddingScale,normTrajectory,branchDepthScale,scaleComparisonData,scaleComparison};
});
