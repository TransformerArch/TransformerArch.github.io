(()=>{
  'use strict';
  const $=s=>document.querySelector(s), $$=s=>Array.from(document.querySelectorAll(s));
  const root=document.documentElement, plane=$('#diagram-plane'), pane=$('#model-explorer');
  const rail=$('#equations'), board=$('#workbench'), bar=$('#proof');
  const small=matchMedia('(max-width: 760px)');

  // Llama 3.1 405B, Fig. 1, p. 4 (model-level), §3.2, Table 3 and Meta's forward code (module-level).
  // https://arxiv.org/pdf/2407.21783v3#page=4
  // Operations follow the atlas plan. h and g are one-based, X is the input after pre-norm.
  const example={
    attention:[
      ['input','Sublayer input','X=\\operatorname{rmsnorm}(R)','in'],
      ['q','Project queries, keys and values','Q=XW_Q,\\ K=XW_K,\\ V=XW_V','project'],
      ['q-shape-0','Split into heads · 16 queries per KV head','h=1,\\ldots,128,\\quad g=\\lceil h/16\\rceil','project'],
      ['rope0','Apply rotary positions to Q and K','\\widetilde Q_h,\\widetilde K_g = \\operatorname{RoPE}(Q_h,K_g)','read'],
      ['scores','Measure query–key similarity with a scaled dot product','S_h=\\widetilde Q_h\\widetilde K_g^{\\mathsf T}\\,/\\,\\sqrt{128}','read'],
      ['mask','Mask future positions','M_{ij}=0\\ (j\\le i),\\quad M_{ij}=-\\infty\\ (j>i)','read'],
      ['softmax','Normalize each row','A_h=\\operatorname{softmax}_{\\rm row}(S_h+M)','read'],
      ['weighted','Sum token values using the attention weights from QKᵀ','Z_h=A_hV_g,\\quad z_{i,h}=\\sum_{j\\le i}a_{ij,h}v_{j,g}','write'],
      ['out-merge','Merge heads','Z=\\operatorname{Concat}(Z_1,\\ldots,Z_{128})','write'],
      ['out','Project back to the stream','Y=ZW_O','write']
    ],
    mlp:[
      ['input','Sublayer input','X=\\operatorname{rmsnorm}(R)','in'],
      ['up','Expand both branches','U=XW_{\\rm up},\\qquad G=XW_{\\rm gate}','project'],
      ['activation','Activate the gate','\\operatorname{SiLU}(G)=G\\odot\\sigma(G)','read'],
      ['*','Multiply channel by channel','H=U\\odot\\operatorname{SiLU}(G)','read'],
      ['down','Project back to the stream','Y=HW_{\\rm down}','write'],
      ['output','Branch output','Y\\in\\mathbb{R}^{B\\times T\\times 16384}','write']
    ]
  };
  const clean=s=>s.replaceAll('&','&amp;').replaceAll('"','&quot;').replaceAll('<','&lt;').replaceAll('>','&gt;');
  const pad=n=>String(n).padStart(2,'0');
  let mode='',step=-1,override,active=false,layoutFrame=0;
  function jump(target,where='start') {
    if(!target)return;
    const pad=where==='center'&&parent===window?Math.max(12,(innerHeight-target.getBoundingClientRect().height)/2-bar.offsetHeight):14;
    window.jumpToAtlasSection(target,target.closest('#modules-section')?'modules':'selected',pad);
  }
  const target=()=>active?$('#study'):$('#architecture-pane');
  function scrollStudy(){
    requestAnimationFrame(()=>requestAnimationFrame(()=>{
      const gr=$('#qwen-gr-example');
      if(window.studyView?.view==='qwen-gr' && gr && !gr.hidden)jump(gr,'center');
      else jump(target());
    }));
  }
  function seek(i){
    if(!active||i<0||i>=example[mode].length)return;
    const slider=$('#forward-progress');
    slider.value=String(Math.ceil((i+.96)*1000/example[mode].length));
    slider.dispatchEvent(new Event('input',{bubbles:true}));
  }
  function focusStep(i){
    if(!active||i===step||!example[mode]?.[i])return;
    step=i;
    $('#step-indicator').textContent=pad(i+1)+' / '+pad(example[mode].length);
    for(const key of rail.children)key.setAttribute('aria-pressed',String(+key.dataset.step===i));
    board.dataset.signal=example[mode][step][3];
  }
  function layout(){
    cancelAnimationFrame(layoutFrame);
    layoutFrame=requestAnimationFrame(()=>{
      if(!active||rail.hidden||small.matches)return;
      const origin=rail.getBoundingClientRect().top;
      const lhs=rail.getBoundingClientRect().left;
      const positions=example[mode].map(([node])=>{
        const anchor=plane.querySelector(node==='*'?'[data-junction="0"] circle':'[data-node="'+node+'"]');
        if(!anchor)return [0,0];
        const r=anchor.getBoundingClientRect();
        const far={q:'v','q-shape-0':'v-shape-0',rope0:'rope1',scores:'mask-preview-0',mask:'mask-preview-0',softmax:'mask-preview-0',up:'gate'}[node];
        const edge=far?plane.querySelector('[data-node="'+far+'"]').getBoundingClientRect().right:r.right;
        return [Math.round(r.top+r.height/2-origin),Math.max(0,Math.round(lhs-edge)-12)];
      });
      Array.from(rail.children).forEach((b,i)=>{b.style.top=positions[i][0]+'px';b.style.setProperty('--bridge',positions[i][1]+'px')});
    });
  }
  function equations(){
    const on=active&&(override??!small.matches);
    rail.hidden=!on;
    $('#eq-switch').setAttribute('aria-pressed',String(on));
    board.classList.toggle('with-math',on);
    layout();
  }
  function render(){
    const v=window.studyView||{};
    const previous=mode;
    mode=v.model==='llama3'&&Object.hasOwn(example,v.view)?v.view:'';
    active=!!mode&&root.classList.contains('folio')&&$('#architecture-diff').hidden;
    // Keep the existing multiply node and its forward-plan id.
    if(mode==='mlp'){
      const multiply=plane.querySelector('[data-junction="0"] text');
      if(multiply&&['*','×'].includes(multiply.textContent))multiply.textContent=active?'×':'*';
    }
    pane.classList.toggle('study-active',active);
    for(const id of ['#study','#step-indicator','#study-footer'])$(id).hidden=!active;
    step=-1;
    if(!active){rail.hidden=true;board.classList.remove('with-math');return;}
    const att=mode==='attention';
    pane.dataset.module=mode;
    $('#study-name').textContent=att?'Grouped-query attention':'SwiGLU feed-forward network';
    $$('#parts a').forEach(a=>a.dataset.part===mode?a.setAttribute('aria-current','page'):a.removeAttribute('aria-current'));
    if(previous!==mode||rail.dataset.part!==mode){
      rail.dataset.part=mode;
      rail.innerHTML=example[mode].map(([id,label,m,tone],i)=>
        '<button type="button" class="op-eq" data-step="'+i+'" data-tone="'+tone+'" aria-pressed="false" title="Pause at '+label+'">'+
        '<span class="op-no">'+pad(i+1)+'</span><span class="op-content"><span class="op-label">'+label+'</span><span class="atlas-math" data-latex="'+clean(m)+'">'+clean(m)+'</span></span></button>'
      ).join('');
    }
    $('#study-footer').innerHTML=(att?
      '<span><b>QK</b> chooses where to read. <b>OV</b> determines what each head contributes to the residual stream.</span>':
      '<span>The two branches expand to 53,248 channels. The product is elementwise, so each token stays at its own position.</span>')+
      '<a href="https://github.com/meta-llama/llama-models/blob/main/models/llama3/model.py" target="_blank" rel="noopener noreferrer">Model code ↗</a>';
    equations();focusStep(window.studyStep||0);layout();
  }
  window.studyTick=focusStep;
  window.addEventListener('study-route',()=>requestAnimationFrame(render));
  new MutationObserver(render).observe($('#architecture-diff'),{attributes:true,attributeFilter:['hidden']});
  new ResizeObserver(layout).observe(plane);
  window.addEventListener('resize',layout);
  small.addEventListener('change',()=>{override=undefined;equations()});
  $('#eq-switch').onclick=()=>{override=rail.hidden;equations()};
  rail.addEventListener('click',e=>{let row=e.target.closest('[data-step]');if(row)seek(+row.dataset.step)});
  plane.addEventListener('click',e=>{
    if(!active)return;
    const n=e.target.closest('[data-node],[data-junction]');if(!n)return;
    const key=n.dataset.node??'*';
    const plan=example[mode];
    const i=plan.findIndex(r=>r[0]===key);
    seek(i>=0?i:({k:1,v:1,gate:1,rope1:3,'k-shape-0':2,'v-shape-0':2,'mask-preview-0':5})[key]??-1);
  });
  function showGR(){
    const f=$('[data-setting=residual]');
    if(!f)return;
    f.closest('details').open=true;
    if(f.disabled){
      const execution=$('[data-setting=execution]');
      if(execution){execution.value='untied';execution.dispatchEvent(new Event('change',{bubbles:true}))}
    }
    const select=$('[data-setting=residual]');select.value='gr';select.dispatchEvent(new Event('change',{bubbles:true}));
    requestAnimationFrame(()=>jump(small.matches?$('[data-gr-step]'):$('[data-setting=residual]'),'center'));
  }
  // Both contents views use the same ordering, targets and jump handlers.
  const contents=$('#proof-contents'),menu=$('#proof-menu');
  const picker=$('#proof-model'),modelMenu=$('#proof-model-menu');
  const selection=window.ModelEvolutionSelection;
  const links=$$('.atlas-contents [data-atlas-jump]');
  for(const link of links)menu.querySelector('.proof-sections').append(link.cloneNode(true));
  for(const option of bar.querySelectorAll('.atlas-theme label'))option.title=option.textContent.trim();
  function expand(which){
    for(const [trigger,panel] of [[contents,menu],[picker,modelMenu]]){
      panel.hidden=trigger!==which;
      trigger.setAttribute('aria-expanded',String(!panel.hidden));
    }
  }
  contents.addEventListener('click',()=>expand(menu.hidden?contents:null));
  contents.addEventListener('keydown',e=>{
    if(e.key!=='ArrowDown')return;
    e.preventDefault();expand(contents);
    menu.querySelector('button').focus({preventScroll:true});
  });
  function availableOption(item,back=false){
    while(item?.disabled)item=back?item.previousElementSibling:item.nextElementSibling;
    return item;
  }
  function openPicker(){
    const selected=selection.current();
    modelMenu.innerHTML=selection.list().map(m=>{
      const note=m.timelineOnly?' · Timeline only':m.milestone?' · Milestone':m.disabled?' · No architecture details':'';
      return '<button type="button" role="option" tabindex="-1" data-switch-id="'+clean(m.id)+'" aria-selected="'+(m.id===selected)+'"'+
        (m.disabled?' disabled aria-disabled="true"':'')+'>'+
        '<span>'+clean(m.label)+'</span><small>'+clean(m.lab)+note+'</small>'+
        '<time>'+m.year+'</time></button>';
    }).join('');
    expand(picker);
    const current=modelMenu.querySelector('[aria-selected=true]')||modelMenu.firstElementChild;
    const active=availableOption(current)||availableOption(current,true);
    if(!active)return;
    modelMenu.scrollTop=active.offsetTop-(modelMenu.clientHeight-active.offsetHeight)/2;
    active.focus({preventScroll:true});
  }
  picker.addEventListener('click',()=>modelMenu.hidden?openPicker():expand(null));
  picker.addEventListener('keydown',e=>{
    if(e.key==='ArrowDown'||e.key==='ArrowUp'){e.preventDefault();openPicker()}
  });
  modelMenu.addEventListener('keydown',e=>{
    if(!['ArrowDown','ArrowUp','Home','End'].includes(e.key))return;
    e.preventDefault();
    const next=availableOption({ArrowDown:e.target.nextElementSibling,ArrowUp:e.target.previousElementSibling,
      Home:modelMenu.firstElementChild,End:modelMenu.lastElementChild}[e.key],e.key==='ArrowUp'||e.key==='End');
    if(!next)return;
    next.focus({preventScroll:true});
    const rect=next.getBoundingClientRect(),box=modelMenu.getBoundingClientRect();
    modelMenu.scrollTop+=Math.max(0,rect.bottom-box.bottom+8)+Math.min(0,rect.top-box.top-8);
  });
  // Pin the part being read, since the diagram and notes can change height substantially.
  function readingPosition(){
    const edge=bar.getBoundingClientRect().bottom;
    const section=links.map(link=>[link.dataset.atlasJump,document.getElementById(link.getAttribute('aria-controls'))])
      .filter(([,node])=>node&&!node.hidden&&node.getBoundingClientRect().top<=edge+26).at(-1);
    if(!section||section[0]==='history')return;
    const [name,node]=section;
    if(name!=='selected')return {name,node,pad:node.getBoundingClientRect().top-edge};
    const parts=$$('#architecture-diff,#diff-graphs,#model-overview,#architecture-pane,#forward-controls,#flow-summary,#workbench,.notes-pane,.architecture-notes,.training-notes');
    const part=parts.filter(p=>p.getClientRects().length&&p.getBoundingClientRect().top<=edge+30).at(-1);
    return {name,node:part||node,pad:12};
  }
  modelMenu.addEventListener('click',e=>{
    const option=e.target.closest('[data-switch-id]');
    if(!option||option.disabled)return;
    const id=option.dataset.switchId;
    const position=readingPosition();
    expand(null);
    picker.focus({preventScroll:true});
    if(id===selection.current())return;
    selection.switchModel(id);
    requestAnimationFrame(()=>requestAnimationFrame(()=>{
      if(position&&selection.current()===id){
        const {name,node,pad}=position;
        const anchor=node.getClientRects().length?node:$('#selected-model-section');
        if(Math.abs(anchor.getBoundingClientRect().top-bar.getBoundingClientRect().bottom-pad)>1)
          window.jumpToAtlasSection(anchor,name,pad);
      }
      refreshNav();
    }));
  });
  function dismiss(e){
    if(!menu.hidden&&!menu.contains(e.target)&&!contents.contains(e.target))expand(null);
    if(!modelMenu.hidden&&!modelMenu.contains(e.target)&&!picker.contains(e.target))expand(null);
  }
  document.addEventListener('pointerdown',dismiss);
  document.addEventListener('focusin',dismiss);
  document.addEventListener('keydown',e=>{
    if(e.key!=='Escape'||(menu.hidden&&modelMenu.hidden))return;
    e.preventDefault();
    const trigger=menu.hidden?picker:contents;
    expand(null);
    trigger.focus({preventScroll:true});
  });
  window.addEventListener('blur',()=>expand(null));
  bar.addEventListener('click',e=>{
    if(menu.contains(e.target)&&e.target.closest('button,a'))expand(null);
    const go=e.target.closest('[data-to]')?.dataset.to;
    if(!go||go==='mix'||e.target.closest('a'))return;
    if(go==='top')window.jumpToAtlasSection(document.body,'history',0);
    else if(go==='gr'){showGR();window.goMix?.('depth')}
  });
  window.addEventListener('atlas-show-circuit',scrollStudy);
  window.addEventListener('hashchange',()=>{setTimeout(()=>{render();scrollStudy()},40)});
  render();
  let requested=0,currentSection;
  function markNav(){
    requested=0;
    const edge=bar.getBoundingClientRect().bottom+18;
    let current='';
    for(const link of links){
      let target=document.getElementById(link.getAttribute('aria-controls'));
      if(target?.hidden&&link.dataset.atlasJump==='selected')target=$('#unknown-model');
      if(target&&!target.hidden&&target.getBoundingClientRect().top<=edge)current=link.dataset.atlasJump;
    }
    if(current===currentSection)return;
    currentSection=current;
    for(const button of bar.querySelectorAll('[data-atlas-jump],[data-to=mix]')){
      if((button.dataset.atlasJump||'modules')===current)button.setAttribute('aria-current','location');
      else button.removeAttribute('aria-current');
    }
  }
  function refreshNav(){if(!requested)requested=requestAnimationFrame(markNav)}
  window.addEventListener('resize',refreshNav,{passive:true});
  refreshNav();
  if(parent!==window){
    // The surrounding article scrolls past a full-height sandboxed frame.
    window.addEventListener('message',event=>{
      if(event.source!==parent||event.data?.type!=='model-evolution-viewport')return;
      const offset=event.data.offset;
      if(!Number.isFinite(offset))return;
      const y=Math.max(0,Math.min(offset,innerHeight-bar.offsetHeight));
      bar.style.transform='translateY('+y+'px)';
      refreshNav();
    });
    return;
  }
  window.addEventListener('scroll',refreshNav,{passive:true});
  const entry=location.hash;
  let touched=false;
  // The atlas source uses its own model navigation. Return to visible module only on a deliberate jump.
  for(const name of ['wheel','keydown','pointerdown','touchstart'])window.addEventListener(name,()=>touched=true,{once:true,passive:true});
  function open(){
    if(touched||entry!==location.hash)return;
    if(!entry && new URLSearchParams(location.search).has('gr')){showGR();window.goMix?.('depth');return;}
    if(entry.includes('/qwen-gr/'))return jump($('#qwen-gr-example'),'center');
    if(entry.startsWith('#/models/'))jump(target());
  }
  window.addEventListener('load',()=>{requestAnimationFrame(()=>requestAnimationFrame(open));setTimeout(open,380)});
})();
