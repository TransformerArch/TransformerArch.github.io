// Appendix B circuits. Keep the original SVG geometry, dependencies and renderer.
(()=>{
'use strict';
const $=(q,s=document)=>s.querySelector(q), all=(q,s=document)=>Array.from(s.querySelectorAll(q));
const T=String.raw, safe=s=>String(s).replace(/&/g,'&amp;').replaceAll('"','&quot;').replaceAll('<','&lt;').replaceAll('>','&gt;');
const html=document.documentElement,enabled=()=>html.classList.contains('folio'),mobile=matchMedia('(max-width: 1110px)'),motion=matchMedia('(prefers-reduced-motion: reduce)');
const button=(k,name,t)=>`<button type="button" data-mx="${k}" title="${t||name}" aria-label="${t||name}">${name}</button>`;
const tex=s=>`<span class="atlas-math" data-latex="${safe(s)}">${safe(s)}</span>`;
const cap=n=>String(n).padStart(2,'0');
const rect=e=>e.getBoundingClientRect();
const pos=(e,pad=12)=>window.jumpToAtlasSection(e,'modules',pad);
function build(tag,cls,inner=''){
  const o=document.createElement(tag);o.className=cls;o.innerHTML=inner;o.setAttribute('data-math-skip','');return o;
}
const navNames=['Token mixing','Channel mixing','Residual stream','Execution'];
const pairNames=['Token & channel mixing','Residual stream & execution'];
const normalize=t=>t.replace(/\s+/g,' ').trim();
const point=(p,l)=>p.getPointAtLength(l);
const distance=(v,q)=>Math.hypot(v.x-q.x,v.y-q.y);
const clamp=x=>Math.max(0,Math.min(1,x));
function capRect(r,p){
  let x=p.x,y=p.y,dx=Math.max(0,r.x-x,x-r.x-r.width),dy=Math.max(0,r.y-y,y-r.y-r.height);
  return dx||dy?Math.hypot(dx,dy):Math.min(x-r.x,r.x+r.width-x,y-r.y,r.y+r.height-y);
}
// A rounded, moving front follows the actual polyline, including right-angle elbows.
function highlight(p,color,kind=''){
  const l=p.getTotalLength();
  if(!l||!Number.isFinite(l))return null;
  const line=document.createElementNS('http://www.w3.org/2000/svg','path');
  line.setAttribute('class','mx-trace '+kind);
  line.setAttribute('d',p.getAttribute('d'));
  line.style.setProperty('--tint',color);
  line.style.visibility='hidden';
  p.after(line);
  let before=-1;
  return function(t){
    t=clamp(t);
    if(t===before)return;
    before=t;
    line.style.visibility=t?'visible':'hidden';
    if(t>0){
      line.style.strokeDasharray=(l*t)+' '+(l+8);
      line.style.opacity=t===1?'.72':'1';
    }
  }
}
// Use one clock for all incoming paths in a row. Simultaneous projections light together.
function blockPlan(svg,s){
  const nodes=[];
  for(const el of all('[data-map-node]',svg)){
    const k=el.dataset.mapNode, box=$(':scope > rect,:scope > polygon,:scope > path',el);
    if(!box)continue;
    const [title,...sub]=all(':scope > text,:scope > .atlas-svg-math',el).map(t=>normalize(t.getAttribute('aria-label')||t.textContent));
    const data=window.opMath?.(k,s,title||'',sub.join(' '));
    if(!data||!data[1])continue;
    const b=box.getBBox();
    nodes.push({el,k,data,b,y:b.y+b.height/2});
  }
  nodes.sort((a,b)=>a.y-b.y||a.b.x-b.b.x);
  const groups=[];
  for(const n of nodes){
    const last=groups[groups.length-1];
    if(!last || Math.abs(n.y-last.y)>6)groups.push({y:n.y,nodes:[],traces:[]});
    const g=groups[groups.length-1];
    g.nodes.push(n);n.index=groups.length-1;
    n.el.setAttribute('data-mx-index',n.index);
    n.el.setAttribute('role','button');n.el.setAttribute('tabindex','0');n.el.setAttribute('aria-label','Inspect '+n.data[0]);
  }
  if(!groups.length)return groups;
  const mask=$('[data-mask-pattern]',svg);
  const rule=nodes.find(n=>['masked-scores','attention-mask','dca-causal-mask'].includes(n.k));
  if(mask&&rule){
    mask.dataset.mxIndex=rule.index;
    mask.setAttribute('tabindex','0');mask.setAttribute('role','button');
  }
  svg.setAttribute('role','group');
  const edges=all('path.rsm-wire,path.rsm-token-feedback,path.rsm-message-return,path.rsm-loop-return',svg).filter(p=>p.getTotalLength()>.01).map(p=>{
    const len=p.getTotalLength(),from=point(p,0),to=point(p,len);
    const dest=nodes.filter(n=>capRect(n.b,to)<5.5).sort((a,b)=>capRect(a.b,to)-capRect(b.b,to))[0];
    const loopSource=p.classList.contains('rsm-loop-return')&&nodes.find(n=>['execution-damp','execution-second','execution-group-b'].includes(n.k));
    return {p,len,from,to,stage:loopSource?loopSource.index:dest?.index,own:!!dest};
  });
  for(let pass=0;pass<5;pass++){
    for(const edge of edges){
      if(edge.stage!==undefined)continue;
      const next=edges.filter(e=>e.stage!==undefined&&distance(e.from,edge.to)<1.5).sort((a,b)=>a.stage-b.stage)[0];
      if(next)edge.stage=next.stage;
    }
  }
  for(const e of edges){
    const g=groups[e.stage]||groups.find(g=>g.y+8>=e.to.y)||groups.at(-1);
    const ink=highlight(e.p,e.p.classList.contains('rsm-message-return')?'#249666':'var(--mx-flow)');
    if(ink)g.traces.push(ink);
  }
  // The carry is continuous. Reveal only as far as the branch that has been read.
  const carries=all('.rsm-water,.rsm-magnitude-tail',svg).filter(p=>p.localName==='path').map(p=>{
    const len=p.getTotalLength(),from=point(p,0),to=point(p,len);
    if(to.y<=from.y)return null;
    return {from:from.y,span:to.y-from.y,ink:highlight(p,'var(--mx-skip)','mx-trunk')};
  }).filter(Boolean);
  const contacts=edges.filter(e=>e.from.x>=221&&e.from.x<=300&&e.to.x>340);
  let carry=0;
  for(const g of groups){
    const tap=contacts.find(e=>groups[e.stage]===g);
    const n=g.nodes.find(n=>n.b.x<305&&n.b.x+n.b.width>=270);
    g.carryStart=carry;
    if(n)carry=Math.max(carry,n.y);
    if(tap)carry=Math.max(carry,tap.from.y);
    g.carryEnd=carry;
  }
  groups.draw=(i,t)=>{
    for(let k=0;k<groups.length;k++)for(const trace of groups[k].traces)trace(k<i?1:k===i?clamp(t*1.32):0);
    const g=groups[i],y=g.carryStart+(g.carryEnd-g.carryStart)*clamp(t*1.45);
    for(const c of carries)c.ink?.((y-c.from)/c.span);
  };
  return groups;
}
function depthMath(s,i){
  const r=s.residual,a=i%2?'M':'A',l=1+(i>>1)%2,n=i+2,p=1+Math.floor(i/4),name=a+'_{'+l+'}',f=name;
  const post=s.norm==='deepnorm'||s.norm==='postnorm',damp=s.execution==='glm-loop';
  const state=j=>damp?(j%4?`x_{${p},${j%4}}`:`x_{${j/4}}`):`x_{${j}}`;
  const x=state(i),y=state(i+1),N=z=>T`\operatorname{Norm}(${z})`;
  const branch=z=>{
    let h=T`${f}\big(${post?z:N(z)}\big)`;
    if(['after','both'].includes(s.auxLocal))h=T`\mathrm{SC}(${h})`;
    return s.norm==='sandwich'?T`\operatorname{Norm}_{o}\!\big(${h}\big)`:h;
  };
  const update=branch(x);
  let expr=T`${x}+${update}`;
  let hint=a==='A'?'Read across tokens and write the result to the stream.':'Transform channels at each position, then write back.';
  const b=Math.floor(i/2)+1;
  if(r==='gr')return [T`R'_{j}=R_{j}+s_{j}${f}\big(\tfrac14\sum_{k=1}^4 G_k\odot\widehat R_k\big)`,'Read by channel. Write one scaled update per stream.'];
  if(r==='hc')return [T`X'=A_r^\top X+\beta\,${branch(T`A_m^\top X`)}`,'Mix carried streams and add the branch output.'];
  if(r==='ihc'||r==='mhc')return [T`X'=${r==='ihc'?'X':'H_{\\rm res}X'}+H_{\rm post}${branch(T`H_{\rm pre}X`)}`,r==='ihc'?'Each stream keeps its own skip.':'The carry mixes streams before the write.'];
  if(r==='ngpt')return [T`x'=\operatorname{unit}\big(x+\alpha_{${a}}\odot(\widehat h_{${a}}-x)\big)`,'Take a learned step and project back to the unit sphere.'];
  if(r==='dca')return a==='A'?[T`z_u=\sum_{j} w_{uj}\,G_{${l},j},\quad u\in\{Q,K,V\}`,'Read the retained history for the attention branch.']:[T`G_{${l+1}}=[G_{${l}},y_{${l}}]`,'Keep the previous history and append the new layer output.'];
  if(['split','attnres'].includes(r)){
    const cross=s.execution==='cross-loop';
    const msg=cross&&p===2,normalized=r==='split'||cross;
    const lanes=a==='A'&&s.token==='attention'&&s.heads!=='mla',split=lanes&&r==='split';
    const sub=lanes?'_u':'',h=split?'h_u':normalized?'h':'r';
    const seed=s.feedback==='fbt'?'u_t':s.embeddingNorm==='rms'?T`\widehat e`:'e';
    const read=msg?T`h'${sub}=(1-f${sub})\odot ${h}+g${sub}\odot m${sub}`:
      !cross&&!i?T`${h}=${seed}`:
      T`${h}=\sum_j\alpha_{${split?'u,':''}j} ${normalized?'z':'v'}_j`;
    const write=a==='M'?T`B_{${b}}=P+y_M`:T`P'=y_A`;
    const hint=msg&&lanes?(split?'Each Q, K and V gate blends its own read and message.':'Three gates blend one shared read with separate Q, K and V messages.'):
      msg?'Blend the current read with the message from pass 1.':
      a==='A'?'Store the attention output as the partial sum.':'Add the MLP output to complete this block.';
    return [read+T`\quad\to\quad `+write,hint];
  }
  if(r==='dsres')expr=T`\frac{\sqrt{${n-1}}}{\sqrt{${n}}}\,${x}+\frac{1}{\sqrt{${n}}}\,${update}`;
  if(r==='depthscale')expr=T`${x}+\frac{1}{${s.execution==='untied'?2:4}}\,${update}`;
  if(r==='gated')expr=T`\alpha_{${a}}\odot ${x}+\beta_{${a}}\odot ${update}`;
  if(r==='edm2'){
    const c=ResidualDepthFlow.magnitudePreservingCoefficients(s.edm2Balance);
    expr=T`${c.carry.toFixed(3)}\,${x}+${c.write.toFixed(3)}\,${update}`;
  }
  if(s.norm==='deepnorm')expr=T`\alpha ${x}+${update}`;
  if(post)expr=N(expr);
  if(s.embeddingSkip==='talkie'&&a==='M')expr+=T`+s_{${l}} e_0`;
  if(damp&&i%4===3)return [T`h_{${p}}=${expr},\quad x_{${p}}=x_{${p-1}}+\beta_{${p}}(h_{${p}}-x_{${p-1}})`,'Damp only after all four updates in this pass.'];
  return [y+'='+expr,hint];
}

function mount(){
 const root=$('#modules-section'),canvas=$('[data-map-diagram]',root),depth=$('[data-fundamental-depth]',root);
 if(!depth||!canvas||!window.opMath)return;
 const controls=$('.rsm-controls',root), cats=all('.rsm-category',controls);
 const center=$('.rsm-center',root),stage=$('.rsm-stage',center),vp=canvas.parentElement;
 const tabs=build('div','mx-tabs mx-extra');
 $('.rsm-categories',root).before(tabs);
 const here=$('.rsm-stage-heading',stage);
 const top=build('div','mx-extra mx-top',`<div class="mx-switch">${button('depth','Depth propagation')}${button('block','Block circuit')}</div><div class="mx-side">${button('options','Configure')}${button('math','Equations')}</div>`);
 here.after(top);
 const player=label=>build('div','mx-extra mx-player',`<span class="mx-caption">${label}</span><span class="mx-count"></span><div class="mx-buttons">${button('prev','Back','Previous step')}${button('play','Play')}${button('next','Step','Next step')}${button('restart','Restart')}</div><select aria-label="Playback speed"><option value=".5">0.5×</option><option value="1" selected>1×</option><option value="1.5">1.5×</option><option value="2">2×</option></select><input type="range" aria-label="Seek in ${label}" min="0" max="1000" value="0"></div>`);
 const dbar=player('Depth'),bbar=player('Block');
 depth.before(dbar);
 const block=build('section','mx-circuit'),tools=vp.previousElementSibling?.matches('.diagram-viewport-tools')?vp.previousElementSibling:null;
 (tools||vp).before(block);
 block.append(bbar);
 const body=build('div','mx-board'),drawing=build('div','mx-canvas'),rail=build('div','mx-extra mx-rail');
 if(tools)drawing.append(tools);
 drawing.append(vp);
 const railhead=build('div','mx-kicker','<b>Operations</b><span>Choose any step</span>');
 const equations=build('div','mx-equations');
 rail.append(railhead,equations);body.append(drawing,rail);block.append(body);
 const ctl={depth:dbar,block:bbar},url=new URLSearchParams(location.search);
 let math=true,part='depth',sched,config,groups=[],depthWires=[],dep=2,dcount=4,bi=0,bb=0,dp=1,
     running=false,speed=1,last=0,frame=0,hovering=false,repeat=false,freeze=false,manual=false;
 let columns;
 function category(id){
   const first=Math.floor(cats.findIndex(cat=>cat.dataset.category===id)/columns)*columns;
   cats.forEach((cat,i)=>cat.classList.toggle('mx-chosen',i>=first&&i<first+columns));
   all('[data-cat]',tabs).forEach((b,i)=>b.setAttribute('aria-pressed',String(i*columns===first)));
   root.dataset.mxTab=id;
   if(enabled())controls.scrollTop=0;
 }
 function sizeControls(width){
   const next=width>=380?2:1;
   if(columns===next)return;
   columns=next;
   controls.classList.toggle('mx-paired',columns===2);
   tabs.innerHTML=(columns===2?pairNames:navNames).map((name,i)=>
     `<button type="button" data-cat="${cats[i*columns].dataset.category}">${columns===1?'<span>0'+(i+1)+'</span>':''}${name}</button>`
   ).join('');
   category(root.dataset.mxTab||'token');
 }
 // Only the tabs change on resize. Keep the original controls and their current values.
 sizeControls(controls.clientWidth);
 new ResizeObserver(([entry])=>sizeControls(entry.contentRect.width)).observe(controls);
 function updateNav(){
   all('[data-mx]',top).forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.mx==='math'?math:b.dataset.mx===part)));
   center.classList.toggle('mx-no-math',!math);
   rail.setAttribute('aria-hidden',String(!math));
 }
 const number=(bar,i,n)=>{const out=$('.mx-count',bar),t=cap(i+1)+' / '+cap(n);if(out.textContent!==t)out.textContent=t;};
 function toggle(run){
   running=run&&enabled();
   for(const k in ctl){
     const b=$('[data-mx=play]',ctl[k]),title=running&&part===k?'Pause':'Play';
     b.textContent=title;b.setAttribute('aria-label',title+' '+k);b.setAttribute('aria-pressed',String(title==='Pause'));
   }
   cancelAnimationFrame(frame);last=0;
   if(running)frame=requestAnimationFrame(tick);
 }
 function page(name,move=false){
   if(part!==name){toggle(false);part=name;}
   updateNav();
   if(move){
     if(mobile.matches&&controls.open)controls.open=false;
     requestAnimationFrame(()=>{pos(ctl[name],top.offsetHeight+8);if(part==='block')centerEquation(true);});
   }
 }
 function activeNode(i,member){
   const n=groups[i].nodes;
   let chosen=member||n[0];
   const single=!!member&&n.length>1;
   groups.forEach((g,j)=>{
     g.nodes.forEach(n=>{
       const lit=i===j&&(!single||n===chosen);
       n.el.classList.toggle('mx-hot',lit);
       n.el.classList.toggle('mx-done',j<i);
       n.el.setAttribute('aria-pressed',String(lit));
     });
     g.btn.setAttribute('aria-pressed',String(i===j));
   });
   number(bbar,i,groups.length);
   if(enabled()&&part==='block'&&vp.clientHeight){
     const r=rect(chosen.el),v=rect(vp);
     if(r.top<v.top+5||r.bottom>v.bottom-6||i===0){
       vp.scrollTo({top:i===0?0:Math.max(0,vp.scrollTop+r.top-v.top-v.height*.4),behavior:motion.matches||!running?'instant':'smooth'});
     }
   }
   centerEquation();
 }
 function centerEquation(instant=false){
   const e=groups[bi]?.btn;
   if(!e||!equations.clientHeight||hovering&&!instant)return;
   const before=rect(e),outside=rect(equations);
   const t=equations.scrollTop+(before.top-outside.top)-(outside.height-before.height)*.45;
   if(before.top<outside.top||before.bottom>outside.bottom||instant&&(before.top<outside.top+12||before.bottom>outside.bottom-12))
      equations.scrollTo({top:Math.max(0,t),behavior:!instant&&!motion.matches&&running?'smooth':'instant'});
 }
 function buildEquations(){
   equations.replaceChildren();
   const fr=document.createDocumentFragment();
   groups.forEach((group,index)=>{
     const parts=group.nodes.map(n=>n.data);
     const k=group.nodes.map(n=>n.k).join(',');
     let caption=parts.map(n=>n[0]).join(' · '), items=[...new Set(parts.map(n=>n[1]))];
     if(k==='q-projection,k-projection,v-projection')caption='Project Q, K and V';
     if(k==='q-reshape,k-reshape,v-reshape')caption='Split heads';
     if(k==='q-reshape,k-reshape,v-reshape'&&config.heads==='mha')items=[items[0].replace(/^Q/,'Q,K,V')];
     if(k==='q-projection,k-projection,v-projection'&&items.join('').length<52)items=[items.join(T`,\ `)];
     if(k.includes('mixer1-gate')&&k.includes('mixer1-up'))caption='Expand both branches';
     const btn=build('button','mx-eq',`<span class="mx-num">${cap(index+1)}</span><span class="mx-text"><span class="mx-op">${safe(caption)}</span>${items.map(tex).join('')}</span>`);
     btn.type='button';btn.dataset.go=index;
     const note=parts.map(n=>n[2]).filter(Boolean).join(' ');
     if(note)btn.title=note;
     group.btn=btn;
     fr.appendChild(btn);
   });
   equations.appendChild(fr);
 }
 let previewFrame=0;
 function sketch(){
   const section=part,now=performance.now();
   cancelAnimationFrame(previewFrame);
   function animate(t){
     if(running||section!==part||!enabled())return;
     const frac=clamp((t-now)/730);
     if(part==='block'){bb=frac;drawBlock()}else{dp=frac;depthPaint()}
     if(frac<1)previewFrame=requestAnimationFrame(animate);
   }
   previewFrame=requestAnimationFrame(animate);
 }
 function drawBlock(){
   if(!groups.length)return;
   groups.draw(bi,motion.matches?1:bb);
   $('input',bbar).value=Math.round(1000*(bi+bb)/groups.length);
 }
 function chooseBlock(i,t=1,member){
   if(!groups.length)return;
   bi=(groups.length+i)%groups.length;bb=t;
   activeNode(bi,member);drawBlock();
 }
 function bindBlock(){
   const svg=$('svg.rsm-diagram',canvas);
   if(!svg)return;
   const key=groups[bi]?.nodes[0]?.k;
   groups=blockPlan(svg,config);
   buildEquations();
   const move=groups.findIndex(g=>g.nodes.some(n=>n.k===key));
   chooseBlock(Math.max(0,move),move<0?0:1);
   requestAnimationFrame(()=>centerEquation(true));
 }
 function depthPaint(){
   for(const tr of depthWires)tr.render(motion.matches?1:(dp-tr.begin)/(tr.end-tr.begin));
   $('input',dbar).value=Math.round(1000*(dep+dp)/dcount);
 }
 function bindDepth(){
   const selected=$('.df-step.is-selected',depth)||$('[data-depth-demo-step][aria-pressed=true]',depth);
   sched=selected?.closest('svg');
   if(!sched)return;
   dep=Number(selected.dataset.depthDemoStep);
   dcount=all('[data-depth-demo-step]',sched).length;
   number(dbar,dep,dcount);
   const [expr,hint]=depthMath(config,dep);
   const label=(dcount===8?'Pass '+(1+(dep>>2))+' · ':'')+'Layer '+(1+(dep>>1)%2)+' · '+(dep%2?'M':'A');
   const formula=build('div','mx-extra mx-depth-math',`<div class="mx-step-choices">${Array.from({length:dcount},(_,i)=>`<button type="button" data-mx-depth="${i}" aria-pressed="${i===dep}" aria-label="Inspect sublayer ${i+1}">${i%2?'M':'A'}${(i>>1)%2+1}</button>`).join('')}</div><button type="button" data-mx-depth="${dep}" class="mx-formula" title="Replay this write"><span>${label}</span>${tex(expr)}</button><small>${safe(hint)}</small>`);
   sched.closest('.depth-flow-scroll').after(formula);
   depthWires=[];
   const ink=(p,b,e,c='var(--mx-flow)')=>{const render=highlight(p,c);if(render)depthWires.push({render,begin:b,end:e})};
   const from=selected.querySelector('rect'),x=+from.getAttribute('x'),y=+from.getAttribute('y')+Number(from.getAttribute('height'))/2;
   for(const p of all('path.df-wire',sched)){
     const len=p.getTotalLength(),start=point(p,0),end=point(p,len);
     const transfer=p.closest('[data-message-to],[data-value-to],[data-value-source="first-v"]');
     if(transfer){
       const step=Number(transfer.dataset.messageTo??transfer.dataset.valueTo??0);
       if(step===dep)ink(p,0,.4,transfer.hasAttribute('data-message-to')?'#249666':'var(--mx-flow)');
       continue;
     }
     if(p.closest('.df-step')){
       if(p.closest('.df-step')!==selected)continue;
       if(p.matches('.df-carry-wire'))ink(p,.15,.7,'var(--mx-skip)');
       else if(end.x<=x+2)ink(p,.06,.35);
       else ink(p,.38,.73);
     }else if(Math.abs(end.x-x)<3&&Math.abs(end.y-y)<4)ink(p,0,.36);
     else if(Math.abs(start.x-(x+54))<3&&Math.abs(start.y-y)<4)ink(p,.43,.84);
     else if(end.x>=x-16&&end.x<=x+1&&Math.abs(end.y-y-50)<5)ink(p,0,.18);
     else if(Math.abs(start.x-(x+74))<=2&&Math.abs(start.y-y-50)<5)ink(p,.74,.95);
   }
   for(const p of all('.depth-rule-detail svg.depth-flow-svg path.df-wire, .depth-merge-flow svg.depth-flow-svg path.df-wire',depth)){
     const end=point(p,p.getTotalLength()),start=point(p,0);
     const a=p.matches('.df-carry-wire'),base=a?.1:clamp((start.x-60)/760)*.72;
     ink(p,base,Math.min(.95,base+.29),a?'var(--mx-skip)':'var(--mx-flow)');
   }
   depthPaint();
 }
 function chooseDepth(i,t=1){
   dp=t;
   i=(i+dcount)%dcount;
   if(dep===i){depthPaint();return}
   const node=$('[data-depth-demo-step="'+i+'"]',sched);
   if(node){
     freeze=true;
     node.dispatchEvent(new MouseEvent('click',{bubbles:true}));
     freeze=false;
   }
 }
 function advance(n,t){
   if(part==='block')chooseBlock(n,t);
   else chooseDepth(n,t);
 }
 function tick(time){
   if(!running)return;
   const delta=Math.min(66,time-(last||time));last=time;
   const box=rect(part==='block'?block:depth);
   if(!enabled()){toggle(false);return}
   if(!document.hidden&&box.top<innerHeight&&box.bottom>60){
     const isBlock=part==='block';
     let t=(isBlock?bb:dp)+delta*speed/(isBlock?1500:2700);
     if(t>=1){
       const next=(isBlock?bi:dep)+1,total=isBlock?groups.length:dcount;
       if(next===total&&!repeat){advance(total-1,1);toggle(false);return;}
       advance(next,0);
     }else if(isBlock){bb=t;drawBlock()}else{dp=t;depthPaint()}
   }else last=0;
   frame=requestAnimationFrame(tick);
 }
 function configState(){return root.mxLive||window.ResidualStreamMap.effectiveConfig(JSON.parse(root.dataset.config||'{}'))}
 const observer=new MutationObserver(list=>{
   const replaced=list.some(v=>v.target===canvas),steps=list.some(v=>v.target===depth);
   config=configState();
   if(replaced){cancelAnimationFrame(previewFrame);toggle(false);bindBlock()}
   if(steps){if(replaced)dp=1;bindDepth()}
 });
 config=configState();bindBlock();bindDepth();
 observer.observe(canvas,{childList:true});observer.observe(depth,{childList:true});
 function userSeek(n,t=1){
   manual=true;toggle(false);advance(n,t);
 }
 function handle(e){
   if(freeze||!enabled())return;cancelAnimationFrame(previewFrame);
   const target=e.target, blockStep=target.closest('[data-mx-index]'), g=target.closest('[data-mx-depth]'), row=target.closest('[data-go]');
   if(target.closest('[data-depth-demo-step]')){manual=true;toggle(false);page('depth');dp=1;return}
   if(blockStep||row){
     manual=true;toggle(false);page('block');
     const i=Number(blockStep?.dataset.mxIndex||row.dataset.go);
     chooseBlock(i,1,groups[i].nodes.find(n=>n.el===blockStep));if(!motion.matches)sketch();
     if(row){const r=rect(groups[i].nodes[0].el),v=rect(vp);
       if(r.top<v.top||r.bottom>v.bottom)vp.scrollTop+=r.top-(v.top+v.height*.48);
       if(r.left<v.left||r.right>v.right)vp.scrollLeft+=r.left+r.width/2-v.left-v.width*.5;
     }
     return;
   }
   if(g){page('depth');userSeek(Number(g.dataset.mxDepth));if(g.classList.contains('mx-formula')&&!motion.matches){dp=0;sketch()}return}
   const key=target.closest('[data-mx]')?.dataset.mx;
   if(!key)return;
   if(key==='options'){controls.open=true;pos(controls);return;}
   if(key==='math'){math=!math;updateNav();if(math)requestAnimationFrame(()=>centerEquation(true));return}
   if(key==='depth'||key==='block'){manual=true;page(key,true);if(!motion.matches){repeat=true;advance(0,0);toggle(true)}return}
   page(target.closest('.mx-circuit')?'block':'depth');
   const k=part==='block'?bi:dep;
   manual=true;
   if(key==='play'){
     if(running){toggle(false);return;}
     if((part==='block'?bb:dp)>=1)advance(k,0);
     repeat=true;toggle(true);
   }else if(key==='restart'){advance(0,0);repeat=false;toggle(true)}
   else userSeek(k+(key==='prev'?-1:1));
 }
 center.addEventListener('click',handle);
 canvas.addEventListener('keydown',e=>{if(e.target.closest('[data-mx-index]')&&[' ','Enter'].includes(e.key)){e.preventDefault();handle(e)}});
 for(const k of ['block','depth']){
   $('input',ctl[k]).addEventListener('input',e=>{
     page(k);const count=k==='block'?groups.length:dcount;
     const v=e.target.value/1000*count,i=Math.min(count-1,Math.floor(v));userSeek(i,v-i);
   });
   $('select',ctl[k]).addEventListener('change',e=>{speed=+e.target.value;for(const bar of [bbar,dbar])$('select',bar).value=speed;});
 }
 tabs.addEventListener('click',e=>{const b=e.target.closest('[data-cat]');if(b)category(b.dataset.cat)});
 equations.addEventListener('mouseenter',()=>hovering=true);
 equations.addEventListener('mouseleave',()=>hovering=false);
 function go(name){
   if(name==='primer'){pos($('.rsm-primer-overview'));return}
   if(name==='vectors'){pos($('.rsm-prenorm-pressure'));return}
   const target=name==='depth'?'depth':'block';
   category(target==='block'?'token':'dynamics');
   if(!mobile.matches)controls.open=true;
   page(target,true);
 }
 window.goMix=go;updateNav();
 $('#proof [data-to=mix]')?.addEventListener('click',()=>go('block'));
 const query=url.get('mix');
 let touched=false;
 for(const name of ['pointerdown','wheel','touchstart','keydown'])window.addEventListener(name,()=>touched=true,{once:true,passive:true});
 window.addEventListener('load',()=>{
   if(query)for(const delay of [50,480])setTimeout(()=>{if(!touched)go(query)},delay);
 });
 const view=new IntersectionObserver(list=>{
   for(const e of list)if(e.isIntersecting&&enabled()&&!motion.matches&&!manual&&(window.parent!==window||window.scrollY>0)&&(!query||query===(e.target===bbar?'block':'depth')||touched)){
     if(running&&rect(part==='block'?block:depth).bottom>125)continue;
     const name=e.target===bbar?'block':'depth';
     page(name);advance(0,0);repeat=true;toggle(true);
   }
 },{threshold:.8});
 view.observe(bbar);view.observe(dbar);
}
if(document.readyState==='loading')document.addEventListener('DOMContentLoaded',mount);else mount();
})();
