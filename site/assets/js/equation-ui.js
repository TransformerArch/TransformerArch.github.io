// Follow the same graph, variant and clock as the forward player.
(()=>{
 'use strict';
 const $=id=>document.getElementById(id),board=$('workbench'),pane=$('model-explorer'),canvas=$('diagram-plane'),root=document.documentElement;
 const small=matchMedia('(max-width: 840px)'),tools=document.createElement('div'),rail=document.createElement('section');
 rail.id='op-rail';rail.hidden=true;rail.setAttribute('data-math-skip','');rail.setAttribute('aria-label','Equations for this module');
 tools.id='op-tools';tools.hidden=true;tools.setAttribute('data-math-skip','');
 tools.innerHTML='<div class="op-caption"><span class="op-count"></span><strong></strong></div><button type="button" id="op-fit" aria-controls="diagram-plane" aria-pressed="false">Fit height</button><button type="button" id="op-expand" aria-controls="op-steps" aria-expanded="false">All equations</button>';
 rail.innerHTML='<div id="op-steps" tabindex="0"></div><div class="op-ref"></div>';
 const button=tools.querySelector('#op-expand'),fit=tools.querySelector('#op-fit'),list=rail.firstElementChild,ref=rail.lastElementChild,caption=tools.querySelector('strong'),count=tools.querySelector('.op-count');
 board.insertBefore(tools,$('scene'));board.append(rail);
 const escape=s=>String(s).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;');
 const pad=n=>String(n).padStart(2,'0');
 let latest=null,renderGraph,priorCtx,rows=[],last='',userChoice,interactive=true,scrollTimer=0;
 function reset(){
  tools.hidden=rail.hidden=true;renderGraph=priorCtx=null;
  pane.classList.remove('math-active','math-open');delete pane.dataset.equationModel;
  list.replaceChildren();rows=[];last='';
 }
 function layout(){
  if(!latest||latest.ctx!==window.mathContext||!rows.length)return;
  const all=userChoice??!small.matches;
  pane.classList.toggle('math-open',all);button.setAttribute('aria-expanded',String(all));
  button.textContent=all?'Current step':'All equations';
  follow(true);
 }
 function follow(force=false){
  const b=list.querySelector('.eq-on');
  if(!b)return;
  if(force||performance.now()>scrollTimer){
   const top=b.offsetTop,low=top+b.offsetHeight;
   if(top<list.scrollTop||low>list.scrollTop+list.clientHeight)list.scrollTop=Math.max(0,top-list.clientHeight*.27);
  }
 }
 function mark(){
  if(!latest||!rows.length)return;
  const {f,event,plan}=latest;
  const index=Math.min(f.index,plan.steps.length-1);
  const signature=index+'|'+(event?.group??'')+'|'+f.complete;
  if(last===signature)return;last=signature;
  const ids=new Set((event?.items||f.items||[]).map(n=>n.node??'*'+n.junction));
  let matches=rows.filter(r=>r.keys.some(k=>ids.has(k)));
  let exact=!!matches.length;
  if(!exact){
   let j=rows.reduce((v,r)=>r.step<=index?Math.max(v,r.step):v,-1);
   matches=rows.filter(r=>r.step===Math.max(j,rows[0].step));
  }
  if(!matches.length)matches=[rows[0]];
  for(const [i,node] of Array.from(list.children).entries()){
   const on=matches.includes(rows[i]);
   node.classList.toggle('eq-on',on);node.classList.toggle('eq-prior',!exact&&interactive);
   if(on)node.setAttribute('aria-current','step');else node.removeAttribute('aria-current');
  }
  const n=rows.indexOf(matches[0]);const end=rows.indexOf(matches[matches.length-1]);count.textContent=pad(n+1)+(end>n?'–'+pad(end+1):'')+' / '+pad(rows.length);
  caption.textContent=!interactive?'Reference equations':f.complete?'Forward pass complete':!exact?'Related equation':matches.length>1?'Current equations':'Forward pass';
  follow();
 }
 function paint(){
  if(!latest||window.mathContext!==latest.ctx)return;
  const {ctx,g,plan,event}=latest,{m,view}=ctx;
  if(!root.classList.contains('folio')||!$('architecture-diff').hidden||m.id==='llama3'&&['attention','mlp'].includes(view)){
   if(renderGraph)reset();return;
  }
  if(g!==renderGraph||ctx!==priorCtx){
   const variant=event?.key?.split('|')[0]||ctx.layer;
   const layer=window.ModelEvolutionForward.profileAtLayer(ctx.profile,event?.layer??ctx.i??0);
   const p=window.ModelEvolutionCore.resolvedProfile(layer,variant);
   interactive=!!plan.steps.length;
   const items=window.modelEquations({g,plan,p,m,view});
   if(!items.length){if(renderGraph)reset();return}
   if(priorCtx?.view!==view||priorCtx?.m!==m)userChoice=undefined;
   rows=items;priorCtx=ctx;renderGraph=g;last='';scrollTimer=0;
   pane.dataset.equationModel=m.id;
   pane.classList.add('math-active');
   tools.hidden=rail.hidden=false;
   list.innerHTML=rows.map(({label,tex,step},i)=>{
    const tone=/norm|scale|gate|clip|decay|forget|bound/i.test(label)?'gain':/score|select|weight|read|similar|mask|mix|choose|softmax/i.test(label)?'read':'write';
    return '<button class="eq-line" data-color="'+tone+'" data-i="'+i+'" type="button" '+(step<0?'disabled':'title="Pause at this operation"')+'><span class="eq-n">'+pad(i+1)+'</span><span class="eq-inner"><span class="eq-name">'+escape(label)+'</span><span class="atlas-math" data-latex="'+escape(tex)+'">'+escape(tex)+'</span></span></button>';
   }).join('');
   const advisory=m.id==='beam2'&&/attention/.test(view)?'Schematic · the window ratio and output gate are assumptions.':m.id==='qwen4max'?'Schematic · the exact training implementation is unpublished.':m.id==='mai2'?'† Diagram assumptions apply to the corresponding equations.':view==='smebu'&&m.id.startsWith('inkling')?'Reported for the Inkling family. Exact coefficients are undisclosed.':'Local notation · projections omit biases unless relevant. Vectors in dot products are columns.';
   const links=window.ModelEvolutionData.diagramReviews[m.profile]?.refs||[];
   const biasRefs=view==='relative-bias'?links.filter(r=>r.views?.includes('relative-bias')):[];
   const url=biasRefs.find(r=>r.basis==='code')?.url||m.modelCode?.url||links.find(r=>r.basis==='code')?.url;
   const topic=/mtp/.test(view)?/\bmtp\b|fig\.?\s*3\b.+\b10\b|draft/i:/cache/.test(view)?/cache|latent|absorption/i:/smebu/.test(view)?/smebu method/i:/ngram|engram/.test(view)?/n-gram|engram/i:/indexer|kpool/.test(view)?/indexer|sparse/i:/moe|expert/.test(view)?/expert|rout|moe\b/i:null;
   const relevant=topic&&links.find(r=>r.url&&topic.test(r.label)&&r.basis!=='code');
   const fig=biasRefs.find(r=>r.basis==='config')||relevant||links.find(r=>r.basis==='figure'&&r.url);
   const paper=links.find(r=>r.basis==='text'&&r.url);
   const link=(to,name)=>/^https:\/\//.test(to||'')?' <a href="'+escape(to)+'" target="_blank" rel="noreferrer">'+escape(name)+' ↗</a>':'';
   ref.innerHTML='<span>'+advisory+'</span><span>'+link(url,'Code')+link(fig?.url||paper?.url,fig?.basis==='figure'?'Figure':fig?.basis==='config'?'Config':'Source')+'</span>';
   list.scrollTop=0;mark();layout(); requestAnimationFrame(()=>follow(true));return;
  }
  mark();
 }
 window.onMathFrame=data=>{latest=data;paint()};
 window.addEventListener('study-route',()=>{if(!window.mathContext){latest=null;reset()}});
 function pause(row,idx){
  if(row?.step>=0)window.seekModelEquation(idx??row.step,row.keys);
 }
 list.addEventListener('click',e=>{const b=e.target.closest('button[data-i]');if(b)pause(rows[+b.dataset.i])});
 canvas.addEventListener('click',e=>{
  if(!rows.length||e.target.closest('[data-detail]'))return;
  const n=e.target.closest('[data-node],[data-junction]');if(!n)return;
  const key=n.dataset.node||'*'+n.dataset.junction;
  const row=rows.find(r=>r.keys.includes(key));
  const i=latest.plan.steps.findIndex(s=>s.items.some(o=>(o.node??'*'+o.junction)===key));
  if(i>=0)pause(row,i);
 });
 button.onclick=()=>{userChoice=!pane.classList.contains('math-open');layout()};
 fit.onclick=()=>fit.setAttribute('aria-pressed',String(fit.getAttribute('aria-pressed')!=='true'));
 for(const type of ['wheel','touchstart','pointerdown'])list.addEventListener(type,()=>{scrollTimer=performance.now()+3200},{passive:true});
 small.addEventListener('change',()=>{userChoice=undefined;layout()});
 const watch=new MutationObserver(paint);
 watch.observe(root,{attributes:true,attributeFilter:['class']});watch.observe($('architecture-diff'),{attributes:true,attributeFilter:['hidden']});
 new ResizeObserver(()=>follow()).observe(list);
})();
