/* The explorer's introductory, schematic prenorm example. Retain its two SVG layouts. */
(()=>{
  'use strict';
  const root=document.documentElement, atlas=document.querySelector('#modules-section');
  if(!atlas)return;
  const T=String.raw;
  const flow=[
    ['Embedding','Embed',T`x_0=E[\mathrm{token}]`],
    ['Attention','Attn',T`x_1=x_0+\operatorname{Attn}(\operatorname{Norm}(x_0))`],
    ['Final MLP','MLP',T`x_N=x_{N-1}+\operatorname{MLP}(\operatorname{Norm}(x_{N-1}))`],
    ['Unembedding','Readout',T`\mathrm{logits}=\operatorname{Norm}(x_N)\,W_U`]
  ];
  const all=(parent,sel)=>Array.from(parent.querySelectorAll(sel));
  const el=(tag,cls,parent)=>{
    const n=document.createElement(tag);n.className=cls;
    if(parent)parent.append(n);
    return n;
  };
  function math(parent,tex){
    const n=el('span','atlas-math',parent);
    n.dataset.latex=tex;n.textContent=tex;
  }
  function label(parent,value,cls){
    const n=el('span',cls,parent);n.textContent=value;
  }
  function setup(figure,kind,rows){
    const isFlow=kind==='flow';
    const heading=figure.querySelector(isFlow?'.rsm-primer-example-label':'h4');
    const rail=el('div','ps-rail ps-extra');
    rail.setAttribute('data-math-skip','');rail.setAttribute('role','group');
    rail.setAttribute('aria-label',isFlow?'Prenorm operations':'Compare perpendicular updates');
    heading.after(rail);
    if(isFlow){
      const toggle=el('button','ps-switch ps-extra',heading);
      toggle.type='button';toggle.setAttribute('aria-pressed','true');
      toggle.innerHTML='<i aria-hidden="true"></i>Equations';
      rail.id='ps-flow-formulas';toggle.setAttribute('aria-controls',rail.id);
      toggle.addEventListener('click',()=>{
        const visible=toggle.getAttribute('aria-pressed')==='true';
        toggle.setAttribute('aria-pressed',String(!visible));
        figure.classList.toggle('ps-no-math',visible);
      });
    }
    rows.forEach(([long,short,...formula],index)=>{
      const b=el('button','ps-cell',rail);
      b.type='button';b.dataset.psStage=index;
      b.setAttribute('aria-label',[long,...formula].join(' · '));
      const title=el('span','ps-caption',b);
      label(title,'0'+(index+1),'ps-index');label(title,long,'ps-full');label(title,short,'ps-short');
      if(formula.length){
        const slot=el('span','ps-formulas',b);formula.forEach(s=>math(slot,s));
      }
    });
    const cells=all(rail,'.ps-cell');
    function activate(index,run=true){
      figure.dataset.psSelected=index;
      cells.forEach((cell,i)=>cell.setAttribute('aria-pressed',String(i===index)));
      all(figure,'svg [data-ps-stage],svg[data-ps-stage]').forEach(n=>{
        const active=+n.dataset.psStage===index;
        n.classList.toggle('ps-lit',active);
        if(!isFlow)n.setAttribute('aria-pressed',String(active));
      });
      if(isFlow)fillWires(figure,index,run);
    }
    figure.addEventListener('click',e=>{
      if(!root.classList.contains('folio'))return;
      const target=e.target.closest('[data-ps-stage]');
      if(target)activate(+target.dataset.psStage);
    });
    rail.addEventListener('keydown',e=>{
      if(!['ArrowRight','ArrowLeft','Home','End'].includes(e.key))return;
      const current=cells.indexOf(e.target);if(current<0)return;
      const count=cells.length;
      const index=e.key==='Home'?0:e.key==='End'?count-1:(current+(e.key==='ArrowLeft'?-1:1)+count)%count;
      e.preventDefault();cells[index].focus({preventScroll:true});activate(index);
    });
    activate(1,false);
  }
  const motion=matchMedia('(prefers-reduced-motion: reduce)');
  function fillWires(figure,index,run){
    const animate=run&&!motion.matches;
    const paths=all(figure,'.ps-wire');
    paths.forEach(p=>{
      p.classList.remove('ps-run');
      p.classList.toggle('ps-filled',+p.dataset.psWire<=index);
    });
    if(!animate)return;
    void figure.offsetHeight;
    paths.filter(p=>+p.dataset.psWire<=index).forEach(p=>p.classList.add('ps-run'));
  }
  function annotate(svg){
    const tag=(node,k)=>{if(node)node.dataset.psStage=k};
    for(const n of all(svg,'[data-primer-block],[data-primer-sum],[data-primer-callout],[data-primer-link]')){
      const {primerBlock:block,primerSum:sum,primerCallout:call,primerLink:link}=n.dataset;
      const k=block==='embedding'?0:/^attention/.test(block||sum||call||'')?1:/^mlp/.test(block||sum||call||'')?2:
        link==='embedding-to-attention-skip'||/^attention-(read|norm|write)/.test(link)?1:
        link==='attention-to-mlp-skip'||/^mlp-/.test(link)?2:3;
      tag(n,k);
      if(block||sum)tag(n.nextElementSibling,k);
    }
    all(svg,'text.state').forEach((n,i)=>tag(n,[0,1,2,2][i]));
    const mobile=svg.classList.contains('mobile');
    // Prevent the mobile return from running along the bottom of its own module.
    // Keep the same source, merge and direction, with a single corner.
    const pathD=n=>mobile?({
      'attention-write':'M 245 175 V 194 H 83','mlp-write':'M 245 474 V 493 H 83'
    })[n.dataset.primerLink]||n.getAttribute('d'):n.getAttribute('d');
    // The same fork coordinates in the horizontal and vertical source drawings.
    for(const n of all(svg,'[data-primer-link="attention-read"],[data-primer-link="mlp-read"]')){
      const [,x,y]=n.getAttribute('d').split(' ');
      const c=document.createElementNS(svg.namespaceURI,'circle');
      c.setAttribute('class','ps-extra ps-tap');c.setAttribute('r','3');c.setAttribute('cx',x);c.setAttribute('cy',y);
      tag(c,n.dataset.psStage);svg.append(c);
    }
    // Overlay each existing wire. Both paths out of a fork fill concurrently.
    const timing={
      'embedding-to-attention-skip':[0,260], 'attention-read':[45,65],
      'attention-norm-to-module':[110,50], 'attention-write':[160,100],
      'attention-to-mlp-skip':[260,270], 'mlp-read':[330,65],
      'mlp-norm-to-module':[395,45], 'mlp-write':[440,90],
      'to-final-norm':[530,75],readout:[605,75]
    };
    for(const path of all(svg,'[data-primer-link]')){
      const [start,duration]=timing[path.dataset.primerLink];
      const copy=document.createElementNS(svg.namespaceURI,'path');
      const route=pathD(path);
      if(route!==path.getAttribute('d')){
        const revised=document.createElementNS(svg.namespaceURI,'path');
        revised.setAttribute('d',route);revised.setAttribute('class','ps-extra flow');
        revised.setAttribute('marker-end',path.getAttribute('marker-end'));
        tag(revised,path.dataset.psStage);
        path.classList.add('ps-original-wire');path.before(revised);
      }
      copy.setAttribute('d',route);
      copy.setAttribute('class','ps-extra ps-wire');
      copy.dataset.psWire=path.dataset.psStage;
      copy.style.setProperty('--ps-delay',start+'ms');
      copy.style.setProperty('--ps-duration',duration+'ms');
      copy.setAttribute('pathLength','100');
      path.after(copy);
    }
    const oldArrow=svg.querySelector('defs marker'),arrow=oldArrow.cloneNode(true);
    arrow.id+='-selected';arrow.setAttribute('class','ps-extra');arrow.firstElementChild.setAttribute('fill','var(--ocean)');
    oldArrow.parentElement.append(arrow);
    svg.style.setProperty('--ps-arrow','url(#'+arrow.id+')');
  }
  function mount(){
    const circuit=atlas.querySelector('.rsm-primer-overview');
    const turn=atlas.querySelector('.rsm-prenorm-pressure');
    if(!circuit||!turn||circuit.querySelector('.ps-rail'))return;
    all(circuit,'.rsm-primer-flow').forEach(annotate);
    setup(circuit,'flow',flow);
    const examples=all(turn,'.rsm-prenorm-case').map((svg,i)=>{
      svg.dataset.psStage=i;
      svg.setAttribute('role','button');
      svg.setAttribute('tabindex','0');
      svg.addEventListener('keydown',e=>{
        if(e.key!=='Enter'&&e.key!==' ')return;
        e.preventDefault();
        svg.dispatchEvent(new MouseEvent('click',{bubbles:true}));
      });
      return [svg.querySelector('.case-title').textContent,['Early','Same update','Same turn'][i]];
    });
    setup(turn,'turn',examples);
  }
  if(atlas.querySelector('.rsm-primer-overview'))mount();
  else{
    const loading=new MutationObserver(()=>{if(atlas.querySelector('.rsm-primer-overview')){loading.disconnect();mount();}});
    loading.observe(atlas,{childList:true});
  }
})();
