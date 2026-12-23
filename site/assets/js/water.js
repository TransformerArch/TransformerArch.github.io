// Draw each fill using the player's own fraction. Keep timing, step groups,
// scrubbing and pause in the existing player; no second animation clock.
(() => {
  'use strict';
  const plane=document.getElementById('diagram-plane');
  const pane=document.getElementById('model-explorer');
  if (!plane || !pane) return;
  const calm=matchMedia('(prefers-reduced-motion: reduce)');
  const wires=new Map();
  function svg(tag,attrs={}) {
    const el=document.createElementNS('http://www.w3.org/2000/svg',tag);
    for (const [k,v] of Object.entries(attrs)) el.setAttribute(k,v);
    return el;
  }
  function paint(trace) {
    const item=wires.get(trace);
    if (!item) return;
    const t=Number(trace.style.opacity)>0 ? Math.min(1,Math.max(0,1-parseFloat(trace.style.strokeDashoffset))) : 0;
    if (!Number.isFinite(t) || t===item.progress) return;
    item.progress=t;
    const {group,line,tip,length}=item;
    group.style.display=t===0?'none':'';
    if (!t) return;
    group.classList.toggle('is-complete',t===1);
    const distance=length*t;
    line.setAttribute('stroke-dasharray',distance+' '+(length+20));
    tip.style.display=t<1?'':'none';
    if (t<1) {
      const p=trace.getPointAtLength(distance);
      tip.setAttribute('transform','translate('+p.x+' '+p.y+')');
      // Taper the moving front at each port, including very short connectors.
      tip.setAttribute('opacity',String(Math.min(1,distance/4,(length-distance)/4)));
    }
  }
  const progress=new MutationObserver(list=>{
    for (const change of list) paint(change.target);
  });
  function bind() {
    progress.disconnect();
    for (const [trace,record] of wires) {
      trace.removeAttribute('data-water-bound');
      record.group.remove();
    }
    wires.clear();
    if (calm.matches || !document.documentElement.classList.contains('folio') || !pane.matches('.study-active,.math-active')) return;
    for (const trace of plane.querySelectorAll('path.forward-trace')) {
      const length=trace.getTotalLength();
      if (!(length>0)) continue;
      const group=svg('g',{class:'flow-water','aria-hidden':'true'});
      if (trace.hasAttribute('transform')) group.setAttribute('transform',trace.getAttribute('transform'));
      const line=svg('path',{d:trace.getAttribute('d')});
      const tip=svg('g');
      tip.append(svg('circle',{r:8}),svg('circle',{r:4.1}));
      group.append(line,tip);
      trace.after(group);
      trace.setAttribute('data-water-bound','');
      wires.set(trace,{group,line,tip,length});
      paint(trace);
      progress.observe(trace,{attributes:true,attributeFilter:['style']});
    }
  }
  window.syncStudyWater=()=>{for(const trace of wires.keys())paint(trace)};
  const watch=new MutationObserver(bind);
  watch.observe(plane,{childList:true});
  watch.observe(pane,{attributes:true,attributeFilter:['class']});
  watch.observe(document.documentElement,{attributes:true,attributeFilter:['class']});
  calm.addEventListener('change',bind);
  bind();
})();
