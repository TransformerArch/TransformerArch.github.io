/* One trip along the recorded predecessors of an explicitly selected model. */
(function(root, factory) {
  const api = factory();
  if (typeof module === 'object' && module.exports) module.exports = api;
  else root.LineageSpotlight = api;
})(typeof window === 'undefined' ? globalThis : window, function() {
  'use strict';

  // Work backwards by generation. A fork's two arms leave together and even
  // a direct shortcut reaches a merge at the same instant as the longer arm.
  function plan(index, selected) {
    const parents = new Map(), distance = new Map([[selected,0]]), edges = [];
    function visit(id) {
      if (parents.has(id)) return;
      const entry = index.get(id);
      const ids = new Set([...(entry?.previous || []), ...(entry?.bases || [])].map(p => p.model.id));
      parents.set(id,ids);
      for (const parent of ids) {
        visit(parent);
        edges.push({fromId:parent,toId:id});
      }
    }
    visit(selected);
    for (let i=edges.length-1; i>=0; i--) {
      const {fromId,toId} = edges[i];
      distance.set(fromId,Math.max(distance.get(fromId) || 0, distance.get(toId)+1));
    }
    const depth = Math.max(...distance.values());
    const step = Math.min(340,1600/Math.max(1,depth));
    const nodes = new Map([...distance].map(([id,d]) => [id,(depth-d)*step]));
    return {nodes,edges,duration:depth*step};
  }

  // Draw above the original links and below the labels. The underlying SVG
  // paths keep their stroke patterns, titles, selection and pointer behaviour.
  function play({svg,index,selected,point,curve,win,complete}) {
    const route = plan(index,selected);
    const make = (tag,cls,parent,attrs={}) => {
      const node = svg.ownerDocument.createElementNS(svg.namespaceURI,tag);
      node.setAttribute('class',cls);
      for (const [key,value] of Object.entries(attrs)) node.setAttribute(key,value);
      if (parent) parent.appendChild(node);
      return node;
    };
    const overlay = make('g','lineage-spotlight',null,{'aria-hidden':'true'});
    const trails = route.edges.map(edge => {
      const d = curve(edge);
      const trail = make('path','lineage-trail',overlay,{d,visibility:'hidden'});
      const spark = make('g','lineage-spark',overlay);
      make('circle','lineage-halo',spark,{r:7});
      make('circle','lineage-core',spark,{r:3});
      return {trail,spark,start:route.nodes.get(edge.fromId),end:route.nodes.get(edge.toId)};
    });
    const marks = Array.from(route.nodes, ([id,arrival]) => {
      const {x,y} = point(id);
      const group = make('g',id===selected?'lineage-end':'lineage-stop',overlay,{transform:'translate('+x+' '+y+')'});
      make('circle','lineage-rim',group,{r:id===selected?8:6});
      const pulse = make('circle','lineage-pulse',group);
      return {group,pulse,arrival,last:id===selected};
    });
    if (trails.length && (!trails[0].trail.getTotalLength || !trails[0].trail.getPointAtLength)) return null;
    svg.insertBefore(overlay,svg.querySelector('.tree-point'));
    for (const part of trails) {
      const length = part.trail.getTotalLength();
      part.length = length;
      part.trail.setAttribute('stroke-dasharray',length+' '+(length+1));
      part.trail.setAttribute('stroke-dashoffset',length);
    }
    const scope = svg.closest('.tree-window, .history-scroll');
    const members = Array.from(scope.querySelectorAll('[data-tree-model], [data-model]'))
      .filter(n => route.nodes.has(n.dataset.treeModel || n.dataset.model));
    for (const n of members) n.classList.add('lineage-member');
    scope.classList.add('lineage-running');
    let frame, start;
    function cancel() {
      win.cancelAnimationFrame(frame);
      overlay.remove();
      scope.classList.remove('lineage-running');
      for (const n of members) n.classList.remove('lineage-member');
    }
    function advance(now) {
      if (!svg.isConnected) { cancel(); return; }
      if (start === undefined) start = now;
      const time = now-start;
      const elapsed = time-route.duration;
      if (elapsed >= 430) {
        cancel();
        complete();
        return;
      }
      if (elapsed > 245) overlay.style.opacity = String((430-elapsed)/185);
      for (const part of trails) {
        if (time < part.start || part.done) continue;
        if (!part.started) {
          part.started = true;
          part.trail.removeAttribute('visibility');
        }
        const t = Math.min(1,(time-part.start)/(part.end-part.start));
        const length = t*part.length;
        part.trail.setAttribute('stroke-dashoffset',part.length-length);
        if (t === 1) {
          part.done = true;
          part.spark.remove();
        } else {
          const p = part.trail.getPointAtLength(length);
          part.spark.setAttribute('transform','translate('+p.x+' '+p.y+')');
          part.spark.style.opacity = '1';
        }
      }
      for (const mark of marks) {
        if (time < mark.arrival || mark.done) continue;
        const t = Math.min(1,(time-mark.arrival)/(mark.last?430:265));
        mark.group.style.opacity = '1';
        mark.pulse.setAttribute('r',5+(mark.last?15:9)*(1-(1-t)**2));
        mark.pulse.style.opacity = String(1-t);
        mark.done = t === 1;
      }
      frame = win.requestAnimationFrame(advance);
    }
    frame = win.requestAnimationFrame(advance);
    return cancel;
  }
  return {plan,play};
});
