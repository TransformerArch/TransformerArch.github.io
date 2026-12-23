/* Forward-pass playback uses the displayed wiring, not wall-clock kernel timings. */
(function(root,factory){
  const api=factory();if(typeof module==='object'&&module.exports)module.exports=api;else root.ModelEvolutionForward=api;
})(typeof globalThis!=='undefined'?globalThis:this,function(){
  'use strict';
  const coord=n=>Math.round(n*1000)/1000;
  function commands(path){
    return [...path.matchAll(/([MLCQ])([^MLCQ]+)/g)].map(m=>({type:m[1],v:m[2].match(/-?\d*\.?\d+/g).map(Number)}));
  }
  function plan(g){
    const empty=reason=>({steps:[],nodes:{},junctions:{},edges:{},reason});
    if(g.playbackReason)return empty(g.playbackReason);
    if(g.nodes.some(n=>n.unknown&&!n.inactive))return empty('Playback is unavailable where the diagram leaves operations or wiring unresolved.');
    const nodes=g.nodes.filter(n=>!n.maskThumbnail&&!n.inactive&&!n.playbackExcluded);
    const sums=g.shapes.filter(s=>s.includes('class="sum"')).map((s,i)=>({id:'sum:'+i,x:+s.match(/cx="([\d.]+)"/)[1],y:+s.match(/cy="([\d.]+)"/)[1],label:s.includes('>*</text>')?'Elementwise multiply':s.includes('data-stream')?'Residual addition':'Add'}));
    const vertices=new Map(),pointCache=new Map();
    const vertex=(id,op)=>{if(!vertices.has(id))vertices.set(id,{id,op,parents:new Set(),children:new Set()});return id;};
    const edge=(a,b)=>{if(a===b)return;vertices.get(a).children.add(b);vertices.get(b).parents.add(a);};
    const onNode=(n,x,y)=>x>=n.x-.6&&x<=n.x+n.w+.6&&y>=n.y-.6&&y<=n.y+n.h+.6&&(Math.min(Math.abs(x-n.x),Math.abs(x-n.x-n.w),Math.abs(y-n.y),Math.abs(y-n.y-n.h))<.6);
    const point=(x,y,terminal=false)=>{
      x=coord(x);y=coord(y);const key=x+','+y;if(pointCache.has(key)){if(terminal)pointCache.get(key).terminal=true;return pointCache.get(key).id;}
      const sum=sums.find(s=>Math.hypot(x-s.x,y-s.y)<=12.6);
      const n=!sum&&nodes.find(n=>onNode(n,x,y));
      const id=sum?vertex(sum.id,{label:sum.label,junction:+sum.id.slice(4)}):n?vertex('node:'+n.id,{label:n.label,node:n.id,shape:n.tensorShape||n.sub?.match(/\[B[^\]]+\]/)?.[0]||''}):vertex('port:'+key);
      pointCache.set(key,{id,x,y,terminal});return id;
    };
    const segments=[],edgePorts=[];
    for(const [index,e] of g.edges.entries()){
      if(e.playback==='next-block'||e.inactive||e.playbackExcluded)continue;
      const parts=commands(e.d);let prev=null,first,last;
      for(const [k,c] of parts.entries()){
        const xy=c.v.slice(-2),id=point(...xy,k===0||k===parts.length-1);if(!first)first=id;
        if(prev)segments.push({a:prev.id,b:id,from:prev.xy,to:xy,straight:c.type==='L',index});
        prev={id,xy};last=id;
      }
      edgePorts[index]={first,last};
    }
    for(const [from,to] of g.forwardDependencies||[]){
      const a=nodes.find(n=>n.id===from),b=nodes.find(n=>n.id===to);
      if(a&&b)edge(vertex('node:'+a.id,{label:a.label,node:a.id}),vertex('node:'+b.id,{label:b.label,node:b.id}));
    }
    // A line may fork at a later path's start, rather than at its own endpoint.
    for(const s of segments){
      let cuts=[{id:s.a,t:0},{id:s.b,t:1}];
      if(s.straight){
        const [x,y]=s.from,dx=s.to[0]-x,dy=s.to[1]-y,len=dx*dx+dy*dy;
        if(len)for(const p of pointCache.values()){
          const t=((p.x-x)*dx+(p.y-y)*dy)/len;
          if(p.terminal&&t>1e-6&&t<1-1e-6&&Math.abs((p.x-x)*dy-(p.y-y)*dx)/Math.sqrt(len)<.6)cuts.push({id:p.id,t});
        }
      }
      cuts.sort((a,b)=>a.t-b.t);for(let i=1;i<cuts.length;i++)edge(cuts[i-1].id,cuts[i].id);
    }
    // The residual rail is continuous; branch reads wait for preceding additions.
    for(const rail of g.streams){
      point(rail.x,rail.start);point(rail.x,rail.end);
      for(const n of nodes)if(rail.x>=n.x&&rail.x<=n.x+n.w){
        if(n.y>=rail.start&&n.y<=rail.end)point(rail.x,n.y);
        if(n.y+n.h>=rail.start&&n.y+n.h<=rail.end)point(rail.x,n.y+n.h);
      }
      const stops=[...pointCache.values()].filter(p=>Math.abs(p.x-rail.x)<.6&&p.y>=rail.start-.6&&p.y<=rail.end+.6);
      for(const s of sums)if(Math.abs(s.x-rail.x)<.6&&s.y>=rail.start&&s.y<=rail.end)stops.push({x:s.x,y:s.y,id:vertex(s.id,{label:s.label,junction:+s.id.slice(4)})});
      stops.sort((a,b)=>a.y-b.y);for(let i=1;i<stops.length;i++)edge(stops[i-1].id,stops[i].id);
    }
    const degree=new Map([...vertices].map(([id,v])=>[id,v.parents.size])),rank=new Map(),queue=[...vertices.keys()].filter(id=>degree.get(id)===0);
    for(let i=0;i<queue.length;i++){
      const id=queue[i],v=vertices.get(id);
      const arrival=Math.max(0,...[...v.parents].map(p=>rank.get(p)));
      rank.set(id,arrival+(v.op?1:0));
      for(const child of v.children){degree.set(child,degree.get(child)-1);if(degree.get(child)===0)queue.push(child);}
    }
    if(queue.length!==vertices.size)return empty('This view contains a recurrent or unresolved connection; step-by-step playback is not mapped.');
    const operations=[...vertices.values()].filter(v=>v.op&&(v.parents.size||v.children.size));
    if(operations.length<2)return empty('This view describes components rather than a complete forward path.');
    const levels=[...new Set(operations.map(v=>rank.get(v.id)))].sort((a,b)=>a-b),result={steps:levels.map(()=>({items:[]})),nodes:{},junctions:{},edges:{},edgeOperations:{}};
    for(const v of operations){const step=levels.indexOf(rank.get(v.id));result.steps[step].items.push(v.op);if(v.op.node)result.nodes[v.op.node]=step;else result.junctions[v.op.junction]=step;}
    for(const [i,p] of edgePorts.entries()){
      if(!p)continue;
      // A return to parallel rails belongs to its producer. Waiting for
      // the next reader would put the last write outside the repeated block.
      if(g.edges[i].flow==='write'&&g.edges[i].taps&&vertices.get(p.first).op){
        result.edges[i]=levels.indexOf(rank.get(p.first));
        result.edgeOperations[i]=[p.first];
        continue;
      }
      const v=vertices.get(p.last),end=rank.get(p.last),target=v.op?end:end+1;
      const step=levels.findIndex(level=>level>=target);result.edges[i]=step<0?levels.length-1:step;
      const pending=[p.last],seen=new Set(),targets=[];
      for(let j=0;j<pending.length;j++){const id=pending[j];if(seen.has(id))continue;seen.add(id);const next=vertices.get(id);if(next.op)targets.push(next.op.node?'node:'+next.op.node:'sum:'+next.op.junction);else pending.push(...next.children);}
      result.edgeOperations[i]=targets;
    }
    return result;
  }
  function frame(plan,progress){
    const p=Math.max(0,Math.min(1,Number(progress)||0)),count=plan.steps.length,raw=p*count;
    return {progress:p,index:p===1?count:Math.floor(raw),fraction:p===1?1:raw%1,complete:p===1,items:p===1?[]:plan.steps[Math.floor(raw)]?.items||[]};
  }
  const opKey=op=>op.node?'node:'+op.node:'sum:'+op.junction;
  const canPlay=(profile,graph)=>!!profile&&profile.kind!=='unknown'&&(profile.kind!=='partial'||graph?.playbackScope==='topology'||graph?.assumedSchedule);
  function variantFor(profile,inventory,index){
    const choices=profile.layerVariants||[],has=id=>choices.some(v=>v.id===id);
    const a=inventory.attention[index],ffn=inventory.ffn[index];
    if(profile.shortConv&&profile.position==='relative-input'&&a==='GA')return 'global';
    if(profile.focusModule==='pangusigma'&&index===inventory.n-1)return 'query';
    if(profile.focusModule&&inventory.ffn.includes('MoE')&&inventory.ffn.includes('FFN')){
      const dense=ffn==='FFN';
      if(a==='SWA')return dense?'dense-local':'local';
      return dense?'dense':'primary';
    }
    if(inventory.applications?.[index]?.pass>1)return a==='GA'?'message-global':'message';
    if(index===0&&has('first'))return 'first';
    if(ffn==='FFN'&&profile.moe&&(has('dense')||profile.alternating||profile.densePrefix)){
      // A dense prefix can contain both local and global attention.
      return a==='GA'&&has('dense-global')?'dense-global':'dense';
    }
    if(profile.decoderVariant==='hy4')return profile.indexerLayers.includes(index+1)?'primary':'shared-index';
    if(profile.decoderVariant==='hy4flash'){
      const engram=profile.engramLayers.includes(index+1);
      return a==='SWA'?(engram?'local-engram':'local'):(engram?'engram':'primary');
    }
    if(profile.decoderVariant==='dsv4')return index<3?(a==='CSA'?'hash-csa':'hash-hca'):(a==='CSA'?'csa':'primary');
    if(profile.decoderVariant==='mistral4'){
      if((index+1)%4===0&&index+1>=40&&has('yoco'))return 'yoco';
      if((index+1)%4===0&&has('nope'))return 'nope';
      if(index+1>=18&&[1,2].includes(index%4)&&has('shared-index'))return 'shared-index';
    }
    if((['GA','MLA','GQA'].includes(a)||(['glm53flash','kimik31'].includes(profile.decoderVariant)&&a==='DSA'))&&has('global'))return 'global';
    return 'primary';
  }
  function layerViews(profile,inventory,build,{perLayer=false}={}){
    const mixed=(inventory.attention.includes('SWA')&&inventory.attention.includes('DSA')&&(profile.focusModule?.startsWith('pangu2')||profile.decoderVariant==='hy4flash'))||
      ((inventory.attention.includes('SWA')||inventory.attention.includes('DeltaNet'))&&inventory.attention.includes('GA'))||
      (inventory.attention.includes('CSA')&&inventory.attention.includes('HCA'));
    const mixedFFN=inventory.ffn.includes('FFN')&&inventory.ffn.includes('MoE');
    const views={},assignments=inventory.attention.map((route,i)=>{
      const variant=variantFor(profile,inventory,i),ffn=profile.decoderVariant==='dsv4'?(i<3?'Hash':'Learned'):mixedFFN?inventory.ffn[i]:null;
      const source=profile.kvSharing?.sourceLayerNumbers?.[i],sharing=source&&source!==i+1?'|KV'+source:'';
      const indexSharing=profile.decoderVariant==='hy4'&&variant==='shared-index'?'|L'+(i+1):profile.decoderVariant==='mistral4'&&variant==='shared-index'?'|I'+(i-i%4+1):'';
      const norm=profile.blockNormLayers?.includes(i+1)?'|stream-norm':'';
      const key=variant+norm+(i>0&&opensInklingBlock(profile,i)?'|empty-P':'')+(mixed?'|'+route:'')+(ffn?'|'+ffn:'')+sharing+indexSharing+(perLayer?'|L'+(i+1):'');
      if(!views[key])views[key]=build(variant,mixed?route:null,ffn,i);
      return key;
    });
    return {views,assignments};
  }
  function routeLayer(profile,inventory,{attention,ffn},current=0){
    const ffnAt=i=>profile.decoderVariant==='dsv4'?(i<3?'Hash':'Learned'):inventory.ffn[i];
    const matches=inventory.attention.map((_,i)=>i).filter(i=>(!attention||inventory.attention[i]===attention)&&(!ffn||ffnAt(i)===ffn));
    if(matches.includes(current))return current;
    // Inspect the other lane while retaining the independent mixer/routing choice
    // whenever that combination exists in the actual layer schedule.
    return matches.find(i=>attention?ffnAt(i)===ffnAt(current):inventory.attention[i]===inventory.attention[current])??matches[0]??-1;
  }
  function opensInklingBlock(profile,i){
    return ['inkling2','inkling2mini'].includes(profile.decoderVariant)&&i%profile.depthAggregation?.layersPerBlock===0;
  }
  function profileAtLayer(profile,index){
    if(opensInklingBlock(profile,index))return {...profile,emptyBlock:true};
    if(profile.decoderVariant==='hy4')return {...profile,currentLayer:index+1,indexSource:profile.indexerLayers.filter(n=>n<=index+1).at(-1)};
    if(profile.decoderVariant==='glm54')return {...profile,currentLayer:index>=26&&index<54?index+1:27};
    if(profile.blockNormLayers)return {...profile,blockNormActive:profile.blockNormLayers.includes(index+1)};
    const source=profile.kvSharing?.sourceLayerNumbers?.[index];
    return source?{...profile,currentLayer:index+1,indexSource:index-index%4+1,layerVariants:profile.layerVariants.map(v=>({...v,label:v.label.replace(/^Layer \d+/,`Layer ${index+1}`),...(v.reuseKV?{kvSource:source}:{}),...(v.reuseIndices?{indexSource:index-index%4+1}:{})}))}:profile;
  }
  function layerGroups(profile,inventory){
    const groups=new Map();
    inventory.attention.forEach((attention,i)=>{
      const variant=variantFor(profile,inventory,i),ffn=inventory.ffn[i],key=[variant,attention,ffn].join('|');
      if(!groups.has(key)){
        const sharing=profile.decoderVariant==='hy4'?(variant==='shared-index'?'reuse IDs':'run indexer'):
          profile.decoderVariant==='hy4flash'&&variant.includes('engram')?'Engram':profile.decoderVariant==='mistral4'?({nope:'NoPE','shared-index':'shared indices',yoco:'YOCO'})[variant]:null;
        const ffnLabel=profile.decoderVariant==='dsv4'?(i<3?'Hash-routed MoE':'Learned-router MoE'):ffn==='FFN'?'dense FFN':ffn;
        const mixer=variant==='query'?'Final query':attention;
        groups.set(key,{variant,attention,ffn,label:mixer+' + '+(profile.focusModule==='pangusigma'&&ffn==='MoE'?'RRE':ffnLabel)+(sharing?' · '+sharing:''),indices:[]});
      }
      groups.get(key).indices.push(i);
    });
    const rank=id=>profile.layerVariants?.findIndex(v=>v.id===id)??0;
    return [...groups.values()].sort((a,b)=>rank(a.variant)-rank(b.variant));
  }
  function chunks(graph,base){
    const frames=graph.shapes.filter(s=>s.includes('class="frame"')).map(s=>Object.fromEntries(['x','y','width','height'].map(k=>[k,+s.match(new RegExp('\\b'+k+'="([\\d.]+)"'))[1]])));
    const sums=graph.shapes.filter(s=>s.includes('class="sum"')).map(s=>({x:+s.match(/cx="([\d.]+)"/)[1],y:+s.match(/cy="([\d.]+)"/)[1]}));
    const groups={};
    for(const [stage,step] of base.steps.entries())for(const op of step.items){
      const n=op.node?graph.nodes.find(n=>n.id===op.node):sums[op.junction],x=n.x+(n.w||0)/2,y=n.y+(n.h||0)/2;
      const body=frames.findIndex(f=>x>=f.x&&x<=f.x+f.width&&y>=f.y&&y<=f.y+f.height);
      // A standalone attention graph can have no outer residual frame.
      // Every operation then belongs to the repeated layer.
      const unframed=!frames.length&&graph.playbackScope==='layer-module';
      let group=n.forwardGroup??(unframed?1:body>=0?1+body*2:0);
      if(n.forwardGroup==null&&body<0&&stage>0){const prior=frames.map((f,i)=>({f,i})).filter(({f})=>y>f.y+f.height&&x>=f.x-30&&x<=f.x+f.width+30).at(-1);if(prior)group=2+prior.i*2;}
      groups[opKey(op)]=group;
    }
    const lastBodyStage=Math.max(-1,...base.steps.flatMap((step,stage)=>step.items.some(op=>groups[opKey(op)]%2===1)?[stage]:[]));
    for(const [stage,step] of base.steps.entries())if(stage>lastBodyStage)for(const op of step.items)if(groups[opKey(op)]===0)groups[opKey(op)]=frames.length*2;
    return {frames,groups};
  }
  function modelSequence(views,inventory,assignments,kind='decoder'){
    const prepared={};for(const [key,graph] of Object.entries(views)){const base=plan(graph);prepared[key]={graph,base,...chunks(graph,base)};}
    const first=prepared[assignments[0]],last=prepared[assignments.at(-1)];
    if(!first?.base.steps.length||(!first.frames.length&&kind!=='layer-module'))return null;
    if(assignments.some(key=>!prepared[key]?.base.steps.length))return null;
    const events=[];let duration=0;
    function append(key,group,layer,phase,stack='decoder',done=[]){
      const p=prepared[key];if(!p?.base.steps.length)return;
      const steps=p.base.steps.map((s,i)=>({stage:i,items:s.items.filter(op=>p.groups[opKey(op)]===group)})).filter(s=>s.items.length);
      const unit=phase==='body'?Math.max(240,1800/Math.max(1,steps.length)):450;
      for(const step of steps){events.push({...step,key,group,layer,phase,stack,done,start:duration,end:duration+unit});duration+=unit;}
    }
    const total=assignments.length;
    if(kind!=='layer-module')append(assignments[0],0,0,'input',kind==='encoder-decoder'?'encoder':'decoder');
    if(kind==='layer-module'){
      for(let i=0;i<total;i++)append(assignments[i],1,i,'body','decoder');
    }else if(first.graph.claPair){
      // Both frames share one K/V projection. A new pair starts with a new K/V.
      for(let i=0;i<total;i++)append(assignments[i],i%2?3:1,i,'body','decoder',i%2?[0,1]:[0]);
      append(assignments.at(-1),4,total-1,'output','decoder',[0,1,3]);
    }else if(kind==='encoder-decoder'){
      for(let i=0;i<total;i++)append(assignments[i],1,i,'body','encoder',[0]);
      append(assignments.at(-1),2,total-1,'bridge','encoder',[0,1]);
      for(let i=0;i<total;i++)append(assignments[i],3,i,'body','decoder',[0,1,2]);
      append(assignments.at(-1),4,total-1,'output','decoder',[0,1,2,3]);
    }else if(kind==='hybrid'&&inventory.modules){
      const folded=new Set(first.graph.nodes.filter(n=>n.foldedPair||n.moduleStrip).map(n=>n.id));
      const components={'Mamba-2':['mamba','Mamba-2'],GA:['attention','GQA'],MoE:['moe','LatentMoE'],FFN:['ffn','MLP · ReLU²']};
      for(let i=0;i<total;i++){
        const type=inventory.modules[i],slot=first.graph.hybridSlots?.[i];
        const group=slot==null?(type==='Mamba-2'?1:type==='GA'?3:5):2*slot+1;
        const done=slot==null?[0]:[0,...Array.from({length:slot},(_,j)=>2*j+1)];
        append(assignments[i],group,i,'body','sublayer',done);
        const event=events.at(-1);
        if(event?.layer===i&&folded.has(event.items[0].node)){
          const [component,label]=components[type];
          event.items=[{...event.items[0],component,label}];
          event.cell=first.graph.hybridCells?.[i];
        }
      }
      const output=last.frames.length*2;
      append(assignments.at(-1),output,total-1,'output','sublayer',Array.from({length:output},(_,j)=>j));
    }else{
      for(let i=0;i<total;i++)append(assignments[i],1,i,'body','decoder',[0]);
      append(assignments.at(-1),2,total-1,'output','decoder',[0,1]);
    }
    if(!events.some(e=>e.phase==='body'))return null;
    return {views:prepared,events,duration,inventory,total,kind};
  }
  // The first two prelude layers index independently. Later four-layer
  // groups share only IDs. Pass 2 reads the corresponding pass 1 cache.
  function glmIndexBars(){
    const rows=[['Prelude',1,26],['Pass 1',27,54],['Pass 2',27,54],['Coda',55,78]];
    const legend='<div class="glm-key"><strong>DSA</strong><span>W/ indexer · select top-k</span><span>W/o indexer · reuse IDs</span></div>';
    return '<div class="glm-index-map">'+legend+rows.map(([name,start,end],stage)=>{
      const tiles=Array.from({length:end-start+1},(_,i)=>{
        const layer=i+start,source=layer<3?layer:layer-(layer-3)%4;
        const own=stage!==2&&source===layer;
        const purpose=own?'w/ indexer · compute top-k':stage===2?'w/o indexer · KV and IDs from pass 1 L'+layer:'w/o indexer · reuse L'+source+' IDs';
        return `<i data-index-mode="${own?'select':'reuse'}" title="${name} L${layer} · ${purpose}"></i>`;
      }).join('');
      const count=stage===2?0:stage===0?8:stage===1?7:6;
      return `<div class="glm-index-row" data-index-stage="${stage}" role="img" aria-label="${name}, L${start}–${end}, ${count} with indexer, ${end-start+1-count} without"><span>${name} · L${start}–${end}</span><div>${tiles}</div></div>`;
    }).join('')+'</div>';
  }
  function glmLoopSequence(graph){
    const base=plan(graph),prepared={graph,base,...chunks(graph,base)},events=[];let duration=0;
    if(!base.steps.length||prepared.frames.length!==2)return null;
    function append(group,layer,phase,pass,done){
      for(const [stage,step] of base.steps.entries()){
        const items=step.items.filter(op=>prepared.groups[opKey(op)]===group);if(!items.length)continue;
        const unit=phase==='body'?180:650;
        events.push({key:'primary',group,layer,phase,pass,stack:'core',done,stage,items,start:duration,end:duration+unit});duration+=unit;
      }
    }
    append(0,0,'input',1,[]);
    for(let i=0;i<28;i++)append(1,i,'body',1,[0]);
    append(2,27,'gate',1,[0,1]);
    for(let i=0;i<28;i++)append(3,i,'body',2,[0,1,2]);
    append(4,27,'gate',2,[0,1,2,3]);
    append(5,27,'output',2,[0,1,2,3,4]);
    return {views:{primary:prepared},events,duration,total:28,kind:'glm-loop',inventory:{n:28,attention:Array(28).fill('DSA'),ffn:Array(28).fill('MoE')}};
  }
  function sequenceFrame(sequence,progress){
    const time=Math.max(0,Math.min(1,Number(progress)||0))*sequence.duration;
    const event=sequence.events.find(e=>time<e.end)||sequence.events.at(-1);
    return {...event,fraction:Math.max(0,Math.min(1,(time-event.start)/(event.end-event.start))),complete:progress>=1};
  }
  const barColors={DeltaNet:'#278d8a',GA:'#797ab6',SWA:'#379c90',MLA:'#797ab6',KDA:'#6f9e56',Lightning:'#278d8a',DSA:'#3679ae',MSA:'#496eaa',MSA2:'#496eaa','Mamba-2':'#6f9e56',CSA:'#6d8fae',FFN:'#d99a67',MoE:'#709fbe','?':'#d5dadb'};
  Object.assign(barColors,{'GA · project KV':'#3679ae','GA · reuse KV':'#278d8a','Final query':'#6f9e56','DSA · LeRoPE':'#3679ae','DSA · NoPE':'#797ab6'});
  function barRows(inventory){
    if(!inventory?.n)return [];
    if(inventory.modules){
      const ffn=type=>['FFN','MoE'].includes(type);
      return [
        ['attention','Mamba / Attention',inventory.modules.map(type=>ffn(type)?null:type)],
        ['ffn','FFN / MoE',inventory.modules.map(type=>ffn(type)?type:null)]
      ];
    }
    return [['attention',inventory.attentionLabel||'Attention',inventory.attentionDisplay||inventory.attention],['ffn','FFN / MoE',inventory.ffn]];
  }
  const barTypeLabel=(type,hybrid)=>hybrid&&type==='GA'?'Attention':type;
  const htmlEscape=s=>String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
  function loopSnapshot(inventory,event){
    const a=inventory?.applications?.[event?.layer];if(!a)return null;
    const phase=a.pass|| (a.stored<6?0:4),output=event.phase==='output';
    const sources=['Embedding'];
    if(a.stored>=6||output)sources.push('Initial 6 layers (prelude) · 0-5');
    if(a.stored>=12||output)sources.push('Core · 6-11 · pass '+(a.pass||3));
    if(a.stored>=18||output)sources.push('Core · 12-17 · pass '+(a.pass||3));
    if(output)sources.push('Final 6 layers (coda) · 18-23');
    else if(a.stored%6)sources.push('Current block · '+(a.stored-a.stored%6)+'-'+(a.stored-1));
    const messages=a.pass>1?['Core · 6-11 · pass '+(a.pass-1),'Core · 12-17 · pass '+(a.pass-1)]:[];
    return {phase,stored:a.stored,pass:a.pass,visit:event.layer,sources,messages,output,
      reset:a.pass>1&&a.stored===6,
      note:output?'Read the embedding and four retained block sums.':a.pass>1&&a.stored===6?'Restart from the initial 6 layers (prelude); read messages from the previous pass.':a.stored%6===0?'Start a new six-layer sum; completed blocks remain available.':'Read across depth; add this layer’s outputs to its current block only.'};
  }
  function guideHTML(sequence,event,f){
    // The player already names the operation. Keep only pass-specific context.
    if(!event||!f?.items?.length)return '';
    if(sequence?.kind==='glm-loop'){
      const stage=event.phase==='body' ? (event.pass===2?'Reuse pass 1 KV and indices for L'+(27+event.layer):
        event.layer%4?'Reuse top-k IDs from L'+(27+event.layer-event.layer%4):'Run the indexer and select top-k IDs') :
        event.phase==='gate'?'Apply damp gate '+event.pass+' after layer 28/28':event.phase==='input'?'L1 and L2 each run an indexer. Groups of four start at L3.':'Coda · six groups of four layers';
      const phase=event.phase==='input'?'Prelude':event.phase==='output'?'Coda':'Pass '+event.pass+' / 2';
      return `<p class="forward-shared-weights">${phase} · ${stage}</p>`;
    }
    const state=loopSnapshot(sequence?.inventory,event);if(!state)return '';
    const phases=[['Initial 6 layers (prelude)',0,6],['Core · pass 1/3',6,18],['Core · pass 2/3',6,18],['Core · pass 3/3',6,18],['Final 6 layers (coda)',18,24]];
    let content=`<p class="forward-shared-weights">Shared core: the same 12 layers and weights, reused 3 times</p><div class="forward-loop-map" aria-label="Stored layers and shared-weight passes">${phases.map(([label,start,end],p)=>`<div class="forward-pass${p===state.phase?' is-active':p<state.phase?' is-done':''}"><strong>${label}</strong><div>${Array.from({length:end-start},(_,i)=>{const layer=start+i;return `<span class="forward-stored${p===state.phase&&layer===state.stored?' is-current':''}" title="Stored layer ${layer}${p>0&&p<4?' · same weights in every core pass':''}">${layer}</span>`;}).join('')}</div></div>`).join('')}</div>`;
    content+=`<div class="forward-banks"><div><strong>Depth sources ${state.output?'for output':'before this layer'}</strong><p>${state.sources.map(s=>`<span class="depth-source">${htmlEscape(s)}</span>`).join('')}</p></div><div><strong>Previous-pass message bank</strong><p>${state.messages.length?state.messages.map(s=>`<span class="message-source">${htmlEscape(s)}</span>`).join(''):'<span class="empty-source">Not read in this phase</span>'}</p></div></div><p class="forward-loop-note${state.reset?' is-reset':''}">${state.note} Core weights are shared; caches are separate. Source availability is schematic, not measured attention weights.</p>`;
    return content;
  }
  function barsHTML(inventory){
    if(!inventory?.n)return '';
    const hybrid=!!inventory.modules,delta=inventory.attention.includes('DeltaNet');
    const positionLabel=i=>{
      const application=inventory.applications?.[i];
      return application?`Application ${i+1} · stored layer ${application.stored+1} · ${application.pass?'core pass '+application.pass+'/3':application.stored<6?'initial 6 layers (prelude)':'final 6 layers (coda)'}`:hybrid?'Sublayer index '+i:'Layer '+(i+1);
    };
    return barRows(inventory).map(([key,label,values])=>{
      const counts={};values.filter(Boolean).forEach(v=>counts[v]=(counts[v]||0)+1);
      const legend=Object.entries(counts).map(([type,n])=>`<span class="forward-bar-count"><i style="background:${barColors[type]||barColors['?']}" aria-hidden="true"></i>${n} ${barTypeLabel(type,hybrid||delta)}</span>`).join(' · ');
      // Give the live type the width of its longest alternative, including gaps.
      const chars=Math.max(1,...Object.keys(counts).map(type=>barTypeLabel(type,hybrid||delta).length));
      return `<div class="forward-bar-row"><div class="forward-bar-label"><strong>${label}</strong><span>${legend} <b data-bar-type="${key}" style="--label-chars:${chars}"></b></span></div><div class="forward-layer-bar${key==='attention'&&inventory.attentionDisplay?' forward-positional-bar':''}" role="img" aria-label="${label} across ${values.length} ${inventory.applications?'layer applications':hybrid?'sublayer positions':'layers'}" style="--layers:${values.length}">${values.map((type,i)=>type?`<span class="forward-layer-cell" data-forward-bar="${key}" data-forward-layer="${i}" style="--cell:${barColors[type]||barColors['?']}" title="${positionLabel(i)} · ${barTypeLabel(type,hybrid||delta)}"></span>`:'<span class="forward-layer-gap" aria-hidden="true"></span>').join('')}</div>${key==='attention'&&inventory.attentionNote?`<p class="forward-bar-note">${htmlEscape(inventory.attentionNote)}</p>`:''}</div>`;
    }).join('')+(inventory.applications?'<p class="forward-bar-note">48 layer applications; 24 stored layers. Core layers 7-18 share weights across three passes. Each pass restarts from the initial 6 layers (prelude); later passes receive messages.</p>':'')+(hybrid?`<p class="forward-bar-note">${inventory.n} residual sublayers, left to right. Gaps mark a sublayer in the other row.</p>`:'');
  }
  function renderSequenceViews(sequence, renderGraph) {
    const views=Object.fromEntries(Object.entries(sequence.views).map(([key,view])=>[key,renderGraph(view.graph)]));
    const sizes=Object.values(views).map(svg=>svg.match(/^<svg\b[^>]*\bviewBox="0 0 ([\d.]+) ([\d.]+)"/));
    if(sizes.some(size=>!size))return views;
    const width=Math.max(...sizes.map(size=>Number(size[1]))),height=Math.max(...sizes.map(size=>Number(size[2])));
    // Reserve one canvas for the entire playback. Switching SWA/GA or dense/MoE
    // must not resize the page; padding leaves every node and wire unchanged.
    return Object.fromEntries(Object.entries(views).map(([key,svg])=>[key,svg.replace(/^<svg\b[^>]*>/,root=>root
      .replace(/\bwidth="[^"]*"/,`width="${width}"`)
      .replace(/\bheight="[^"]*"/,`height="${height}"`)
      .replace(/\bviewBox="[^"]*"/,`viewBox="0 0 ${width} ${height}"`))]));
  }
  function mount({panel,plane,play,reset,slider,status,speed,scope,bars,counter,guide,depth,renderDepth,previous,next,motion,requestFrame,cancelFrame}){
    let renderedViews={};
    let current={steps:[]},progress=0,running=false,request=0,last=null,bindings=[],traces=[],sequence=null,options={},viewKey=null,viewLayer=null,cells=[],typeLabels=[],blockLabels=[],sublayerLabels=[],resumeVisible=false;
    const raf=requestFrame||requestAnimationFrame,caf=cancelFrame||cancelAnimationFrame;
    let inView=true;
    function cancelTick(){last=null;if(request)caf(request);request=0;}
    function scheduleTick(){if(running&&inView&&!request)request=raf(tick);}
    function stop(){running=false;cancelTick();}
    function start(){if(!current.steps.length)return;running=true;last=null;scheduleTick();}
    // Replacing offscreen guide/depth contents can briefly shrink the document
    // in WebKit, pulling a reader back up from the footer. Keep play intent intact.
    const pane=panel.closest?.('.architecture-pane');
    if(pane&&typeof IntersectionObserver!=='undefined'){
      new IntersectionObserver(([entry])=>{
        inView=entry.isIntersecting;
        if(inView)scheduleTick();else cancelTick();
      },{rootMargin:'160px 0px'}).observe(pane);
    }
    function bind(prepared){
      bindings=[];traces=[];
      for(const element of plane.querySelectorAll('[data-node], [data-junction], [data-edge]')){
        const type=element.dataset.node!==undefined?'nodes':element.dataset.junction!==undefined?'junctions':'edges';
        const key=element.dataset.node??element.dataset.junction??element.dataset.edge,step=current[type]?.[key];
        if(step===undefined)continue;
        const keys=type==='nodes'?['node:'+key]:type==='junctions'?['sum:'+key]:current.edgeOperations?.[key]||[];
        const groups=prepared?[...new Set(keys.map(k=>prepared.groups[k]).filter(k=>k!==undefined))]:[];
        const binding={element,step,groups};bindings.push(binding);
        if(type==='edges'){
          const path=element.tagName.toLowerCase()==='path'?element:element.querySelector('path');
          if(path){const trace=path.cloneNode(false);trace.removeAttribute('data-edge');trace.removeAttribute('marker-end');trace.removeAttribute('stroke-dasharray');trace.setAttribute('class','forward-trace');trace.setAttribute('pathLength','1');trace.setAttribute('aria-hidden','true');path.parentNode.appendChild(trace);traces.push({...binding,element:trace});}
        }
      }
      blockLabels=[...plane.querySelectorAll('[data-forward-block]')];
      sublayerLabels=[...plane.querySelectorAll('[data-sublayer-offset]')];
      runCells=prepared?.graph.hybridCells?[...plane.querySelectorAll('[data-hybrid-cell]')]:[];
    }
    let indexRows=[],activeIndex=null,activeStage=null,runCells=[],lastGuide='',lastDepth='';
    function paint(){
      const event=sequence?sequenceFrame(sequence,progress):null;
      if(event&&event.key!==viewKey){
        viewKey=event.key;const prepared=sequence.views[viewKey];current=prepared.base;
        plane.innerHTML=renderedViews[viewKey];bind(prepared);
        viewLayer=null;
      }
      if(event&&event.layer!==viewLayer){
        viewLayer=event.layer;
        if(sequence.kind!=='glm-loop')options.onVariant?.(viewKey.split('|')[0],event.layer);
      }
      for(const cell of runCells)cell.classList.toggle('is-current',event?.cell===+cell.dataset.hybridCell);
      const f=event?{index:event.stage,fraction:event.fraction,items:event.items,complete:event.complete}:frame(current,progress),started=progress>0||running;
      if (typeof window!=='undefined' && window.studyView?.model==='llama3' && ['attention','mlp'].includes(window.studyView.view)) {
        window.studyStep=Math.min(f.index,current.steps.length-1);
        window.studyTick?.(window.studyStep);
      }
      const state=b=>{
        if(f.complete)return 'done';
        if(event){if(!b.groups.includes(event.group))return b.groups.some(g=>event.done.includes(g))?'done':'pending';}
        return b.step<f.index?'done':b.step===f.index?'active':'pending';
      };
      plane.classList.toggle('forward-mode',started);plane.classList.toggle('forward-playing',running);
      for(const b of bindings){
        const s=state(b);for(const name of ['pending','active','done'])b.element.classList.toggle('forward-'+name,started&&s===name);
      }
      for(const b of traces){const s=state(b);b.element.style.strokeDashoffset=String(s==='done'?0:s==='active'?1-f.fraction:1);b.element.style.opacity=started&&s!=='pending'?'1':'0';}
      globalThis.window?.syncStudyWater?.();
      if(typeof window!=='undefined' && window.mathContext && window.onMathFrame){
        const ctx=window.mathContext;
        window.onMathFrame({ctx,g:event?sequence.views[event.key].graph:ctx.g,plan:current,event,f});
      }
      if(event)updateBlockLabels(event);
      if(indexRows.length&&event){
        const stage=indexRows[event.phase==='input'?0:event.phase==='output'?3:event.pass];
        const index=event.phase==='body'?stage?.querySelectorAll('[data-index-mode]')[event.layer]:null;
        if(activeStage!==stage){
          activeStage?.classList.remove('is-active');stage?.classList.add('is-active');activeStage=stage;
        }
        if(activeIndex!==index){
          activeIndex?.classList.remove('is-current');index?.classList.add('is-current');activeIndex=index;
        }
      }
      if(options.outline){
        const display=options.outline.paint(event,f);
        counter.hidden=false;counter.textContent=display.counter;
        status.textContent=display.info;
        slider.setAttribute('aria-valuetext',display.counter+' · '+display.info);
        slider.value=String(Math.round(progress*1000));slider.style.setProperty('--forward-progress',progress*100+'%');
        syncPlayback();
        return;
      }
      slider.value=String(Math.round(progress*1000));slider.style.setProperty('--forward-progress',progress*100+'%');
      const names=f.items.map(i=>i.label),label=names.slice(0,3).join(' + ')+(names.length>3?' + '+(names.length-3)+' more':'');
      const blockLabel=sequence?.views[viewKey]?.graph.blockLabel||'Residual block';
      const encoderDecoder=sequence?.kind==='encoder-decoder';
      const stackLabel=encoderDecoder?(event.stack==='encoder'?'Encoder':'Decoder'):event?.stack==='sublayer'?'Sublayer':blockLabel;
      const application=event&&sequence.inventory.applications?.[event.layer];
      const loopLabel=application?` · stored layer ${application.stored+1} · ${application.pass?'core pass '+application.pass+'/3':application.stored<6?'initial 6 layers (prelude)':'final 6 layers (coda)'}`:'';
      const layerLabel=sequence?.kind==='glm-loop'?(event.phase==='input'?'Initial 26 layers (prelude)':event.phase==='body'?`Core pass ${event.pass}/2 · layer ${event.layer+1}/28 · stored L${event.layer+27}`:event.phase==='gate'?`Core pass ${event.pass}/2 · 28/28 complete · damp gate ${event.pass}`:'Final 24 layers (coda) -> lmhead'):event?`${stackLabel} · ${event.layer+1}/${sequence.total}${loopLabel}`:'';
      status.textContent=event?(f.complete?'Output ready · restarting':`${layerLabel} · ${label}`):!started?'Ready · '+current.steps.length+' stages':f.complete?'Output ready':`Stage ${f.index+1} / ${current.steps.length} · ${label}`;
      if(counter){counter.hidden=false;counter.textContent=layerLabel||'Forward pass';}
      if(guide){const html=options.readFormula?'':guideHTML(sequence,event,f);if(lastGuide!==html){lastGuide=html;guide.innerHTML=html;guide.hidden=!html;}}
      if(depth){const html=options.readFormula?options.readFormula(f.items):event&&renderDepth?renderDepth(options.depthTopology,event,sequence):'';if(lastDepth!==html){lastDepth=html;depth.innerHTML=html;depth.hidden=!html;}}
      if(event){
        const jointStage=current.nodes['attention-ffn'];
        const attnStage=jointStage??current.nodes.attention??current.nodes.mamba??-1,ffnStage=jointStage??current.nodes.ffn??current.nodes.moe??Infinity;
        for(const cell of cells){
          const i=+cell.dataset.forwardLayer,row=cell.dataset.forwardBar;
          let done=event.phase==='output'||event.phase==='bridge'||f.complete||i<event.layer;
          let active=event.phase==='body'&&i===event.layer;
          if(i===event.layer&&event.phase==='body'&&!sequence.inventory.modules){
            if(row==='attention'&&ffnStage>attnStage&&event.stage>=ffnStage){done=true;active=false;}
            if(row==='ffn'&&event.stage<ffnStage)active=false;
          }
          if(event.phase==='input'){done=false;active=false;}
          cell.classList.toggle('is-done',done);cell.classList.toggle('is-current',active);cell.setAttribute('aria-current',active?'step':'false');
        }
        for(const tag of typeLabels){const values=barRows(sequence.inventory).find(([key])=>key===tag.dataset.barType)?.[2];tag.textContent=barTypeLabel(values?.[event.layer],!!sequence.inventory.modules||sequence.inventory.attention.includes('DeltaNet'))||'';}
      }
      slider.setAttribute('aria-valuetext',status.textContent);
      syncPlayback();
    }
    function updateBlockLabels(event){
      const encoderDecoder=sequence.kind==='encoder-decoder';
      const stackLabel=event.stack==='sublayer'?'Sublayer':sequence.views[viewKey].graph.blockLabel||'Residual block';
      // A reused drawing can represent many layers. Beam counts the embedding as state 1.
      for(const tag of sublayerLabels){
        const layer=event.group===1?event.layer+1:event.done.includes(1)?sequence.total:1;
        const label=`n = ${2*layer+Number(tag.dataset.sublayerOffset)} in this layer`;
        if(tag.textContent!==label)tag.textContent=label;
      }
      for(const tag of blockLabels){
        const block=Number(tag.dataset.forwardBlock),group=1+block*2;
        if(sequence.kind==='glm-loop'){
          const pass=block+1,count=event.pass>pass||event.phase==='output'?28:event.pass===pass?(event.phase==='input'?0:event.phase==='body'?event.layer+1:28):0;
          tag.textContent=Number(tag.dataset.forwardLine)>0?'':`Pass ${pass} / 2 · core layer ${count} / 28`;
          continue;
        }
        const count=event.group===group?event.layer+1:event.done.includes(group)?sequence.total:1;
        const name=encoderDecoder?(block===0?'Encoder':'Decoder'):stackLabel;
        tag.textContent=Number(tag.dataset.forwardLine)>0?'':`${name} · ${count}/${sequence.total}`;
      }
    }
    function tick(now){
      request=0;if(!running)return;
      if(last!==null){progress+=Math.min(100,Math.max(0,now-last))*Number(speed.value||1)/(options.outline&&sequence?(sequence.kind==='glm-loop'?2:1)*sequence.total*1100:sequence?.duration||current.steps.length*650);if(progress>=1)progress%=1;}
      last=now;paint();scheduleTick();
    }
    play.addEventListener('click',()=>{if(!current.steps.length)return;if(running)stop();else{if(progress===1)progress=0;start();}paint();});
    reset.addEventListener('click',()=>{progress=0;last=null;paint();});
    slider.addEventListener('input',()=>{stop();progress=Number(slider.value)/1000;paint();});
    function step(direction){
      if(!current.steps.length)return;stop();
      if(options.outline&&sequence){
        const stops=options.outline.stops;
        const index=stops.findLastIndex(t=>t<=progress+.000001);
        progress=stops[Math.min(stops.length-1,Math.max(0,index+direction))];
      }else if(sequence){const event=sequenceFrame(sequence,progress),index=sequence.events.findIndex(e=>e.start===event.start),target=sequence.events[Math.max(0,Math.min(sequence.events.length-1,index+direction))];progress=(target.start+.001)/sequence.duration;}
      else progress=(Math.max(0,Math.min(current.steps.length-1,frame(current,progress).index+direction))+.001)/current.steps.length;
      paint();
    }
    previous?.addEventListener('click',()=>step(-1));next?.addEventListener('click',()=>step(1));
    function jump(key){
      if(!options.outline||!Number.isInteger(key))return;
      stop();progress=options.outline.jump(key,current.steps.length);paint();
    }
    bars?.addEventListener('click',event=>{
      const button=event.target.closest('[data-flow-start]');
      if(!button||!options.outline)return;
      jump(Number(button.dataset.flowStart));
    });
    // Both toolbars drive the same playback clock and step through the same stops.
    const local=id=>panel.ownerDocument?.getElementById('attnres-'+id);
    const localPlay=local('play'),localSpeed=local('speed');
    const localBack=local('previous'),localStep=local('next');
    localBack?.addEventListener('click',()=>previous.click());
    localPlay?.addEventListener('click',()=>play.click());
    localStep?.addEventListener('click',()=>next.click());
    if(localSpeed){
      localSpeed.replaceChildren(...Array.from(speed.options,opt=>opt.cloneNode(true)));
      localSpeed.value=speed.value;
      localSpeed.addEventListener('change',()=>{speed.value=localSpeed.value;});
      speed.addEventListener('change',()=>{localSpeed.value=speed.value;});
    }
    function syncPlayback(){
      const label=running?'Pause':'Play',pressed=String(running);
      if(play.textContent!==label)play.textContent=label;
      play.setAttribute('aria-pressed',pressed);
      if(!localPlay)return;
      if(localPlay.textContent!==label)localPlay.textContent=label;
      if(localPlay.getAttribute('aria-pressed')!==pressed)localPlay.setAttribute('aria-pressed',pressed);
      if(localPlay.disabled!==play.disabled){
        localPlay.disabled=play.disabled;localBack.disabled=previous.disabled;
        localStep.disabled=next.disabled;localSpeed.disabled=speed.disabled;
      }
    }
    // Reuse the timeline so both playback modes stop at the same read.
    function seekAttnRes(event){
      const button=event.target.closest('[data-mini-seek],[data-k3-seek],[data-ink-seek]');
      if(!button||!sequence)return;
      const step=Number(button.dataset.miniSeek??button.dataset.k3Seek??button.dataset.inkSeek);
      if(!Number.isInteger(step)||step<0||step>sequence.total*2)return;
      const focus=button.dataset.inkSeek!=null?'[data-ink-seek="'+step+'"]':button.dataset.k3Seek!=null?'[data-k3-seek="'+step+'"]':
        (button.closest('.mt-reads')?'.mt-reads':button.closest('.mt-jumps')?'.mt-jumps':'.mt-steps')+' [data-mini-seek="'+step+'"]';
      const target=sequence.events.find(e=>step===sequence.total*2?
        e.phase==='output'&&e.items.some(i=>i.node==='final-attnres'):
        e.phase==='body'&&e.layer===Math.floor(step/2)&&e.items.some(i=>i.node===(step%2?'attnres1':'attnres0')));
      if(!target)return;
      stop();progress=(target.start+.001)/sequence.duration;paint();
      if(event.detail===0)event.currentTarget.querySelector(focus)?.focus({preventScroll:true});
    }
    panel.ownerDocument?.getElementById('flow-depth')?.addEventListener('click',seekAttnRes);
    depth?.addEventListener('click',seekAttnRes);
    function seekDepth(event){
      const target=event.target.closest('[data-depth-layer]');
      if(!target||!sequence||(event.type==='keydown'&&!['Enter',' '].includes(event.key)))return;
      const next=sequence.events.find(e=>e.phase==='body'&&e.layer===Number(target.dataset.depthLayer)&&e.stack===target.dataset.depthStack);
      if(next){event.preventDefault();stop();progress=(next.start+.001)/sequence.duration;paint();}
    }
    depth?.addEventListener('click',seekDepth);depth?.addEventListener('keydown',seekDepth);
    motion?.addEventListener('change',()=>{if(motion.matches){stop();paint();}});
    if(typeof window!=='undefined')window.seekModelEquation=function(step,keys){
      if(!current?.steps.length||step<0)return;
      if(sequence){
        const here=sequenceFrame(sequence,progress);
        const available=sequence.events.filter(e=>e.key===here.key&&e.stage===step&&e.items.some(op=>keys.includes(op.node??'*'+op.junction)));
        const target=available.find(e=>e.layer===here.layer)||available[0];if(!target)return;
        progress=(target.start+.96*(target.end-target.start))/sequence.duration;
      }else progress=(step+.96)/current.steps.length;
      stop();paint();
    };
    function setGraph(g,config={}){
      stop();progress=0;bindings=[];traces=[];sequence=null;viewKey=null;viewLayer=null;options=config;resumeVisible=false;plane.classList.toggle('forward-mode',false);plane.classList.toggle('forward-playing',false);
      lastGuide=lastDepth='';
      panel.hidden=!g;if(guide){guide.innerHTML='';guide.hidden=true;}if(depth){depth.innerHTML='';depth.hidden=true;}if(!g)return;
      current=options.disabled?{steps:[],reason:'Playback is unavailable for a component summary with unresolved wiring.'}:plan(g);
      if(!options.disabled)sequence=options.sequence||null;
      panel.classList?.toggle('model-sequence',!!sequence);
      panel.classList?.toggle('loop-counter',sequence?.kind==='glm-loop'||!!sequence?.inventory.applications);
      panel.classList?.toggle('application-counter',!!sequence?.inventory.applications&&!options.outline);
      renderedViews=sequence?renderSequenceViews(sequence,options.renderGraph):{};
      if(sequence)current=sequence.views[sequence.events[0].key].base;
      if(sequence&&!((options.outline||g.claPair||g.decoderSchedule)&&options.startLayer===0)&&(Number.isInteger(options.startLayer)||options.startVariant)){
        const start=sequence.events.find(e=>e.phase==='body'&&(Number.isInteger(options.startLayer)?e.layer===options.startLayer:e.key.split('|')[0]===options.startVariant));
        // Stay inside the requested event despite floating-point roundoff at its boundary.
        if(start)progress=(start.start+.001)/sequence.duration;
      }
      if(Number.isFinite(options.resumeAt))progress=options.resumeAt;
      const available=current.steps.length>0;play.disabled=reset.disabled=slider.disabled=speed.disabled=!available;
      if(previous)previous.disabled=!available;if(next)next.disabled=!available;
      // The layer bars already show the schedule, counts and any assumed ratio.
      scope.textContent='';
      if(!available)scope.textContent=current.reason;
      else if(g.hybridCells)scope.textContent='M2 = Mamba-2 · GQA = global attention · MoE = LatentMoE. Each cell is one residual update.';
      else if(sequence?.kind==='glm-loop')scope.textContent='Initial 26 -> core 28 -> damp gate 1 -> same core 28 -> damp gate 2 -> final 24.';
      else if(sequence?.kind==='encoder-decoder')scope.textContent=(g.playbackScope==='topology'?'Topology only · ':'')+'Encoder -> Decoder -> LM head.';
      else if(sequence?.inventory.ffn.includes('FFN')&&sequence.inventory.ffn.includes('MoE'))scope.textContent='Expert routing happens within each MoE layer.';
      if(bars){bars.innerHTML=options.hideLayerBars?'':barsHTML(options.inventory);bars.hidden=!!options.hideLayerBars||!options.inventory?.n;cells=[...bars.querySelectorAll('[data-forward-layer]')];typeLabels=[...bars.querySelectorAll('[data-bar-type]')];}
      if(options.outline){
        bars.hidden=!options.outline.controls;bars.innerHTML=options.outline.controls;
        cells=[];typeLabels=[];blockLabels=[];
        scope.textContent='Choose a stage or drag the slider. Select a module to inspect it.';
      }else if(!sequence)bind();
      scope.hidden=!scope.textContent;
      indexRows=[];activeIndex=activeStage=null;
      if(bars&&sequence?.kind==='glm-loop'){
        bars.hidden=false;bars.innerHTML=(options.outline?.controls||'')+glmIndexBars();
        indexRows=[...bars.querySelectorAll('[data-index-stage]')];
        cells=[];typeLabels=[];
      }
      if(available&&!motion?.matches&&options.autoplay!==false)start();
      paint();if(!available)status.textContent='Forward pass not mapped';
    }
    function currentCoreIndex(){
      const event=sequence?.kind==='glm-loop'?sequenceFrame(sequence,progress):null;
      return event?.phase==='body'?26+event.layer:26;
    }
    return {setGraph,jump,currentCoreIndex,position:()=>progress,isPlaying:()=>running||resumeVisible,pause(){stop();paint();},visibility(hidden){if(hidden){resumeVisible=running;stop();}else if(resumeVisible){resumeVisible=false;start();}paint();}};
  }
  return {plan,frame,canPlay,variantFor,routeLayer,profileAtLayer,layerViews,layerGroups,modelSequence,glmLoopSequence,sequenceFrame,barRows,barsHTML,loopSnapshot,guideHTML,renderSequenceViews,mount};
});
