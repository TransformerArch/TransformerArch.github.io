/* Depth units, source availability and cache provenance; not measured attention weights. */
(function(root,factory){const api=factory(typeof module==='object'&&module.exports?require('./residual_depth_flow.js'):root.ResidualDepthFlow);if(typeof module==='object'&&module.exports)module.exports=api;else root.ModelEvolutionDepth=api;})(typeof globalThis!=='undefined'?globalThis:this,function(depthFlow){
  'use strict';
  const esc=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
  function topology(profile,inventory){
    if(!inventory?.n)return null;
    const units=[],groups=[],encoder=profile.kind==='encoder-decoder'||profile.encoderDecoder;
    const add=(indices,stack,parts,application)=>units.push({index:units.length,indices,stack,parts,application});
    if(inventory.modules){
      let pending=[];
      inventory.modules.forEach((type,i)=>{pending.push(i);if(['FFN','MoE'].includes(type)){add(pending,'sublayer',pending.map(j=>inventory.modules[j]));pending=[];}});
      if(pending.length)add(pending,'sublayer',pending.map(j=>inventory.modules[j]));
    }else for(const stack of encoder?['encoder','decoder']:['decoder'])for(let i=0;i<inventory.n;i++)add([i],stack,[inventory.attention[i],inventory.ffn[i]],inventory.applications?.[i]);
    const blockSize=profile.depthAggregation?.layersPerBlock,attnres=!!blockSize;
    if(attnres){
      for(let start=0;start<units.length;start+=blockSize){
        const end=Math.min(start+blockSize,units.length),a=units[start].application;
        groups.push({index:groups.length,start,end,label:a?(a.pass?`Core ${a.stored<12?'A':'B'} · pass ${a.pass}`:a.stored<6?'Initial 6':'Final 6'):`Block ${groups.length+1}`,range:`${start+1}-${end}`});
      }
    }else if(encoder){for(const stack of ['encoder','decoder']){const selected=units.filter(u=>u.stack===stack);groups.push({index:groups.length,start:selected[0].index,end:selected.at(-1).index+1,label:stack==='encoder'?'Encoder':'Decoder'});}}
    else groups.push({index:0,start:0,end:units.length,label:inventory.modules?'Mamba / attention + FFN depth units':'Full decoder blocks'});
    return {units,groups,attnres,blockSize,loop:profile.loop,hybrid:!!inventory.modules,encoder,kvSources:profile.focusModule==='hunyuanlarge'?units.map((_,i)=>i+1-i%2):profile.kvSharing?.sourceLayerNumbers,kvStage:profile.stage,variant:profile.decoderVariant||profile.focusModule};
  }
  function snapshot(top,event,sequence){
    if(!top||!event)return null;
    const unit=top.units.find(u=>u.stack===event.stack&&u.indices.includes(event.layer))||top.units.find(u=>u.indices.includes(event.layer));
    if(!unit)return null;
    const output=event.phase==='output'||event.complete,group=top.groups.find(g=>unit.index>=g.start&&unit.index<g.end);
    const events=sequence.events.filter(e=>e.stack===unit.stack&&e.phase==='body'&&unit.indices.includes(e.layer));
    const at=events.findIndex(e=>e.start===event.start),progress=output?1:at<0?0:Math.round((at+event.fraction)/Math.max(1,events.length)*20)/20;
    const state={unit,group,output,progress,reading:false,sources:[],messages:[],activeGroups:[],sourceLayer:null};
    if(top.kvSources){state.sourceLayer=top.kvSources[event.layer];state.reusesKV=state.sourceLayer!==event.layer+1;}
    if(!top.attnres)return state;
    let eligible=top.groups.filter(g=>g.index<=group.index);
    if(top.loop){
      const bank=depthFlow.miniBanks(group.index,true);
      eligible=bank.groups.map(i=>top.groups[i]);
      state.messages=bank.messages.map(i=>top.groups[i]);
    }
    const prepared=sequence.views[event.key],ffnRead=prepared?.base.nodes.attnres1;
    const afterAttention=event.phase==='body'&&ffnRead!==undefined&&event.stage>=ffnRead;
    const hasPartial=output||unit.index>group.start||afterAttention;
    state.activeGroups=eligible.filter(g=>g.index<group.index||hasPartial).map(g=>g.index);
    state.sources=[{id:'embedding',label:'Embedding'},...eligible.filter(g=>state.activeGroups.includes(g.index)).map(g=>({id:'group-'+g.index,label:g.label+(g.index===group.index&&!output?' · partial sum':' · sum'),group:g.index}))];
    state.afterAttention=afterAttention;state.writing=event.items.some(i=>i.junction!==undefined);
    state.reading=event.items.some(i=>/^attnres\d$|^final-attnres$/.test(i.node||''));
    state.mixing=event.items.some(i=>/^attnres[01]-shape-/.test(i.node||''));
    state.direct=unit.index===0&&!afterAttention&&!output;
    state.readName=output?'Final read':afterAttention?'FFN / MoE read':'Attention read';
    state.queries=['inkling2','inkling2mini'].includes(top.variant)&&!afterAttention&&!output&&sequence.inventory.attention[event.layer]==='GA'?3:1;
    return state;
  }
  // Repeated rows share parameters, not activations. Keep the two message
  // sources visually distinct from this pass's available depth sources.
  function miniLoopMap(top,s){
    const parts=[],rowY=[8,66,66,132,132,198,198,264];
    const bx=i=>i===0||i===7?263:i%2?148:423;
    for(let pass=1;pass<=3;pass++){
      const y=rowY[2*pass-1];
      parts.push(`<text x="12" y="${y+21}" class="mini-pass-label">Pass ${pass}/3</text><path class="mini-order-wire" d="M 393 ${y+25} H 417"/>`);
    }
    for(const g of top.groups){
      const i=g.index,x=bx(i),y=rowY[i],a=top.units[g.start].application;
      const read=s.activeGroups.includes(i),message=s.messages.some(m=>m.index===i),current=i===s.group.index;
      const label=i===0?'Initial 6 layers (prelude)':i===7?'Final 6 layers (coda)':a.stored<12?'Core A · layers 7–12':'Core B · layers 13–18';
      parts.push(`<g class="mini-depth-block${current?' is-current':''}${read?' is-source':''}${message?' is-message':''}" data-depth-group="${i}"><rect x="${x}" y="${y}" width="245" height="51" rx="5"/><text x="${x+122.5}" y="${y+15}" text-anchor="middle">${label}</text>`);
      for(let n=g.start;n<g.end;n++){
        const u=top.units[n],cx=x+9+(n-g.start)*38,active=n===s.unit.index,done=s.output||n<s.unit.index;
        const name=`Stored layer ${u.application.stored+1}${a.pass?' · pass '+a.pass:''} · application ${n+1}/48`;
        parts.push(`<g class="depth-unit${active?' is-current':''}${done?' is-done':''}" data-depth-layer="${u.indices[0]}" data-depth-stack="decoder" role="button" tabindex="0" aria-label="${esc(name)}"><title>${esc(name)}</title><rect x="${cx}" y="${y+25}" width="34" height="17" rx="2"/>${active?`<rect class="depth-unit-fill" x="${cx}" y="${y+25}" width="${34*s.progress}" height="17"/>`:''}<text x="${cx+17}" y="${y+37}" text-anchor="middle">${u.application.stored+1}</text></g>`);
      }
      parts.push('</g>');
    }
    return `<div class="depth-flow-scroll"><svg class="depth-map mini-depth-map" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 720 322" role="group" aria-label="Three passes reuse the same core weights; select a stored layer in its pass">${parts.join('')}</svg></div><div class="mini-depth-legend"><span>Blue · current-pass sources</span><span>Dashed green · previous-pass messages</span><span>Orange · executing block</span></div><p class="depth-caption">The same Core A / B weights run in all three rows. Each pass restores the prelude state; only the previous pass supplies messages. Select a layer to inspect its reads and write below.</p>`;
  }
  // Both the paired model view and operation playback read the same eligible sources.
  // Inkling 2 Mini. Official looping design and Goodfire Figs. 2–3 (HTML).
  // Block states hold branch outputs. A read or a gated message is never a write.
  function miniTrace(top,s,spec){
    const {group,unit,output}=s, first=top.units[group.start].application.stored+1;
    const size=group.end-group.start, total=size*2;
    const before=output?total:2*(unit.index-group.start)+Number(s.afterAttention);
    const written=before+Number(!output&&s.writing);
    const sub=n=>String(n).replace(/\d/g,d=>'₀₁₂₃₄₅₆₇₈₉'[d]);
    const label=i=>i===0?'Prelude':i===7?'Coda':'Core '+(i%2?'A':'B')+sub(Math.ceil(i/2));
    const term=n=>(n%2?'M':'A')+sub(first+Math.floor(n/2));
    function partial(count){
      if(!count)return '0';
      const pairs=Math.floor(count/2),pair=i=>'('+term(i*2)+'+'+term(i*2+1)+')';
      const pieces=pairs<=3?Array.from({length:pairs},(_,i)=>pair(i)):[pair(0),'…',pair(pairs-1)];
      if(count%2)pieces.push(term(count-1));
      return pieces.join(' + ');
    }
    const jumps=[1,2,3].map(pass=>{
      const i=top.units.findIndex(u=>u.application.pass===pass&&u.application.stored===15);
      return [i*2,'Pass '+pass,'Layer 16 in pass '+pass];
    });
    jumps.push([top.groups[7].start*2,'Coda','First coda layer'],[top.units.length*2,'Final','Final depth read']);
    const shortcuts=jumps.map(([step,name,hint])=>`<button type="button" data-mini-seek="${step}" title="${hint}" aria-label="${hint}" aria-pressed="${step===group.start*2+before}">${name}</button>`).join('');
    const columns=Array.from({length:size},(_,k)=>{
      const buttons=[0,1].map(j=>{
        const pos=k*2+j,active=pos===before,step=group.start*2+pos;
        return `<button type="button" data-mini-seek="${step}" class="${pos<written?'in-sum':''}" aria-pressed="${active}" aria-label="Layer ${first+k} · ${j?'MoE':'attention'}${pos<written?' · included in P':''}">${j?'M':'A'}</button>`;
      }).join('');
      return `<div><span>L${first+k}</span><div>${buttons}</div></div>`;
    }).join('');
    const depth=s.sources.map(v=>v.id==='embedding'?'Emb':v.group===group.index&&!output?'P':label(v.group));
    const past=s.messages.map(g=>label(g.index)), pass=unit.application.pass;
    const destination=group.index===0?'Each pass starts from the embedding and prelude.':
      group.index===7?'Only the last pass supplies core sums to the coda.':
      pass===3?'Both pass 3 sums enter the coda’s depth read.':
      `Both pass ${pass} sums supply messages to Core A and B in pass ${pass+1}.`;
    const message=past.length?`${past.join(' · ')} → ${s.afterAttention?'MoE gate':'Q / K / V gates'}`:
      output?'No message gate at readout.':group.index===7?'No cross-loop gate in the coda.':
      pass===1?'Pass 1 has no earlier core sums.':'The prelude runs once.';
    const rule=output?'Final read · no further write':
      s.writing?`P′ = P + ${term(before)}${written===total?' · save '+label(group.index):''}`:
      `Next write · P′ = P + ${term(before)}`;
    return `<section class="mini-trace" data-mini-count="${written}" aria-label="Inkling 2 Mini · partial sum and cross-loop messages">
      <div class="mt-top"><strong>${written===total?'Block sum':'Partial sum'} P</strong><span>${written} / ${total} outputs</span></div>
      <div class="mt-steps" role="group" aria-label="Inspect a sublayer">${columns}</div>
      <div class="mt-key">A = attention · M = MoE · amber = in P</div>
      <div class="mt-formula">P${s.writing&&!output?'′':''} = ${partial(written)}</div>
      <div class="mt-rule">${rule}</div>
      <div class="mt-read"><b>Depth</b><span>${depth.join(' · ')} → ${output?'lmhead':s.direct?'direct':spec.queries===3?'hQ, hK, hV':'h'}</span></div>
      <div class="mt-read mt-prev"><b>${past.length?'Pass '+(pass-1):'Message'}</b><span>${message}</span></div>
      <div class="mt-out">${destination}</div>
      <div class="mt-jumps" role="group" aria-label="Compare layer 16 across passes or jump to the coda">
        <span>Try L16</span>${shortcuts}
      </div>
    </section>`;
  }

  function readoutHTML(top,event,sequence,s=snapshot(top,event,sequence)){
    if(!s||!top.attnres)return '';
    const mini=top.variant==='inkling2mini';
    const short=g=>g===0?'Prelude':g===7?'Coda':g%2?'Core A':'Core B';
    const spec={sources:s.sources.map(v=>({...v,short:v.id==='embedding'?'Embedding':v.group===s.group.index&&!s.output?'Current P':mini?short(v.group):`B${v.group+1} sum`,partial:v.group===s.group.index&&!s.output})),final:s.output,direct:s.direct,queries:s.queries,normalizedValues:['inkling2','inkling2mini'].includes(top.variant),operation:mini?(s.afterAttention?'MoE':sequence.inventory.attention[event.layer]):s.afterAttention?'FFN / MoE':'Attention / token mixer',readName:s.readName,reading:s.reading,writing:s.writing,mixing:s.mixing,afterAttention:s.afterAttention,pass:s.unit.application?.pass,messages:s.messages.map(g=>({id:'group-'+g.index,label:g.label,short:short(g.index)+' · pass '+(s.unit.application.pass-1)}))};
    // The final read omits the write path. Retain its space through the restart.
    spec.canvasHeight=mini?408:244;
    return mini?miniTrace(top,s,spec)+depthFlow.loopBlockReadWrite(spec):depthFlow.blockReadWrite(spec);
  }
  function render(top,event,sequence){
    const s=snapshot(top,event,sequence);if(!s)return '';
    const W=720,left=8,span=W-16,cell=span/top.units.length,cy=58,ch=18;
    const x=i=>left+i*cell,center=i=>x(i)+cell/2;
    const groupBoxes=top.groups.map(g=>{
      const active=g.index===s.group.index,read=s.activeGroups.includes(g.index);
      const cx=(x(g.start)+x(g.end))/2,kvMap=top.variant==='mistral4'&&top.kvSources;
      return `<g class="depth-group${active?' is-current':''}${read?' is-source':''}" data-depth-group="${g.index}"><rect x="${x(g.start)+1}" y="28" width="${cell*(g.end-g.start)-2}" height="58" rx="4"/><text x="${kvMap?x(g.start)+6:cx}" y="40" text-anchor="${kvMap?'start':'middle'}">${esc(g.label)}</text>${top.attnres?`<text x="${cx}" y="52" text-anchor="middle">${g.range}</text>`:''}</g>`;
    }).join('');
    const cells=top.units.map(u=>{
      const current=u.index===s.unit.index,done=s.output||u.index<s.unit.index,source=s.reusesKV&&u.indices.includes(s.sourceLayer-1),width=Math.max(1,cell-2),a=u.application;
      const label=`${top.hybrid?'Depth unit':'Layer'} ${u.index+1} · ${u.parts.join(' + ')}${top.hybrid?' · sublayers '+(u.indices[0]+1)+'-'+(u.indices.at(-1)+1):''}${a?` · stored layer ${a.stored+1}${a.pass?' · pass '+a.pass:''}`:''}`;
      return `<g class="depth-unit${current?' is-current':''}${done?' is-done':''}${source?' is-kv-source':''}" role="button" tabindex="0" data-depth-layer="${u.indices[0]}" data-depth-stack="${u.stack}" aria-label="${esc(label)}"><title>${esc(label)}</title><rect x="${x(u.index)+1}" y="${cy}" width="${width}" height="${ch}" rx="1"/>${current?`<rect class="depth-unit-fill" x="${x(u.index)+1}" y="${cy}" width="${width*s.progress}" height="${ch}" rx="1"/>`:''}</g>`;
    }).join('');
    let kv='';
    if(top.variant==='mistral4'&&top.kvSources){
      // Show the fixed sharing topology before the source/receivers execute.
      // Draw each common trunk once, so overlapping future routes stay faint.
      const targetsBySource=new Map();
      top.kvSources.forEach((source,i)=>{
        if(source===i+1)return;
        if(!targetsBySource.has(source))targetsBySource.set(source,[]);
        targetsBySource.get(source).push(i);
      });
      for(const [source,targets] of targetsBySource){
        const sx=center(source-1),last=center(targets.at(-1));
        kv+=`<g class="depth-kv-network" data-depth-kv-source="${source}"><title>YOCO · layer ${source} supplies the normalized KV latent</title><path class="depth-kv-wire" d="M ${sx} 55 V 17 H ${last}"/>${targets.map(i=>{const tx=center(i);return `<g data-depth-kv-target="${i+1}"><title>Layer ${source} KV -> layer ${i+1}</title><path class="depth-kv-wire" d="M ${tx} 17 V 55"/><path class="depth-kv-arrow" d="M ${tx-3} 50 L ${tx} 55 L ${tx+3} 50"/></g>`;}).join('')}</g>`;
      }
      if(targetsBySource.size)kv+='<text class="depth-kv-label" x="8" y="19">YOCO · shared KV connections</text>';
    }
    if(s.reusesKV){const sx=center(s.sourceLayer-1),tx=center(s.unit.index);kv+=`<g class="depth-kv-active" data-depth-kv-active="${event.layer+1}"><path class="depth-kv-wire" d="M ${sx} 55 L ${sx} 17 L ${tx} 17 L ${tx} 55"/><path class="depth-kv-arrow" d="M ${tx-3} 50 L ${tx} 55 L ${tx+3} 50"/></g>`;}
    const complete=s.output?top.units.length:s.unit.index+1;
    const title=top.encoder?`${event.stack==='encoder'?'Encoder':'Decoder'} ${event.layer+1}/${sequence.total}`:`${top.hybrid?'Unit':'Layer'} ${complete}/${top.units.length}`;
    let readout='';
    if(top.attnres){
      readout=readoutHTML(top,event,sequence,s);
    }else if(top.kvSources)readout=`<div class="depth-kv-read"><strong>${s.reusesKV?`L${s.sourceLayer} KV -> L${event.layer+1}`:`L${event.layer+1} produces its own KV`}</strong><span>${s.reusesKV?top.variant==='hunyuanlarge'?'CLA · projected K/V before RoPE':(top.kvStage==='initial'&&event.layer+1<40?'CLA':'YOCO')+' · normalized KV latent':''}</span></div>`;
    const note=top.attnres?`Each group contains up to ${top.blockSize} layers. Before each sublayer: mix completed sums + the current partial sum + embedding. After it: add its output to the current sum. Blue shows available sources, not softmax weights.`:top.hybrid?'One cell groups the mixers through the next FFN / MoE in the released order. No depth softmax.':top.kvSources?(top.variant==='mistral4'?'Faint dashed lines: YOCO connections. Dark blue: current KV read. ':'')+'Blue outline: KV source. One cell = attention + FFN / MoE. Layer numbers are 1-based.':'One cell = a complete layer, including attention and FFN / MoE. No depth softmax.';
    const map=top.variant==='inkling2mini'?miniLoopMap(top,s):`<svg class="depth-map" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 720 94" role="group" aria-label="${esc('Depth propagation · '+title)}">${groupBoxes}${kv}${cells}</svg>`;
    return `<div class="depth-heading"><strong>Depth propagation</strong><span>${title}</span></div>${map}${readout}<p class="depth-caption">${note}</p>`;
  }
  return {topology,snapshot,render,readoutHTML};
});
