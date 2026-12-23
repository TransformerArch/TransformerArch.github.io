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
    return {units,groups,hiddenSize:profile.hiddenSize,attnres,blockSize,loop:profile.loop,hybrid:!!inventory.modules,encoder,kvSources:profile.focusModule==='hunyuanlarge'?units.map((_,i)=>i+1-i%2):profile.kvSharing?.sourceLayerNumbers,kvStage:profile.stage,variant:profile.decoderVariant||profile.focusModule};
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
    const prepared=sequence.views[event.key],ffnRead=prepared?.base.nodes.attnres1;
    const afterAttention=event.phase==='body'&&ffnRead!==undefined&&event.stage>=ffnRead;
    state.writing=event.items.some(i=>i.junction!==undefined);
    state.reading=event.items.some(i=>/^attnres\d$|^final-attnres$/.test(i.node||''));
    state.mixing=event.items.some(i=>/^attnres[01]-shape-/.test(i.node||''));
    return depthSources(top,state,afterAttention);
  }
  function depthSources(top,state,afterAttention){
    const {unit,group,output}=state;
    let eligible=top.groups.filter(g=>g.index<=group.index);
    if(top.loop){
      const bank=depthFlow.miniBanks(group.index,true);
      eligible=bank.groups.map(i=>top.groups[i]);
      state.messages=bank.messages.map(i=>top.groups[i]);
    }
    const hasPartial=output||unit.index>group.start||afterAttention;
    state.activeGroups=eligible.filter(g=>g.index<group.index||hasPartial).map(g=>g.index);
    state.sources=[{id:'embedding',label:'Embedding'},...eligible.filter(g=>state.activeGroups.includes(g.index)).map(g=>({id:'group-'+g.index,label:g.label+(g.index===group.index&&!output?' · partial sum':' · sum'),group:g.index}))];
    state.afterAttention=afterAttention;
    state.direct=unit.index===0&&!afterAttention&&!output;
    state.readName=output?'Final read':afterAttention?'FFN / MoE read':'Attention read';
    state.queries=['inkling2','inkling2mini'].includes(top.variant)&&!afterAttention&&!output&&unit.parts[0]==='GA'?3:1;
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
      const label=i===0?'Initial 6 layers (prelude)':i===7?'Final 6 layers (coda)':a.stored<12?'Core A · L7–12 · 1 AttnRes block':'Core B · L13–18 · 1 AttnRes block';
      parts.push(`<g class="mini-depth-block${current?' is-current':''}${read?' is-source':''}${message?' is-message':''}" data-depth-group="${i}"><rect x="${x}" y="${y}" width="245" height="51" rx="5"/><text x="${x+122.5}" y="${y+15}" text-anchor="middle">${label}</text>`);
      for(let n=g.start;n<g.end;n++){
        const u=top.units[n],cx=x+9+(n-g.start)*38,active=n===s.unit.index,done=s.output||n<s.unit.index;
        const name=`Stored layer ${u.application.stored+1}${a.pass?' · pass '+a.pass:''} · application ${n+1}/48`;
        parts.push(`<g class="depth-unit${active?' is-current':''}${done?' is-done':''}" data-depth-layer="${u.indices[0]}" data-depth-stack="decoder" role="button" tabindex="0" aria-label="${esc(name)}"><title>${esc(name)}</title><rect x="${cx}" y="${y+25}" width="34" height="17" rx="2"/>${active?`<rect class="depth-unit-fill" x="${cx}" y="${y+25}" width="${34*s.progress}" height="17"/>`:''}<text x="${cx+17}" y="${y+37}" text-anchor="middle">${u.application.stored+1}</text></g>`);
      }
      parts.push('</g>');
    }
    return `<div class="depth-flow-scroll"><svg class="depth-map mini-depth-map" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 720 322" role="group" aria-label="Three passes reuse the same core weights. Select a stored layer in its pass.">${parts.join('')}</svg></div><div class="mini-depth-legend"><span>Depth-wise AttnRes · current pass</span><span>Cross-loop attention · previous pass</span><span>Executing block</span></div><p class="depth-caption">All three passes share the Core A and B weights. Each pass starts from the embedding and prelude. Select a layer to inspect its reads and write.</p>`;
  }
  // Both the paired model view and operation playback read the same eligible sources.
  // Inkling 2 Mini. Official looping design and Goodfire Figs. 2–3 (HTML).
  // Block states hold branch outputs. A read or a gated message is never a write.
  function miniTrace(top,s,spec,items){
    const {group,unit,output}=s, first=top.units[group.start].application.stored+1;
    const size=group.end-group.start, total=size*2;
    const before=output?total:2*(unit.index-group.start)+Number(s.afterAttention);
    const written=before+Number(!output&&s.writing);
    const sub=n=>String(n).replace(/\d/g,d=>'₀₁₂₃₄₅₆₇₈₉'[d]);
    const label=miniGroupName;
    const term=n=>(n%2?'M':'A')+sub(first+Math.floor(n/2));
    function partial(count){
      if(!count)return '0';
      const pairs=Math.floor(count/2),pair=i=>'('+term(i*2)+'+'+term(i*2+1)+')';
      const pieces=pairs<=3?Array.from({length:pairs},(_,i)=>pair(i)):[pair(0),'…',pair(pairs-1)];
      if(count%2)pieces.push(term(count-1));
      return pieces.join(' + ');
    }
    const refLayer=unit.application.stored===17?18:16;
    const refPass=unit.application.pass||2;
    const seek=(pass,layer)=>2*top.units.findIndex(u=>u.application.pass===pass&&u.application.stored===layer-1);
    const jumps=[1,2,3].map(pass=>[seek(pass,refLayer),'Pass '+pass,'Layer '+refLayer+' in pass '+pass]);
    jumps.push([top.groups[7].start*2,'Coda','First coda layer'],[top.units.length*2,'Final','Final depth read']);
    const shortcuts=links=>links.map(([step,name,hint])=>`<button type="button" data-mini-seek="${step}" title="${hint}" aria-label="${hint}" aria-pressed="${step===group.start*2+before}">${name}</button>`).join('');
    const reads=[[16,'SWA · 1 read'],[18,'Global · 3 reads']].map(([layer,name])=>
      [seek(refPass,layer),'L'+layer+' '+name,'Pass '+refPass+' · layer '+layer+' · '+name]);
    const columns=Array.from({length:size},(_,k)=>{
      const buttons=[0,1].map(j=>{
        const pos=k*2+j,active=pos===before,step=group.start*2+pos;
        return `<button type="button" data-mini-seek="${step}" class="${pos<written?'in-sum':''}" aria-pressed="${active}" aria-label="Layer ${first+k} · ${j?'MoE':'attention'}${pos<written?' · included in P':''}">${j?'M':'A'}</button>`;
      }).join('');
      return `<div><span>L${first+k}</span><div>${buttons}</div></div>`;
    }).join('');
    const depth=s.sources.map(v=>v.id==='embedding'?'e':v.group===group.index&&!output?'P':label(v.group));
    const past=s.messages.map(g=>label(g.index)), pass=unit.application.pass;
    const destination=group.index===0?'Each pass starts from the embedding and prelude.':
      group.index===7?'Only the last pass supplies core sums to the coda.':
      pass===3?'Both pass 3 sums enter the coda’s depth read.':
      `Both pass ${pass} sums supply messages to Core A and B in pass ${pass+1}.`;
    const message=past.length?`${past.join(' · ')} → ${s.afterAttention?'MoE gate':'Q / K / V gates'}`:
      output?'No message gate at readout.':group.index===7?'No cross-loop gate in the coda.':
      pass===1?'Pass 1 has no earlier core sums.':'The prelude runs once.';
    const next=before+1===total?'save '+label(group.index):'P for '+term(before+1);
    const rule=output?'Final read · no further write':`P′ = P + ${term(before)} → ${next}`;
    const direct=output?['Final read','h → rmsnorm → lmhead','All four retained sums and the embedding enter this read.']:
      s.afterAttention?['MoE input','x = rmsnorm(h)','The MoE reads the block sum after attention writes to it.']:
      spec.queries===3?['Global attention inputs','xᵤ = rmsnormᵤ(hᵤ)','Q, K and V each have their own input norm.']:
      ['SWA input','x = rmsnorm(h)','All three projections share this normalized input.'];
    return `<section class="mini-trace" data-math-skip data-mini-count="${written}" aria-label="Inkling 2 Mini · partial sum and cross-loop messages">
      <div class="mt-top"><strong>${written===total?'Block sum':'Partial sum'} P</strong><span>${written} / ${total} outputs</span></div>
      <div class="mt-steps" role="group" aria-label="Inspect a sublayer">${columns}</div>
      <div class="mt-key">A = attention · M = MoE · amber = in P</div>
      <div class="mt-formula">P${s.writing&&!output?'′':''} = ${partial(written)}</div>
      <div class="mt-rule">${rule}</div>
      <div class="mt-read"><b>${s.direct?'Direct read':'Depth-wise AttnRes'}</b><span>S = [${depth.join(', ')}]</span></div>
      ${inklingTrace(top,s,items,true)}
      <div class="mt-message">
      <div class="mt-read mt-prev${past.length?'':' mt-off'}"><b>Cross-loop attention</b><span>${message}</span></div>
      ${past.length?miniMessageMath(s):`<div class="dq-route"><b>${direct[0]}</b><div>${direct[1]}</div><span>${direct[2]}</span></div>`}
      <div class="mt-out">${destination}</div>
      </div>
      <div class="mt-jumps mt-reads" role="group" aria-label="Compare current depth reads in pass ${refPass}">
        <span>Pass ${refPass}</span>${shortcuts(reads)}
      </div>
      <div class="mt-jumps mt-passes" role="group" aria-label="Compare layer ${refLayer} across passes or jump to the coda">
        <span>L${refLayer}</span>${shortcuts(jumps)}
      </div>
    </section>`;
  }

  // Kimi K3, Fig. 2 (p. 3), §2.2 Eqs. 8–10 (p. 6). The published
  // _apply_attn_res folds the rmsnorm gain into the learned score vector.
  // One row of the source matrix per block, all at the SAME token.
  function k3Context(top,index,kind){
    const final=kind==='final',mlp=kind==='mlp';
    const unit=top.units[final?top.units.length-1:index];
    const group=top.groups.find(g=>g.start<=unit.index&&unit.index<g.end);
    const layer=unit.index+1, block=group.index+1, size=2*(group.end-group.start);
    const count=final?size:2*(unit.index-group.start)+Number(mlp);
    const completed=final?block:block-1,partial=!final&&count>0;
    const op=final?'lmhead':mlp?(unit.parts[1]==='FFN'?'Dense FFN':'LatentMoE'):
      (unit.parts[0]==='DSA'?'Gated DSA':unit.parts[0]==='MLA'?'Gated MLA':'KDA');
    return {layer,block,size,count,completed,partial,final,mlp,op,first:group.start+1,end:top.units.length*2,
      direct:!final&&!mlp&&layer===1,n:1+completed+Number(partial)};
  }
  function k3Trace(c,items,detail=false){
    const {layer,block,size,count,completed,partial,final,mlp,op,first,direct,n}=c;
    const node=items[0]?.node||'',sub=i=>'<sub>'+i+'</sub>';
    const name=mlp?'M':'A',branch=name+sub(layer),q=final?'w'+sub('out'):'w'+sub(name+layer);
    const b=i=>'B'+sub(i),alpha=i=>'α'+sub(i),P='<span class="k3-p">P</span>';
    const src=['e',...Array.from({length:completed},(_,i)=>b(i+1)),...(partial?[P]:[])];
    const term=i=>(i%2?'M':'A')+sub(first+Math.floor(i/2));
    const sum=count===0?'0':count<=3?Array.from({length:count},(_,i)=>term(i)).join(' + '):
      term(0)+' + '+term(1)+' + … + '+term(count-1);
    const phase=items.some(i=>i.junction!=null)||node==='write'||node==='block-end'?'write':
      /^source\d+$/.test(node)?'partial':
      /^(sources|embedding|depth-bank|block-input|all-sources)/.test(node)?'sources':
      node==='keys'||node==='values'?'keys':node==='query'?'score':node==='weights'?'weights':
      /^(norm|pre-norm|finalnorm)/.test(node)?'norm':
      /^(sublayer|attention|ffn|head)/.test(node)?'apply':
      node==='mixture'?'mix':'read';
    const row=(id,label,eq)=>{
      const active=phase===id||(phase==='read'&&['score','weights','mix'].includes(id))||(phase==='write'&&id==='next');
      return `<div class="k3-line${active?' is-current':''}" data-k3-row="${id}"><b>${label}</b><span>${eq}</span></div>`;
    };
    const weighted=i=>alpha(i)+'&nbsp;'+src[i];
    const read=n<=3?src.map((_,i)=>weighted(i)).join(' + '):
      weighted(0)+' + '+weighted(1)+' + … + '+weighted(n-1);
    const sources=tail=>{
      const list=src.slice(0,1+completed);
      if(tail)list.push(tail);
      return list.length<=5?list.join(', '):'e, '+b(1)+', …, '+b(completed)+(tail?', '+tail:'');
    };
    const denominator=n<=3?src.map((_,i)=>'exp(s'+sub(i)+')').join(' + '):
      '<span class="k3-sigma"><span>∑</span><sup>'+(n-1)+'</sup><sub>j=0</sub></span> exp(s'+sub('j')+')';
    const fraction='<span class="k3-ratio"><span>exp(s'+sub('i')+')</span><span>'+denominator+'</span></span>';
    const updated='<span class="k3-updated">P′</span>';
    const write=updated+' = '+(partial?'P + ':'')+branch;
    const save=count+1===size,last=mlp&&layer*2===c.end;
    const target=last?'Final read':'L'+(mlp?layer+1:layer)+(mlp?' A':' M');
    const handoff=save?b(block)+' ← '+updated+(last?'':' · P ← 0'):'V = ['+sources(updated)+']';
    const head=final?'Final read':('L'+layer+' · '+op);
    const left=final?b(block)+' = '+sum:('P = '+sum);
    const right=final?size+' outputs':count+' / '+size+' before write';
    const steps=[[23,'L12 M'],[24,'L13 A'],[25,'L13 M'],[26,'L14 A'],[c.end,'Final']];
    const jumps=detail?'':`<div class="k3-jumps" role="group" aria-label="Inspect a block boundary or the final read">
      ${steps.map(([step,label])=>`<button type="button" data-k3-seek="${step}" aria-pressed="${step===(final?c.end:2*(layer-1)+Number(mlp))}">${label}</button>`).join('')}
    </div>`;
    const softmax=direct?
      row('keys','Keys','No keys needed')+row('score','Query','No query at L1 attention')+row('weights','Weights','One source · no softmax')+row('mix','Read','r = e'):
      row('keys','Keys','K'+sub('i')+' = rmsnorm(V'+sub('i')+')')+
      row('score','Score','s'+sub('i')+' = <strong class="dq-symbol">'+q+'</strong> · K'+sub('i'))+
      row('weights','Softmax','α'+sub('i')+' = '+fraction)+
      row('mix','Read','r = '+read);
    return `<section class="k3-trace" data-math-skip data-k3-count="${n}" data-k3-phase="${phase}" aria-label="Block attention residuals">
      <header><strong>${head}</strong><span>${n} source${n===1?'':'s'} · B${block}</span></header>
      <div class="k3-partial${phase==='partial'?' is-current':''}"><span>${left}</span><small>${right}</small></div>
      ${row('sources','Values','V = ['+sources(partial?P:'')+']')}
      ${queryBadge(direct?'':q,direct?'Embedding only':'1 × 7,168',phase==='score')}
      ${softmax}
      ${phase==='norm'?row('norm','Norm','x = rmsnorm(r)'):row('apply',final?'Output':'Branch',(final?'logits':branch)+' = '+op+'(rmsnorm(r))')}
      ${row('write',final?'Done':'Write',final?'No write after the final read':write)}
      ${final?'<div class="k3-line" aria-hidden="true"></div>':
        row('next',save?'Save':'Next','<span>'+handoff+'</span><small class="k3-target">→ '+target+'</small>')}
      ${jumps}
    </section>`;
  }

  // Learned vectors are reused across token positions. Each token gets its own
  // distribution over available sources. The first attention bypasses this read.
  function queryBadge(w,shape,active,message=false){
    const title=message?'Message query':'Depth query';
    return `<div class="dq-badge${w?'':' dq-direct'}${active?' is-current':''}">
      <b>${w?'Learned '+title.toLowerCase():'Direct read'}</b><strong>${w||'e'}</strong><small>${shape}</small></div>`;
  }
  function inklingContext(top,index,kind){
    const output=kind==='final',unit=top.units[output?top.units.length-1:index];
    const group=top.groups.find(g=>g.start<=unit.index&&unit.index<g.end);
    return depthSources(top,{unit,group,output,messages:[]},kind==='mlp');
  }
  // Both BlockAttentionResidual and Mini's MessageAttentionResidual pass the
  // same gain-free normalized vectors for K and V to scaled dot-product attention.
  function inklingTrace(top,s,items,compact=false){
    const {unit,group,afterAttention:mlp,output:final,direct,messages}=s;
    const layer=(unit.application?.stored??unit.index)+1,pass=unit.application?.pass;
    const q=direct?0:s.queries,n=s.sources.length,d=top.hiddenSize.toLocaleString('en-US');
    const sub=x=>'<sub>'+x+'</sub>',b=i=>'B'+sub(i+1);
    const name=mlp?'M':'A',op=final?'Final read':mlp?'MoE':unit.parts[0];
    const index=final?'out':name+layer;
    const parameter=q===3?['Q','K','V'].map(u=>'w'+sub(u+layer)).join(' · '):'w'+sub(index);
    const w='<strong class="dq-symbol">'+(q===3?'w'+sub('u'+layer):parameter)+'</strong>';
    const count=final?0:(unit.index-group.start)*2+Number(mlp),save=count+1===2*(group.end-group.start);
    const term=i=>(i%2?'M':'A')+sub(layer-Math.floor(count/2)+Math.floor(i/2));
    const sum=!count?'0':count<4?Array.from({length:count},(_,i)=>term(i)).join(' + '):term(0)+' + '+term(1)+' + … + '+term(count-1);
    const sourceNames=s.sources.map(v=>v.id==='embedding'?'e':v.group===group.index&&!final?'P':
      unit.application?miniGroupName(v.group):b(v.group));
    const sources=n<=5?sourceNames.join(', '):'e, '+b(0)+', …, '+sourceNames.slice(-2).join(', ');
    const node=items[0]?.node||'';
    const phase=s.writing?'write':s.mixing?'gate':s.reading?'read':
      /^source\d+$|^sources$|^embedding$|^block-input$|^depth-bank$/.test(node)?'sources':
      node==='source-norm'||node==='values'?'keys':
      /^depth-query/.test(node)?'query':/^(scores|scale)/.test(node)?'score':
      /^weights/.test(node)?'weights':/^mixture/.test(node)?'mix':
      /^(message|past)/.test(node)?'gate':/^read/.test(node)?'norm':'apply';
    const row=(id,label,eq)=>{
      const active=phase===id||(phase==='read'&&['score','weights','mix'].includes(id))||(phase==='write'&&id==='next');
      return `<div class="k3-line${active?' is-current':''}" data-k3-row="${id}"><b>${label}</b><span>${eq}</span></div>`;
    };
    const i=sub(q===3?'u,i':'i'),j=sub(q===3?'u,j':'j'),u=q===3?sub('u'):'';
    const weighted=j=>'α'+sub(q===3?'u,'+j:j)+' Z'+sub(j);
    const mixture=n<4?sourceNames.map((_,j)=>weighted(j)).join(' + '):'∑'+sub('i')+' α'+i+' Z'+sub('i');
    const branch=name+sub(layer),next=mlp?'A'+sub(layer+1):'M'+sub(layer);
    const output='<span class="k3-updated">P′</span>';
    const last=unit.index===top.units.length-1;
    const title=final?op:'L'+layer+' · '+op+(pass?' · pass '+pass:'');
    const read=`<div class="ink-read" data-ink-queries="${q}" data-ink-sources="${n}" data-ink-phase="${phase}">
      ${queryBadge(direct?'':parameter,direct?'Embedding only':q+' × '+d,['read','query','score'].includes(phase))}
      ${row('keys','Depth K, V',direct?'One source · no depth mixing':'K'+sub('i')+' = V'+sub('i')+' = Z'+sub('i')+' = rms(S'+sub('i')+')')}
      ${row('score','Score',direct?'No query at L1 attention':'s'+i+' = '+w+' · Z'+sub('i')+' / √'+d)}
      ${row('weights','Softmax',direct?'No softmax':'α'+i+' = exp(s'+i+') / ∑'+sub('j')+' exp(s'+j+')')}
      ${row('mix','Read',direct?'h = e':'h'+u+' = '+mixture)}
      <div class="dq-hint">${q===3?'u ∈ {Q, K, V} · separate weights for each projection':direct?'The first attention output starts P.':mlp?'The MoE reads P after the attention write.':final?'One final mixture feeds rmsnorm and the lmhead.':'SWA shares h across Q, K and V.'}</div>
    </div>`;
    if(compact)return read;
    const msg=messages.length?miniMessageMath(s,phase):'';
    const h=messages.length?'h′'+sub(mlp?'M':'u'):'h'+u;
    const norm='rmsnorm('+h+')';
    const nextRead=save?(unit.application?miniGroupName(group.index):b(group.index))+' ← '+output+(last?' → final read':' · reset P'):
      'S'+sub('next')+' = ['+sources.replace(/, P$/,'')+', '+output+'] → '+next;
    const sourceRow=row('sources','Sources','S = ['+sources+']');
    const current=final?top.units.length*2:2*unit.index+Number(mlp);
    const jumps=unit.application||!('reading' in s)?'':`<div class="k3-jumps" role="group" aria-label="Compare SWA, global attention and a block boundary">
      ${[[8,'L5 SWA'],[10,'L6 GA'],[11,'L6 MoE'],[12,'L7 SWA'],[top.units.length*2,'Final']].map(([step,label])=>
        `<button type="button" data-ink-seek="${step}" aria-pressed="${step===current}">${label}</button>`).join('')}
    </div>`;
    const update=final?row('apply','Output','logits = lmhead(rmsnorm(h))')+row('write','Done','No further write'):
      row('write','Write',output+' = '+(count?'P + ':'')+branch)+row('next',save?'Save':'Next',nextRead);
    return `<section class="k3-trace ink-trace" data-math-skip aria-label="Inkling 2 block attention residuals">
      <header><strong>${title}</strong><span>${n} source${n===1?'':'s'} · d = ${d}</span></header>
      <div class="k3-partial"><span>${final?'All retained blocks':'P = '+sum}</span><small>${final?'Final read':count+' / 12 before write'}</small></div>
      ${sourceRow}${read}${msg}
      ${phase==='norm'||final?row('norm','Input','x = '+norm):row('apply','Branch',branch+' = ShortConv('+op+'('+norm+'))')}
      ${update}${jumps}
    </section>`;
  }
  function miniGroupName(i){
    return i===0?'Prelude':i===7?'Coda':'Core '+(i%2?'A':'B')+'₀₁₂₃'[Math.ceil(i/2)];
  }
  function miniMessageMath(s,phase){
    const mlp=s.afterAttention,layer=s.unit.application.stored+1;
    const lanes=mlp?'M':'Q, K, V',h=s.queries===3?'h<sub>u</sub>':'h';
    return `<div class="dq-message${s.mixing||phase==='gate'?' is-current':''}">
      ${queryBadge('v<sub>u'+layer+'</sub>','u ∈ {'+lanes+'}',false,true)}
      <div>Y<sub>j</sub> = rms(Core<sub>j</sub>) · j ∈ {A, B} · pass ${s.unit.application.pass-1}</div>
      <div>m<sub>u</sub> = ∑<sub>j</sub> softmax<sub>j</sub>(<strong class="dq-symbol">v<sub>u${layer}</sub></strong> · Y<sub>j</sub> / √2,304) Y<sub>j</sub></div>
      <div>h′<sub>u</sub> = (1 − f<sub>u</sub>) ⊙ ${h} + g<sub>u</sub> ⊙ m<sub>u</sub></div>
    </div>`;
  }

  function readoutHTML(top,event,sequence,s=snapshot(top,event,sequence)){
    if(!s||!top.attnres)return '';
    const mini=top.variant==='inkling2mini';
    const short=g=>g===0?'Prelude':g===7?'Coda':g%2?'Core A':'Core B';
    const spec={sources:s.sources.map(v=>({...v,short:v.id==='embedding'?'Embedding':v.group===s.group.index&&!s.output?'Current P':mini?short(v.group):`B${v.group+1} sum`,partial:v.group===s.group.index&&!s.output})),final:s.output,direct:s.direct,queries:s.queries,normalizedValues:['inkling2','inkling2mini'].includes(top.variant),operation:mini?(s.afterAttention?'MoE':sequence.inventory.attention[event.layer]):s.afterAttention?'FFN / MoE':'Attention / token mixer',readName:s.readName,reading:s.reading,writing:s.writing,mixing:s.mixing,afterAttention:s.afterAttention,pass:s.unit.application?.pass,messages:s.messages.map(g=>({id:'group-'+g.index,label:g.label,short:short(g.index)+' · pass '+(s.unit.application.pass-1)}))};
    // The final read omits the write path. Retain its space through the restart.
    spec.canvasHeight=mini?408:244;
    if(['kimik3','kimik31'].includes(top.variant)){
      const c=k3Context(top,s.unit.index,s.output?'final':s.afterAttention?'mlp':'attention');
      spec.operation=c.op;
      spec.queryName=c.final?'wout':'w'+(c.mlp?'M':'A')+c.layer;
      return k3Trace(c,event.items)+depthFlow.blockReadWrite(spec);
    }
    if(spec.normalizedValues){
      const layer=(s.unit.application?.stored??s.unit.index)+1;
      spec.queryName=s.output?'wout':'w'+(s.afterAttention?'M':'A')+layer;
      spec.operation=s.afterAttention?'MoE':s.unit.parts[0];
      return mini?miniTrace(top,s,spec,event.items)+depthFlow.loopBlockReadWrite(spec):
        inklingTrace(top,s,event.items)+depthFlow.blockReadWrite(spec);
    }
    return depthFlow.blockReadWrite(spec);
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
    const map=top.variant==='inkling2mini'?miniLoopMap(top,s):`<svg class="depth-map" xmlns="http://www.w3.org/2000/svg" viewBox="${top.kvSources?'0 0 720 94':'0 23 720 67'}" role="group" aria-label="${esc('Depth propagation · '+title)}">${groupBoxes}${kv}${cells}</svg>`;
    return `<div class="depth-heading"><strong>Depth propagation</strong><span>${title}</span></div>${map}${readout}<p class="depth-caption">${note}</p>`;
  }
  return {topology,snapshot,render,readoutHTML,k3Context,k3Trace,inklingContext,inklingTrace};
});
