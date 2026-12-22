/* Layer inventories and training schedules. Counts and boundaries come from model data. */
(function(root,factory){
  const api=factory();if(typeof module==='object'&&module.exports)module.exports=api;else root.ModelEvolutionOverview=api;
})(typeof globalThis!=='undefined'?globalThis:this,function(){
  'use strict';
  const esc=v=>String(v??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
  const colors={'CSA2 Full':'#5b89b8','CSA2 Reindex':'#8691bf','CSA2 Reuse':'#72a49b',DeltaNet:'#278d8a',Lightning:'#278d8a',MSA:'#496eaa',MSA2:'#496eaa',DSA:'#3679ae',GA:'#797ab6',SWA:'#379c90',LSA:'#9b9b61',MLA:'#797ab6',KDA:'#6f9e56','Mamba-2':'#6f9e56',CSA:'#6d8fae',HCA:'#b18aa6',FFN:'#d99a67',MoE:'#709fbe','?':'#d5dadb'};
  Object.assign(colors,{'DSA · LeRoPE':'#3679ae','DSA · NoPE':'#797ab6'});
  const number=n=>{if(n>=1e12)return +(n/1e12).toPrecision(4)+'T';if(n>=1e9)return +(n/1e9).toPrecision(4)+'B';if(n>=1e6)return +(n/1e6).toPrecision(4)+'M';if(n>=1e3)return +(n/1e3).toPrecision(4)+'K';return String(+n.toPrecision(4));};
  const disclosureLabels={architecture:'Model architecture',pretraining:'Pre-training amount',optimization:'Optimization',infra:'Infrastructure',codebase:'Training codebase',weights:'Model weights',data:'Pre-training corpus'};
  function disclosureScore(m){return Object.keys(disclosureLabels).filter(k=>m.openness?.items?.[k]?.disclosed===true).length;}
  function disclosureStatus(key,item){
    if(item.status==='partial')return item.disclosed?'Partial · counted':'Partial · no point';
    if(!item.disclosed)return item.status==='unreleased'?'Not released':'Not verified';
    return key==='weights'?'Released':key==='data'?'Publicly available':'Disclosed';
  }
  function openness(m){
    const count=disclosureScore(m),total=Object.keys(disclosureLabels).length;
    const items=Object.entries(disclosureLabels).map(([key,label])=>{
      const item=m.openness?.items?.[key]||{};
      return {...item,label,state:disclosureStatus(key,item)};
    });
    return `<details class="openness">
      <summary><strong>Openness</strong> <span class="openness-score">${count}/${total}</span>
        <span class="openness-lights" aria-hidden="true">${items.map(i=>`<span class="openness-item${i.disclosed?' is-disclosed':''}" title="${i.label} · ${i.state}"><i></i></span>`).join('')}</span>
      </summary>
      <div class="openness-evidence">
        <ul>${items.map(i=>`<li><strong>${i.label}</strong> · ${i.state}${i.note?` · ${esc(i.note)}`:''}${/^https:\/\//.test(i.source||'')?` <a href="${esc(i.source)}" target="_blank" rel="noopener noreferrer" aria-label="${i.label} evidence">Evidence -></a>`:''}</li>`).join('')}</ul>
        <p><strong>Public disclosure · ${count}/${total} · ${+(count/total*100).toFixed(1)}%</strong>. Each disclosed category earns one point. The score includes later public releases and does not assess licensing or reproducibility.</p>
        <p>Training code requires a public pre-training implementation. Inference code, fine-tuning recipes and isolated kernels do not qualify. Released weights include official license-gated research checkpoints. API access, promised releases and private partner licensing do not qualify.</p>
        <p>The full pre-training corpus must be available directly or through public upstream datasets with preprocessing code and mixture weights. Rehosting is optional. Upstream deletions and opt-outs can limit reproducibility without automatically disqualifying a release. Partial datasets, descriptions without data access and post-training data do not qualify.</p>
        <p><a href="/docs/CORPUS_DISCLOSURE_AUDIT.md" target="_blank" rel="noopener noreferrer">Corpus disclosure review · December 2nd 2026</a></p>
      </div>
    </details>`;
  }
  function layers(p,m){
    const s=m.stack||{},n=s.layers||p?.layers;
    if(!Number.isInteger(n)||n<1)return {attention:[],ffn:[],note:s.note||'Layer count or order is not disclosed for this entry.'};
    const cycle=s.attentionCycle;
    const attention=s.attentionTypes||Array.from({length:n},(_,i)=>cycle?cycle[i%cycle.length]:(p?.stackAttention||s.attention||'?'));
    const ffn=s.ffnTypes||Array.from({length:n},(_,i)=>s.ffn==='unknown'?'?':p?.alternating?(i%2?'MoE':'FFN'):p?.densePrefix&&i<p.densePrefix?'FFN':p?.moe?'MoE':s.ffn||'FFN');
    const loop=p?.loop;
    const applications=loop?[...Array.from({length:loop.start},(_,i)=>({stored:i,pass:0})),...Array.from({length:loop.passes},(_,pass)=>Array.from({length:loop.end-loop.start},(_,i)=>({stored:loop.start+i,pass:pass+1}))).flat(),...Array.from({length:p.layers-loop.end},(_,i)=>({stored:loop.end+i,pass:0}))]:null;
    // Positional labels are display metadata; routing still uses the DSA inventory.
    const positional=p?.focusModule==='hunyuanlarge'?{
      attentionDisplay:attention.map((_,i)=>i%2?'GA · reuse KV':'GA · project KV')
    }:p?.focusModule==='pangusigma'?{
      attentionDisplay:attention.map((a,i)=>i===n-1?'Final query':a)
    }:p?.decoderVariant==='mistral4'?{
      attentionDisplay:attention.map((type,i)=>type+' · '+((i+1)%4?'LeRoPE':'NoPE')),
      attentionNote:'All layers use MLA + DSA. LeRoPE : NoPE = 3 : 1, inherited from the former SWA / global positions; no sliding window remains.'
    }:{};
    return {attention,ffn,n,note:s.note||'',attentionLabel:s.attentionLabel,attentionNote:s.attentionNote,attentionAssumption:s.attentionAssumption,applications,...positional};
  }
  function strip(label,values,note){
    if(!values.length)return `<div class="stack-row"><strong>${label}</strong><p class="stack-empty">${esc(note)}</p></div>`;
    const counts={};values.forEach(v=>counts[v]=(counts[v]||0)+1);
    return `<div class="stack-row"><div class="stack-heading"><strong>${label}</strong><span>${values.length} layers</span></div><div class="stack-scroll"><div class="stack-strip" role="img" aria-label="${esc(label+': '+Object.entries(counts).map(([k,v])=>v+' '+k).join(', '))}" style="--layers:${values.length}">${values.map((v,i)=>`<span class="stack-cell ${v==='GA'||v==='MLA'?'stack-tall':''}" style="--cell:${colors[v]||colors['?']}" title="Layer ${i+1} · ${esc(v)}"><span class="sr-only">${i+1}: ${esc(v)}</span></span>`).join('')}</div></div><div class="stack-legend">${Object.entries(counts).map(([k,v])=>`<span><i style="background:${colors[k]||colors['?']}"></i>${v} ${esc(k==='?'?'unmapped':k)}</span>`).join('')}<span class="stack-direction">Layer 1 -> ${values.length}</span></div></div>`;
  }
  function architecture(p,m,{showLayers=true}={}){
    const s=layers(p,m),params=m.parameters;
    let parameters='<p class="stack-empty">Active / total parameter counts are not disclosed.</p>';
    if(params?.totalB>0){
      const active=params.activeB,ratio=active==null?null:Math.min(1,active/params.totalB);
      parameters=`<div class="parameter-label"><strong>${active==null?'Active count unavailable':number(active*1e9)+' active'} / ${number(params.totalB*1e9)} total</strong><span>${ratio==null?'':+(ratio*100).toFixed(2)+'% per token'}</span></div><div class="parameter-track" role="img" aria-label="${esc(active==null?'Active count unavailable':number(active*1e9)+' of '+number(params.totalB*1e9)+' parameters active per token')}">${ratio==null?'':`<span style="width:${ratio*100}%"></span>`}</div><p class="parameter-caption">${ratio===1?'Dense · all model parameters counted as active':ratio==null?'Total size shown; no active fraction inferred.':'MoE · active count includes shared layers and selected experts.'}${params.rumor?' · Rumored counts':params.note?' · '+esc(params.note):''}</p>`;
    }
    const stacks=m.stack?.moduleTypes
      ? strip('Sublayer sequence',m.stack.moduleTypes,s.note)
      : p?.kind==='encoder-decoder'||p?.encoderDecoder
      ? strip('Encoder self-attention · bidirectional',s.attention,s.note)+strip('Encoder FFN / MoE',s.ffn,s.note)+strip('Decoder self-attention · causal',s.attention,s.note)+strip('Decoder cross-attention · encoder K/V',s.attention,s.note)+strip('Decoder FFN / MoE',s.ffn,s.note)
      : strip('Attention',s.attentionDisplay||s.attention,s.note)+strip('FFN / MoE',s.ffn,s.note);
    return `${openness(m)}<div class="stack-overview">${showLayers?stacks:''}${s.note&&s.attention.length?`<p class="stack-note">${esc(s.note)}</p>`:''}<div class="parameter-row"><div class="stack-heading"><strong>Parameters per token</strong></div>${parameters}</div>${routing(p)}</div>`;
  }
  function routing(p){
    const m=p?.moe;if(!m)return '';
    if(!Number.isInteger(m.experts)||!Number.isInteger(m.active))return '<div class="routing-overview"><strong>MoE routing per token</strong><p class="stack-empty">Expert counts are not specified for this configuration.</p></div>';
    const grouped=p.focusModule==='pangupro',lookup=p.focusModule==='pangusigma';
    const selected=i=>grouped?i%8===0:i<m.active;
    const label=grouped?'1 per group · 8 groups of 8':lookup?'Fixed lookup · 1 / 640':`Top-${m.active} / ${m.experts} routed`,shared=m.shared||0,sharedUnknown=m.shared===null;
    const pool=Array.from({length:m.experts},(_,i)=>`<span class="expert-cell${selected(i)?' expert-selected':''}" title="Routed expert ${i+1}${selected(i)?' · selected in this example':''}"></span>`).join('');
    return `<div class="routing-overview"><div class="stack-heading"><strong>MoE routing per token</strong><span>At a MoE layer</span></div><div class="routing-flow"><div class="routing-token">One token</div><div class="routing-paths"><div class="routed-pool"><div class="routing-path-label">${lookup?`Domain + token ID`:`Router`} -> <strong>${label}</strong></div><div class="expert-pool" role="img" aria-label="${label}" style="--experts:${Math.min(m.experts,64)}">${pool}</div></div>${shared?`<div class="shared-pool"><div class="routing-path-label">Direct path -> <strong>${shared} shared · always evaluated</strong></div><div class="shared-experts">${Array.from({length:shared},(_,i)=>`<span>Shared ${i+1}</span>`).join('')}</div></div>`:'<p class="no-shared">'+(sharedUnknown?'Shared-expert status undisclosed':'No shared experts')+'</p>'}</div></div><p class="parameter-caption">Highlighted routed IDs illustrate one token’s selection.${m.routingNote?' '+esc(m.routingNote):''}${m.capacityLimited?' Capacity limits can drop selected assignments; the residual path preserves tokens.':''}${shared?' Shared experts run for every token; their contribution can still be weighted.':''}</p></div>`;
  }
  // Batch is GLOBAL, including data parallelism and gradient accumulation.
  function fixedBatchTokens(steps,sequences,sequenceLength){return steps*sequences*sequenceLength;}
  function tokenAtStep(step,batches){
    let tokens=0,left=step;
    for(const batch of batches){
      if(!(batch.tokensPerStep>0))throw new Error('A token conversion needs a known global batch.');
      const capacity=batch.until==null?Infinity:(batch.until-tokens)/batch.tokensPerStep;
      const used=Math.min(left,capacity);tokens+=used*batch.tokensPerStep;left-=used;
      if(left<=1e-9)return tokens;
    }
    return null;
  }
  function stepAtToken(token,batches){
    let tokens=0,steps=0;
    for(const b of batches){
      const end=Math.min(token,b.until??Infinity);
      steps+=(end-tokens)/b.tokensPerStep;tokens=end;
      if(tokens>=token)return steps;
    }
    return null;
  }
  function segmentPoints(segment,schedule){
    const steps=segment.domain==='steps',start=segment.start,end=segment.end;
    const limit=Math.min(schedule.totalTokens,segment.untilTokens??Infinity,schedule.displayTokens??Infinity);
    const nativeLimit=steps?stepAtToken(limit,schedule.stepBatches):limit;
    const clippedEnd=Math.min(end,nativeLimit);
    const minimum=schedule.displayStartTokens||0;
    const clippedStart=Math.max(start,steps?stepAtToken(minimum,schedule.stepBatches):minimum);
    if(end<=start||clippedEnd<=clippedStart)return [];
    const points=[];
    // Include batch boundaries so step-domain curvature is mapped piecewise to tokens.
    const samples=Array.from({length:101},(_,i)=>clippedStart+(clippedEnd-clippedStart)*i/100);
    if(segment.warmupSteps>clippedStart&&segment.warmupSteps<clippedEnd)samples.push(segment.warmupSteps);
    if(steps)for(const b of schedule.stepBatches){if(b.until){const t=stepAtToken(b.until,schedule.stepBatches);if(t>clippedStart&&t<clippedEnd)samples.push(t);}}
    samples.sort((a,b)=>a-b);
    for(const t of samples){
      const u=(t-start)/(end-start);
      let value=segment.from;
      if(segment.shape==='linear')value=segment.from+(segment.to-segment.from)*u;
      else if(segment.shape==='cosine')value=segment.to+(segment.from-segment.to)*(1+Math.cos(Math.PI*u))/2;
      else if(segment.shape==='exponential')value=segment.from*Math.pow(segment.to/segment.from,u);
      else if(segment.shape==='minus-sqrt')value=segment.from+(segment.to-segment.from)*Math.sqrt(u);
      else if(segment.shape==='inverse-sqrt')value=segment.from*Math.sqrt(segment.reference/t);
      if(segment.warmupSteps)value*=Math.min(t/segment.warmupSteps,1);
      if(segment.floor!=null)value=Math.max(value,segment.floor);
      const x=steps?tokenAtStep(t,schedule.stepBatches):t;
      if(x!=null)points.push([x,value]);
    }
    return points;
  }
  function warmupInterval(schedule){
    const first=(schedule.lr||[]).find(s=>s.start===0&&((s.shape==='linear'&&s.to>s.from)||s.warmupSteps));
    if(first){
      const end=first.domain==='steps'?tokenAtStep(first.warmupSteps||first.end,schedule.stepBatches):first.end;
      return {end,label:'Warmup'};
    }
    if(schedule.warmupRange)return {end:schedule.warmupRange.latestEnd,label:'Warmup range',uncertain:true};
    const hold=schedule.lr?.[0],decay=schedule.lr?.[1];
    if(hold?.start===0&&hold.shape==='constant'&&decay?.shape==='inverse-sqrt'){
      return {end:hold.domain==='steps'?tokenAtStep(hold.end,schedule.stepBatches):hold.end,label:'Initial LR hold'};
    }
    return null;
  }
  function chart(label,segments,schedule,kind){
    const horizon=schedule.displayTokens||schedule.totalTokens;
    const plotSchedule={...schedule,displayStartTokens:0};
    const lines=(segments||[]).map(s=>({segment:s,points:segmentPoints(s,plotSchedule)})).filter(x=>x.points.length>1);
    const W=720,H=250,left=94,right=24,top=24,bottom=66;
    if(!lines.length)return `<div class="schedule-chart"><h4>${esc(label)}</h4><p class="stack-empty">${esc(schedule[kind+'Missing']||'The report does not specify a complete numeric schedule.')}</p></div>`;
    const band=schedule[kind+'Range'];
    let lower=[],upper=[];
    if(band){
      lower=segmentPoints({...band,start:0,end:band.latestEnd,shape:'linear'},plotSchedule);
      upper=[...segmentPoints({...band,start:0,end:band.earliestEnd,shape:'linear'},plotSchedule),...segmentPoints({start:band.earliestEnd,end:band.latestEnd,from:band.to,shape:'constant'},plotSchedule)];
    }
    // Include the uncertainty band's upper edge when scaling the visible window.
    const peak=Math.max(0,...lines.flatMap(l=>l.points.map(p=>p[1])),...upper.map(p=>p[1]),...lower.map(p=>p[1]));
    const ymax=peak>0?peak*1.12:1;
    const x=t=>left+t/horizon*(W-left-right),y=v=>H-bottom-v/ymax*(H-top-bottom);
    const yfmt=v=>kind==='batch'?number(v):v===0?'0':v.toExponential(1);
    let svg=`<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(label+' versus cumulative training tokens on a linear x-axis')}"><title>${esc(label)} versus cumulative training tokens (linear scale)</title>`;
    const phases=[...(schedule.phases||[]),...(schedule[kind+'Phases']||[])];
    if(kind==='lr'&&schedule.warmupRange)phases.push({start:0,end:schedule.warmupRange.latestEnd,label:'Warmup · token boundary uncertain',uncertainWarmup:true});
    // Leave uncovered intervals explicit instead of extending the last known value.
    let covered=0;
    for(const [start,end] of [...lines.map(l=>[l.points[0][0],l.points.at(-1)[0]]),[horizon,horizon]].sort((a,b)=>a[0]-b[0])){
      if(start-covered>Math.max(1,horizon*1e-9)&&!phases.some(p=>p.start<start&&p.end>covered))phases.push({start:covered,end:start,label:'Unmapped interval'});
      covered=Math.max(covered,end);
    }
    for(const phase of phases){
      const start=Math.max(0,phase.start),end=Math.min(horizon,phase.end);
      if(end<=start)continue;
      const detail=phase.uncertainWarmup?schedule.warmupLabel:'Numeric schedule not reconstructed for this interval';
      svg+=`<rect class="schedule-unknown" x="${x(start)}" y="${top}" width="${x(end)-x(start)}" height="${H-bottom-top}"><title>${esc(phase.label)}${detail?' · '+esc(detail):''}</title></rect>`;
    }
    for(const f of [0,.5,1])svg+=`<path class="schedule-grid" d="M ${left} ${y(peak*f)} H ${W-right}"/><text x="${left-10}" y="${y(peak*f)+6}" text-anchor="end">${yfmt(peak*f)}</text>`;
    svg+=`<path class="schedule-axis" d="M ${left} ${top} V ${H-bottom} H ${W-right}"/>`;
    for(const f of [0,.25,.5,.75,1])svg+=`<text x="${x(horizon*f)}" y="${H-bottom+27}" text-anchor="${f===0?'start':f===1?'end':'middle'}">${number(horizon*f)}</text>`;
    const path=points=>points.map((p,i)=>(i?'L':'M')+' '+x(p[0]).toFixed(2)+' '+y(p[1]).toFixed(2)).join(' ');
    if(upper.length&&lower.length){
      svg+=`<path class="schedule-range" d="${path([...upper,...lower.slice().reverse()])} Z"><title>${esc(band.label)}</title></path>`;
      svg+=`<path class="schedule-line schedule-estimated" d="${path(upper)}"><title>${esc(band.label)}</title></path>`;
    }
    const warmup=warmupInterval(schedule);
    if(warmup?.end>0&&warmup.end<horizon&&schedule.displayTokens){
      svg+=`<path class="schedule-boundary" d="M ${x(warmup.end)} ${top} V ${H-bottom}"><title>${esc(warmup.label)} · ${number(warmup.end)} tokens</title></path>`;
    }
    let previous=null;
    for(const {segment:s,points} of lines){
      if(previous&&Math.abs(previous[0]-points[0][0])<1&&Math.abs(previous[1]-points[0][1])>ymax*1e-12)svg+=`<path class="schedule-line" d="M ${x(previous[0])} ${y(previous[1])} L ${x(points[0][0])} ${y(points[0][1])}"/>`;
      previous=points.at(-1);
      svg+=`<path class="schedule-line ${s.approximate?'schedule-estimated':''}" d="${path(points)}"><title>${esc(s.label||s.shape||'Constant')}${s.approximate?' · schematic interpolation':''}</title></path>`;
    }
    svg+=`<text x="${(left+W-right)/2}" y="${H-10}" text-anchor="middle">Cumulative training tokens</text></svg>`;
    const notes=[];
    if(band)notes.push(`Shaded ramp endpoints · ${number(band.earliestEnd)}–${number(band.latestEnd)} tokens`);
    const visiblePhases=phases.filter(p=>p.start<horizon&&p.end>0);
    if(visiblePhases.some(p=>p.uncertainWarmup))notes.push('Gray · warmup token boundary uncertain');
    if(visiblePhases.some(p=>!p.uncertainWarmup))notes.push('Gray · numeric schedule not reconstructed for shaded intervals');
    return `<div class="schedule-chart"><h4>${esc(label)}${kind==='batch'?' · tokens / optimizer step':''}</h4>${svg}${notes.length?`<p class="schedule-axis-note">${notes.map(esc).join(' · ')}</p>`:''}</div>`;
  }
  function warmupZoom(schedule){
    const interval=warmupInterval(schedule);
    if(!interval?.end||interval.end>=schedule.totalTokens/10)return '';
    const early={...schedule,displayTokens:Math.min(schedule.totalTokens,interval.end*2)};
    const boundary=interval.uncertain?`${number(schedule.warmupRange.earliestEnd)}–${number(interval.end)} tokens; exact boundary unknown`:`${number(interval.end)} tokens`;
    return `<details class="warmup-zoom" open><summary>Early training · first ${number(early.displayTokens)} tokens</summary><p class="schedule-axis-note">${esc(interval.label)} · ${esc(boundary)}</p><div class="schedule-charts">${chart(schedule.lrLabel||'Learning rate',schedule.lr,early,'lr')}${chart('Global batch size',schedule.batch,early,'batch')}</div></details>`;
  }
  function training(m){
    const s=m.trainingSchedule;
    if(!s)return '<p class="stack-empty">A numeric pre-training LR / batch schedule is not disclosed in the mapped sources.</p>';
    if(s.fractionalBatch){
      const x=f=>80+f*660,y=v=>250-v/160e6*170;
      const path=s.fractionalBatch.map(([a,b,v],i)=>`${i?'L':'M'} ${x(a)} ${y(v)} L ${x(b)} ${y(v)}`).join(' ');
      return `<div class="schedule-charts"><div><strong>Global batch size</strong><svg viewBox="0 0 800 320" role="img" aria-label="40M tokens per step for the first quarter, 80M for the second quarter, and 160M for the final half; linear x-axis of training-token fractions"><rect width="800" height="320" fill="white"/>${[40e6,80e6,160e6].map(v=>`<line x1="80" x2="740" y1="${y(v)}" y2="${y(v)}" stroke="#e5e7eb"/><text x="68" y="${y(v)+6}" text-anchor="end" font-size="18">${v/1e6}M</text>`).join('')}<path d="${path}" fill="none" stroke="#31836b" stroke-width="4"/>${[0,.25,.5,.75,1].map(v=>`<text x="${x(v)}" y="280" text-anchor="middle" font-size="18">${v*100}%</text>`).join('')}<text x="410" y="311" text-anchor="middle" font-size="18">Training tokens · fraction of undisclosed total</text></svg></div><div><strong>Learning rate</strong><p class="stack-empty">Empirically rescaled at each batch stage. No numeric LR curve or warmup duration disclosed.</p></div></div><div class="schedule-caption">${s.notes.map(t=>`<p>${esc(t)}</p>`).join('')}</div>`;
    }
    if(!s.totalTokens)return `<div class="schedule-caption">${(s.notes||[]).map(t=>`<p>${esc(t)}</p>`).join('')}</div>`;
    return `<div class="schedule-charts">${s.lrSchematic?.kind==='wsd'?wsdSchematic(s.lrSchematic):chart(s.lrLabel||'Learning rate',s.lr,s,'lr')}${chart('Global batch size',s.batch,s,'batch')}</div>${warmupZoom(s)}<div class="schedule-caption">${s.warmupLabel?`<p><strong>Warmup</strong> · ${esc(s.warmupLabel)}</p>`:''}${(s.notes||[]).map(t=>`<p>${esc(t)}</p>`).join('')}</div>`;
  }
  function wsdSchematic(s){
    // No warmup boundary or final LR is inferred from the rounded token total.
    const decay=Array.from({length:61},(_,i)=>`${i?'L':'M'} ${480+i*3.3} ${184-132*Math.pow(.5,i/15)}`).join(' ');
    return `<div class="schedule-chart"><h4>Base learning rate · WSD phases</h4><svg viewBox="0 0 720 250" role="img" aria-label="WSD schematic only; phase widths are not to scale and no warmup token boundary is inferred"><title>WSD phase shape, not a reconstructed token schedule</title><path class="schedule-axis" d="M 94 24 V 184 H 696"/><path class="schedule-grid" d="M 94 52 H 696"/><text x="84" y="58" text-anchor="end">${esc(s.peak)}</text><text x="84" y="190" text-anchor="end">0</text><path class="schedule-line schedule-estimated" d="M 94 184 L 194 52 L 480 52 ${decay.replace(/^M/,'L')}"/><text x="150" y="215" text-anchor="middle">Warmup</text><text x="337" y="215" text-anchor="middle">Stable</text><text x="580" y="215" text-anchor="middle">Decay</text><text x="395" y="244" text-anchor="middle">Phase widths not to scale</text></svg><p class="schedule-axis-note">Warmup duration and exact endpoint undisclosed. Decay halves LR every ${esc(s.halfLifeSteps.toLocaleString('en-US'))} steps, about ${number(s.halfLifeTokens)} tokens.</p></div>`;
  }
  return {layers,architecture,routing,training,number,fixedBatchTokens,tokenAtStep,stepAtToken,segmentPoints,openness,disclosureScore};
});
