/* Generated operator-ledger estimates and separately labeled reported values. */
(function(root){
  'use strict';
  const escape = text => String(text).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
  const scientific = value => Number(value).toExponential(2).replace('e+',' x 10^');
  const scientificRange = (value,upper) => {
    if(upper==null)return scientific(value);
    const format=scientific(value)===scientific(upper)&&value!==upper
      ? v=>Number(v).toExponential(5).replace('e+',' x 10^') : scientific;
    return format(value)+' – '+format(upper);
  };
  const tokenLabel = value => value>=1e12 ? `${(value/1e12).toFixed(2)}T` : `${(value/1e9).toFixed(2)}B`;
  const colors = {unknown:'#64748b',dense:'#ba682b',moe:'#3679ae',hybrid:'#31836b',reported:'#7953a6',hardware:'#5b6982',chart:'#0e7490',rumor:'#c43b3b'};
  const plotInk = series => `var(--plot-${series},${colors[series]})`;
  const sizeLabel = n => `${Number((n>=1000?n/1000:n<1?n*1000:n).toPrecision(5))}${n>=1000?'T':n<1?'M':'B'}`;
  const parameterLabel = p => (p.parameters.activeB < p.parameters.totalB
    ? `${sizeLabel(p.parameters.activeB)} active / ${sizeLabel(p.parameters.totalB)} total parameters`
    : `${sizeLabel(p.parameters.totalB)} parameters · dense`)+(p.parameters.rumor?' (rumor)':'');
  const metrics = {
    compute:{label:'Pre-training compute',shortLabel:'FLOPs',unit:'FLOPs',missing:'total pre-training compute',value:p=>p.flops},
    parameters:{label:'Total parameters',shortLabel:'Parameters',unit:'parameters',missing:'total parameter counts',value:p=>p.parameters?.totalB*1e9},
    tokens:{label:'Training tokens',shortLabel:'Tokens',unit:'tokens',missing:'total training tokens',value:p=>p.knownTrainingTokens||p.tokens}
  };
  const positive=value=>Number.isFinite(value)&&value>0;
  const metricValue=(p,metric='compute')=>metrics[metric].value(p);
  const metricFormat=(value,metric)=>metric==='compute'?scientific(value):sizeLabel(value/1e9);
  function metricText(p,metric){
    const prefix=metric==='parameters'&&p.parameters?.lowerBound?'>' : '';
    return prefix+metricFormat(metricValue(p,metric),metric);
  }
  function allPoints(data){return [...new Map([...data.points,...(data.perToken||[]),...(data.metricOnly||[])].map(p=>[p.id,p])).values()].sort((a,b)=>a.date.localeCompare(b.date)||a.id.localeCompare(b.id));}
  function metricPoints(data,metric='compute'){return allPoints(data).filter(p=>positive(metricValue(p,metric)));}
  function kind(point,metric='compute'){
    if(metric==='parameters'&&point.parameters?.rumor||metric==='tokens'&&point.tokensRumor)return 'rumor';
    if(metric==='compute'&&point.basis==='chart-derived')return 'chart';
    if(point.basis==='rumor'||metric==='compute'&&['reported','hardware'].includes(point.basis))return point.basis;
    if(point.series)return point.series;
    const modules=point.byModule||{};
    return modules.lightning||modules.kimi_linear||modules.gated_delta||modules.gated_deltanet||modules.mamba2?'hybrid':modules.moe||point.parameters?.activeB<point.parameters?.totalB?'moe':'dense';
  }
  function layout(input,metric='compute'){
    const points=input.filter(p=>positive(metricValue(p,metric)));
    const width=1440,height=760,left=108,right=35,top=45,bottom=66;
    const years=points.map(p=>new Date(`${p.date}T00:00:00Z`).getTime());
    if(!points.length)return {width,height,points:[],yearTicks:[],computeTicks:[]};
    const first=Math.min(...points.map(p=>Number(p.date.slice(0,4))));
    const last=Math.max(...points.map(p=>Number(p.date.slice(0,4))))+1;
    const start=Date.UTC(first,0,1),end=Date.UTC(last,0,1);
    const value=p=>metricValue(p,metric);
    const upper=p=>metric==='compute'&&positive(p.upperFlops)?p.upperFlops:value(p);
    const minExp=Math.floor(Math.log10(Math.min(...points.map(value))));
    const maxExp=Math.ceil(Math.log10(Math.max(...points.map(upper))));
    const x=time=>left+(time-start)/(end-start)*(width-left-right);
    const y=v=>height-bottom-(Math.log10(v)-minExp)/Math.max(1,maxExp-minExp)*(height-top-bottom);
    const placed=[];
    const mapped=points.map((p,i)=>{
      const px=x(years[i]),low=y(value(p)),high=y(upper(p)),py=(low+high)/2;
      const label=p.label.replace(' · ',' ')+(metric==='parameters'&&p.parameters?.lowerBound?' '+metricText(p,metric):''),w=label.length*6.58+10,h=16.1;
      const candidates=[];
      for(const dy of [-30,12,-58,40,-86,68,-114,96,-142,124,-170,152,-198,180,-226,208])for(const side of [1,-1]){
        candidates.push({x:Math.min(width-right-w,Math.max(left,px+(side===1?13:-w-13))),y:Math.max(top,Math.min(height-bottom-h,py+dy)),w,h});
      }
      const overlap=b=>placed.some(a=>b.x<a.x+a.w+5 && b.x+b.w+5>a.x && b.y<a.y+a.h+5 && b.y+b.h+5>a.y);
      const obstruction=b=>points.some((q,j)=>{const qx=x(years[j]),qy=y(value(q));return qx>b.x-8&&qx<b.x+b.w+8&&qy>b.y-8&&qy<b.y+b.h+8;});
      // Search the full plot when many families share a release year.
      for(let by=top;by<height-bottom-h;by+=30)for(let bx=left;bx<width-right-w;bx+=30)candidates.push({x:bx,y:by,w,h});
      // Crowded recent models should use the nearest free label position.
      const distance=b=>Math.max(b.x-px,0,px-b.x-b.w)**2+Math.max(b.y-py,0,py-b.y-b.h)**2;
      candidates.sort((a,b)=>distance(a)-distance(b));
      const box=candidates.find(b=>!overlap(b)&&!obstruction(b))||candidates.find(b=>!overlap(b))||candidates[0];
      placed.push(box);
      return {...p,x:px,y:py,lowY:low,highY:high,metricValue:value(p),metricUpper:upper(p)>value(p)?upper(p):null,labelBox:box,shortLabel:label,color:colors[kind(p,metric)]};
    });
    return {width,height,left,right,top,bottom,points:mapped,
      yearTicks:Array.from({length:last-first+1},(_,i)=>({label:first+i,x:x(Date.UTC(first+i,0,1))})),
      computeTicks:Array.from({length:maxExp-minExp+1},(_,i)=>({exponent:minExp+i,y:y(10**(minExp+i))}))};
  }
  function labSeries(points,labels={}){
    const series=new Map();
    for(const p of points)for(const id of p.labs||[]){if(!series.has(id))series.set(id,[]);series.get(id).push(p);}
    return [...series].map(([id,values])=>({id,label:labels[id]||id,points:values.sort((a,b)=>a.date.localeCompare(b.date)||a.id.localeCompare(b.id))})).sort((a,b)=>a.label.localeCompare(b.label));
  }
  function svg(data,selected='',selectedLab='',metric='compute'){
    const config=metrics[metric],g=layout(metricPoints(data,metric),metric);
    if(!g.points.length)return `<p>No models have disclosed ${config.missing}.</p>`;
    return `<svg viewBox="0 0 ${g.width} ${g.height}" class="compute-svg" role="group" aria-label="Year versus ${config.label.toLowerCase()}; Y-axis uses a logarithmic scale. Missing values are excluded. Rumored values are labeled.">
      <text x="${g.left}" y="23" class="compute-axis-title">${config.label}${metric==='compute'?' · FLOPs':''} (log scale)</text>
      ${g.computeTicks.map(t=>`<line x1="${g.left}" x2="${g.width-g.right}" y1="${t.y}" y2="${t.y}" class="compute-grid"/><text x="${g.left-18}" y="${t.y+6}" text-anchor="end" class="compute-tick">${metric==='compute'?`10<tspan baseline-shift="super" font-size="8.4">${t.exponent}</tspan>`:metricFormat(10**t.exponent,metric)}</text>`).join('')}
      ${g.yearTicks.map(t=>`<line x1="${t.x}" x2="${t.x}" y1="${g.top}" y2="${g.height-g.bottom}" class="compute-grid vertical"/><text x="${t.x}" y="${g.height-g.bottom+29}" text-anchor="middle" class="compute-tick">${t.label}</text>`).join('')}
      <text x="${g.width-g.right}" y="${g.height-8}" text-anchor="end" class="compute-axis-title">Year · model date</text>
      <g class="compute-lab-lines">${labSeries(g.points,data.labs).filter(l=>l.points.length>1).sort((a,b)=>Number(a.id===selectedLab)-Number(b.id===selectedLab)).map(l=>`<path data-compute-lab="${escape(l.id)}" data-series="${l.points.map(p=>escape(p.id)).join(' ')}" class="compute-lab-line${selectedLab===l.id?' is-active':selectedLab?' is-dimmed':''}" d="${l.points.map((p,i)=>`${i?'L':'M'} ${p.x} ${p.y}`).join(' ')}"><title>${escape(l.label)} · chronological ${config.label.toLowerCase()} progression; not weight lineage. Range entries connect at their log midpoint.</title></path>`).join('')}</g>
      ${g.points.map(p=>{const b=p.labelBox,range=metricText(p,metric)+(p.metricUpper?' to '+metricFormat(p.metricUpper,metric):'');return `<g class="compute-point${p.id===selected?' selected':''}${selectedLab?((p.labs||[]).includes(selectedLab)?' is-lab-active':' is-lab-dimmed'):''}" data-compute-id="${escape(p.id)}" tabindex="0" role="button" aria-pressed="${p.id===selected}" aria-label="${escape(p.label+', '+p.date+', '+range+' '+config.unit+'. Select for model details.')}" data-reveal-at="${p.x.toFixed(2)}" data-reveal-y="${p.y.toFixed(2)}" style="--point-color:${plotInk(kind(p,metric))}">
        <title>${escape(p.label+' · '+range+' '+config.unit+(metric==='compute'||p.basis==='metric-only'?'\n'+p.scope:kind(p,metric)==='rumor'?' · Rumor, unverified':''))}</title>
        <path d="M ${p.x} ${p.y} L ${Math.max(b.x,Math.min(b.x+b.w,p.x))} ${b.y+b.h/2}" class="compute-leader"/>
        <rect class="compute-focus-ring" x="${p.x-11}" y="${p.highY-11}" width="22" height="${p.lowY-p.highY+22}" rx="11" aria-hidden="true"/>
        ${kind(p,metric)==='rumor'?`<path d="M ${p.x} ${p.y-9} l 9 9 -9 9 -9 -9 Z" class="compute-dot"/>`:metric==='compute'&&p.basis==='reported'?`<rect x="${p.x-7}" y="${p.y-7}" width="14" height="14" class="compute-reported"/>`:metric==='compute'&&p.basis==='chart-derived'?`<circle cx="${p.x}" cy="${p.y}" r="8" fill="var(--block,white)" stroke="var(--point-color)" stroke-width="2.5" stroke-dasharray="3 2"/>`:p.metricUpper?`<path d="M ${p.x} ${p.highY} V ${p.lowY} M ${p.x-6} ${p.highY} H ${p.x+6} M ${p.x-6} ${p.lowY} H ${p.x+6}" class="compute-range"/>`:`<circle cx="${p.x}" cy="${p.y}" r="7" class="compute-dot"/>`}
        <rect x="${b.x-3}" y="${b.y-1}" width="${b.w+6}" height="${b.h+2}" rx="4" class="compute-label-bg"/>
        <text x="${b.x+2}" y="${b.y+11.9}" class="compute-label">${escape(p.shortLabel)}</text>
      </g>`;}).join('')}</svg>`;
  }
  function sensitivityDetails(s){
    if(!s)return '';
    const spread=Object.values(s.effects).reduce((a,b)=>a+b,0);
    const labels={sequence:'Sequence length only · 8K -> 192K, 1 MTP',auxiliary:'MTP only · 1 -> 3, at 8K',interaction:'Interaction · longer context in the extra MTP blocks'};
    return `<section class="compute-sensitivity"><h4>Sequence length vs. MTP</h4>
      <p>Vary the final ${tokenLabel(s.phaseTokens)} tokens. Each cell is <strong>total pre-training FLOPs</strong>, including the unchanged initial phase.</p>
      <div class="compute-table-scroll"><table><caption>Total FLOPs by tail context and ${escape(s.auxiliaryLabel.toLowerCase())}</caption><thead><tr><th scope="col">Tail seqlen</th>${s.auxiliaryCounts.map(n=>`<th scope="col">${n} ${escape(n===1?s.auxiliaryLabel.replace(/s$/,''):s.auxiliaryLabel)}</th>`).join('')}</tr></thead><tbody>${s.rows.map(r=>`<tr><th scope="row">${r.sequenceLength/1024}K</th>${r.flops.map(f=>`<td>${scientific(f)}</td>`).join('')}</tr>`).join('')}</tbody></table></div>
      <p><strong>What widens the interval?</strong> Relative to 8K / 1 MTP:</p>
      <ul>${Object.entries(s.effects).map(([k,v])=>`<li>${labels[k]}: <strong>+${scientific(v)}</strong> · ${(100*v/spread).toFixed(1)}% of the interval width</li>`).join('')}</ul>
      <p>${escape(s.note)}</p><p>For fixed token count, causal attention FLOPs grow linearly with sequence length. Two extra MTP blocks add two auxiliary blocks alongside 62 main decoder blocks.</p></section>`;
  }
  function hardwareInputs(b){
    if(!b)return '';
    if(b.gpu_hours!=null){
      const peak=b.dense_bf16_flops_per_gpu/1e12,mfu=b.mfu_range.map(v=>(100*v).toLocaleString('en-US')).join('–');
      return `<ul><li>${(b.gpu_hours/1e6).toLocaleString('en-US')}M H100 GPU-hours · reported</li><li>${escape(b.gpu_model)}${b.gpu_model_assumed?' · assumed':''}</li><li>Dense BF16 peak reference: ${peak.toLocaleString('en-US')} TFLOP/s per GPU</li><li>MFU: ${mfu}%${b.mfu_assumed?' · assumed':''}, averaged over the reported GPU-hours</li><li>GPU count, elapsed days, actual H100 variant, MFU and pre-training precision undisclosed</li></ul>`;
    }
    return `<ul><li>${b.gpus.toLocaleString('en-US')} NVIDIA GB200 GPUs</li><li>${b.days} days · 4.15M GPU-hours (rounded)</li><li>Dense BF16 peak: 2.5 PFLOP/s per GPU</li><li>MFU: 36% of BF16 peak; FP8 training</li><li>Goodput: 94.1%</li><li>Context: 4K -> 40K; total backbone tokens undisclosed</li></ul>`;
  }
  function phaseList(phases,perToken){
    return '<ul>'+phases.map(ph=>{
      const lengths=ph.sequenceHistogram.map(([s,c])=>s.toLocaleString('en-US')+(ph.sequenceHistogram.length>1?` (weight ${c})`:'')).join(', ');
      const amount=perToken?'per-token normalization':tokenLabel(ph.tokens)+' tokens';
      return `<li>${escape(ph.name)} · ${amount} · seqlen ${lengths}${ph.flops==null?'':` · <strong>${scientific(ph.flops)} FLOPs${perToken?' / token':''}</strong>`}</li>`;
    }).join('')+'</ul>';
  }
  function calculationDetails(p){
    const comparison=p.paperComparison;
    const diagnostic=comparison?`<p>Paper total <strong>${scientific(comparison.reported)}</strong> FLOPs. Operator scenarios differ by ${[comparison.differencePercent,comparison.upperDifferencePercent].filter(x=>x!=null).map(x=>(x>=0?'+':'')+x.toFixed(2)+'%').join(' to ')}. Accounting and packing may differ.</p>`:'';
    const cases=(p.auditCases||[]).map(row=>`<details class="compute-phase-accounting">
      <summary>${escape(row.name)} · ${row.flops.toExponential(5)} FLOPs</summary>
      <p>${escape(row.note)}</p>${phaseList(row.phases,false)}
      <p>Forward ${scientific(row.forward)} · backward ${scientific(row.backward)} FLOPs</p>
      <ul>${Object.entries(row.byModule).map(([key,value])=>`<li>${escape(key.replaceAll('_',' '))} · ${scientific(value)}</li>`).join('')}</ul>
    </details>`).join('');
    return diagnostic+(cases?`<h4>Separate calculations · outside the plotted value</h4>${cases}`:'');
  }
  function disclosedDetails(p,metric){
    const value=metricText(p,metric)+' '+metrics[metric].unit;
    const sources=p.sources.filter(url=>url.startsWith('https://')).map((url,i)=>
      `<a href="${escape(url)}" target="_blank" rel="noopener noreferrer">Source${p.sources.length>1?' '+(i+1):''} ↗</a>`).join(' · ');
    return `<div class="compute-detail-title"><strong>${escape(p.label)}</strong><span>${escape(p.date)}</span><b>${escape(value)}</b></div>
      ${p.scope?`<p>${escape(p.scope)}</p>`:''}<div class="compute-sources">${sources}</div>`;
  }
  function details(p,metric='compute',deferBody=false){
    if(p.basis==='metric-only')return positive(metricValue(p,metric))?disclosedDetails(p,metric):'';
    const perToken=p.flopsPerToken!=null;
    const value=perToken?p.flopsPerToken:p.flops,upper=perToken?p.upperFlopsPerToken:p.upperFlops;
    const range=scientificRange(value,upper);
    const badge=p.basis==='chart-derived'?(p.chartDerivation?.unitVerified?'Official chart value':'Chart-derived · inferred'):p.basis==='rumor'?'Rumor · unverified':p.basis==='reported'?'Paper-reported':p.basis==='hardware'?'Hardware-derived · conditional':p.estimateKind==='conditional'?'Conditional estimate':p.estimateKind==='scenario_range'?'Operator estimate · scenarios':p.estimateKind==='attention_bounds'?'Operator estimate · attention bounds':'Operator estimate';
    return `<div class="compute-detail-title"><strong>${escape(p.label)}</strong><span class="compute-badge ${p.basis==='rumor'?'rumor':''}">${metric==='compute'?'':'Compute basis · '}${badge}</span><span>${escape(p.date)} · ${p.coverageBand?p.coverageBand.map(row=>tokenLabel(row.tokens)).join(' – ')+' tokens counted':p.tokens?tokenLabel(p.tokens)+' tokens'+(p.tokensRumor?' (rumor)':''):'Total training tokens undisclosed'}</span><span>${escape(parameterLabel(p))}</span><b>${metric==='compute'?range+' FLOPs'+(perToken?' / token':''):positive(metricValue(p,metric))?metricFormat(metricValue(p,metric),metric)+' '+metrics[metric].unit:'Not plotted · '+metrics[metric].missing+' undisclosed'}</b></div>
      <details class="compute-explanation">
      <summary>FLOPs calculation and sources</summary>
      ${deferBody?'':explanation(p,metric)}
      </details>`;
  }
  function explanation(p,metric){
    const perToken=p.flopsPerToken!=null;
    const upper=perToken?p.upperFlopsPerToken:p.upperFlops;
    const range=scientificRange(perToken?p.flopsPerToken:p.flops,upper);
    const comparison=p.comparison?.estimate?`<div class="compute-comparison"><strong>Independent operator estimate</strong><p>${scientific(p.comparison.estimate)}${p.comparison.upperEstimate?' – '+scientific(p.comparison.upperEstimate):''} FLOPs (${(100*(p.comparison.estimate/p.flops-1)).toFixed(2)}%${p.comparison.upperEstimate?' to '+(100*(p.comparison.upperEstimate/p.flops-1)).toFixed(2)+'%':''} vs. reported).</p><p>${escape(p.comparison.note||'')}</p></div>`:'';
    return `${metric!=='compute'?`<p>Pre-training compute: ${range} FLOPs${perToken?' / token':''}.</p>`:''}
      <p>${escape(p.scope)}</p>
      ${p.flopsPerStep!=null?`<p><strong>${scientific(p.flopsPerStep)} FLOPs / step</strong> · ${p.tokensPerStep.toLocaleString('en-US')} tokens per batch. Total update count unverified.</p>`:''}
      ${p.chartDerivation?.transform==='log10'?`<div class="compute-comparison"><strong>Read from the official chart</strong><ul><li>Chart coordinate log10(FLOPs) = ${p.chartDerivation.log10Flops}; 10^${p.chartDerivation.log10Flops} = ${p.flops.toExponential(4)} FLOPs</li><li>${escape(p.chartDerivation.note)}</li></ul></div>`:p.chartDerivation?`<div class="compute-comparison"><strong>Public chart reconstruction · unit inferred</strong><ul><li>Raw compute: ${p.chartDerivation.rawCompute.toLocaleString('en-US',{maximumFractionDigits:10})}</li><li>Assuming ${escape(p.chartDerivation.assumedUnit)}: raw value * 1e15 * 86,400 = ${p.flops.toExponential(6)} FLOPs</li><li>OpenAI's chart code does not label the unit or the complete FLOPs accounting.</li>${p.priorRumor?`<li>Earlier leak: ${scientific(p.priorRumor.flops)} FLOPs · rumor, retained separately.</li>`:''}</ul></div>`:''}
      ${comparison}${sensitivityDetails(p.sensitivity)}${calculationDetails(p)}
      ${p.coverageBand?`<div class="compute-comparison"><strong>Phase-coverage band · seqlen 8,192 assumed</strong><ul>${p.coverageBand.map(row=>`<li>${escape(row.label)} · ${tokenLabel(row.tokens)} tokens: <strong>${scientific(row.flops)} FLOPs</strong></li>`).join('')}</ul><p>Same architecture and sequence length; only the included training phases differ. This is not a statistical uncertainty interval.</p></div>`:''}
      ${p.phaseAccounting?`<details class="compute-phase-accounting"><summary>Architecture changes and compute coverage</summary><ul>${p.phaseAccounting.map(ph=>`<li><strong>${escape(ph.stage)}</strong>: ${escape(ph.architecture)}<br>${escape(ph.workload)}</li>`).join('')}</ul><p>The 45-day budget cannot be assigned to these phases from the disclosed information. Do not multiply the final DSA configuration by all tokens or add adaptation FLOPs again.</p></details>`:''}
      <div class="compute-detail-columns"><div><h4>Training inputs</h4>${hardwareInputs(p.hardwareBudget)}${phaseList(p.phases,perToken)}${p.upperPhases?`<details class="compute-phase-accounting"><summary>Second scenario · training inputs</summary>${phaseList(p.upperPhases,perToken)}</details>`:''}${p.scenarioNote?`<p>${escape(p.scenarioNote)} The interval does not represent statistical uncertainty.</p>`:''}</div>
      <div><h4>${p.basis==='reported'?'Independent estimate':'Forward + backward'} by module${upper?' · scenario endpoints':''}${perToken?' / token':''}</h4>${Object.keys(p.byModule).length?`<ul>${Object.entries(p.byModule).map(([name,value])=>`<li>${escape(name.replaceAll('_',' '))}: <strong>${scientificRange(value,p.upperByModule?.[name]!==value?p.upperByModule?.[name]:null)}</strong></li>`).join('')}</ul>`:'<p>No verified operator breakdown is available for this value.</p>'}</div></div>
      <div class="compute-sources">${p.sources.filter(u=>/^https:\/\//.test(u)).map((u,i)=>`<a href="${escape(u)}" target="_blank" rel="noopener noreferrer">${u.includes('reflection.ai/api/interactive-app/')?'Official chart source':u.includes('reflection.ai/blog/')?'Announcement':u.includes('observablehq.com')?'Public chart source':u.includes('ridgerzhu.com')?'Reconstruction':u.includes('x.com/')?'Discovery post':u.includes('openai.com')?'Announcement':u.includes('nvidia.com')?'Hardware specifications':u.includes('reddit.com')?'Leak (unverified)':u.includes('arxiv')||u.includes('.pdf')?'Paper':u.includes('config.json')?'Model config':u.includes('huggingface.co')?'Model card / code':'Implementation'}${i?' '+(i+1):''} -></a>`).join(' · ')} · <a href="/assets/data/${escape(p.inputPath)}" target="_blank" rel="noopener">${escape(p.label)} · compute inputs -></a></div>`;
  }
  function legend(metric){
    return `<span><i style="background:${plotInk('dense')}"></i>Dense</span><span><i style="background:${plotInk('moe')}"></i>MoE</span><span><i style="background:${plotInk('hybrid')}"></i>Hybrid</span>${metric!=='compute'?`<span><i style="background:${plotInk('unknown')}"></i>Unspecified architecture</span>`: ''}${metric==='compute'?`<span style="color:${plotInk('reported')}">□ Paper-reported</span><span style="color:${plotInk('hardware')}">Hardware-derived range</span><span style="color:${plotInk('chart')}">◌ Chart-derived · check scope</span><span>Context / phase-coverage scenarios</span>`:''}<span style="color:${plotInk('rumor')}">◆ Rumor</span>`;
  }
  function mount(host,data,{onSelect=()=>{},onResize=()=>{},hasArchitecture=()=>false,getModel=()=>null}={}){
    let selected=data.points[0]?.id||'',selectedLab='',metric='compute',focusModel=false;
    let matches=null,keywordLabels=[],clearKeywords;
    const points=allPoints(data),labs=labSeries(points,data.labs),pointsById=new Map(points.map(p=>[p.id,p]));
    const omitted=data.omitted.filter(x=>x.category==='missing_inputs');
    const omittedById=new Map(data.omitted.map(p=>[p.id,p]));
    const choices=[...new Map([...data.omitted,...points].map(p=>[p.id,p])).values()].sort((a,b)=>(a.date||getModel(a.id)?.date||'9999').localeCompare(b.date||getModel(b.id)?.date||'9999'));
    const selectedLabel=id=>pointsById.get(id)?.label||getModel(id)?.label||omittedById.get(id)?.label||id;
    host.innerHTML=`<div class="compute-heading"><h2 id="compute-heading">Pre-training compute</h2><span class="compute-count">${data.points.length} models · active/total for MoE</span></div>
      <p class="compute-intro"><strong>Pre-training FLOPs only. SFT and RL post-training are excluded.</strong> Switch the Y-axis between compute, total parameters and processed training tokens. Each logarithmic axis shows all models with a value for that metric. Select a point for inputs and scope.</p>
      <div class="compute-metric-picker" role="group" aria-label="Y-axis metric"><strong>Y-axis</strong>${Object.entries(metrics).map(([id,m])=>`<button type="button" data-compute-metric="${id}" aria-pressed="${id===metric}" aria-label="${m.label}"><span class="metric-full">${m.label}</span><span class="metric-short">${m.shortLabel}</span></button>`).join('')}</div>
      <p class="compute-axis-note" role="status" aria-live="polite"></p>
      <p class="compute-keyword-status" role="status" hidden></p>
      <div class="compute-lab-picker"><label>Research lab <select class="compute-lab-select" aria-label="Highlight a research lab in the compute graph"><option value="">All labs</option>${labs.map(l=>`<option value="${escape(l.id)}">${escape(l.label)}</option>`).join('')}</select></label><button type="button" data-compute-reset disabled>Show all models</button><span class="compute-lab-status" role="status" aria-live="polite">All labs · ${data.points.length} models</span></div>
      <p class="compute-lab-hint">Select a model in the timeline or plot to highlight it. Select a lab to compare its models. Dotted lines show release order.</p>
      <div class="compute-legend">${legend(metric)}</div>
      <label class="compute-model-picker">Model<select class="compute-model-select" aria-label="Select a model in the compute plot"><option value="">Select a model</option>${choices.map(p=>`<option value="${escape(p.id)}">${escape(p.label)}</option>`).join('')}</select></label>
      <div class="compute-plot">
        <div class="compute-scroll" data-diagram-viewport="Compute plot" tabindex="0" aria-label="Model trends plot; enlarge to read and scroll inside the plot">${svg(data,selected)}</div>
      </div>
      <div class="compute-detail" aria-live="polite"></div>
      <div class="mobile-selection-links"><button type="button" data-atlas-jump="selected">View selected architecture</button><button type="button" data-atlas-jump="history">Model history</button></div>
      <details class="compute-table"><summary>Details</summary>
        <details class="compute-estimates"><summary>Compute estimates and omitted models</summary>
          <p class="compute-method">Operator estimates count forward + backward matmuls, causal attention, selected routed and shared experts. Embedding / LM head, norms, optimizer updates and recomputation excluded. Paper-reported, hardware-derived, chart-derived and rumor values keep their original scope. Chart-derived units may be inferred. Weight release is not an inclusion requirement.</p>
          <div class="compute-table-scroll"><table><thead><tr><th>Model</th><th>Date</th><th>FLOPs</th></tr></thead><tbody>${data.points.map(p=>`<tr><td><button type="button" data-compute-id="${escape(p.id)}">${escape(p.label)}</button></td><td>${escape(p.date)}</td><td>${scientific(p.flops)}${p.upperFlops?' – '+scientific(p.upperFlops):''}</td></tr>`).join('')}</tbody></table></div><p>Operator estimates need architecture dimensions and a processed-token workload, regardless of weight release. Separately labeled hardware estimates use GPU time and utilization. Missing inputs and related checkpoints:</p><ul>${omitted.map(p=>`<li><strong>${escape(p.label)}</strong>: ${escape(p.reason)}</li>`).join('')}</ul></details>
        ${(data.perToken||[]).length?`<details class="compute-token-panel"><summary>FLOPs/token · total training tokens unverified</summary><div class="compute-per-token">${data.perToken.map(p=>`<button type="button" data-compute-id="${escape(p.id)}">${escape(p.label)} · ${scientificRange(p.flopsPerToken,p.upperFlopsPerToken)} FLOPs/token</button>`).join('')}</div></details>`:''}
      </details>`;
    const axisStatus=()=>{
      const shown=metricPoints(data,metric),missing=(data.catalogSize||points.length)-shown.length;
      const status=host.querySelector('.compute-keyword-status');
      if(status){
        status.hidden=!matches;
        const count=matches?shown.filter(p=>matches.has(p.id)).length:0;
        status.textContent=matches?`${keywordLabels.join(' AND ')} · ${count} of ${matches.size} matches on this axis`:'';
      }
      host.querySelector('.compute-axis-note').textContent=`${shown.length} models shown${missing?` · ${missing} without ${metrics[metric].missing} excluded`:''}.`+(metric==='parameters'?' MoE uses total parameters, including inactive experts.':metric==='tokens'?' Processed pre-training tokens, not unique corpus size.':'');
      host.querySelector('.compute-count').textContent=`${shown.length} models · ${metrics[metric].label}`;
    };
    const setFocus=enabled=>{
      host.classList.toggle('has-model-focus',enabled);
      host.querySelector('[data-compute-reset]').disabled=!enabled&&!selectedLab&&!matches;
    };
    const focusLab=()=>{
      host.querySelectorAll('[data-compute-lab]').forEach(n=>{
        const active=n.dataset.computeLab===selectedLab;
        n.classList.toggle('is-active',active);
        n.classList.toggle('is-dimmed',!!selectedLab&&!active);
        if(active)n.parentNode.appendChild(n);
      });
      host.querySelectorAll('.compute-point').forEach(n=>{
        n.classList.toggle('is-keyword-match',!!matches?.has(n.dataset.computeId));
        const active=(pointsById.get(n.dataset.computeId)?.labs||[]).includes(selectedLab);
        n.classList.toggle('is-lab-active',!!selectedLab&&active);
        n.classList.toggle('is-lab-dimmed',!!selectedLab&&!active);
      });
      const lab=labs.find(l=>l.id===selectedLab),shown=metricPoints(data,metric);
      const count=lab?shown.filter(p=>p.labs.includes(selectedLab)).length:shown.length;
      host.querySelector('.compute-lab-status').textContent=lab
        ? `${lab.label} · ${count} ${count===1?'model · no connecting line':'models'}${count===0?' on this axis':''}`
        : `All labs · ${count} models`;
    };
    const mobile=host.ownerDocument?.defaultView?.matchMedia('(max-width: 760px), (max-width: 950px) and (pointer: coarse)');
    const card=host.querySelector('.compute-detail');
    const closeOnMobile=()=>{
      const panel=card.querySelector?.('.compute-explanation');
      if(mobile?.matches&&panel)panel.open=false;
    };
    mobile?.addEventListener('change',closeOnMobile);
    const update=(id,notify=false,focus=true)=>{
      const point=pointsById.get(id);
      selected=id;
      focusModel=focus;
      const picker=host.querySelector('.compute-model-select');
      // Some timeline-only announcements have no entry in the compute ledger.
      const placeholder=picker.options?.[0];
      if(placeholder){
        const unlisted=id&&!pointsById.has(id)&&!omittedById.has(id);
        placeholder.value=unlisted?id:'';
        placeholder.textContent=unlisted?selectedLabel(id):'Select a model';
      }
      picker.value=id;
      let target;
      host.querySelectorAll('.compute-point').forEach(n=>{
        const active=n.dataset.computeId===id;
        n.classList.toggle('selected',active);
        n.setAttribute('aria-pressed',String(active));
        if(active)target=n;
      });
      const missing=!point||!positive(metricValue(point,metric));
      setFocus(focusModel&&!missing);
      // Reveal the marker and label within the plot only.
      if(focusModel&&target){
        const viewport=host.querySelector('.compute-scroll');
        if(viewport&&(viewport.scrollWidth>viewport.clientWidth||viewport.scrollHeight>viewport.clientHeight)){
          const box=target.getBoundingClientRect(),frame=viewport.getBoundingClientRect();
          if(box.left<frame.left||box.right>frame.left+viewport.clientWidth)
            viewport.scrollLeft+=(box.left+box.right-viewport.clientWidth)/2-frame.left;
          if(box.top<frame.top||box.bottom>frame.top+viewport.clientHeight)
            viewport.scrollTop+=(box.top+box.bottom-viewport.clientHeight)/2-frame.top;
        }
      }
      // Selection stays in sync with history even when this axis has no point to highlight.
      card.hidden=missing;
      card.innerHTML=missing?'':details(point,metric,mobile?.matches);
      if(!missing&&point.basis!=='metric-only'&&!hasArchitecture(id))
        card.innerHTML+='<p class="compute-panel-note">Model details below: <code>NotImplementedError</code>.</p>';
      // On phones keep the calculation out of the live region until explicitly expanded.
      if(!missing&&point.basis!=='metric-only'&&mobile?.matches){
        const panel=card.querySelector('.compute-explanation');
        panel.open=false;
        panel.addEventListener('toggle',function expand(){
          if(!panel.open)return;
          panel.removeEventListener('toggle',expand);
          panel.insertAdjacentHTML('beforeend',explanation(point,metric));
          onResize();
        });
      }
      axisStatus();
      if(notify)onSelect(id);
      onResize();
    };
    host.addEventListener('click',e=>{
      if(e.target.hasAttribute?.('data-compute-reset')){
        selectedLab='';
        clearKeywords?.();
        host.querySelector('.compute-lab-select').value='';
        focusLab();
        update(selected,false,false);
        return;
      }
      const toggle=e.target.closest('[data-compute-metric]');
      if(toggle?.dataset.computeMetric){
        const next=toggle.dataset.computeMetric;if(!metrics[next]||next===metric)return;
        metric=next;
        host.querySelectorAll('[data-compute-metric]').forEach(n=>n.setAttribute('aria-pressed',String(n.dataset.computeMetric===metric)));
        host.querySelector('.compute-scroll').innerHTML=svg(data,selected,selectedLab,metric);
        host.querySelector('.compute-legend').innerHTML=legend(metric);
        host.querySelector('.compute-method').hidden=metric!=='compute';
        const perToken=host.querySelector('.compute-token-panel');if(perToken)perToken.hidden=metric!=='compute';
        focusLab();update(selected,false,focusModel);return;
      }
      const n=e.target.closest('[data-compute-id]');if(n)update(n.dataset.computeId,true);
    });
    host.addEventListener('keydown',e=>{const n=e.target.closest('.compute-point');if(n&&['Enter',' '].includes(e.key)){e.preventDefault();update(n.dataset.computeId,true);}});
    // Toggle does not bubble. Capture it for newly selected models as well.
    host.addEventListener('toggle',()=>onResize(),true);
    host.querySelector('.compute-lab-select').addEventListener('change',e=>{
      selectedLab=e.target.value;
      focusModel=false;
      setFocus(false);
      focusLab();
      onResize();
    });
    host.querySelector('.compute-model-select').addEventListener('change',e=>{if(e.target.value)update(e.target.value,true);});
    update(selected,false,false);
    function highlight(ids,labels=[],clear){
      matches=ids;keywordLabels=labels;clearKeywords=ids?clear:null;
      host.classList.toggle('has-keyword-filter',!!matches);
      focusLab();
      axisStatus();
      setFocus(focusModel&&positive(metricValue(pointsById.get(selected)||{},metric)));
    }
    return {select:(id,focus=true)=>update(id,false,focus),highlight};
  }
  const api={layout,svg,details,mount,scientific,labSeries,metricPoints,metricValue};
  if(typeof module==='object'&&module.exports)module.exports=api;else root.ModelComputeChart=api;
})(typeof window!=='undefined'?window:globalThis);
