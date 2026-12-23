/* The graph and model data are separate so a new entry needs no UI rewrite. */
(function () {
  'use strict';
  const source = window.ModelEvolutionData, core = window.ModelEvolutionCore;
  const data = window.ModelHistoryMap.catalog(source);
  const counts = window.ModelHistoryMap.coverage(data);
  const lineage = window.ModelHistoryMap.lineage(data);
  const byId = new Map(source.models.map(model => [model.id, model]));
  const canSelect = id => byId.has(id);
  const hasDetails = id => canSelect(id) && byId.get(id).selectable !== false && byId.get(id).detailMode !== 'notes';
  const canSwitch = m => !!m && window.ModelHistoryMap.hasCoverage(m,data.profiles);
  const labs = new Map(data.labs.map(lab => [lab.id, lab]));
  const labLabel = model => model.labLabel || (model.jointLabs||[model.lab]).map(id=>labs.get(id).label).join(' / ');
  const chronologicalModels = [...data.models].sort((a,b)=>a.date.localeCompare(b.date));
  const defaultModel = chronologicalModels.at(-1)?.id || data.baseline;
  const searchKey = text => String(text).normalize('NFKD').toLowerCase().replace(/α/g,'alpha').replace(/σ/g,'sigma').replace(/π/g,'pi').replace(/[^a-z0-9]/g,'');
  const searchModels = query => {
    const words=query.trim().split(/\s+/).map(searchKey).filter(Boolean);
    return words.length ? chronologicalModels.filter(m=>words.every(word=>searchKey(m.label+' '+m.id+' '+labLabel(m)+' '+labs.get(m.lab).label+' '+(m.searchAliases||'')).includes(word))) : [];
  };
  const el = id => document.getElementById(id);
  const esc = core.escape;
  const viewNames = {'relative-bias':'Input-dependent position bias','mhc':'mHC read / mix / write','index-compressor':'Indexer compression','kv-compressor':'Token compression','csa-indexer':'Lightning indexer',overview:'Overview','parallel-block':'Parallel layer',attention:'Attention','encoder-attention':'Encoder attention','cross-attention':'Cross-attention','mla-inference':'Inference','mla-absorbed':'Equivalent absorbed form','mla-cache':'MLA cache','dsa-indexer':'DSA indexer','dsa-selection':'Selected KV','msa-indexer':'MSA indexer','msa2-indexer':'MSA2 indexer','msa2-pooling':'Index-key pooling','msa2-training':'Indexer KL training','msa2-lookahead':'Two-layer lookahead','msa2-visual-moe':'Visual expert choice','mistral-cache':'KV / index sharing',vision:'Vision input',attnres:'Attention depth read','attnres-mlp':'FFN / MoE depth read','attnres-final':'Final depth read','qk-clip':'Q/K clipping','loop-message':'Loop message gate','loop-schedule':'Shared-weight loop','pruning':'Pruning and healing','kda-state':'KDA state',shortconv:'ShortConv','static-shortconv':'Static ShortConv','dynamic-shortconv':'Dynamic ShortConv','depth-residual':'Depth-scaled residual',mamba:'Mamba-2','shared-expert':'Shared expert',mlp:'MLP',moe:'MoE',expert:'Expert MLP',norm:'Normalization','residual-gate':'Residual gate','lm-head':'lmhead'};
  Object.assign(viewNames,{'gated-norm':'Channel gate (GatedNorm)',xsa:'Exclusive Self Attention','ced-block':'Single-Pass mHC block','csa-full':'CSA2 Full','csa-reindex':'CSA2 Reindex','csa-reuse':'CSA2 Reuse','csa-sharing':'KV / index sharing',ngram:'N-gram memory','qwen-gr':'Gated Residual','qwen-gdn-block':'GDN + MoE layer','qwen-qsa-block':'QSA + MoE layer',qsa:'Qwen Sparse Attention'});
  Object.assign(viewNames,{smebu:'SMEBU bias update','trinity-norm':'Depth-scaled sandwichnorm'});
  viewNames['glm-pass1']='Pass 1 · sparse MLA';
  const glmModes=[['glm-pass1','Pass 1 · select / reuse'],['attention','Pass 2 · two banks'],['dsa-indexer','Indexer']];
  const isGlmAttention=(id,view)=>id==='glm54'&&glmModes.some(([key])=>key===view);
  Object.assign(viewNames,{'ihc':'iHC read / write','hy-engram':'Engram','msa-training':'MSA training','mtp-training':'MTP training','embedding-gradient':'Embedding gradient','kpool':'KPool indexer'});
  let state = core.initialState(defaultModel),navigation,missingRoute=null;
  const modelSelectionListeners=new Set();let announcedModel=null;
  window.ModelEvolutionSelection={
    current:()=>missingRoute?.selected||state.selected,
    select:id=>selectModel(id),
    list(){
      return chronologicalModels.map(m=>({
        id:m.id,label:m.label,lab:labLabel(m),year:m.date.slice(0,4),
        timelineOnly:m.selectable===false,milestone:m.detailMode==='notes',disabled:!canSwitch(m)
      })).reverse();
    },
    switchModel(id){
      if(!canSwitch(byId.get(id))||(!missingRoute&&id===state.selected))return;
      // Keep only a compatible module. Layer numbers and variants belong to the old model.
      const view=missingRoute||byId.get(id).diagramAvailable===false?'overview':state.view;
      const forView=name=>readRoute(window.ModelEvolutionNavigation.format({selected:id,view:name}));
      let route=forView(view);
      if(route.view==='overview'&&(view==='mlp'||view==='moe'))route=forView(view==='mlp'?'moe':'mlp');
      navigation.navigate(route,routeSnapshot());
      restoreRoute(route);
      historyMap.spotlight(id);
    },
    subscribe(listener){modelSelectionListeners.add(listener);return ()=>modelSelectionListeners.delete(listener);},
    highlight(ids,labels,clear){
      historyMap.highlight(ids);
      computeChart.highlight(ids,labels,clear);
      scheduleHeight();
    }
  };
  const motionQuery = window.matchMedia('(prefers-reduced-motion: reduce)');
  let hasFlow=false;
  let playbackStartVariant=null;
  let playbackStartLayer=null,playbackLayer=0;
  const forward=window.ModelEvolutionForward.mount({panel:el('forward-controls'),plane:el('diagram-plane'),play:el('forward-play'),reset:el('forward-reset'),slider:el('forward-progress'),status:el('forward-status'),speed:el('forward-speed'),scope:el('forward-scope'),bars:el('forward-layer-bars'),counter:el('forward-counter'),guide:el('forward-guide'),depth:el('depth-propagation'),renderDepth:window.ModelEvolutionDepth.render,previous:el('forward-previous'),next:el('forward-next'),motion:motionQuery,requestFrame:requestAnimationFrame,cancelFrame:cancelAnimationFrame});
  let computeChart,historyMap;
  const layout = core.timeline(data,{compact:document.body?.dataset?.timelineDensity==='compact'});
  const historyScroll = el('history-scroll');

  function safeLink(url, label) {
    const allowed=/^https?:\/\//.test(url)||/^\/assets\/data\/(?:checkpoint_stats|compute_inputs)\/[\w.-]+\.json$/.test(url);
    return allowed ? `<a href="${esc(url)}" target="_blank" rel="noopener noreferrer">${esc(label)} -></a>` : esc(label);
  }
  function inlineNote(text) {
    // Keep authored LaTeX intact; links/code are separate tokens and raw HTML stays escaped.
    const tokens=/\[([^\]]+)\]\((https?:\/\/[^\s)]+|\/assets\/data\/(?:checkpoint_stats|compute_inputs)\/[\w.-]+\.json)\)|`([^`]+)`|(\$\$[\s\S]+?\$\$|\\\([\s\S]+?\\\)|\\\[[\s\S]+?\\\]|\$(?!\s)[^$]+?\$)/g;
    let html='',last=0;
    for(const match of text.matchAll(tokens)) {
      html+=esc(text.slice(last,match.index));
      if(match[4]!==undefined) html+=window.AtlasMath?window.AtlasMath.html(match[4]):esc(match[4]);
      else html+=match[3]===undefined?safeLink(match[2],match[1]):`<code>${esc(match[3])}</code>`;
      last=match.index+match[0].length;
    }
    return html+esc(text.slice(last));
  }
  function noteList(notes, highlightedNotes=new Set(), highlightClass='architecture-highlight', figures=[], inserted=new Set()) {
    return notes.map(note=>{
      if(note.table){
        const {headers,rows}=note.table;
        return `<li class="note-table"><div class="note-table-scroll" tabindex="0" role="region" aria-label="Model note comparison"><table><thead><tr>${headers.map(cell=>`<th scope="col">${inlineNote(cell)}</th>`).join('')}</tr></thead><tbody>${rows.map(row=>`<tr>${row.map((cell,i)=>i?`<td>${inlineNote(cell)}</td>`:`<th scope="row">${inlineNote(cell)}</th>`).join('')}</tr>`).join('')}</tbody></table></div></li>`;
      }
      const text=typeof note==='string'?note:note.text;
      // Classification markers stay in the authored data, not the visible notes.
      if(!text.trim()||/^milestone(?:\s*\([^)]*\))?$/i.test(text.trim()))return noteList(note.children||[],highlightedNotes,highlightClass,figures,inserted);
      const attached=figures.filter(figure=>figure.afterNotePrefix&&text.replace(/`/g,'').startsWith(figure.afterNotePrefix)&&!inserted.has(figure));
      attached.forEach(figure=>inserted.add(figure));
      const childItems=(note.children?.length?noteList(note.children,highlightedNotes,highlightClass,figures,inserted):'')+trainingFigures(attached);
      if(note.category&&!childItems)return '';
      const children=childItems?`<ul>${childItems}</ul>`:'';
      const className=note.category?'note-category':note.highlight==='green'?'training-highlight':highlightedNotes.has(text)?highlightClass:'';
      // Backticks select authored highlights; render their contents as prose/links.
      const displayText=className&&!note.category?text.replace(/`([^`\n]+)`/g,'$1'):text;
      const label=note.category?`<span class="note-category-label">${inlineNote(displayText)}</span>`:className?`<span class="note-item-label">${inlineNote(displayText)}</span>`:inlineNote(displayText);
      return `<li${className?` class="${className}"`:''}>${label}${children}</li>`;
    }).join('');
  }
  function recipeNotes(recipe, fields) {
    return Object.entries(fields).filter(([key])=>recipe[key]).map(([key,label])=>{
      const value=recipe[key];
      const note=typeof value==='object'?{text:value.name,children:value.items || []}:{text:`${label}: ${value}`};
      return note;
    });
  }
  function trainingFigures(figures = []) {
    return figures.filter(figure=>/^\/assets\/images\/[\w/.-]+$/.test(figure.src)).map(figure=>{
      const size=Number.isInteger(figure.width)&&Number.isInteger(figure.height)&&figure.width>0&&figure.height>0?` width="${figure.width}" height="${figure.height}"`:'';
      const statistics=/^\/assets\/data\/checkpoint_stats\/[\w-]+\.json$/.test(figure.statisticsPath||'')?` · <a href="${esc(figure.statisticsPath)}" target="_blank" rel="noopener noreferrer">Measurement statistics (JSON) -></a>`:'';
      return `<li class="note-evidence"><figure class="training-evidence"><a href="${esc(figure.src)}" target="_blank" rel="noopener noreferrer" aria-label="Open full-size figure: ${esc(figure.alt)}"><img src="${esc(figure.src)}" alt="${esc(figure.alt)}"${size} loading="lazy"></a><figcaption>${inlineNote(figure.caption)}<br>${safeLink(figure.source,figure.sourceLabel)} · <a href="${esc(figure.src)}" target="_blank" rel="noopener noreferrer">Full-size figure -></a>${statistics}</figcaption></figure></li>`;
    }).join('');
  }
  function routeState(route){
    if(!route||!canSelect(route.selected))return null;
    const model=byId.get(route.selected),base=data.profiles[model.profile];
    const stage=base?.stages?.[route.stage]?route.stage:'final',profile=core.stageProfile(base,stage);
    const inventory=window.ModelEvolutionOverview.layers(profile,model);
    let index=Number.isInteger(route.index)&&route.index>=0&&route.index<inventory.n?route.index:0;
    // An expert deep link must open a routed layer. A normal model visit
    // starts at the embedding, including any dense prefix.
    if(route.index===undefined&&(profile?.focusModule||['hy4','hy4flash'].includes(profile?.decoderVariant))&&!route.layer&&['moe','expert','shared-expert'].includes(route.view)){
      const first=inventory.attention.findIndex((_,i)=>window.ModelEvolutionForward.variantFor(profile,inventory,i)==='primary');
      if(first>=0)index=first;
    }
    if(route.index===undefined&&route.layer){
      const found=inventory.attention.findIndex((_,i)=>window.ModelEvolutionForward.variantFor(profile,inventory,i)===route.layer);
      if(found>=0)index=found;
    }
    if(isGlmAttention(model.id,route.view)&&(index<26||index>=54))index=26;
    if(model.id==='hy4flash'){
      if(route.view==='hy-engram'&&!profile.engramLayers.includes(index+1))index=profile.engramLayers[0]-1;
      if(route.view==='dsa-indexer'&&inventory.attention[index]!=='DSA')index=0;
    }
    if(model.id==='glm53flash'&&route.view==='kpool'&&inventory.attention[index]!=='DSA')index=inventory.attention.indexOf('DSA');
    if(model.id==='kimik31'&&route.view==='dsa-indexer'&&inventory.attention[index]!=='DSA')index=inventory.attention.indexOf('DSA');
    const layer=profile&&inventory.n?window.ModelEvolutionForward.variantFor(profile,inventory,index):'primary';
    let view=Object.hasOwn(viewNames,route.view)?route.view:'overview';
    if(!hasDetails(model.id))view='overview';
    return {selected:model.id,stage,layer,view,index,explicitFirst:!!profile?.focusModule&&layer==='dense'};
  }
  function routeSnapshot(){return missingRoute||routeState({...state,index:playbackStartLayer??playbackLayer});}
  const routeViews=new Map();
  function availableViews(route){
    const key=[route.selected,route.stage,route.layer].join('/');
    if(routeViews.has(key))return routeViews.get(key);
    const model=byId.get(route.selected),profile=core.stageProfile(data.profiles[model.profile],route.stage),seen=new Set(),queue=['overview'];
    if(profile?.mlaInferenceReviewed||profile?.decoderVariant==='mistral4'){
      queue.push('mla-inference','mla-cache');
      if(profile.decoderVariant==='mistral4')queue.push('mla-absorbed');
    }
    while(queue.length){
      const view=queue.shift();if(seen.has(view)||!Object.hasOwn(viewNames,view))continue;
      seen.add(view);
      for(const node of core.buildGraph(profile,model,view,route.layer).nodes)if(node.detail&&!seen.has(node.detail))queue.push(node.detail);
    }
    routeViews.set(key,seen);return seen;
  }
  function readRoute(hash){
    const parsed=window.ModelEvolutionNavigation.parse(hash);
    if(hash.startsWith('#/models/')&&parsed&&!canSelect(parsed.selected))return {selected:parsed.selected,view:'overview',missing:true};
    const route=hash===''?routeState(core.initialState(defaultModel)):routeState(parsed);
    if(route&&route.view!=='overview'&&!availableViews(route).has(route.view))route.view='overview';
    return route;
  }
  function restoreRoute(route){
    if(route.missing){
      missingRoute=route;
      architectureDiff?.update(null);
      forward.setGraph(null);
      el('selected-model-section').hidden=true;
      el('model-list').value='';
      el('proof-model-label').textContent='Models';
      const notice=el('unknown-model');
      notice.textContent='Model not found ('+route.selected+'). Choose another model from the timeline.';
      notice.hidden=false;
      announcedModel=null;
      computeChart.select(route.selected,true);
      scheduleHeight();
      return;
    }
    missingRoute=null;
    const {index,explicitFirst,...restored}=route;
    state=restored;playbackLayer=index;playbackStartLayer=index;playbackStartVariant=state.layer;
    // A fresh visit shows the full plot. A model link or history change focuses its point.
    if(announcedModel!==state.selected)computeChart.select(state.selected,announcedModel!==null||!!location.hash);
    el('model-search').value='';renderSearch();render();
    el('selection-announcement').textContent=byId.get(state.selected).label+' · '+viewNames[state.view];
  }
  function dispatch(action,previous=routeSnapshot()) {
    if(missingRoute&&action.type!=='select')return;
    missingRoute=null;
    state = action.type==='select'?core.initialState(action.id):core.reduce(state, action);
    if(['select','stage'].includes(action.type)){
      playbackLayer=playbackStartLayer=0;
      playbackStartVariant=null;
    }
    // Store only explicit navigation. onVariant updates playback without history writes.
    const next=routeSnapshot();
    if(isGlmAttention(next.selected,next.view))playbackLayer=playbackStartLayer=next.index;
    state={...state,layer:next.layer};
    navigation?.navigate(next,previous);
    if(action.type==='select')computeChart.select(state.selected);
    render();
  }
  function selectModel(id, locate = false, fromTree = false) {
    if (!canSelect(id)) return;
    el('model-search').value='';renderSearch();
    dispatch({type:'select',id});
    if (locate) locateModel();
    if (!fromTree) historyMap.spotlight(id);
    el('selection-announcement').textContent = byId.get(id).label + (byId.get(id).selectable!==false?' selected. Notes are updated below.':' selected. Sources are updated below.');
  }
  function locateModel(instant = false) {
    historyMap.openDetail();
    const p = layout.positions[state.selected];
    if(!p)return;
    historyScroll.scrollTo({top:Math.max(0,p.y-layout.header-32),left:Math.max(0,p.x-(historyScroll.clientWidth-p.width)/2),behavior:instant || motionQuery.matches ? 'auto' : 'smooth'});
  }
  function renderSearch() {
    const query=el('model-search').value||'',matches=searchModels(query);
    el('model-search-panel').hidden=!query.trim();
    el('model-search-status').textContent=!query.trim()?'':matches.length?`${matches.length} matching ${matches.length===1?'entry':'entries'} · oldest first`:'No matching models.';
    el('model-search-results').innerHTML=matches.map(m=>`<li><button type="button" data-search-model="${esc(m.id)}"${m.selectable===false?' class="timeline-only"':''}><strong>${esc(m.label)}</strong><span>${esc(labLabel(m))} · ${esc(m.dateLabel)}${m.selectable===false?' · Timeline only':''}</span></button></li>`).join('');
    scheduleHeight();
  }
  const relationLabels=window.ModelHistoryMap.kinds;
  function renderTrace(model,trace){
    const name=id=>byId.get(id).label;
    const other=e=>e.toId===model.id?e.fromId:e.toId;
    const jump=(id,label=name(id),hint='')=>`<button type="button" data-trace-model="${esc(id)}" title="${esc([name(id),byId.get(id).dateLabel,hint].filter(Boolean).join(' · '))}">${esc(label)}</button>`;
    const row=e=>{
      const divider=['sibling','parallel'].includes(e.kind)?' ↔ ':['people','context','chronology'].includes(e.kind)?' · ':' → ';
      const refs=[e.source,...(e.also||[])].map((url,i)=>safeLink(url,'Source '+(i+1))).join(' ');
      const method=e.originOf?e.originOf+' origin':e.moeTopic||e.method;
      const badge=relationLabels[e.kind]+(method?' · '+method:'');
      return `<li><div><span class="relation-kind ${e.kind}">${esc(badge)}</span> ${jump(e.fromId)}${divider}${jump(e.toId)}</div>${esc(e.note)} <span class="trace-refs">${refs}</span></li>`;
    };
    const short=window.ModelHistoryMap.compactName;
    const groups=new Map();
    const chip=(key,id,hint='')=>{
      if(!groups.has(key))groups.set(key,[]);
      groups.get(key).push(jump(id,short(name(id)),hint));
    };
    const direct=new Map(trace.direct.map(e=>[other(e),e]));
    const focus=e=>{
      if(e.originOf&&e.toId===model.id)return e.originOf+' from';
      if(e.originOf&&e.kind!=='family')return e.originOf+' in';
      if(e.kind==='transfer')return e.toId===model.id?'Base / teacher':'Derived models';
      if(e.kind==='family'||['series','branch','flagship'].includes(e.lineage))return 'Series';
      if(e.kind==='chronology')return 'Lab order';
      if(e.moeTopic)return e.toId===model.id?'Earlier MoE work':'Later MoE work';
      if(e.kind==='parallel')return 'Shared method';
      if(e.kind==='design')return e.toId===model.id?'Earlier designs':'Later designs';
      return relationLabels[e.kind];
    };
    for(const id of trace.ids){
      const e=direct.get(id);
      chip(e?focus(e):'Earlier paths',id,e?.note);
    }
    const priority=['Series',relationLabels.sibling,'Lab order','Base / teacher','Derived models',
      'Earlier MoE work','Later MoE work','Earlier designs','Later designs',
      'Shared method',relationLabels.foundation,relationLabels.research,relationLabels.context,relationLabels.people,'Earlier paths'];
    const rank=k=>k.endsWith(' from')?-1:k.endsWith(' in')?1.5:priority.indexOf(k);
    const sorted=[...groups.keys()].sort((a,b)=>rank(a)-rank(b));
    const chips=sorted.map(k=>`<span>${esc(k)}</span>${groups.get(k).join('')}`).join('');
    el('history-trace').innerHTML=`<strong>${esc(short(model.label))}</strong>${chips}`;
    el('history-trace').scrollLeft=0;
    el('history-evidence-label').textContent='Why connected? ('+(trace.direct.length+trace.earlier.length)+')';
    const ordered=[...direct.values()];
    ordered.sort((a,b)=>rank(focus(a))-rank(focus(b)));
    const papers=trace.papers.map(p=>safeLink(p.url,p.label)).join('');
    el('edge-note').innerHTML=`<ul>${ordered.map(row).join('')}</ul>`+
      (papers?`<h4>Module papers</h4><div class="module-papers">${papers}</div>`:'')+
      (trace.earlier.length?`<h4>Earlier connections</h4><ul>${trace.earlier.map(row).join('')}</ul>`:'');
  }
  function renderHistory() {
    el('model-list').innerHTML=chronologicalModels.map(m=>`<option value="${esc(m.id)}"${m.selectable===false?' class="timeline-only"':''}>${esc(m.dateLabel+' · '+m.label+' · '+labLabel(m)+(m.selectable===false?' · Timeline only':''))}</option>`).join('');
    el('history-canvas').style.width = layout.width + 'px';
    el('history-canvas').style.height = layout.height + 'px';
    el('lab-headings').style.setProperty('--lane-dot',layout.dotOffset+'px');
    el('lab-headings').innerHTML = '<span class="year-heading">YEAR</span>' + layout.regions.map((region,index) => `<div class="region-group" data-region="${esc(region.id)}" style="width:${region.width}px;margin-right:${index<layout.regions.length-1?layout.regionGap:0}px;--region-tint:var(--region-${region.id},${region.tint})"><div class="region-heading"><span>${esc(region.label)} · ${counts[region.id]}</span></div><div class="region-labs">${region.labs.map(lab => `<div class="lab-heading" style="width:${lab.width}px;--lab-color:${lab.color}"${lab.regionNote?` title="${esc(lab.regionNote)}"`:''}><i></i>${esc(lab.label)}</div>`).join('')}</div></div>`).join('');
    el('history-regions').innerHTML = layout.regions.map(region => `<div class="history-region" style="left:${region.x}px;top:${layout.header}px;width:${region.width}px;--region-tint:var(--region-${region.id},${region.tint})"></div>`).join('');
    el('history-lanes').innerHTML = layout.columns.map(lab => `<span class="lab-lane" style="left:${lab.x+layout.dotOffset}px;top:${layout.header}px" data-lane="${esc(lab.id)}"></span>`).join('');
    el('history-years').innerHTML = layout.years.map(year => `<div class="year-row" style="top:${year.y}px;height:${year.height}px"><span>${year.year}</span></div>`).join('');
    el('history-year').innerHTML = layout.years.map(year => `<option value="${year.year}">${year.year}</option>`).join('');
    const edgeSvg = el('history-edges');
    edgeSvg.setAttribute('viewBox',`0 0 ${layout.width} ${layout.height}`);
    edgeSvg.setAttribute('width',layout.width);
    edgeSvg.setAttribute('height',layout.height);
    const jointLinks=data.models.filter(m=>m.jointLabs).flatMap(m=>m.jointLabs.map(id=>{
      const p=layout.positions[m.id],column=layout.columns.find(c=>c.id===id);
      return `<path class="collaboration-link" d="M ${column.x+layout.dotOffset} ${p.dotY-24} Q ${column.x+layout.dotOffset} ${p.dotY} ${p.dotX} ${p.dotY}" style="stroke:${labs.get(id).color}"><title>${esc(labLabel(m)+' · joint work')}</title></path>`;
    })).join('');
    const dots=Object.values(layout.positions);
    edgeSvg.innerHTML = jointLinks + data.edges.map((edge,i) => {
      return `<path class="history-edge ${esc(edge.kind)}${edge.onFocus?' on-focus':''}" data-edge="${i}" d="${window.ModelHistoryMap.detailPath(layout,edge,dots)}"><title>${esc(relationLabels[edge.kind]+': '+edge.note)}</title></path>`;
    }).join('');
    el('history-nodes').innerHTML = data.models.map(model => {
      const p = layout.positions[model.id];
      const timelineOnly=model.selectable===false;
      const status=timelineOnly ? ' · Timeline only; details not covered.' : '';
      return `<button type="button" class="history-node ${esc(model.kind)}${timelineOnly?' timeline-only':''}" data-model="${esc(model.id)}" style="left:${p.x}px;top:${p.y}px;width:${p.width}px;--lab-color:${labs.get(model.lab).color}" aria-pressed="false"${timelineOnly?' title="'+esc(model.summary||"Timeline only. Details not implemented.")+'"':''} aria-label="${esc(model.label+' · '+labLabel(model)+' · '+model.dateLabel+status)}"><span class="model-dot" aria-hidden="true"></span><span class="history-node-label"><strong>${esc(model.label)}</strong><small>${esc(model.dateLabel)}${timelineOnly?' · Timeline only':''}</small></span></button>`;
    }).join('');
  }
  function renderPublications(model) {
    const publications=[...(model.publicationLinks||[])];
    const code=model.modelCode;
    if(code){
      const [repository,permalink]=code.url.split('/blob/');
      const [commit,...path]=permalink.split('/');
      const revision=commit.slice(0,8);
      publications.push({
        label:'Model code · '+code.source,url:code.url,
        date:code.revisionDate,dateLabel:'rev. '+(code.revisionDate||revision),
        description:repository.split('/').slice(-2).join('/')+' · '+path.join('/')+' @ '+revision
      });
    }
    // One source per event. A related paper should not displace the model report.
    const find=pattern=>publications.find(p=>pattern.test(p.label));
    const primary=new Set([
      find(/^Announcement$/)||find(/^Announcement \/ weights$/)||find(/^(Blog \/ news|Research page|Project page|Architecture blog|Release history)$/),
      find(/^arXiv v1$/)||find(/^Report/)||find(/(family|system card|withdrawn).*arXiv v1$/i),
      find(/^Weight(s| release)/)||find(/^Base weight release$/),
      find(/^Model code · /)||find(/^Repository$/)
    ].filter(Boolean));
    if(!primary.size&&publications.length)primary.add(publications[0]);
    const extra=publications.filter(p=>!primary.has(p));
    const totals={},counts={};
    for(const p of publications)totals[p.label]=(totals[p.label]||0)+1;
    const linkHTML=link=>{
      const suffix=totals[link.label]>1?' '+(counts[link.label]=(counts[link.label]||0)+1):'';
      const label=link.label+suffix;
      const shortLabel=link.label.startsWith('Model code · ')?'Code':
        ({'Report / model card':'Model card','Weight release':'Weights'}[link.label]||link.label)+suffix;
      const date=link.date?`<time datetime="${esc(link.date)}">${esc(link.dateLabel)}</time>`:`<span>${esc(link.dateLabel||'Date unverified')}</span>`;
      const description=[label,link.description,link.dateBasis].filter(Boolean).join(' · ');
      return `<a href="${esc(link.url)}" target="_blank" rel="noopener noreferrer" title="${esc(description)}" aria-label="${esc(label+' · '+(link.dateLabel||'Date unverified'))}"><span>${esc(shortLabel)}</span><span class="publication-date">${date}</span></a>`;
    };
    const host=el('model-publication-links');
    host.hidden=!publications.length;
    host.innerHTML=[...primary].map(linkHTML).join('')+(extra.length?`
      <button type="button" class="more-sources" aria-expanded="false" aria-controls="secondary-sources">More sources (${extra.length})</button>
      <div id="secondary-sources" hidden>${extra.map(linkHTML).join('')}</div>`:'');
  }
  function renderSelection(model) {
    architectureDiff?.update(model);
    historyMap.onSelection(model.id);
    el('model-list').value=model.id;
    el('proof-model-label').textContent=model.label;
    el('model-list').classList.toggle('is-timeline-only',model.selectable===false);
    el('history-year').value=model.date.slice(0,4);
    document.querySelectorAll('[data-model]:not(:disabled)').forEach(node => node.setAttribute('aria-pressed',String(node.dataset.model===model.id)));
    const trace=window.ModelHistoryMap.trace(data,model.id);
    el('history-edges').querySelectorAll('[data-edge]').forEach(node => {
      const edge=data.edges[Number(node.dataset.edge)],active=trace.highlight.has(edge);
      node.classList.toggle('active',active);node.classList.toggle('dimmed',!active);
    });
    renderTrace(model,trace);
    el('history-position').textContent = model.label+' · '+model.dateLabel;
    el('model-lab').textContent = labLabel(model);
    el('model-name').textContent = model.label;
    const relatives=window.ModelHistoryMap.lineageLinks(lineage.get(model.id));
    el('model-lineage').innerHTML=relatives;
    el('model-lineage').hidden=!relatives;
    const kindLabel = model.kind==='exception' ? 'Encoder–decoder exception' : '';
    el('model-meta').textContent = !hasDetails(model.id) ? model.dateLabel : [model.dateLabel,kindLabel,model.baseLabel ? 'Base architecture: '+model.baseLabel : ''].filter(Boolean).join(' · ');
    const index=chronologicalModels.indexOf(model);
    el('model-count').textContent = String(index+1).padStart(2,'0')+' / '+chronologicalModels.length;
    el('previous-model').disabled = index===0;
    el('next-model').disabled = index===chronologicalModels.length-1;
  }
  Object.assign(viewNames,{'beam2-residual':'nGPT + mHC · activation space','beam2-mtp':'GLAD-MTP draft head','beam2-local-attention':'Local attention'});
  function renderBreadcrumbs() {
    const trail = ['overview'];
    const profile=data.profiles[byId.get(state.selected).profile];
    if((profile?.fusedParallel||profile?.parallelBlock)&&['attention','mlp'].includes(state.view))trail.push('parallel-block');
    if (['expert','shared-expert'].includes(state.view)) trail.push('moe');
    if(state.selected==='glm54'&&state.view==='dsa-indexer')trail.push('glm-pass1');
    else if (['relative-bias','mla-inference','mla-absorbed','mla-cache','dsa-indexer','dsa-selection','msa-indexer','msa2-indexer','msa2-pooling','msa2-training','msa2-lookahead','mistral-cache','kda-state'].includes(state.view) || (state.view==='shortconv' && ['kimik3','kimik31'].includes(state.selected))) trail.push('attention');
    if(state.view==='msa-training')trail.push('attention','msa-indexer');
    if(state.view==='kpool')trail.push('attention');
    if (state.view!=='overview') trail.push(state.view);
    el('breadcrumbs').innerHTML = trail.map((view,i) => (i ? '<span aria-hidden="true">/</span>' : '') + (i===trail.length-1 ? `<span aria-current="page">${viewNames[view]}</span>` : `<button type="button" data-view="${view}">${viewNames[view]}</button>`)).join('');
  }
  // Build the picker once per navigation. Playback only changes its selection.
  function renderLayers(profile, model) {
    if(isGlmAttention(model.id,state.view)){
      const host=el('layer-options'),source=playbackLayer+1-(playbackLayer-26)%4;
      host.hidden=false;
      host.classList.toggle('architecture-highlight',false);
      const options=Array.from({length:28},(_,i)=>`<option value="${26+i}"${26+i===playbackLayer?' selected':''}>L${27+i}</option>`).join('');
      const label=state.view==='attention'?'Pass 2 skips indexing':state.view==='dsa-indexer'?'Pass 1 indexer at L'+source:source===playbackLayer+1?'Runs the indexer':'Reuses L'+source+' IDs';
      host.innerHTML=`<label class="layer-select">Core layer <select data-glm-layer aria-label="GLM-5.4 core layer">${options}</select></label><span class="layer-index-note">${label} · L${source}–${source+3} share token IDs. Each layer has its own KV.</span>`;
      return;
    }
    const inventory=window.ModelEvolutionOverview.layers(profile,model),groups=profile?window.ModelEvolutionForward.layerGroups(profile,inventory):[];
    if(profile?.decoderVariant==='mistral4'){
      el('layer-options').hidden=false;
      el('layer-options').innerHTML=`<label class="layer-select">Current layer <select data-ml4-layer aria-label="Mistral Large 4 current layer">${Array.from({length:inventory.n},(_,i)=>`<option value="${i}"${i===playbackLayer?' selected':''}>${i+1} / ${inventory.n}</option>`).join('')}</select></label><span class="layer-index-note">MLA + DSA · paths switch with the current layer</span>`;
      const select=el('layer-options').querySelector('[data-ml4-layer]');
      return (key,layer)=>{if(select)select.value=String(layer);};
    }
    const multiple = profile && (groups.length>1 || profile.stages);
    el('layer-options').hidden = !multiple;
    el('layer-options').classList.toggle('architecture-highlight',!!model.highlights?.includes('layerPattern'));
    const stageLabels=profile?.stageLabels||{initial:'Initial · SWA + CLA + YOCO',final:'Final · DSA'};
    const stages=profile?.stages?`<div class="stage-options" role="group" aria-label="Architecture stage"><strong>Architecture stage</strong>${Object.entries(stageLabels).map(([id,label])=>`<button type="button" data-stage="${id}" aria-pressed="${state.stage===id}">${esc(label)}</button>`).join('')}</div>`:'';
    const firstIndex=profile?.focusModule||window.ModelFlowOverview.supports(model.id)?1:0;
    const groupLabel=(g,full=false)=>g.label+' ('+(inventory?.applications?'applications':'layers')+' '+g.indices.slice(0,full?Infinity:8).map(i=>i+firstIndex).join(', ')+(!full&&g.indices.length>8?', …':'')+')';
    el('layer-options').innerHTML = stages+(multiple?`<div class="layer-variants" role="group" aria-label="Layer groups">${groups.map(g=>`<button type="button" data-layer="${g.variant}" data-layer-index="${g.indices[0]}" title="${esc(groupLabel(g,true))}" aria-label="${esc(groupLabel(g,true))}" aria-pressed="${state.layer===g.variant&&g.indices.includes(playbackLayer)}">${esc(groupLabel(g))}</button>`).join('')}</div><p class="layer-index-note">${inventory?.applications?'The progress bar identifies the stored layer and core pass.':'Layer indices start at '+firstIndex+'.'} Hover for the full list.</p>`:'');
    if(!multiple)return;
    const buttons=el('layer-options').querySelectorAll('[data-layer]');
    return (key,layer)=>buttons.forEach((button,i)=>{
      const selected=groups[i].variant===key&&groups[i].indices.includes(layer);
      button.setAttribute('aria-pressed',String(selected));
    });
  }
  function renderMlaModes(profile) {
    const host=el('mla-modes'),ml4=profile?.decoderVariant==='mistral4';
    if(profile&&isGlmAttention(state.selected,state.view)){
      host.hidden=false;
      host.innerHTML='<span>Sparse MLA</span>'+glmModes.map(([key,label])=>`<button type="button" data-mla-view="${key}" aria-pressed="${state.view===key}">${label}</button>`).join('');
      return;
    }
    host.hidden=!(profile?.mlaInferenceReviewed||ml4)||!['attention','mla-inference','mla-absorbed','mla-cache'].includes(state.view);
    const modes=[['attention',profile?.decoderVariant==='glm5'?'Expanded forward':'Training'],['mla-inference',profile?.decoderVariant==='glm5'?'Latent-space view':'Inference'],...(ml4&&state.view!=='attention'?[['mla-absorbed','Equivalent absorbed form']]:[])];
    host.innerHTML=host.hidden?'':`<span>MLA computation</span>${modes.map(([view,label])=>`<button type="button" data-mla-view="${view}" aria-pressed="${view===(state.view==='mla-cache'?'mla-inference':state.view)}">${label}</button>`).join('')}`;
  }
  function renderFlow() {
    el('flow-source').hidden=!hasFlow;
  }
  function renderModelNotes(model) {
    const architectureNotes=model.architectureNotes.filter(n=>!(n.category&&n.text==='notes')).map(n=>n.category&&n.text==='arch'?{...n,children:(n.children||[]).filter(child=>child.text!=='module dimensions')}:n);
    el('model-notes').innerHTML=noteList(architectureNotes,new Set(model.highlightNotes || []));
    const recipe=model.training;
    const fields={optimizer:'Optimizer',initialization:'Initialization',batch:'Batch size',schedule:'Learning-rate schedule',stability:'Stability',regularization:'Regularization'};
    const isCompute=note=>note.category&&note.text==='compute';
    const optimizationNotes=model.trainingNotes.filter(note=>!isCompute(note));
    const computeNotes=model.trainingNotes.filter(isCompute);
    const insertedFigures=new Set(),figures=model.trainingFigures||[];
    el('training-notes').innerHTML=noteList(model.notesFromChronology?optimizationNotes:[...recipeNotes(recipe,fields),...optimizationNotes],new Set(model.trainingHighlightNotes || []),'training-highlight',figures,insertedFigures)+trainingFigures(figures.filter(figure=>!insertedFigures.has(figure)));
    el('compute-notes').innerHTML=noteList(model.notesFromChronology?computeNotes:[...recipeNotes(recipe,{tokens:'Training tokens'}),...computeNotes],new Set(model.highlightNotes || []));
    const infraNotes=model.notesFromChronology?model.infraNotes:[...recipeNotes(model.infra,{hardware:'Hardware',precision:'Precision',duration:'Training time',utilization:'Utilization'}),...model.infraNotes];
    el('infra-notes').innerHTML=noteList(infraNotes);
    for(const group of ['compute','infra'])el(group+'-details').hidden=!el(group+'-notes').innerHTML;
  }
  let fullDiagram='',outlineActive=false;
  function flowMode(full){
    if(full===(fullDiagram===state.selected))return;
    fullDiagram=full?state.selected:'';
    render(forward.position());
  }
  el('flow-simple').addEventListener('click',()=>flowMode(false));
  el('flow-full').addEventListener('click',()=>flowMode(true));
  const flowLinks={
    inkling2mini:[['attnres','Attention read'],['attnres-mlp','MoE read'],['attnres-final','Final read'],['attention','Attention'],['moe','MoE'],['loop-message','Messages']],
    inkling2:[['attnres','Attention read'],['attnres-mlp','MoE read'],['static-shortconv','ShortConv'],['attnres-final','Final read']],
    kimik3:[['attnres','Attention read'],['attnres-mlp','FFN / MoE read'],['attnres-final','Final read']],
    kimik31:[['attnres','Attention read'],['attnres-mlp','FFN / MoE read'],['attention','Gated DSA','DSA'],['dsa-indexer','DSA indexer','DSA'],['attnres-final','Final read']],
    glm54:[['loop-schedule','Loop schedule'],['glm-pass1','Pass 1 MLA'],['attention','Pass 2 MLA'],['residual-gate','Gate equation']],
    qwen4max:[['qwen-gr','Gated residual']]
  };
  function render(resumeAt) {
    if(missingRoute)return;
    el('unknown-model').hidden=true;
    el('selected-model-section').hidden=false;
    if(announcedModel!==state.selected){
      announcedModel=state.selected;
      renderPublications(byId.get(state.selected));
      el('compute-details').open=el('infra-details').open=false;
      modelSelectionListeners.forEach(listener=>listener(state.selected));
    }
    const model=byId.get(state.selected),profile=core.stageProfile(data.profiles[model.profile],state.stage);
    const hasOutline=window.ModelFlowOverview.supports(model.id)&&state.view==='overview';
    if(fullDiagram!==model.id)fullDiagram='';
    outlineActive=hasOutline&&!fullDiagram;
    el('flow-mode').hidden=!hasOutline;
    el('flow-simple').setAttribute('aria-pressed',String(outlineActive));
    el('flow-full').setAttribute('aria-pressed',String(!outlineActive));
    el('model-explorer').classList.toggle('outline-active',outlineActive);
    el('flow-layer').hidden=el('flow-links').hidden=el('flow-summary').hidden=!outlineActive;
    if(!outlineActive)for(const id of ['flow-map','flow-depth','flow-layers'])el(id).innerHTML='';
    el('flow-links').innerHTML=outlineActive?flowLinks[model.id].map(([view,label,route])=>`<button type="button" data-detail="${view}"${route?' data-attention-route="'+route+'"':''}>${label} ↗</button>`).join(''):'';
    const notesOnly=!hasDetails(model.id);
    const comparison=el('stream-carry-example');
    el('qwen-gr-example').hidden=notesOnly||model.id!=='qwen4max'||state.view!=='qwen-gr';
    const beamRotation=state.view==='beam2-residual';
    const mixed=state.view==='mhc'||(model.id==='dsv41'&&state.view==='residual-gate');
    comparison.hidden=notesOnly||(!mixed&&!beamRotation&&state.view!=='ihc');
    if(comparison.hidden)comparison.innerHTML='';
    else{
      const example=window.ResidualDepthFlow.carryGeometry(state.view);
      comparison.innerHTML=beamRotation
        ? '<details><summary>Compare with standard mHC and iHC before the write</summary>'+example+'</details>'
        : example;
    }
    const milestoneNotes=notesOnly&&model.selectable!==false&&model.notesFromChronology&&
      (model.architectureNotes.some(n=>n.category&&n.text==='arch')||model.trainingNotes.length>0||model.infraNotes.length>0);
    const diagramPending=model.diagramAvailable===false;
    if(notesOnly||diagramPending){window.mathContext=null;window.studyView={model:model.id,view:''};window.dispatchEvent?.(new Event('study-route'));}
    renderMlaModes(notesOnly||diagramPending?null:profile);
    el('detail-unimplemented').hidden=model.selectable!==false&&!diagramPending;
    el('detail-unimplemented-message').textContent=notesOnly?`${model.label}: detailed model analysis has not been implemented.`:diagramPending?`${model.label}: the architecture diagram has not been implemented. Model notes are available below.`:'';
    for(const id of ['model-overview','training-section','architecture-pane'])el(id).hidden=notesOnly||diagramPending;
    el('technical-notes').hidden=notesOnly&&!milestoneNotes;
    el('model-explorer').classList.toggle('notes-only',notesOnly);
    el('model-explorer').classList.toggle('diagram-pending',diagramPending&&!notesOnly);
    renderSelection(model);
    el('rumor-alert').hidden=!model.rumor;
    el('rumor-alert').textContent=model.id==='gpt4'?'*rumor alert · architecture, model size and training tokens; chart-derived compute is labeled separately':'*rumor alert';
    const generalNotes=model.architectureNotes.filter(n=>n.category&&n.text==='notes').flatMap(n=>n.children||[]);
    const generalHTML=noteList(generalNotes,new Set(model.highlightNotes || []));
    el('general-notes-section').hidden=!generalHTML;
    el('general-notes').innerHTML=generalHTML;
    el('sources-heading').textContent=notesOnly?'Sources':'Sources & scope';
    el('sources-panel').open=false;
    el('diagram-references').open=false;
    el('diagram-key').open=false;
    el('dimension-panel').open=false;
    el('source-scope').hidden=notesOnly;
    el('source-scope').textContent=notesOnly?'':[model.scope,profile && profile.scope].filter(Boolean).join(' ');
    el('model-sources').innerHTML=model.sources.map(source=>`<li>${safeLink(source.url,source.label)}</li>`).join('');
    if(notesOnly||diagramPending){
      forward.setGraph(null);
      // Clear the previous model so hidden diagrams cannot retain stale flow or details.
      for(const id of ['model-overview','training-timeline','diagram-plane','diagram-references','detail-description','breadcrumbs','layer-options','model-notes','training-notes','compute-notes','infra-notes'])el(id).innerHTML='';
      el('detail-description').hidden=true;
      el('dimension-panel').hidden=true;
      el('dimension-evidence').innerHTML='';
      el('diagram-plane').classList.toggle('wide-diagram',false);
      if(!notesOnly||milestoneNotes)renderModelNotes(model);
      hasFlow=false;renderFlow();scheduleHeight();return;
    }
    el('model-overview').innerHTML=window.ModelEvolutionOverview.architecture(profile,model,{showLayers:false});
    el('training-timeline').innerHTML=window.ModelEvolutionOverview.training(model);
    const inventory={...window.ModelEvolutionOverview.layers(profile,model),modules:model.stack?.moduleTypes};
    const depthTopology=window.ModelEvolutionDepth.topology(profile,inventory);
    const indexForGraph=playbackStartLayer??playbackLayer;
    const layerProfile=window.ModelEvolutionForward.profileAtLayer(profile,indexForGraph);
    const readers=window.ModelEvolutionDepth;
    const kind=state.view==='attnres-final'?'final':state.view==='attnres-mlp'?'mlp':'attention';
    const read=state.view.startsWith('attnres');
    const k3Read=read&&['kimik3','kimik31'].includes(model.id)?readers.k3Context(depthTopology,indexForGraph,kind):null;
    const inklingRead=read&&['inkling2','inkling2mini'].includes(model.id)?readers.inklingContext(depthTopology,indexForGraph,kind):null;
    const readFormula=k3Read?items=>readers.k3Trace(k3Read,items,true):
      inklingRead?items=>readers.inklingTrace(depthTopology,inklingRead,items):null;
    const graph=core.buildGraph(read?{...layerProfile,k3Read,inklingRead}:layerProfile,model,state.view,state.layer);
    const topology=el('diagram-topology');
    const trinity=profile?.decoderVariant==='trinity';
    const normDetail=(trinity&&state.view==='trinity-norm')||(profile?.outputGainInit&&state.view==='norm');
    topology.hidden=profile?.normPlacement!=='sandwich'||(state.view!=='overview'&&!normDetail);
    topology.textContent=topology.hidden?'':trinity?'DSSN · Pangu Ultra → Trinity Large':
      profile.outputGainInit?'DSSN · introduced in Huawei Pangu Ultra':
      'SandwichNorm · normalization before and after each sublayer'+(profile.inferredBody?' · inferred placement':'');
    renderBreadcrumbs();
    window.mathContext={m:model,profile,view:state.view,g:graph,layer:state.layer,i:indexForGraph,outline:outlineActive};
    window.studyView={model:model.id,view:state.view};
    window.dispatchEvent?.(new Event('study-route'));
    const markLayer=renderLayers(profile,model);
    if(!outlineActive)el('diagram-plane').innerHTML=core.svg(graph);
    const disabled=!window.ModelEvolutionForward.canPlay(profile,graph);
    let sequence=null;
    if(state.view==='overview'&&graph.glmLoopOverview&&!disabled){
      sequence=window.ModelEvolutionForward.glmLoopSequence(graph);
    }else if(state.view==='overview'&&inventory.n&&!disabled&&!graph.fullModelTopology){
      const {assignments,views}=window.ModelEvolutionForward.layerViews(profile,inventory,(key,route,ffn,index)=>core.withFFNCircuit(core.withAttentionCircuit(core.buildGraph(window.ModelEvolutionForward.profileAtLayer(profile,index),model,'overview',key),route),ffn,profile));
      sequence=window.ModelEvolutionForward.modelSequence(views,inventory,assignments,profile.encoderDecoder?'encoder-decoder':profile.kind);
    }else if(graph.playbackScope==='layer-module'&&inventory.n&&!disabled){
      const {assignments,views}=window.ModelEvolutionForward.layerViews(profile,inventory,(key,route,ffn,index)=>core.buildGraph(window.ModelEvolutionForward.profileAtLayer(profile,index),model,state.view,key),{perLayer:true});
      sequence=window.ModelEvolutionForward.modelSequence(views,inventory,assignments,'layer-module');
    }
    const outline=outlineActive?window.ModelFlowOverview.create(model.id,inventory,depthTopology,sequence,{
      el,depth:window.ModelEvolutionDepth,block:view=>core.svg(core.buildGraph(profile,model,view))
    }):null;
    // A fresh model or route plays by default. Swapping layouts keeps the transport state.
    const autoplay=!Number.isFinite(resumeAt)||forward.isPlaying();
    forward.setGraph(graph,{readFormula,outline,resumeAt,autoplay,overview:state.view==='overview',disabled,inventory,sequence,hideLayerBars:!!outline||profile?.macroOverview,depthTopology,startVariant:playbackStartVariant,startLayer:graph.playbackScope==='layer-module'||(outline&&depthTopology?.attnres)?(playbackStartLayer??playbackLayer):playbackStartLayer,renderGraph:g=>core.svg(g),onVariant:(key,layer)=>{state={...state,layer:key};playbackLayer=layer;if(!outline)markLayer?.(key,layer);}});
    playbackStartVariant=null;playbackStartLayer=null;
    if(architectureDiff?.open())forward.visibility(true);
    el('diagram-plane').classList.toggle('wide-diagram',!outline&&Math.max(graph.width,...Object.values(sequence?.views||{}).map(v=>v.graph.width))>600);
    hasFlow=graph.streams.length>0;
    renderFlow();
    const review=data.diagramReviews[model.profile],references=el('diagram-references');
    references.hidden=!review;
    const sourceLabels=profile?.decoderVariant==='command'
      ? {code:'Transformers implementation',config:profile.vision?'Official config':'Converted config · MLX Community'}
      : model.id==='pangupro'
      ? {code:'Mirrored implementation',config:'Mirrored config'}
      : model.id==='pangur' ? {code:'Inference code',config:'Official config'}
      : {code:'Official implementation',config:'Official config'};
    references.innerHTML=review ? '<summary>Diagram evidence</summary><ul>'+review.refs.filter(ref=>!ref.views||ref.views.includes(state.view)).map(ref=>`<li><span class="reference-basis">${esc(ref.sourceLabel||{figure:'Figure checked',text:'Paper text',...sourceLabels}[ref.basis])}</span> ${safeLink(ref.url,ref.label)}</li>`).join('')+`</ul><p>${esc(review.note)}</p>` : '';
    const description=el('detail-description');
    description.hidden=state.view==='overview';
    description.innerHTML=state.view==='overview'?'':`<strong>${esc(graph.title)}</strong>${esc(graph.description)}`;
    const dimensionSources=model.dimensionEvidence||profile?.dimensionEvidence||{};
    el('dimension-panel').hidden=!Object.values(dimensionSources).some(links=>links.length);
    el('dimension-evidence').innerHTML=Object.entries({paper:'Paper / report',...sourceLabels}).map(([kind,label])=>{
      const links=(dimensionSources[kind]||[]).slice(0,3);
      return `<p><strong>${label}:</strong> ${links.length?links.map((url,i)=>safeLink(url,label+(links.length>1?' '+(i+1):''))).join(' · '):'No exact public source recovered'}</p>`;
    }).join('');
    renderModelNotes(model);
    scheduleHeight();
  }
  let heightRequest=0,lastHeight=0;
  function scheduleHeight() {
    if(heightRequest)return;
    heightRequest=requestAnimationFrame(()=>{
      heightRequest=0;
      const height=Math.ceil(el('atlas').getBoundingClientRect().height)+(el('proof')?.offsetHeight||0)+2;
      if(height!==lastHeight && window.parent!==window){lastHeight=height;window.parent.postMessage({type:'model-evolution-height',height},'*');}
    });
  }

  for(const id of ['history-trace','edge-note'])el(id).addEventListener('click',event=>{
    const button=event.target.closest('[data-trace-model]');
    if(!button||!byId.has(button.dataset.traceModel))return;
    const previous=state.selected;
    historyMap.follow(button.dataset.traceModel);
    if(event.detail===0)el('history-trace').querySelector('[data-trace-model="'+previous+'"]')?.focus({preventScroll:true});
  });
  const countHelp=el('tree-count-help'),countNote=el('tree-count-note');
  function showCountHelp(visible){
    countHelp.setAttribute('aria-expanded',String(visible));
    countNote.hidden=!visible;
  }
  countHelp.addEventListener('pointerenter',e=>{if(e.pointerType==='mouse')showCountHelp(true);});
  countHelp.addEventListener('pointerleave',e=>{if(e.pointerType==='mouse')showCountHelp(false);});
  countHelp.addEventListener('click',event=>showCountHelp(event.pointerType==='mouse'||countNote.hidden));
  countHelp.addEventListener('blur',()=>showCountHelp(false));
  document.addEventListener('pointerdown',event=>{if(!countNote.hidden&&!countHelp.contains(event.target))showCountHelp(false);});
  document.addEventListener('keydown',event=>{if(event.key==='Escape'&&!countNote.hidden)showCountHelp(false);});
  el('model-publication-links').addEventListener('click',event=>{
    const toggle=event.target.closest('.more-sources');
    if(!toggle)return;
    const group=el(toggle.getAttribute('aria-controls'));
    group.hidden=!group.hidden;
    toggle.setAttribute('aria-expanded',String(!group.hidden));
    scheduleHeight();
  });
  el('stream-carry-example').addEventListener('input',event=>window.ResidualDepthFlow.updateCarryGeometry(event.target));
  el('history-nodes').addEventListener('click',event=>{const button=event.target.closest('[data-model]');if(button)selectModel(button.dataset.model);});
  el('model-lineage').addEventListener('click',event=>{
    const link=event.target.closest('[data-lineage-model]');
    if(!link||event.metaKey||event.ctrlKey||event.shiftKey||event.altKey)return;
    event.preventDefault();
    selectModel(link.dataset.lineageModel);
  });
  el('model-list').addEventListener('change',event=>selectModel(event.target.value,true));
  el('model-search').addEventListener('input',renderSearch);
  el('model-search').addEventListener('keydown',event=>{
    if(event.key==='Escape'){event.preventDefault();el('model-search').value='';renderSearch();}
    if(event.key==='Enter'){
      event.preventDefault();
      const first=searchModels(el('model-search').value||'').find(m=>canSelect(m.id));
      if(first)selectModel(first.id,true);
    }
    if(event.key==='ArrowDown'){
      const first=el('model-search-results').querySelector('button:not(:disabled)');
      if(first){event.preventDefault();first.focus();}
    }
  });
  el('model-search-results').addEventListener('click',event=>{
    const button=event.target.closest('[data-search-model]');
    if(button&&canSelect(button.dataset.searchModel)){selectModel(button.dataset.searchModel,true);el('model-search').focus({preventScroll:true});}
  });
  el('locate-model').addEventListener('click',()=>locateModel());
  el('history-year').addEventListener('change',event=>{
    const year=layout.years.find(item=>String(item.year)===event.target.value);
    if(year)historyMap.openDetail();
    if(year)historyScroll.scrollTo({top:year.y-layout.header,behavior:motionQuery.matches?'auto':'smooth'});
  });
  ['previous','next'].forEach(direction=>el(direction+'-model').addEventListener('click',()=>{
    const index=chronologicalModels.indexOf(byId.get(state.selected))+(direction==='next'?1:-1);
    if(chronologicalModels[index])selectModel(chronologicalModels[index].id,true);
  }));
  // Route the circuit shortcuts through the same history as diagram clicks.
  for(const container of [el('proof'),el('parts')])container?.addEventListener('click',event=>{
    const link=event.target.closest('a[href^="#/models/"]');
    if(!link||event.metaKey||event.ctrlKey||event.shiftKey||event.altKey||event.button>0)return;
    const route=readRoute(link.hash);
    if(!route||route.missing)return;
    event.preventDefault();
    navigation.navigate(route,routeSnapshot());
    restoreRoute(route);
    window.dispatchEvent?.(new Event('atlas-show-circuit'));
  });
  el('breadcrumbs').addEventListener('click',event=>{const button=event.target.closest('[data-view]');if(button)dispatch({type:'detail',view:button.dataset.view});});
  el('mla-modes').addEventListener('click',event=>{
    const button=event.target.closest('[data-mla-view]');
    if(button&&(state.selected==='glm54'?isGlmAttention(state.selected,button.dataset.mlaView):['attention','mla-inference','mla-absorbed'].includes(button.dataset.mlaView)))dispatch({type:'detail',view:button.dataset.mlaView});
  });
  el('layer-options').addEventListener('change',event=>{
    const glm=event.target.dataset.glmLayer!==undefined&&isGlmAttention(state.selected,state.view);
    if(!glm&&event.target.dataset.ml4Layer===undefined)return;
    const previous=routeSnapshot(),model=byId.get(state.selected),profile=core.stageProfile(data.profiles[model.profile],state.stage),inventory=window.ModelEvolutionOverview.layers(profile,model);
    const index=Number(event.target.value);if(!Number.isInteger(index)||index<0||index>=inventory.n)return;
    if(glm&&(index<26||index>=54))return;
    playbackLayer=playbackStartLayer=index;
    dispatch({type:'layer',layer:window.ModelEvolutionForward.variantFor(profile,inventory,index)},previous);
  });
  el('layer-options').addEventListener('click',event=>{
    const stageButton=event.target.closest('[data-stage]');
    if(stageButton?.dataset.stage){dispatch({type:'stage',stage:stageButton.dataset.stage});return;}
    const button=event.target.closest('[data-layer]');
    if(button){
      const previous=routeSnapshot(),model=byId.get(state.selected),profile=core.stageProfile(data.profiles[model.profile],state.stage),inventory=window.ModelEvolutionOverview.layers(profile,model);
      const index=button.dataset.layerIndex===undefined?inventory.attention.findIndex((_,i)=>window.ModelEvolutionForward.variantFor(profile,inventory,i)===button.dataset.layer):Number(button.dataset.layerIndex);
      playbackStartVariant=button.dataset.layer;playbackStartLayer=Math.max(0,index);
      if(profile?.focusModule||state.view==='relative-bias')playbackLayer=playbackStartLayer;
      if(state.view!=='relative-bias')state=core.reduce(state,{type:'detail',view:'overview'});
      dispatch({type:'layer',layer:button.dataset.layer},previous);
    }
  });
  function openDetail(event) {
    const target=event.target.closest('[data-detail]');
    if(!target)return;
    if(event.type==='keydown' && !['Enter',' '].includes(event.key))return;
    const previous=routeSnapshot();
    if(target.dataset.attentionRoute||target.dataset.ffnRoute){
      const model=byId.get(state.selected),profile=core.stageProfile(data.profiles[model.profile],state.stage),inventory=window.ModelEvolutionOverview.layers(profile,model);
      const index=window.ModelEvolutionForward.routeLayer(profile,inventory,{ffn:target.dataset.ffnRoute,attention:target.dataset.attentionRoute},playbackLayer);
      if(index>=0){playbackLayer=index;state={...state,layer:window.ModelEvolutionForward.variantFor(profile,inventory,index)};}
    }
    if(state.view==='overview'&&isGlmAttention(state.selected,target.dataset.detail))playbackLayer=playbackStartLayer=forward.currentCoreIndex();
    event.preventDefault();dispatch({type:'detail',view:target.dataset.detail},previous);
    el('breadcrumbs').querySelector('button')?.focus({preventScroll:true});
  }
  function chooseFlow(event){
    const target=event.target.closest('[data-flow-start]');
    if(!target){openDetail(event);return;}
    if(event.type==='keydown'&&!['Enter',' '].includes(event.key))return;
    event.preventDefault();forward.jump(Number(target.dataset.flowStart));
  }
  for(const id of ['flow-map','flow-layers']){
    el(id).addEventListener('click',chooseFlow);
    el(id).addEventListener('keydown',chooseFlow);
  }
  el('flow-links').addEventListener('click',openDetail);
  el('diagram-plane').addEventListener('click',openDetail);
  el('diagram-plane').addEventListener('keydown',openDetail);
  for(const id of ['history-legend','history-evidence','compute-details','infra-details','sources-panel','diagram-references','diagram-key','dimension-panel','scope-details','estimator-details'])el(id).addEventListener('toggle',scheduleHeight);
  window.addEventListener('resize',scheduleHeight);
  window.addEventListener('atlas-math-rendered',scheduleHeight);
  const architectureDiff=window.ModelArchitectureDiff?.mount({
    el,core,data,hasCoverage:window.ModelHistoryMap.hasCoverage,
    records:()=>window.ModelArchitectureStatistics?.records,
    select:id=>selectModel(id),resize:scheduleHeight,
    visibility:()=>forward.visibility(architectureDiff.open()||document.hidden)
  });
  document.addEventListener('visibilitychange',()=>{
    if(!architectureDiff?.open())forward.visibility(document.hidden);
  });
  if(window.ResizeObserver)new ResizeObserver(([entry])=>{
    // WebKit can clamp scrollY while a diagram is between two DOM trees.
    // Keep the last laid-out height on the parent, so the atlas itself stays
    // free to shrink on a real change (folding a section, rotation, etc.).
    if(window.parent===window){
      const size=entry.borderBoxSize?.[0]?.blockSize??entry.target.getBoundingClientRect().height;
      document.body.style.minHeight=size+'px';
    }
    scheduleHeight();
  }).observe(el('atlas'),{box:'border-box'});
  computeChart=window.ModelComputeChart.mount(el('compute-section'),window.ModelFlopsData,{
    onSelect:id=>selectModel(id),onResize:scheduleHeight,hasArchitecture:hasDetails,getModel:id=>byId.get(id)
  });
  renderHistory();
  historyMap=window.ModelHistoryMap.mount({win:window,el,data,layout,motion:motionQuery,lineageIndex:lineage,
    select:id=>selectModel(id,false,true),resize:scheduleHeight});
  restoreRoute(readRoute(location.hash)||routeState(core.initialState(defaultModel)));
  navigation=window.ModelEvolutionNavigation.mount({window,read:readRoute,onNavigate:restoreRoute});
  document.fonts?.ready.then(scheduleHeight);
})();
