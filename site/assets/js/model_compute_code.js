/* Read-only source inspector. Python is displayed here; calculation runs at build time. */
(function(root,factory){
  'use strict';
  const api=factory();
  if(typeof module==='object'&&module.exports)module.exports=api;
  else{
    root.ModelComputeCode=api;
    const section=document.getElementById('compute-code-section');
    if(section){const controller=api.mount(section,root.ModelFlopsData,{
      load:api.bundleLoader(root.ModelComputeInspectorData,async url=>{
        const response=await root.fetch(url);
        if(!response.ok)throw new Error('Python source unavailable: '+response.status);
        return response.text();
      }),copy:text=>api.copyText(text,root,document),
      catalog:root.ModelEvolutionData,partial:root.ModelComputeInspectorData?.partial,
      initialModel:root.ModelEvolutionSelection?.current(),onSelect:id=>root.ModelEvolutionSelection?.select(id)
    });root.ModelEvolutionSelection?.subscribe(id=>controller.selectModel(id));}
  }
})(typeof window!=='undefined'?window:globalThis,function(){
  'use strict';
  const escape=s=>String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
  const keywords=new Set('and as assert async await break class continue def del elif else except False finally for from global if import in is lambda None nonlocal not or pass raise return True try while with yield'.split(' '));
  // Tokenize raw source once; never reprocess generated HTML as source code.
  function highlight(text,language){
    const pattern=language==='json'
      ? /"(?:\\.|[^"\\])*"|-?\b\d+(?:\.\d+)?(?:[eE][+-]?\d+)?\b|\b(?:true|false|null)\b/g
      : /#[^\n]*|(?:[rRuUbBfF]{0,2})(?:"""[\s\S]*?"""|'''[\s\S]*?'''|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*')|\b(?:0[xX][\da-fA-F_]+|\d[\d_]*(?:\.[\d_]*)?(?:[eE][+-]?[\d_]+)?)\b|\b[A-Za-z_]\w*\b/g;
    let result='',position=0;
    for(const match of text.matchAll(pattern)){
      const value=match[0],tail=text.slice(match.index+value.length);let kind='';
      if(language==='json'){
        kind=value.startsWith('"')?(/^\s*:/.test(tail)?'key':'string'):(/^-?\d/.test(value)?'number':'keyword');
      }else if(value.startsWith('#'))kind='comment';
      else if(/^[rRuUbBfF]{0,2}["']/.test(value))kind='string';
      else if(/^\d/.test(value))kind='number';
      else if(keywords.has(value))kind='keyword';
      else if(/^\s*\(/.test(tail))kind='function';
      result+=escape(text.slice(position,match.index))+(kind?'<span class="code-'+kind+'">'+escape(value)+'</span>':escape(value));
      position=match.index+value.length;
    }
    return result+escape(text.slice(position));
  }
  function route(config){
    const calls=[],notes=[];
    if(config.model){
      calls.push('flops_estimate(config["model"], phases=config["phases"])'+(config.per_token_only?'["flops_per_token"]':''));
      notes.push(config.per_token_only?'Operator estimate per token; total training FLOPs are unavailable.':'Operator estimate: dimensions and training phases feed the Python estimator.');
      if(config.upper_model||config.upper_phases){
        calls.push('flops_estimate(config.get("upper_model", config["model"]),\n    phases=config.get("upper_phases", config["phases"]))'+(config.per_token_only?'["flops_per_token"]':''));
        notes.push('The upper scenario is a separate calculation, not a statistical confidence bound.');
      }
      if(config.audit_cases?.length){
        calls.push('audit_cases(config)');
        notes.push('See build_model_flops.py for independent stage and algorithm comparisons. These are separate from the plotted value.');
      }
    }
    if(config.hardware_budget){
      calls.push('hardware_flops(config["hardware_budget"])');
      notes.push('Hardware-derived range; uses the stated GPU budget and utilization assumptions. See build_model_flops.py.');
    }
    if(config.reported_flops!=null){
      calls.push('plotted_flops = config["reported_flops"]');
      notes.push(config.basis==='chart-derived'?'Chart-derived plotted value; not an operator reconstruction.':'The published total is plotted; an operator estimate, when available, is an independent comparison.');
    }
    return {calls,notes};
  }
  function provenance(row,config){
    if(config.reported_flops!=null)return config.basis==='chart-derived'?'Chart-derived FLOPs.':'Published FLOPs'+(config.model?' · module-level estimate available for comparison.':'.');
    if(config.hardware_budget)return 'Hardware-derived FLOPs · GPU-hours and MFU.';
    if(config.model)return config.per_token_only?'Forward + backward FLOPs per token · training total unavailable.':'Module-level forward + backward FLOPs.';
    return row.availability==='details'?'Architecture details · FLOPs calculation unavailable.':'Insufficient disclosed details · FLOPs unavailable.';
  }
  function modelRows(data,catalog={},partial=[]){
    const rows=new Map([...(data.points||[]),...(data.perToken||[]),...partial].map(r=>[r.id,{...r,availability:r.flops>0?'total':'partial'}]));
    const counts=new Map((data.metricOnly||[]).map(p=>[p.id,p]));
    for(const model of catalog.models||[]){
      if(rows.has(model.id))continue;
      const count=counts.get(model.id),parameters=count?.parameters??model.parameters,tokens=count?.tokens??null;
      const profile=catalog.profiles?.[model.profile],known=profile&&model.profile!=='unknown'&&!!(profile.layers||profile.hiddenSize||model.moduleDimensions?.length);
      const reason=(data.omitted||[]).find(r=>r.id===model.id)?.reason;
      rows.set(model.id,{id:model.id,label:model.label,date:model.date,parameters,tokens,
        availability:known?'details':'unavailable',scope:reason||model.computeScope||(known?'An operator ledger and complete training workload have not been mapped for this model.':'Architecture dimensions and a complete training workload are not available in the mapped sources.'),
        details:{id:model.id,status:known?'architecture_only':'unavailable',training_flops:null,flops_per_token:null,
          parameters:parameters||null,training_tokens:tokens,metric_scope:count?.scope||undefined,metric_sources:count?.sources,
          architecture:known?Object.fromEntries(Object.entries(profile).filter(([key])=>['kind','layers','hiddenSize','heads','kvHeads','headDim','ffnSize','moe','attention','activation','scope'].includes(key))):null,
          ...(known&&profile?.decoderVariant==='command'?{
            schedule:model.stack,block:profile.topology,window:profile.window??null,position:profile.position,
            per_head_qk_layernorm:profile.qkLayerNorm,logit_scale:profile.logitMultiplier,vocab_size:profile.vocabSize,
            shared_ffn_width:profile.sharedFfnSize,training_sequence_length:null
          }:{}),
          ...(known&&model.id==='kimik31'?{
            base_model:'Kimi K3',stage:'post-training',
            schedule:{kda_layer_count:model.stack.attentionTypes.filter(t=>t==='KDA').length,
              gated_dsa_layer_numbers:model.stack.attentionTypes.flatMap((t,i)=>t==='DSA'?[i+1]:[])},
            mla:{q_rank:profile.qRank,kv_rank:profile.kvRank,heads:profile.heads,
              qk_head_dim:profile.qkNopeDim+profile.qkRopeDim,value_head_dim:profile.valueDim},
            dsa_indexer:{heads:profile.indexHeads,head_dim:profile.indexHeadDim,top_k:profile.indexTopK},
            attention_residual_blocks:profile.attnResBlocks,position:profile.position,
            ffn:{dense_layers:profile.densePrefix,dense_width:profile.denseFfnSize,
              latent_width:profile.latentMoe.width,routed_expert_width:profile.ffnSize,
              shared_expert_width:profile.sharedFfnSize,shared_combined_width:profile.sharedFfnCombined}
          }:{}),
          ...(known&&profile?.decoderVariant?.startsWith('hy4')?{
            schedule:model.stack,
            mla:{q_rank:profile.qRank,kv_rank:profile.kvRank,head_dim:profile.headDim,heads:profile.heads,swa_heads:profile.attentionHeadSettings?.SWA?.qHeads,index_heads:profile.indexHeads,top_k:profile.indexTopK,indexer_layers:profile.indexerLayers},
            ffn:{dense_layers:profile.densePrefix,dense_width:profile.denseFfnSize,latent_width:profile.latentMoe?.width,shared_width:profile.sharedFfnSize},
            engram_layers:profile.engramLayers,training_sequence_length:null
          }:{}),module_dimensions:known?model.moduleDimensions||[]:[],sources:model.sources||[]}});
    }
    return [...rows.values()].sort((a,b)=>(a.date||'').localeCompare(b.date||'')||a.label.localeCompare(b.label));
  }
  function matches(row,query){
    const normalize=s=>s.toLowerCase().replace(/([a-z])(\d)/g,'$1 $2').replace(/[^a-z0-9]+/g,' ').trim();
    const text=normalize(row.label+' '+row.id+' '+row.date);
    return normalize(query).split(/\s+/).every(term=>text.includes(term));
  }
  const number=value=>Number(value).toExponential(3).replace('e+','e');
  const tokenCount=value=>value>=1e12?(value/1e12).toLocaleString('en')+'T':value>=1e9?(value/1e9).toLocaleString('en')+'B':value.toLocaleString('en');
  function availabilityHTML(row,config){
    const partial=row.availability==='partial',unavailable=['details','unavailable'].includes(row.availability);
    const title=unavailable?(row.availability==='details'?'Architecture available · calculation not mapped':'Insufficient disclosed details'):partial?'Per-token estimate · training total unavailable':'Training compute available';
    let html='<div class="compute-availability is-'+escape(row.availability)+'"><strong>'+title+'</strong>';
    if(row.parameters)html+='<p>'+escape((row.parameters.activeB!=null?row.parameters.activeB+'B active / ':'')+(row.parameters.lowerBound?'>':'')+row.parameters.totalB+'B total parameters')+'</p>';
    if(config.metric_scope)html+='<p>'+escape(config.metric_scope)+'</p>';
    html+='<p>Training tokens: '+((row.knownTrainingTokens||row.tokens)>0?escape(tokenCount(row.knownTrainingTokens||row.tokens)):'not disclosed / not established')+' · Total FLOPs: '+(row.flops>0?escape(number(row.flops)+(row.upperFlops?' – '+number(row.upperFlops):'')):'unavailable')+'</p>';
    if(row.coverageBand)html+='<table><caption>Phase-coverage band · seqlen 8,192 assumed</caption><thead><tr><th>Included phases</th><th>Tokens</th><th>FLOPs</th></tr></thead><tbody>'+row.coverageBand.map(r=>'<tr><td>'+escape(r.label)+'</td><td>'+tokenCount(r.tokens)+'</td><td>'+number(r.flops)+'</td></tr>').join('')+'</tbody></table><p>'+escape(row.scope)+'</p>';
    if(row.referenceEstimates){
      html+='<table><caption>Reference text workloads · forward + backward per token</caption><thead><tr><th>Sequence length</th><th>FLOPs / token</th></tr></thead><tbody>'+row.referenceEstimates.map(r=>'<tr><td>'+r.sequenceLength.toLocaleString('en')+'</td><td>'+number(r.flopsPerToken)+'</td></tr>').join('')+'</tbody></table><p>These lengths do not reconstruct the training schedule.</p>';
    }else if((row.flopsPerToken||row.operatorFlopsPerToken)>0){
      html+='<p>Forward + backward FLOPs / token: '+number(row.flopsPerToken||row.operatorFlopsPerToken)+(row.upperFlopsPerToken?' – '+number(row.upperFlopsPerToken):'')+' · for the configured sequence workload</p>';
    }
    if(partial||unavailable)html+='<p>'+escape(row.unavailableReason||config.unavailable_reason||row.scope||'Total training tokens are not disclosed.')+'</p>';
    if(partial&&row.referenceEstimates)html+='<details><summary>Included modules &amp; scope</summary><p>'+escape(row.scope)+'</p></details>';
    return html+'</div>';
  }
  function bundleLoader(bundle,fetchSource){
    return async path=>{
      if(!bundle)throw new Error('Compute data bundle unavailable');
      if(path==='compute_sources.json')return {files:await Promise.all(bundle.files.map(async file=>{
        if(file.url){
          if(!fetchSource)throw new Error('Python source loader unavailable');
          return {...file,code:await fetchSource(file.url)};
        }
        return file;
      }))};
      const id=path.match(/^compute_inputs\/([\w-]+)\.json$/)?.[1];
      if(!id||!Object.prototype.hasOwnProperty.call(bundle.inputs,id))throw new Error('Compute config unavailable');
      return bundle.inputs[id];
    };
  }
  async function copyText(text,win,doc){
    if(win.navigator.clipboard&&win.navigator.clipboard.writeText){
      try{await win.navigator.clipboard.writeText(text);return;}catch(_){/* Embedded pages may deny clipboard access. */}
    }
    const previous=doc.activeElement,input=doc.createElement('textarea');
    input.value=text;input.setAttribute('readonly','');input.style.cssText='position:fixed;top:0;left:0;opacity:0;font-size:16px';
    doc.body.appendChild(input);
    try{input.focus({preventScroll:true});input.select();input.setSelectionRange(0,text.length);if(!doc.execCommand('copy'))throw new Error('Clipboard access denied');}
    finally{input.remove();if(previous&&previous.focus)previous.focus({preventScroll:true});}
  }
  function mount(section,data,environment){
    const el=id=>section.querySelector('#'+id),cache=new Map();
    const fileSelect=el('compute-python-file'),modelSelect=el('compute-config-model');
    const python=el('compute-python-code'),json=el('compute-config-code');
    const pythonCopy=el('compute-python-copy'),jsonCopy=el('compute-config-copy');
    const pythonDownload=el('compute-python-download');
    const context=el('compute-config-context'),details=el('compute-config-details'),sourceContext=el('compute-python-context'),status=el('compute-code-status');
    const rows=modelRows(data,environment.catalog,environment.partial),search=el('compute-config-search');
    let files=[],rawPython='',rawJSON='',selection=0;
    function load(path){
      if(!cache.has(path))cache.set(path,Promise.resolve().then(()=>environment.load(path)).catch(error=>{cache.delete(path);throw error;}));
      return cache.get(path);
    }
    function showCode(node,text,language){node.innerHTML=highlight(text,language);node.parentElement.scrollTop=0;node.parentElement.scrollLeft=0;}
    function selectFile(){
      const file=files.find(f=>f.name===fileSelect.value);if(!file)return;
      rawPython=file.code;showCode(python,rawPython,'python');pythonCopy.disabled=false;
      if(pythonDownload){
        pythonDownload.hidden=!file.url;
        if(file.url){pythonDownload.href=file.url;pythonDownload.download=file.name;}
      }
      sourceContext.textContent={
        'flops_estimate.py':'Module-level forward + backward FLOPs.',
        'build_model_flops.py':'Chart assembly · module estimates, hardware budgets and reported FLOPs.'
      }[file.name]||file.name;
    }
    async function selectModel(id){
      const current=++selection,row=rows.find(r=>r.id===id);
      rawJSON='';jsonCopy.disabled=true;context.textContent='';details.innerHTML='';json.textContent='Loading model config…';
      if(!row){json.textContent='No compute config available.';return;}
      if(search?.value&&!matches(row,search.value)){search.value='';options();}
      modelSelect.value=id;
      try{
        const config=row.details?{...row.details,unavailable_reason:row.scope}:await load(row.inputPath);
        if(current!==selection)return;
        rawJSON=JSON.stringify(config,null,2)+'\n';showCode(json,rawJSON,'json');jsonCopy.disabled=false;
        const info=route(config);
        context.textContent=provenance(row,config);
        details.innerHTML=availabilityHTML(row,config)+info.notes.map(n=>'<p>'+escape(n)+'</p>').join('')+(info.calls.length?'<p><code>'+escape(info.calls.join('\n'))+'</code></p>':'');
      }catch(_){if(current===selection){json.textContent='Could not load this model config. Select the model again to retry.';context.textContent='No previous model’s config is shown.';}}
    }
    async function copy(kind){
      const text=kind==='Python'?rawPython:rawJSON;if(!text)return;
      status.textContent='';
      try{await environment.copy(text);status.textContent=kind+' copied.';}
      catch(_){status.textContent='Clipboard unavailable. Select the code and copy it manually.';}
    }
    fileSelect.addEventListener('change',selectFile);
    function chooseModel(id){const task=selectModel(id);if(id)environment.onSelect?.(id);return task;}
    modelSelect.addEventListener('change',()=>chooseModel(modelSelect.value));
    pythonCopy.addEventListener('click',()=>copy('Python'));
    jsonCopy.addEventListener('click',()=>copy('JSON'));
    for(const button of section.querySelectorAll?.('.compute-code-toggle')||[]){
      const kind=button.getAttribute('aria-controls')===python.id?'Python':'JSON';
      button.addEventListener('click',()=>{
        const expand=button.getAttribute('aria-expanded')!=='true';
        button.setAttribute('aria-expanded',String(expand));
        button.textContent=(expand?'Collapse ':'Expand ')+kind;
      });
    }
    function options(query=''){
      const selected=modelSelect.value,visible=rows.filter(r=>matches(r,query));
      modelSelect.innerHTML=visible.map(r=>'<option class="is-'+r.availability+'" value="'+escape(r.id)+'">'+escape(r.date+' · '+r.label+({total:'',partial:' · per-token only',details:' · details only',unavailable:' · unavailable'}[r.availability]))+'</option>').join('');
      modelSelect.disabled=!visible.length;
      if(visible.some(r=>r.id===selected))modelSelect.value=selected;
      return visible;
    }
    options();
    if(search)search.addEventListener('input',()=>{
      const selected=modelSelect.value,visible=options(search.value);
      if(!visible.some(r=>r.id===selected))chooseModel(visible[0]?.id);
    });
    modelSelect.disabled=!rows.length;
    const sources=load('compute_sources.json').then(bundle=>{
      files=bundle.files;fileSelect.innerHTML=files.map(f=>'<option value="'+escape(f.name)+'">'+escape(f.name)+'</option>').join('');
      fileSelect.value='flops_estimate.py';fileSelect.disabled=false;selectFile();
    }).catch(_=>{python.textContent='Could not load Python source. Reload the page to retry.';});
    const ready=Promise.all([sources,selectModel(environment.initialModel||rows.at(-1)?.id)]);
    return {ready,selectModel};
  }
  return {highlight,route,modelRows,matches,availabilityHTML,bundleLoader,copyText,mount};
});
