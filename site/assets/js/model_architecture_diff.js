/* The second model follows the atlas selection. The reference stays local to Diff. */
(function(root,factory){
  const api=factory();
  if(typeof module==='object'&&module.exports)module.exports=api;
  else root.ModelArchitectureDiff=api;
})(typeof window==='undefined'?globalThis:window,function(){
  'use strict';

  function reference(id){
    return id==='llama3'?'llama2':'llama3';
  }

  function eligible(model,profiles,hasCoverage){
    const profile=profiles[model?.profile];
    return !!(model&&profile&&profile.kind!=='unknown'&&model.diagramAvailable!==false&&hasCoverage(model,profiles));
  }

  // Keep category definitions aligned with the keyword filter, but distinguish
  // variants where the filter deliberately groups several mechanisms together.
  function headCount(profile,key){
    const routes=Object.entries(profile.attentionHeadSettings||{}).filter(([name])=>name!=='DeltaNet');
    const values=routes.map(([name,settings])=>[name,settings[key]]);
    if(values.length&&values.every(([,count])=>Number.isFinite(count))){
      if(new Set(values.map(([,n])=>n)).size===1)return values[0][1];
      return values.map(([name,n])=>name+' '+n).join(' / ');
    }
    return key==='qHeads'?profile.heads:profile.kvHeads;
  }
  function fields(record,profile){
    const items=new Map();
    const tags=new Map(record.keywords.map(t=>[t.section,t]));
    function put(key,label,value,section,heading,detail){
      items.set(key,{label,value:value==null?null:String(value),section,heading,detail});
    }
    function keyword(key,label,section,variant){
      const t=tags.get(key);
      const value=!t||t.key.endsWith('-unknown')?null:variant||t.label;
      const heading=t?.unverified?'Unverified':t?.inferred?'Inferred':'';
      put(key,label,value,section,heading,t?.detail||t?.description);
    }
    const merge={mhc:record.unitL2?'mHC + unit L2':'mHC',ihc:'iHC',gr:'Gated Residual (GR)'};
    keyword('normalization','Norm placement');
    keyword('residual','Residual stream');
    keyword('merge','Stream control',null,merge[record.streamVariant]);
    keyword('layout','Mixer layout');
    keyword('execution','Layer execution');
    const mixer=tags.get('attention')?.variant;
    keyword('attention','Token mixer','attention',mixer&&mixer+' + softmax');
    keyword('heads','Attention type','attention');
    keyword('sparsity','Attention sparsity','attention');
    keyword('position','Position','attention');
    keyword('mixers','Local mixer','attention');
    keyword('memory','Auxiliary memory','attention');
    put('queries','Q heads',headCount(profile,'qHeads'),'attention');
    put('kvHeads','KV heads',profile.kvRank?null:headCount(profile,'kHeads'),'attention');
    put('headDim','Head dimension',profile.headDim,'attention');
    put('kvRank','KV latent width',profile.kvRank,'attention');
    put('qRank','Q latent width',profile.qRank,'attention');
    keyword('ffn','MLP sparsity','ffn');
    keyword('mlp','MLP type','ffn');
    put('activation','Activation',profile.activation,'ffn');
    put('active','Routed per token',profile.moe?.active,'ffn');
    put('experts','Routed experts',profile.moe?.experts,'ffn');
    put('shared','Shared experts',profile.moe?.shared,'ffn');
    const width=n=>n?.toLocaleString('en-US');
    put('expertWidth','Routed expert width',record.ffn==='moe'?width(profile.ffnSize):null,'ffn');
    put('denseWidth','Dense FFN width',width(record.ffn==='dense'?profile.ffnSize:profile.denseFfnSize),'ffn');
    put('norm','Normalization',profile.norm==='RMSNorm'?'rmsnorm':profile.norm);
    put('layers','Layers',profile.layers);
    put('width','Hidden width',width(profile.hiddenSize));
    const tied=profile.tied;
    put('tied','lmhead',typeof tied==='boolean'?(tied?'Tied':'Untied'):null);
    keyword('optimizer','Optimizer');
    keyword('parameterization','Parameterization');
    if(record.ffn==='dense'){
      for(const key of ['active','experts','shared','expertWidth'])items.get(key).na=true;
    }
    if(tags.get('heads')?.label==='MLA')items.get('kvHeads').na=true;
    if(['MHA','MQA','GQA'].includes(tags.get('heads')?.label)){
      for(const key of ['kvRank','qRank'])items.get(key).na=true;
    }
    return items;
  }

  function compare(left,right,section){
    const rows=[];
    for(const [key,a] of left){
      if(section!=='overview'&&a.section!==section&&key!=='width'&&key!=='layout')continue;
      const b=right.get(key);
      if(a.value===null&&b.value===null)continue;
      const known=a.value!==null&&b.value!==null;
      rows.push({key,label:a.label,a,b,changed:known&&a.value!==b.value});
    }
    return rows;
  }

  // For a combined block, use the same expanded layer that the main viewer
  // opens. It exposes separate attention and feed-forward targets.
  const expandedViews={dsv41:'ced-block',qwen4max:'qwen-gdn-block'};
  // Surface the sparse layer first. When K3 is the other pane, align its
  // gated MLA with the same layer in K3.1. A manual layer pick always wins.
  const defaultVariant=(id,other)=>id==='kimik31'||(id==='kimik3'&&other==='kimik31')?'global':'primary';
  function variants({model,profile}){
    if(model.id==='qwen4max')return [{id:'primary',label:'Gated DeltaNet + MoE'},{id:'qsa',label:'QSA + MoE'}];
    if(model.id==='glm54')return [{id:'primary',label:'Pass 2 · two banks'},{id:'glm-pass1',label:'Pass 1 · sparse MLA'}];
    if(profile.layerVariants)return profile.layerVariants;
    if(profile.densePrefix||profile.alternating)return [
      {id:'primary',label:'MoE layer'},{id:'dense',label:'Dense FFN layer'}
    ];
    return [];
  }
  function graphFor(core,entry,section,variant=defaultVariant(entry.model.id)){
    const {model,profile,record}=entry;
    const specific=variant==='qsa'||variant==='glm-pass1';
    const layer=specific?'primary':variant;
    const parallel=profile.topology==='parallel';
    const packed=profile.fusedParallel||profile.parallelBlock;
    const overview=packed?'parallel-block':variant==='qsa'?'qwen-qsa-block':expandedViews[model.id]||'overview';
    const block=core.buildGraph(profile,model,overview,layer,[]);
    // A dense prefix can be selected in a model that also has routed layers.
    const ffn=block.nodes.some(n=>n.detail==='moe')?'moe':'mlp';
    const view=section==='ffn'?ffn:specific?variant:'attention';
    // A parallel layer has a single residual write. Keep the original layer
    // intact in both detail tabs, including the shared projections or norms.
    const whole=section==='overview'||parallel;
    const moduleGraph=()=>core.buildGraph(profile,model,view,layer,[]);
    return {
      graph:whole?block:moduleGraph(),parallel,
      tags:new Map(record.keywords.map(t=>[t.section,t.key])),
      profile:core.resolvedProfile(profile,layer),section,overview,ffn,
      expanded:whole&&overview!=='overview',
      // Logical operations are used for matching only, never as a standalone
      // diagram for a parallel layer.
      branchForMatching:parallel&&section!=='overview'?moduleGraph:null
    };
  }

  // Match operations by role, independent of their position in the SVG or
  // the names used in a particular drawing. An additional occurrence (e.g.
  // the second pass of a loop) is a separate block.
  const aliases={
    overview:{embed:'embedding','lm-head':'head','final-norm':'finalnorm','embed-norm':'embedding-norm',
      'attn-norm-in':'attn-pre','attn-norm-out':'attn-post','attn-norm':'attn-pre',
      'attention-norm':'attn-pre',pre:'attn-pre',post:'attn-post',
      'moe-norm-in':'ffn-pre','moe-norm-out':'ffn-post','moe-norm':'ffn-pre',
      'moe-pre':'ffn-pre','moe-post':'ffn-post','mlp-pre':'ffn-pre','mlp-post':'ffn-post',
      'ffn-norm':'ffn-pre','mlp-norm':'ffn-pre','postnorm0':'attn-post','postnorm1':'ffn-post',
      'prenorm0':'attn-pre','prenorm1':'ffn-pre','head-scale':'logit-scale','aux-prediction':'mtp'},
    attention:{'q-proj':'q','k-proj':'k','v-proj':'v','output-proj':'out','merge-heads':'out-merge',
      'q-split':'q-shape-0','k-split':'k-shape-0','v-split':'v-shape-0',
      rope0:'q-rope',rope1:'k-rope','q-rot':'q-rope','k-rot':'k-rope',qknorm0:'q-norm',qknorm1:'k-norm',av:'weighted',
      qk:'scores','mask-example':'mask-preview-0','mask-preview':'mask-preview-0',
      'q-down':'qcompress','kv-down':'kvcompress','q-up':'qup','kv-up':'kvup'},
    ffn:{'bias-add':'expert-bias-add',weight0:'expert-weight0',weight1:'expert-weight1',weight2:'expert-weight2',
      'inset-gate-proj':'gate','inset-up-proj':'up','inset-down':'down','inset-gate-cap':'activation'}
  };
  const attentionLinks=['attention','glm-pass1','qsa'];
  const ffnLinks=['mlp','moe'];
  function roleOf(node,pane,startsAtNorm0){
    const {id,detail,label}=node;
    if(pane.section==='overview'){
      if(attentionLinks.includes(detail))return 'attention';
      if(ffnLinks.includes(detail))return id==='enc-ffn'?id:'ffn';
      if(/^norm[012]$/.test(id)){
        const branch=id===(startsAtNorm0?'norm0':'norm1')?'attn':'ffn';
        return branch+(pane.tags.get('normalization')==='normalization-post'?'-post':'-pre');
      }
    }
    if(pane.section==='attention'){
      if(/^(merge|result|head-merge)$/.test(id)&&/^merge heads$/i.test(label))return 'out-merge';
      if(/^(project|projection)$/.test(id)&&/^output projection/i.test(label))return 'out';
      if(/^(values?|token-mix)$/.test(id)&&/weights.*V|weighted sum of v|probabilities \* V/i.test(label))return 'weighted';
      if(id==='prob'&&/^softmax$/i.test(label))return 'softmax';
    }
    if(pane.section==='ffn'&&id==='x'&&/input/i.test(label))return 'input';
    return aliases[pane.section][id]||id;
  }
  const clean=value=>String(value??'').toLowerCase().replace(/†/g,'').replace(/\bproj\./g,'projection')
    .replace(/\blm head\b/g,'lmhead').replace(/(\d),(?=\d{3}\b)/g,'$1').replace(/\s+/g,' ').trim();

  // Compare local parameters, not propagated tensor sizes. Changing width
  // affects a projection, but does not turn SiLU or softmax into a new op.
  function signature(n,role,{profile:p,section,overview,tags}){
    const label=clean(n.label);
    const sub=clean(n.sub).replace(/\[b,\s*[^\]]+\]/g,'').replace(/[ ·→>-]+$/,'').trim();
    const formula=clean(n.formula);
    if(section==='overview'){
      if(role==='embedding'&&/^(token|vocabulary) embedding$/.test(label))return ['token embedding'];
      if(role==='head')return ['lmhead',p.tied,p.hiddenSize,p.lmHeadSize??p.vocabSize];
      if(role==='attention'){
        const known=key=>tags.get(key)?.endsWith('-unknown')?null:tags.get(key);
        const partial=tags.get('heads')==='heads-unknown';
        // A hybrid's sparsity tag describes only its softmax layers.
        return [known('attention'),known('heads'),p.attention==='KDA'?null:known('sparsity'),known('position'),
          partial?null:label,partial?null:sub,partial?null:n.headLines];
      }
      if(role==='ffn')return [label,sub,p.activation,p.moe?.active,p.moe?.experts,p.moe?.shared,p.ffnSize];
      if(role==='softcap')return ['softcap',p.logitSoftcap??(Number(label.match(/\d+/)?.[0])||null)];
      if(role==='block-input'&&p.depthAggregation)return [label,p.depthAggregation.layersPerBlock];
      if(/^output-conv/.test(role))return [label];
    }
    if(role==='input'||role==='output')return [role];
    // Keep tuple positions identical for symbolic and numeric projections.
    // Unreported widths don't imply an additional operation or changed size.
    const linear=section==='attention'?/^(q|k|v|out|gate-proj)$/:/^(up|gate|down)$/;
    if(section!=='overview'&&linear.test(role)&&(n.projection||n.projectionUnknown||/proj(ection)?\b/.test(label))){
      return [role,n.projection?.widths,overview==='parallel-block',/latent/.test(label),
        n.projectionUnknown?null:/\+ bias/.test(label),formula||null];
    }
    if(n.normalization||/rmsnorm|layernorm/.test(label)){
      const kind=/rmsnorm/.test(label)?'rmsnorm':/layernorm/.test(label)?'layernorm':label;
      const gain=/gain.free|no gain/.test(label+' '+sub)||formula==='rms(x)'?'unit':
        /zero.centered/.test(label+' '+sub)||formula.includes('1 +')?'offset':formula||n.normGain;
      return [kind,gain,/input.scaled/.test(label+' '+sub),/two independent/.test(label)];
    }
    if(section==='attention'){
      if(role==='softmax'&&/^(row-wise |causal mask -> )?softmax$/.test(label))return ['softmax'];
      if(role==='scores'&&/^qk(\^t|ᵀ)/.test(label)&&!sub.includes('content'))
        return ['scaled dot product',p.headDim];
      if(/^(?:[qkv]-shape-0|out-merge)$/.test(role)&&/reshape|split heads|merge heads/.test(label))
        return [role,n.tensorShape];
      if(role==='q-rope'||role==='k-rope')return ['rope',/partial/.test(label+' '+sub),p.ropeDims,p.ropeTheta];
      if(role==='weighted'&&/\* v\b|weighted sum of v/.test(label))
        return ['weighted sum',p.heads&&p.kvHeads?p.heads/p.kvHeads:null];
      if(role==='mask'&&/causal/.test(label)){
        const local=/swa|local|sliding window/.test(label+' '+sub);
        return ['causal',/sparse|selected/.test(label)?'sparse':local&&/global/.test(label)?'mixed':local?'local':'global',local?p.window:null];
      }
      if(n.maskThumbnail)return ['mask example',!!n.maskThumbnail.window,!!n.maskThumbnail.sparse];
    }
    if(section==='ffn'){
      if(role==='token')return [label];
      // K3 describes the bias update during training. Both inference
      // paths make the same biased top-16 selection.
      if(role==='selection'&&['kimik3','kimik31'].includes(p.decoderVariant))return [label,p.moe.active,p.moe.experts];
      if(n.expertBiasTable)return ['bias',n.expertBiasTable.experts];
      if(n.selectedExpert||/^expert\d+$/.test(role))return ['expert',p.activation,p.ffnSize];
      if(role==='combine'&&/sum|weighted/.test(label))return ['weighted sum',formula];
    }
    if(n.projection)return [label,n.projection.widths,formula];
    if(n.tensorOperation)return [label,n.tensorShape];
    return [label,sub,formula,n.headLines,n.moduleStrip?.types];
  }

  function operations(pane){
    const result=new Map(),counts=new Map();
    const startsAtNorm0=pane.graph.nodes.some(n=>n.id==='norm0');
    for(const node of pane.graph.nodes){
      if(/^choose-/.test(node.id))continue;
      if(pane.section==='attention'&&node.id==='scale'&&/undisclosed/.test(node.sub))continue;
      const role=roleOf(node,pane,startsAtNorm0);
      const count=counts.get(role)||0;
      counts.set(role,count+1);
      result.set(role+':'+count,{role,node,values:signature(node,role,pane)});
      // Some attention diagrams combine a causal mask and softmax in one box.
      if(pane.section==='attention'&&role==='softmax'&&/^causal mask -> softmax$/i.test(node.label)&&!result.has('mask:0'))
        result.set('mask:0',{role:'mask',node,values:['causal','global',null]});
    }
    return result;
  }
  function comparable(op,pane,other){
    if(!op)return true;
    const {node,role}=op;
    if(node.unknown||node.inactive)return false;
    if([pane,other].every(p=>['kimik3','kimik31'].includes(p.profile.decoderVariant))){
      // Training-only MTP is outside both inference backbones. The extra
      // cache box in the sparse drawing shows where the new gather reads.
      if(role==='mtp'||role==='cache')return false;
    }
    if(pane.section==='overview'&&/^(attn-pre|attn-post|ffn-pre|ffn-post|finalnorm)$/.test(role)
        &&other.tags.get('normalization')==='normalization-unknown')return false;
    if(/^(q-rope|k-rope|position)$/.test(role)&&other.tags.get('position')==='position-unknown')return false;
    if(pane.section==='attention'&&[pane,other].some(p=>p.profile.decoderVariant==='beam2')
        &&['gate-proj','gate-sigmoid','gated','return','q-norm','k-norm','q-scale'].includes(role))return false;
    return true;
  }
  function differsFromExpert(op,pane,other){
    // An MoE drawing can stop at the expert boundary. Compare the known
    // expert recipe instead of treating an omitted inner diagram as deletion.
    const p=other.profile;
    if(op.role==='activation')return !!(p.activation&&pane.profile.activation)&&
      (p.activation!==pane.profile.activation||p.activationVariant!==pane.profile.activationVariant);
    if(op.role==='gate'&&other.tags.get('mlp')==='mlp-classic')return true;
    if(op.role==='up'||op.role==='gate'||op.role==='down'){
      if(pane.overview==='parallel-block')return true; // Packed input/output differs even when expert widths are unknown.
      const widths=op.node.projection?.widths;
      const expected=op.role==='down'?[p.ffnSize,p.hiddenSize]:[p.hiddenSize,p.ffnSize];
      return !!widths?.some((width,i)=>Number.isFinite(expected[i])&&width!==expected[i]);
    }
    return true;
  }
  function compareOperations(left,right){
    const a=operations(left),b=operations(right);
    const changed=[new Set(),new Set()];
    const outsideLayer=new Set(['embedding','embedding-norm','embedding-scale','position','finalnorm','head','logit-scale','softcap','mtp']);
    for(const key of new Set([...a.keys(),...b.keys()])){
      const x=a.get(key),y=b.get(key);
      if(!comparable(x,left,right)||!comparable(y,right,left))continue;
      if(!x||!y){
        const {role}=x||y;
        if(/^(input|output|token|start|inset-input|inset-output)$/.test(role))continue;
        const present=x?left:right,other=x?right:left;
        if(present.section==='ffn'&&other.ffn==='moe'&&!differsFromExpert(x||y,present,other))continue;
      }
      if((left.expanded||right.expanded)&&outsideLayer.has((x||y).role))continue;
      // An undocumented value on one side is not evidence of a difference.
      if(x&&y&&!x.values.some((value,i)=>value!=null&&y.values[i]!=null&&JSON.stringify(value)!==JSON.stringify(y.values[i])))continue;
      if(x)changed[0].add(x.node.id);
      if(y)changed[1].add(y.node.id);
    }
    return changed;
  }

  // Map the requested operations back to blocks in the complete layer.
  // A branch outside the current comparison provides context, not a change.
  function parallelChanges(pane,ids){
    const branch=pane.section==='attention'?'attention':'ffn';
    const changed=new Set();
    const packed=pane.overview==='parallel-block';
    const blocks={
      q:'fused-in',k:'fused-in',v:'fused-in',up:'fused-in',gate:'fused-in',
      out:'fused-out',down:'fused-out',
      'q-shape-0':'q-reshape','k-shape-0':'k-reshape','v-shape-0':'v-reshape',
      rope0:'q-rope',rope1:'k-rope','out-merge':'head-merge',
      activation:pane.profile.fusedParallel?'silu':'gelu'
    };
    for(const id of ids){
      if(id==='input'||id==='output')continue;
      changed.add(packed ? blocks[id]||branch : branch);
    }
    return changed;
  }
  function differences(left,right){
    const pair=[left,right];
    if(left.section==='overview'||(!left.parallel&&!right.parallel))return compareOperations(left,right);
    if(left.parallel&&right.parallel){
      return compareOperations(...pair.map(p=>({...p,section:'overview'})));
    }
    const logical=pair.map(p=>p.parallel?{...p,graph:p.branchForMatching(),expanded:false}:p);
    const changes=compareOperations(...logical);
    return pair.map((p,i)=>p.parallel?parallelChanges(p,changes[i]):changes[i]);
  }

  function diagram(core,pane,changed,side,pairFrame){
    const {graph,section}=pane;
    const prefix='diff-'+side+'-';
    const nodes=graph.nodes.map(n=>{
      const drill=(section==='overview'||pane.parallel)&&(attentionLinks.includes(n.detail)||ffnLinks.includes(n.detail));
      return {...n,changed:changed.has(n.id),architecturalRule:false,detail:drill?n.detail:null};
    });
    const edges=graph.edges.map(e=>({...e,changed:false,tone:e.tone==='blue'?'orange':e.tone}));
    const texts=graph.texts.map(t=>({...t,changed:false}));
    const svg=core.svg({...graph,nodes,edges,texts,pairComparison:true,pairFrame})
      .replace(/ id="/g,' id="'+prefix)
      .replace(/url\(#/g,'url(#'+prefix)
      .replace(/aria-labelledby="([^"]+)"/g,(_,names)=>'aria-labelledby="'+names.split(' ').map(id=>prefix+id).join(' ')+'"')
      .replace(/ data-detail="/g,' data-diff-open="')
      .replace(/ data-node="([^"]+)"/g,(attr,id)=>changed.has(id)?attr+' data-pair-change="true"':attr);
    const fit=pairFrame?100*graph.width/pairFrame.width:100;
    return `<div class="diagram-plane" style="--diff-native:${graph.width}px;--diff-fit:${fit}%">${svg}</div>`;
  }

  function mount({el,core,data,records,hasCoverage,select,resize,visibility}){
    const esc=core.escape;
    const host=el('selected-model-section'),panel=el('architecture-diff'),toggle=el('architecture-diff-toggle');
    const a=el('diff-a'),b=el('diff-b'),graphs=el('diff-graphs'),all=el('diff-all'),more=el('diff-more');
    const models=new Map(data.models.map(m=>[m.id,m]));
    const layers=new Map();
    let items,selected,base,expanded=false,section='overview';
    let singlePane=false;
    panel.hidden=true;
    const open=()=>!panel.hidden;
    function prepare(){
      if(items)return;
      const catalog=records();
      if(!catalog?.length)return;
      const labs=new Map();
      items=new Map();
      for(const record of catalog){
        const model=models.get(record.id);
        if(!eligible(model,data.profiles,hasCoverage))continue;
        const profile=core.stageProfile(data.profiles[model.profile],'final');
        items.set(record.id,{record,profile,model,values:fields(record,profile)});
        if(!labs.has(record.lab))labs.set(record.lab,[]);
        labs.get(record.lab).push(record);
      }
      a.innerHTML=b.innerHTML=[...labs].sort(([l],[r])=>l.localeCompare(r)).map(([lab,list])=>
        `<optgroup label="${esc(lab)}">`+list.map(m=>`<option value="${esc(m.id)}">${esc(m.label)}</option>`).join('')+'</optgroup>').join('');
    }
    function press(id,key,value){
      for(const button of el(id).querySelectorAll('button'))button.setAttribute('aria-pressed',String(button.dataset[key]===value));
    }
    function cell(item){
      if(item.na&&item.value===null)return '<span class="diff-unknown" aria-label="Not applicable">–</span>';
      if(item.value===null)return '<span class="diff-unknown">Unknown</span>';
      const evidence=item.heading?` <small>${esc(item.heading)}</small>`:'';
      return `<span${item.detail?' title="'+esc(item.detail)+'"':''}>${esc(item.value)}${evidence}</span>`;
    }
    const diagramLayer=id=>layers.get(id)??defaultVariant(id,id===base?selected:base);
    function displayedFields(id){
      const item=items.get(id),layer=diagramLayer(id);
      if(section==='overview'||layer==='primary')return item.values;
      const profile=core.resolvedProfile(item.profile,layer);
      if(section==='ffn'&&item.record.ffn==='moe'&&item.profile.moe&&!profile.moe){
        const values=fields({...item.record,ffn:'dense'},profile);
        values.set('ffn',{label:'MLP sparsity',value:'Dense',section:'ffn'});
        return values;
      }
      return fields(item.record,profile);
    }
    function table(){
      const pairs=compare(displayedFields(base),displayedFields(selected),section);
      const changes=pairs.filter(r=>r.changed);
      const comparable=pairs.some(r=>r.a.value!==null&&r.b.value!==null);
      el('diff-count').textContent=comparable?changes.length+(changes.length===1?' field differs':' fields differ'):'No shared fields';
      const rows=all.checked?pairs:changes;
      const limit=4;
      more.hidden=all.checked||rows.length<=limit;
      more.textContent=expanded?'Show fewer':'Show all '+rows.length+' differences';
      more.setAttribute('aria-expanded',String(expanded));
      const visible=expanded||all.checked?rows:rows.slice(0,limit);
      const left=items.get(base).record,right=items.get(selected).record;
      el('diff-rows').innerHTML=visible.length?
        `<table aria-label="Compared fields"><thead class="sr-only"><tr><th>Field</th><th>A · ${esc(left.label)}</th><th>B · ${esc(right.label)}</th></tr></thead><tbody>`+
        visible.map(row=>`<tr class="${row.changed?'diff-changed':'diff-neutral'}"><th scope="row">${esc(row.label)}</th><td>${cell(row.a)}</td><td>${cell(row.b)}</td></tr>`).join('')+'</tbody></table>':
        (comparable?'<p>No differences in the fields known for both models.</p>':'<p>No fields are documented for both models in this view.</p>');
      resize();
    }
    function render(){
      const pair=[items.get(base),items.get(selected)];
      for(const option of a.options)option.disabled=option.value===selected;
      a.value=base;b.value=selected;
      press('diff-views','diffView',section);
      table();
      const panes=pair.map(item=>graphFor(core,item,section,diagramLayer(item.model.id)));
      const hint=el('diff-hint');
      const parallel=panes.filter(p=>p.parallel).length;
      hint.hidden=section!=='overview'&&!parallel;
      hint.textContent=parallel===2?'Both diagrams keep the full parallel layer. The tabs filter the table.':
        parallel===1?'Select attention or MLP / MoE to expand the sequential side. The parallel layer stays intact.':
        'Select attention or MLP / MoE in either diagram to compare both.';
      const changed=differences(...panes);
      // A single visible diagram needs its natural row gaps. Keeping the
      // desktop alignment here can double a short diagram's height on a phone.
      const width=graphs.getBoundingClientRect?.().width;
      singlePane=width>0&&width<=740;
      const frame=singlePane?null:core.comparisonFrame(panes.map(p=>p.graph));
      graphs.innerHTML=pair.map((item,i)=>{
        const {profile,model,record}=item,side=i?'b':'a',badge=side.toUpperCase();
        el('diff-meta-'+side).textContent=record.lab+' · '+record.dateLabel;
        const title=badge+' · '+model.label;
        const choices=section==='ffn'&&model.id==='beam2'?[]:variants(item);
        const layer=diagramLayer(model.id);
        const pick=choices.length>1?`<select data-diff-layer="${side}" aria-label="Diagram layer for ${esc(title)}">`+
          choices.map(v=>`<option value="${esc(v.id)}"${v.id===layer?' selected':''}>${esc(v.label)}</option>`).join('')+'</select>':'';
        const pane=panes[i];
        const scope=pane.parallel?'Parallel layer':section==='attention'?'Attention':
          section==='ffn'?(pane.ffn==='moe'?'MoE':'MLP'):pane.overview==='ced-block'?'CED layer':'';
        const note=model.id==='beam2'?(section==='ffn'?'':'5:1 SWA/GA and output gating are assumed.'):
          profile.inferredBody?'The block layout is inferred.':'';
        const markup=diagram(core,panes[i],changed[i],side,frame);
        return `<figure data-diff-pane="${side}"><figcaption><b>${badge}</b> ${esc(model.label)}${scope?' · '+scope:''}${pick}</figcaption>`+
          `${note?'<p>'+note+'</p>':''}<div class="diff-canvas" tabindex="0" role="region" aria-label="${esc(title)}">${markup}</div></figure>`;
      }).join('');
      resize();
    }
    if(typeof ResizeObserver==='function'){
      new ResizeObserver(([entry])=>{
        const width=entry.contentRect.width;
        if(open()&&width>0&&(width<=740)!==singlePane)render();
      }).observe(graphs);
    }
    function show(on){
      panel.hidden=!on;
      toggle.setAttribute('aria-expanded',String(on));
      host.classList.toggle('comparing',on);
      visibility();
      if(on)render();
      else{
        graphs.innerHTML='';
        el('diff-rows').innerHTML='';
        resize();
      }
    }
    function close(){
      show(false);
      toggle.focus({preventScroll:true});
    }
    toggle.addEventListener('click',()=>{
      if(open()){close();return;}
      prepare();
      if(!items?.has(selected))return;
      base=reference(selected);
      layers.clear();
      section='overview';expanded=false;all.checked=false;
      graphs.dataset.side='b';graphs.dataset.size='fit';
      press('diff-sides','diffSide','b');
      press('diff-sizes','diffSize','fit');
      show(true);
    });
    el('diff-close').addEventListener('click',close);
    host.addEventListener('keydown',event=>{
      if(open()&&event.key==='Escape'&&!event.defaultPrevented){
        event.preventDefault();close();
      }
    });
    a.addEventListener('change',()=>{
      if(!items.has(a.value)||a.value===selected){a.value=base;return;}
      base=a.value;
      expanded=false;
      render();
    });
    b.addEventListener('change',()=>{
      if(items.has(b.value))select(b.value);
      else b.value=selected;
    });
    all.addEventListener('change',()=>{expanded=false;table();});
    more.addEventListener('click',()=>{expanded=!expanded;table();});
    function bind(id,key,apply){
      el(id).addEventListener('click',event=>{
        const value=event.target.closest('button')?.dataset[key];
        if(!value)return;
        press(id,key,value);apply(value);resize();
      });
    }
    function changeView(value){
      section=value;
      expanded=false;
      render();
    }
    function drill(event){
      if(event.type==='keydown'&&!['Enter',' '].includes(event.key))return;
      const target=event.target.closest('[data-diff-open]');
      if(!target)return;
      const view=target.dataset.diffOpen;
      if(!attentionLinks.includes(view)&&!ffnLinks.includes(view))return;
      event.preventDefault();
      const side=target.closest('[data-diff-pane]').dataset.diffPane;
      const id=side==='a'?base:selected;
      if(id==='glm54'&&['attention','glm-pass1'].includes(view))layers.set(id,view==='glm-pass1'?view:'primary');
      changeView(ffnLinks.includes(view)?'ffn':'attention');
      const toolbar=el('diff-views');
      toolbar.querySelector('[aria-pressed="true"]')?.focus({preventScroll:true});
      toolbar.scrollIntoView?.({block:'nearest'});
    }
    graphs.addEventListener('click',drill);
    graphs.addEventListener('keydown',drill);
    graphs.addEventListener('change',event=>{
      const picker=event.target.closest('[data-diff-layer]');
      if(!picker)return;
      const side=picker.dataset.diffLayer,id=side==='a'?base:selected;
      if(!variants(items.get(id)).some(v=>v.id===picker.value))return;
      layers.set(id,picker.value);
      render();
      graphs.querySelector('[data-diff-layer="'+side+'"]')?.focus({preventScroll:true});
    });
    bind('diff-views','diffView',changeView);
    bind('diff-sides','diffSide',value=>{graphs.dataset.side=value;});
    bind('diff-sizes','diffSize',value=>{graphs.dataset.size=value;});
    function update(model){
      const previous=selected;
      selected=model?.id;
      toggle.hidden=!model;
      toggle.disabled=!eligible(model,data.profiles,hasCoverage);
      toggle.title=toggle.disabled?'No documented architecture diagram to compare':'Compare model architectures';
      if(!open())return;
      if(toggle.disabled||!items.has(selected)){show(false);return;}
      if(previous===selected)return;
      if(base===selected)base=previous;
      expanded=false;
      render();
    }
    return {update,open};
  }
  return {fields,compare,diagram,reference,eligible,variants,graphFor,differences,mount};
});
