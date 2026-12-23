/* Pure data, layout and interaction logic; also usable by the local verification script. */
(function (root, factory) {
  const api = factory();
  if (typeof module === 'object' && module.exports) module.exports = api;
  else root.ModelEvolutionCore = api;
})(typeof globalThis !== 'undefined' ? globalThis : this, function () {
  'use strict';
  const WIDTH = 420;
  const escape = value => String(value == null ? '' : value).replace(/[&<>"']/g, char => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[char]));
  const labels = {norm:'Normalization',normBias:'Normalization bias',position:'Position',attention:'Attention',attentionPattern:'Attention layout',activation:'MLP / activation',moe:'MoE routing',topology:'Residual branches',layers:'Depth',tied:'Embedding / head'};
  function differences(current, previous) {
    if (!current || !previous || current.kind === 'unknown' || previous.kind === 'unknown') return [];
    const changed = Object.keys(labels).filter(key => key !== 'moe' && current[key] != null && previous[key] != null && (key!=='topology' || [current.topology,previous.topology].every(value=>['sequential','parallel'].includes(value))) && JSON.stringify(current[key]) !== JSON.stringify(previous[key]));
    if (current.kind !== 'partial' && previous.kind !== 'partial' && JSON.stringify(current.moe || null) !== JSON.stringify(previous.moe || null)) changed.push('moe');
    return changed;
  }
  function initialState(id) { return {selected:id,view:'overview',layer:'primary',stage:'final'}; }
  function reduce(state, action) {
    switch (action.type) {
      case 'select': return action.id === state.selected ? state : {...state,selected:action.id,view:'overview',layer:'primary',stage:'final'};
      case 'stage': return {...state,stage:action.stage,view:'overview',layer:'primary'};
      case 'detail': return {...state,view:action.view};
      case 'layer': return {...state,layer:action.layer};
      default: return state;
    }
  }
  function comparisonRows(profile, baseline) {
    if(!profile || profile.kind==='unknown')return [];
    const format=(p,key)=>{
      if(key==='moe')return p.moe ? `${p.moe.active ?? '?'} of ${p.moe.experts ?? '?'} routed${p.moe.shared ? ` + ${p.moe.shared} shared` : ''}` : 'Dense FFN';
      if(key==='tied')return p.tied ? 'Tied weights' : 'Separate weights';
      if(key==='normBias')return p.normBias ? 'Scale + bias' : 'Scale only';
      if(key==='layers')return `${p.layers} layers`;
      return ({learned:'Learned absolute',rope:'RoPE','decoupled-rope':'Decoupled RoPE','relative-xl':'Transformer-XL relative','relative-t5':'T5 relative',relative:'Relative positions',sequential:'Sequential',parallel:'Parallel'})[p[key]] || p[key];
    };
    const keys=profile===baseline ? ['norm','position','attention','activation','topology','layers','tied'] : differences(profile,baseline);
    return keys.filter(key=>key!=='topology'||profile.topology==='parallel').map(key=>({key,label:labels[key],before:key==='topology'?'':format(baseline,key),after:format(profile,key)}));
  }
  function timeline(data, {compact=false}={}) {
    const left=84,lane=compact?168:216,header=76,regionGap=compact?12:20,positions={},years=[],columns=[];
    let cursor=left;
    const regions=data.regions.map((region,index)=>{
      const x=cursor;
      const labs=data.labs.filter(lab=>lab.region===region.id).map(lab=>{
        const column={...lab,x:cursor,width:lane};
        columns.push(column);cursor+=lane;return column;
      });
      const group={...region,x,width:cursor-x,labs};
      if(index<data.regions.length-1)cursor+=regionGap;
      return group;
    });
    const byLab=new Map(columns.map(column=>[column.id,column]));
    let offset=header;
    for (let year=2017;year<=2026;year++) {
      const last={}; let maxY=0,displacement=0;
      const start=Date.UTC(year,0,1),duration=Date.UTC(year+1,0,1)-start;
      const entries=data.models.filter(m => Number(m.date.slice(0,4))===year)
        .sort((a,b)=>a.date.localeCompare(b.date)||a.id.localeCompare(b.id));
      entries.forEach(m => {
        const target=28+(Date.parse(m.date)-start)/duration*384;
        const owners=m.jointLabs||[m.lab];
        const y=Math.max(target+displacement,...owners.map(lab=>(last[lab]??-104)+104));
        // Collision spacing extends the shared date axis, not just one lab's lane.
        // Later announcements must remain below earlier ones across all columns.
        displacement=y-target;
        owners.forEach(lab=>last[lab]=y);maxY=Math.max(maxY,y+88);
        const x=owners.reduce((sum,lab)=>sum+byLab.get(lab).x,0)/owners.length+16;
        positions[m.id]={x,y:offset+y,width:lane-32,height:88,dotX:x+16,dotY:offset+y+44,jointLabs:m.jointLabs||null};
      });
      const height=Math.max(year===2026 ? 420 : 440,maxY+28);
      years.push({year,y:offset,height});offset+=height;
    }
    return {positions,years,columns,regions,regionGap,width:cursor,height:offset+32,lane,left,header,dotOffset:32};
  }
  function stageProfile(profile, stage='final') {
    return profile?.stages?.[stage] ? {...profile,...profile.stages[stage]} : profile;
  }
  function resolvedProfile(profile, layer) {
    const p={...profile};
    Object.assign(p,p.layerVariants?.find(v=>v.id===layer)||{});
    if(p.shortConv&&p.position==='relative-input')p.inkGlobal=layer==='global';
    if ((layer==='dense'||layer==='dense-global'||layer==='dense-local') && p.moe) {p.moe=null;p.activation=p.denseActivation!==undefined?p.denseActivation:p.activation;p.ffnSize=p.denseFfnSize!==undefined?p.denseFfnSize:p.ffnSize;}
    return p;
  }
  function layerDescription(p, layer) {
    if(p.layerVariants)return p.layerVariants.find(v=>v.id===layer)?.label||p.layerVariants[0].label;
    if (p.alternating) return `${layer==='dense'?'Dense':'MoE'} block * ${p.layers/2} · alternating Dense / MoE`;
    if (p.densePrefix) return layer==='dense' ? `Dense block * ${p.densePrefix} · first ${p.densePrefix} layers` : `MoE block * ${p.layers-p.densePrefix} · after ${p.densePrefix} dense`;
    return `Residual block * ${p.layers || 'N'}`;
  }
  function graph(title, height=640) {
    const g={title,width:WIDTH,height,nodes:[],shapes:[],edges:[],texts:[],streams:[],description:'',note:''};
    g.node=(id,label,x,y,w=220,h=44,opts={})=>{const n={id,label,x,y,w,h,...opts};g.nodes.push(n);return n;};
    g.line=(x1,y1,x2,y2,opts={})=>g.edges.push({d:`M ${x1} ${y1} L ${x2} ${y2}`,...opts});
    g.path=(d,opts={})=>g.edges.push({d,...opts});
    g.text=(text,x,y,opts={})=>g.texts.push({text,x,y,...opts});
    g.frame=(x,y,w,h)=>g.shapes.push(`<rect class="frame" x="${x}" y="${y}" width="${w}" height="${h}" rx="10"/>`);
    g.sum=(x,y,text='+',stream=false)=>g.shapes.push(`<g class="sum"${stream?' data-stream="true"':''}><circle cx="${x}" cy="${y}" r="12"/><text x="${x}" y="${y+5}" text-anchor="middle">${escape(text)}</text></g>`);
    g.stream=(x,start,end,opts={})=>g.streams.push({x,start,end,width:48,...opts});
    return g;
  }
  function summaryGraph(p, model, changes=[]) {
    const g=graph(model.label+' · documented scope',530);
    const partial=p.kind==='partial';
    g.node('input','Input tokens',100,35,220,44);
    g.line(210,79,210,115);
    if (partial) {
      const features=p.features || ['Attention','Feed-forward network'];
      g.frame(48,105,324,features.length*87+35);
      features.forEach((label,i)=>{
        let detail=null;
        if (/attention/i.test(label) && !/residual/i.test(label)) detail='attention';
        // Partial profiles list known components, but do not borrow a complete MoE diagram.
        if (/moe|expert/i.test(label) && p.diagramReviewed) detail='moe';
        g.node('feature'+i,label,80,132+i*87,260,55,{detail,unknown:true,changed:changes.includes(p.featureKeys?.[i]),sub:'Known components; wiring omitted'});
      });
      const y=132+features.length*87+15;
      g.node('output','Output tokens',100,y,220,44);
      g.height=y+90;
      g.note=p.scope;
      g.description='Only documented components are shown. Dashed boxes omit exact internal wiring.';
    } else {
      g.node('unknown',p.unknownLabel || 'Architecture not disclosed',65,145,290,128,{unknown:true,sub:p.unknownDescription || 'Internal block layout is unknown.'});
      g.line(210,273,210,330,{dashed:true});
      g.node('output','Output',100,330,220,44);
      g.text('?',210,120,{size:22});
      g.note=p.scope;
      g.description='The architecture is undisclosed or has not been verified for this figure.';
    }
    return g;
  }
  function encoderDecoder(p, model, changes=[]) {
    if(p.normPlacement==='pre')return preNormEncoderDecoder(p,model,changes);
    if(!p.moe&&!p.encoderDecoder)return postNormEncoderDecoder(p,model,changes);
    const g=graph(model.label+' · documented encoder-decoder topology',660);
    g.playbackScope='topology';
    g.width=600;
    g.node('input','Source embedding',15,20,245,55,{sub:'Vocabulary 64,000'});
    g.node('targets','Target embedding',340,20,245,55,{sub:'Shifted right · vocabulary 32,000'});
    g.frame(5,108,265,315);g.frame(330,108,265,415);
    g.text(`ENCODER * ${p.layers}`,137,130,{size:11,width:235});
    g.text(`DECODER * ${p.layers}`,462,130,{size:11,width:235});
    g.node('enc-attn','Self-attention',20,155,235,60,{sub:'Bidirectional · 16 heads',detail:'encoder-attention'});
    g.node('dec-attn','Self-attention',345,155,235,60,{sub:'Causal · 16 heads',detail:'attention'});
    g.node('cross','Cross-attention',345,260,235,60,{sub:'Q: decoder · K/V: encoder',detail:'cross-attention'});
    const label=p.moe?'Top-2 MoE · ReLU':'Dense FFN · ReLU';
    g.node('enc-ffn',label,20,345,235,60,{detail:p.moe?'moe':'mlp',changed:changes.includes('moe')});
    g.node('dec-ffn',label,345,445,235,60,{detail:p.moe?'moe':'mlp',changed:changes.includes('moe')});
    g.line(137,75,137,155);g.line(462,75,462,155);g.line(137,215,137,345);
    g.line(462,215,462,260);g.line(462,320,462,445);
    g.path('M 137 405 L 137 465 L 300 465 L 300 290 L 345 290');
    g.text('Final encoder K/V',170,488,{size:11,width:250});
    g.text('Dense / MoE alternate',137,286,{size:11,width:240});
    g.text('Dense / MoE alternate',462,386,{size:11,width:240});
    g.node('head','LM head',340,565,245,55,{sub:'Embedding tying not established'});g.line(462,505,462,565);
    g.description='Two separate stacks with encoder memory feeding decoder cross-attention. This topology omits residual and normalization wiring because the original-run norm placement is unresolved.';
    g.note=p.scope;return g;
  }
  function preNormEncoderDecoder(p,model,changes=[]) {
    const g=graph(model.label+' · prenorm with RMSNorm encoder and decoder',1210);
    g.width=880;
    const encoder=118,decoder=762;
    g.node('input','Source token embedding',8,20,220,65,{sub:'Shared input embedding'});
    g.node('targets','Target token embedding',652,20,220,65,{sub:'Shared · shifted right'});
    g.line(encoder,85,encoder,135);g.line(decoder,85,decoder,135);
    g.stream(encoder,135,675,{labelX:16});g.stream(decoder,135,1045,{labelX:856});
    g.frame(28,155,384,470);g.frame(456,155,416,840);
    g.text(`ENCODER * ${p.layers}`,277,177,{size:11,width:240});
    g.text(`DECODER * ${p.layers}`,600,177,{size:11,width:240});
    function branch(id,label,rail,y,write,opts={}) {
      const x=rail===encoder?154:480,center=x+121,direction=rail===encoder?1:-1;
      g.path(`M ${rail} ${y-18} C ${rail+direction*60} ${y-18} ${center} ${y-25} ${center} ${y}`,{flow:'read'});
      g.node(id+'-norm','RMSNorm',x,y,242,42,{detail:'norm'});
      g.line(center,y+42,center,y+62);
      g.node(id,label,x,y+62,242,60,opts);
      g.path(`M ${center} ${y+122} C ${center} ${write} ${rail+direction*60} ${write} ${rail+direction*12} ${write}`,{flow:'write'});
      g.sum(rail,write,'+',true);
    }
    branch('enc-attn','Self-attention',encoder,215,375,{sub:'Bidirectional · relative bias',detail:'encoder-attention'});
    branch('enc-ffn','Top-1 MoE · ReLU',encoder,430,600,{detail:'moe',changed:changes.includes('moe')});
    g.node('enc-final-norm','Final RMSNorm',48,636,140,42,{detail:'norm'});
    g.line(encoder,678,encoder,710);g.node('memory','Encoder output',8,710,220,60,{sub:`After all ${p.layers} encoder layers`});
    branch('dec-attn','Self-attention',decoder,215,375,{sub:'Causal · relative bias',detail:'attention'});
    branch('cross','Cross-attention',decoder,650,805,{detail:'cross-attention',sub:'Q: decoder · K/V: encoder'});
    g.line(228,742,480,742,{flow:'memory'});g.text('Encoder K / V',354,720,{size:11,width:230});
    branch('dec-ffn','Top-1 MoE · ReLU',decoder,835,985,{detail:'moe',changed:changes.includes('moe')});
    g.node('dec-final-norm','Final RMSNorm',692,1008,140,42,{detail:'norm'});
    g.line(decoder,1050,decoder,1100);g.node('head','LM head',652,1100,220,65,{sub:'Untied in released Switch-C'});
    g.description='Switch-C has separate encoder and decoder residual streams. RMSNorm precedes every attention or expert branch; each branch adds back to its own stream. Both stacks end with RMSNorm. Final encoder output supplies cross-attention K/V.';
    g.note=p.scope+' Dropout, capacity decisions and final softmax are omitted from this overview; open MoE for routing.';
    return g;
  }
  function postNormEncoderDecoder(p,model,changes=[]) {
    const g=graph(model.label+' · encoder and decoder residual streams',1120);
    g.width=880;
    const encoder=118,decoder=762;
    g.node('input','Input embeddings',8,20,220,70,{sub:'* √512 + sinusoidal position'});
    g.node('targets','Target embeddings',652,20,220,70,{sub:'Shifted right · * √512 + position'});
    g.path(`M ${encoder} 90 L ${encoder} 140`,{flow:'input'});
    g.path(`M ${decoder} 90 L ${decoder} 140`,{flow:'input'});
    g.stream(encoder,140,590,{labelX:16});g.stream(decoder,140,1010,{labelX:856});
    g.frame(28,165,384,420);g.frame(456,165,416,825);
    g.text(`ENCODER * ${p.layers}`,277,187,{size:11,width:240});
    g.text(`DECODER * ${p.layers}`,600,187,{size:11,width:240});
    function branch(id,label,rail,read,y,h,write,opts={}) {
      // Mirror the decoder branches so encoder K/V reaches cross-attention
      // through the center gap without crossing either residual stream.
      const x=rail===encoder?154:480,center=x+121,direction=rail===encoder?1:-1;
      g.path(`M ${rail} ${read} C ${rail+direction*60} ${read} ${center} ${read-12} ${center} ${y}`,{flow:'read'});
      g.node(id,label,x,y,242,h,opts);
      g.path(`M ${center} ${y+h} C ${center} ${write} ${rail+direction*60} ${write} ${rail+direction*12} ${write}`,{flow:'write'});
      g.sum(rail,write,'+',true);
    }
    function postNorm(id,rail,y) {
      g.node(id,'LayerNorm',rail-70,y,140,42,{detail:'norm'});
    }
    branch('enc-attn','Self-attention',encoder,215,230,60,310,{sub:'Bidirectional',detail:'encoder-attention'});
    postNorm('enc-norm',encoder,335);
    branch('enc-ffn','MLP · ReLU',encoder,402,418,60,510,{detail:'mlp'});
    postNorm('enc-out',encoder,535);
    g.path('M 118 590 L 118 620',{flow:'output'});
    g.node('memory','Encoder output',8,620,220,60,{sub:'After all 6 encoder layers'});
    branch('dec-attn','Self-attention',decoder,215,230,60,310,{detail:'attention',sub:'Causal'});
    postNorm('dec-norm',decoder,335);
    branch('cross','Cross-attention',decoder,590,620,60,730,{detail:'cross-attention',sub:'Q: decoder · K/V: encoder'});
    postNorm('cross-norm',decoder,755);
    branch('dec-ffn','MLP · ReLU',decoder,825,840,60,940,{detail:'mlp'});
    postNorm('dec-out',decoder,960);
    g.line(228,650,480,650,{flow:'memory'});
    g.text('Encoder K / V',354,630,{size:11,width:230});
    g.text('Decoder Q',600,570,{size:11,width:230});
    g.path('M 762 1010 L 762 1040',{flow:'output'});
    g.node('head','LM head',652,1040,220,50);
    g.nodes.forEach(n=>{
      n.changed=n.label==='LayerNorm'?changes.includes('norm'):/attn|cross/.test(n.id)?changes.includes('attention'):/ffn/.test(n.id)?changes.includes('activation'):['input','targets'].includes(n.id)?changes.includes('position'):false;
    });
    g.description='The original Transformer has separate encoder and decoder residual streams. Each sublayer adds its output back, then LayerNorm transforms the main stream. Encoder output supplies cross-attention keys and values.';
    g.note='Transformer base · 6 encoder layers + 6 decoder layers. LayerNorm follows each residual addition, as in Figure 1. Encoder output supplies K/V to every decoder cross-attention layer. Dropout and the final softmax are omitted.';
    return g;
  }
  function postNormDecoder(p,changes) {
    const g=graph('Decoder · post-norm residual stream',900),rail=118;
    const attnChanged=changes.includes('attention'),ffnChanged=changes.includes('activation');
    const attnTone=attnChanged?'blue':'orange',ffnTone=ffnChanged?'blue':'orange';
    g.stream(rail,144,760,{label:false});
    g.node('embedding','Token embedding',8,20,220,50,{changed:changes.includes('tied')});
    g.path('M 118 70 L 118 144',{flow:'input'});
    g.node('position','Learned position',190,106,214,46,{changed:changes.includes('position')});
    g.path('M 297 152 C 297 185 180 186 130 186',{flow:'write',tone:changes.includes('position')?'blue':'orange'});
    g.sum(rail,186,'+',true);
    g.frame(28,213,384,520);
    g.text(layerDescription(p,'primary'),275,233,{size:10,width:250});
    // Post-norm transforms the main stream AFTER each residual addition.
    g.path('M 118 270 C 180 270 318 260 318 288',{flow:'read',tone:attnTone});
    g.node('attention',p.attention+' attention',232,288,172,80,{detail:'attention',changed:attnChanged,sub:'Global causal'});
    g.path('M 318 368 C 318 398 180 398 130 398',{flow:'write',tone:attnTone});
    g.sum(rail,398,'+',true);
    g.node('norm1',p.norm,8,426,220,48,{detail:'norm',changed:changes.includes('normPlacement')});
    // The FFN reads the normalized result of attention plus its skip path.
    g.path('M 118 500 C 180 500 318 490 318 518',{flow:'read',tone:ffnTone});
    g.node('ffn','MLP · '+p.activation,232,518,172,80,{detail:'mlp',changed:ffnChanged});
    g.path('M 318 598 C 318 630 180 630 130 630',{flow:'write',tone:ffnTone});
    g.sum(rail,630,'+',true);
    g.node('norm2',p.norm,8,658,220,48,{detail:'norm',changed:changes.includes('normPlacement')});
    g.path('M 118 760 L 118 810',{flow:'output'});
    g.node('head','LM head',8,810,220,60,{sub:'Tied with token embedding',changed:changes.includes('tied')});
    g.description='Each attention or MLP branch adds its output to the residual stream, then LayerNorm transforms the combined state. The FFN reads after the first LayerNorm. The last block already ends in LayerNorm; there is no additional final normalization before the tied language-model head.';
    g.note=p.scope;
    return g;
  }
  function overview(original, layer, changes) {
    const p=resolvedProfile(original,layer),g=graph('Decoder · residual stream',880);
    const changed=key=>changes.includes(key),parallel=p.topology==='parallel';
    if(parallel){g.blockLabel='Parallel layer';g.title='Parallel layer · residual stream';}
    const learned=['learned','sinusoidal'].includes(p.position),rail=118;
    const norm=p.norm || 'Norm · ?',normChanged=changed('norm')||changed('normBias');
    const attentionChanged=changed('attention')||changed('position')||changed('attentionPattern')||changed('topology');
    const ffnChanged=changed('activation')||changed('moe')||changed('topology')||changed('layerPattern');
    const attnTone=attentionChanged?'blue':'orange',ffnTone=ffnChanged?'blue':'orange';
    g.stream(rail,144,680);
    g.node('embedding','Token embedding',8,20,220,50,{changed:changed('tied')});
    g.path('M 118 70 L 118 144',{flow:'input'});
    if(learned) {
      g.node('position',p.position==='learned'?'Learned position':'Sinusoidal position',190,106,214,46,{changed:changed('position')});
      g.path('M 297 152 C 297 185 180 186 130 186',{flow:'write',tone:changed('position')?'blue':'orange'});
      g.sum(rail,186,'+',true);
    } else {
      g.text(p.position==='rope'?'RoPE on Q / K':p.position==='decoupled-rope'?'Decoupled RoPE':p.position==='none'?'No positional embedding in this layer':'Relative positions in attention',277,151,{size:10,width:250});
    }
    g.frame(28,213,384,431);
    g.text(parallel?'Parallel layer * '+p.layers:layerDescription(original,layer),275,233,{size:10,width:250,changed:changed('layers')||changed('layerPattern')});
    // Read from the main stream; normalization belongs to the branch, not the rail.
    g.path('M 118 254 C 180 254 277 240 277 271',{flow:'read'});
    g.node('norm1',p.parallelNorms==='separate'?'Two independent LayerNorms':norm,158,271,238,38,{detail:p.parallelNorms==='separate'?'parallel-block':'norm',changed:normChanged,unknown:!p.norm});
    if(parallel&&(p.fusedParallel||p.parallelBlock)){
      g.line(277,309,277,338,{flow:'read',tone:attnTone});
      g.node('attention-ffn','Parallel layer',158,338,238,100,{detail:'parallel-block',changed:attentionChanged||ffnChanged,sub:p.fusedParallel?'MQA + SwiGLU · fused input / output projections':'MHA + GELU MLP · combined branch output'});
      g.path('M 277 438 C 277 480 180 500 130 500',{flow:'write',tone:attnTone});
      g.sum(rail,500,'+',true);
    } else if(parallel) {
      // Both sublayers receive the SAME normalized state, before either write.
      g.path('M 277 309 L 277 333 L 210 333 L 210 365',{flow:'read',tone:attnTone});
      g.path('M 277 333 L 342 333 L 342 365',{flow:'read',tone:ffnTone});
      g.node('attention',p.attention,150,365,120,100,{detail:'attention',changed:attentionChanged,sub:'Attention · RoPE'});
      g.node('ffn',p.moe?'MoE':'MLP',282,365,120,100,{detail:p.moe?'moe':'mlp',changed:ffnChanged,sub:p.activation || 'Expert FFNs'});
      g.path('M 210 465 C 210 504 242 520 264 520',{flow:'write',tone:attnTone});
      g.path('M 342 465 C 342 504 310 520 288 520',{flow:'write',tone:ffnTone});
      g.sum(276,520);
      g.path('M 276 532 C 276 570 180 577 130 577',{flow:'write'});
      g.sum(rail,577,'+',true);
      g.text('Parallel layer · same input',277,616,{size:10,width:250});
    } else {
      g.line(277,309,277,338,{flow:'read',tone:attnTone});
      g.node('attention',p.attention+' attention',158,338,238,60,{detail:'attention',changed:attentionChanged,sub:p.attentionPattern || (p.position==='rope'?'RoPE on Q / K':p.position==='decoupled-rope'?'Decoupled RoPE':null)});
      g.path('M 277 398 C 277 427 180 428 130 428',{flow:'write',tone:attnTone});
      g.sum(rail,428,'+',true);
      // The FFN reads the updated residual state AFTER the attention write.
      g.path('M 118 458 C 180 458 277 446 277 475',{flow:'read'});
      g.node('norm2',norm,158,475,238,38,{detail:'norm',changed:normChanged,unknown:!p.norm});
      g.line(277,513,277,542,{flow:'read',tone:ffnTone});
      g.node('ffn',p.moe?'Mixture of Experts':'MLP · '+(p.activation || '?'),158,542,238,60,{detail:p.moe?'moe':'mlp',changed:ffnChanged,unknown:!p.moe&&!p.activation,sub:p.moe?`${p.moe.active || '?'} / ${p.moe.experts || '?'} routed${p.moe.shared?' + shared':''}`:'Feed-forward network'});
      g.path('M 277 602 C 277 631 180 632 130 632',{flow:'write',tone:ffnTone});
      g.sum(rail,632,'+',true);
    }
    g.path('M 118 680 L 118 724',{flow:'output'});
    g.node('finalnorm',p.norm?'Final '+p.norm:'Final norm · ?',8,724,220,50,{changed:normChanged,unknown:!p.norm,detail:'norm'});
    g.line(118,774,118,802,{flow:'output'});
    g.node('head','LM head',8,802,220,60,{sub:p.tied===true?'Tied with token embedding':p.tied===false?'Separate output projection':'Weight tying not specified',changed:changed('tied')});
    if(p.logitScale){
      g.line(rail,862,rail,900,{flow:'output'});
      g.node('logit-scale','* 1 / sqrt(d_model)',8,900,220,70,{fixedScale:true,sub:`Fixed logit multiplier · d_model = ${p.logitScale.inverseSqrtDimension.toLocaleString('en-US')}`});
      g.height=1010;
    }
    g.note=original.scope;
    g.description='The orange residual stream carries the hidden state downward. Each branch reads from the stream and adds its output back at +. '+(parallel?(p.parallelNorms==='separate'?'Attention and MLP normalize the same residual state with independent LayerNorms.':'Attention and MLP read the same normalized input.'):'The FFN reads the state after the attention update.');
    if(p.logitScale)g.description+=' LM head logits are multiplied by 1 / sqrt(d_model) before softmax.';
    if(p.fusedParallel)g.description+=' Attention and SwiGLU share one packed input projection and one combined output projection; select Parallel layer to expand them.';
    if(p.parallelBlock)g.description+=' Select Parallel layer to expand both branches and their combined output.';
    return g;
  }
  function parallelProjectionBlock(p){
    const glu=!!p.fusedParallel,dual=p.parallelNorms==='separate';
    const g=graph((glu?'PaLM':p.parallelBlock)+' · Parallel layer',1175);g.width=920;
    const d=p.hiddenSize,h=p.heads,hd=p.headDim,kh=p.kvHeads||h,q=h*hd,kv=kh*hd,f=p.ffnSize;
    const packed=q+2*kv+f*(glu?2:1),joined=q+f,fmt=n=>n.toLocaleString('en-US');
    const projection=(id,label,x,y,w,from,to,sub)=>{
      const n=g.node(id,label,x,y,w,85,{sub,fusedProjection:true});
      setProjection(n,[from,to]);n.dimensionLabel=`${fmt(from)} -> ${fmt(to)}`;return n;
    };
    g.node('input',dual?'Shared residual state':'Shared normalized input',240,20,440,60,{sub:`[B, T, ${fmt(d)}]`});
    if(dual){
      g.path('M 460 80 L 460 95 L 240 95 L 240 110');g.path('M 460 95 L 680 95 L 680 110');
      g.node('attn-norm','LayerNorm 1',40,110,400,55,{detail:'norm',sub:'Attention input · independent gain / bias'});
      g.node('mlp-norm','LayerNorm 2',480,110,400,55,{detail:'norm',sub:'MLP input · independent gain / bias'});
      g.line(240,165,240,205);g.line(680,165,680,205);
    }else{
      g.line(460,80,460,205);g.text('One shared prenorm before this block',460,150,{size:11,width:860});
    }
    projection('fused-in',glu?'Fused QKV + FFN up / gate':'Fused QKV + FFN up',20,205,880,dual?2*d:d,packed,
      dual?`[LN1(x), LN2(x)] · ${fmt(2*d)} -> ${fmt(packed)} · block-diagonal weights`:`[B, T, ${fmt(d)}] -> [B, T, ${fmt(packed)}]`);
    g.line(460,290,460,320);
    const slices=[q,kv,kv,f,...(glu?[f]:[])];
    g.node('split-input',glu?'Split Q | K | V | up | gate':'Split Q | K | V | up',20,320,880,60,{sub:slices.map(fmt).join(' | '),splitWidths:slices});
    for(const [id,label,x,heads] of [['q-reshape','Split Q heads',20,h],['k-reshape','Split K heads',200,kh],['v-reshape','Split V heads',380,kh]]){
      g.line(x+80,380,x+80,410);
      g.node(id,label,x,410,160,80,{sub:`[B, T, ${fmt(heads*hd)}] -> [B, ${heads}, T, ${hd}]`});
    }
    for(const [id,label,x] of [['q-rope','Q '+(glu?'':'partial ')+'RoPE',20],['k-rope','K '+(glu?'':'partial ')+'RoPE',200]]){
      g.line(x+80,490,x+80,525);g.node(id,label,x,525,160,60,{sub:glu?`${hd} dimensions`:`${p.ropeDims} / ${hd} dimensions`});g.line(x+80,585,x+80,625);
    }
    g.line(460,490,460,625);
    g.node('attention','Causal '+(kh===1?'MQA':'MHA')+' core',20,625,520,85,{detail:'attention',sub:`softmax(QK^T / sqrt(${hd})) V`});
    g.line(280,710,280,745);
    g.node('head-merge','Merge heads',20,745,520,65,{sub:`[B, ${h}, T, ${hd}] -> [B, T, ${fmt(q)}]`});
    if(glu){
      g.line(820,380,820,420);g.node('silu','SiLU',740,420,160,65,{activation:true,sub:`[B, T, ${fmt(f)}]`});
      g.path('M 640 380 L 640 655 L 718 655');g.path('M 820 485 L 820 655 L 742 655');g.sum(730,655,'*');
      g.text('up slice',640,548,{size:11,width:150});g.line(730,667,730,745);
      g.node('ffn','SwiGLU intermediate',560,745,340,65,{detail:'mlp',sub:`SiLU(g) * u · [B, T, ${fmt(f)}]`});
    }else{
      g.line(730,380,730,420);g.node('gelu','GELU',560,420,340,65,{activation:true,sub:`[B, T, ${fmt(f)}]`});
      g.line(730,485,730,745);g.node('ffn','FFN intermediate',560,745,340,65,{detail:'mlp',sub:`[B, T, ${fmt(f)}]`});
    }
    g.path('M 280 810 L 280 835 L 360 835 L 360 865');g.path('M 730 810 L 730 835 L 600 835 L 600 865');
    g.node('concat','Concatenate attention / FFN channels',140,865,640,65,{sub:`${fmt(q)} + ${fmt(f)} = [B, T, ${fmt(joined)}]`});
    g.line(460,930,460,965);
    projection('fused-out','Fused O projection + FFN down',140,965,640,joined,d,`[B, T, ${fmt(joined)}] -> [B, T, ${fmt(d)}]`);
    g.line(460,1050,460,1080);g.node('output','Combined branch output',240,1080,440,70,{sub:`[B, T, ${fmt(d)}] · add once to the residual stream`});
    g.description='One fused input projection produces the attention and FFN channels. Split the result, run both branches in parallel, then combine O and FFN down in one fused output projection.';
    if(dual)g.description+=' Two independent LayerNorm inputs remain distinct: the packed input operator has block-diagonal weights.';
    const common='Concatenation denotes an equivalent linear operation, not a required memory copy. Fused output = O(attention) + down(FFN); affine biases, when present, add together.';
    g.note=glu?'Fusion reference: ViT-22B Fig. 2 / section 2 (PDF p.3), visually inspected; it credits PaLM. PaLM report section 2 supplies MQA, SwiGLU, RoPE, dimensions and omitted biases. The reference figure’s GELU and QK normalization are not imported. '+common:
      (dual?'GPT-NeoX section 2.1.2 and official code: separate LayerNorms, packed QKV, GELU MLP, then a combined residual write. The input operator shown here is block-diagonal over [LN1(x), LN2(x)]; it is not one common normalized input. ':'GPT-J official TransformerLayerShard: shared prenorm, separate Q/K/V and GELU MLP projections, then attn_out + dense_out. ')+
      'The drawing regroups the same linear projections algebraically. '+common;
    return g;
  }
  function geluParallel(p){return parallelProjectionBlock(p);}
  function palmParallel(p){return parallelProjectionBlock(p);}
  function scaledDecoderOverview(p,changes) {
    const g=graph('MiniCPM · width and depth scaling',1205),rail=118;
    const scaled=changes.includes('parameterization');
    g.node('embedding','Token embedding',8,20,220,60,{sub:'122,753 tokens · tied'});
    g.line(rail,80,rail,108,{flow:'input'});
    g.node('embedding-scale','* '+p.embeddingMultiplier,8,108,220,48,{changed:scaled,sub:'Embedding output'});
    g.line(rail,156,rail,192,{flow:'input'});
    g.stream(rail,192,896);
    g.frame(28,225,384,646);
    g.text('Residual block * '+p.layers,277,248,{size:11,width:240});
    const branch=(id,read,label,sub,detail)=>{
      const normY=read+24,blockY=read+108,scaleY=read+194,write=read+274;
      g.path(`M ${rail} ${read} C 180 ${read} 277 ${read-12} 277 ${normY}`,{flow:'read-'+id});
      g.node(id+'-norm','RMSNorm',158,normY,238,50,{detail:'norm',sub:'Pre-norm'});
      g.line(277,normY+50,277,blockY,{flow:'read'});
      g.node(id,label,158,blockY,238,60,{detail,sub});
      g.line(277,blockY+60,277,scaleY,{flow:'write',tone:scaled?'blue':'orange'});
      g.node(id+'-scale',`* ${p.residualScale} / sqrt(${p.layers})`,158,scaleY,238,56,{changed:scaled,sub:'Branch output * 0.2214'});
      g.path(`M 277 ${scaleY+56} C 277 ${write} 180 ${write} 130 ${write}`,{flow:'write-'+id,tone:scaled?'blue':'orange'});
      g.sum(rail,write,'+',true);
    };
    branch('attention',276,'MHA attention','36 Q / 36 KV · RoPE','attention');
    branch('ffn',580,'MLP · SwiGLU','2,304 -> 5,760 -> 2,304','mlp');
    g.line(rail,896,rail,930,{flow:'output'});
    g.node('finalnorm','Final RMSNorm',8,930,220,50,{detail:'norm'});
    g.line(rail,980,rail,1012,{flow:'output'});
    g.node('head-scale','Hidden state / '+(p.hiddenSize/p.baseWidth),8,1012,220,58,{changed:scaled,detail:'lm-head',sub:'Width ratio 2,304 / 256'});
    g.line(rail,1070,rail,1110,{flow:'output'});
    g.node('head','LM head',8,1110,220,60,{detail:'lm-head',sub:'Tied with token embedding'});
    g.description='The embedding is scaled before entering the residual stream. Attention and MLP each read through RMSNorm; only their output branches are depth-scaled before addition. The residual path is not scaled. After final RMSNorm, the hidden state is divided by the width ratio before the tied LM head.';
    g.note='MiniCPM 1 · 2.4B non-embedding / 2.72B total. Paper Table 7 and released code establish the scaling. The smaller 1.2B model has different depth and GQA settings. Dropout and the final sampling softmax are omitted.';
    return g;
  }
  function scaledDecoderHead(p) {
    const g=graph('MiniCPM · tied LM head',480),ratio=p.hiddenSize/p.baseWidth;
    g.node('input','Final normalized state',70,20,280,60,{sub:'After all '+p.layers+' residual blocks'});
    g.line(210,80,210,125);
    g.node('scale','Hidden state / '+ratio,70,125,280,64,{changed:true,sub:'d_model / d_base = '+ratio});
    g.line(210,189,210,235);
    g.node('head','Linear LM head',70,235,280,64,{sub:'Tied embedding weights · no bias'});
    g.line(210,299,210,345);
    g.node('logits','Vocabulary logits',70,345,280,60,{sub:'122,753 scores per token'});
    g.description='The released default forward path divides the normalized hidden state before applying the LM head. Because the head has no bias, this equals dividing its output logits by the same width ratio.';
    g.note='Embedding * 12 and LM output /9 are separate multipliers. Weight tying does not cancel either operation.';
    return g;
  }
  // A chapter gives the length of each visible row and the number of
  // consecutive repetitions. Validate every collapsed step against moduleTypes.
  function nemotronSchedule(id,modules){
    const ultra=id==='nemotron3ultra',dense=id==='nemotronh';
    // Fig. 2, p. 3 of each Nemotron 3 report. Ultra has a 9 + 7 + 9 cycle.
    const chapters=dense?[[4,11],[4,2]]:ultra?[[4,9,7,9],[1,8]]:[[3,9],[4,11],[1,9],[1,8]];
    const positions=[],rows=[],strips=[];
    for(const [repeat,...lengths] of chapters){
      const start=positions.length,pattern=rows.length;
      const period=lengths.reduce((sum,n)=>sum+n,0);
      for(const length of lengths){
        const local=rows.length-pattern,offset=start+local;
        if(offset&&!dense){
          const range=ultra&&start===0?(local+1)+'–'+(local+length)+' of 25':(start+1)+'–'+(start+period*repeat);
          const title=length===8?'Tail · 4 pairs':repeat>1&&!ultra?repeat+' × '+length:'';
          strips.push({from:rows.length,range,title,types:modules.slice(offset,offset+length)});
        }
        rows.push(...modules.slice(offset,offset+length));
      }
      for(let i=0;i<repeat*period;i++)positions.push(pattern+i%period);
    }
    if(positions.length!==modules.length||modules.some((type,i)=>type!==rows[positions[i]])){
      throw new Error('Unexpected sublayer schedule for '+id);
    }
    return {positions,rows,strips};
  }
  function hybridOverview(p,changes,modules,id){
    const dense=id==='nemotronh',ultra=id==='nemotron3ultra';
    const {positions,rows,strips}=nemotronSchedule(id,modules);
    const title=dense?'Nemotron-H 8B · one set and the final pairs':(ultra?'Nemotron 3 Ultra':'Nemotron 3 Super')+' · sublayer order';
    const g=graph(title,0),rail=94;
    g.width=580;g.compact='overview';g.preserveGeometry=true;
    g.node('embedding','Token embedding',8,14,172,54,{sub:'Width '+p.hiddenSize.toLocaleString('en-US')+' · untied'});
    if(dense){
      g.text('8B · 4 sets × 11 layers',370,33,{size:14,width:372});
      g.text('5 Mamba-2 · 1 GQA · 5 MLP per set',370,59,{size:11,width:372});
    }else{
      const count=type=>modules.filter(t=>t===type).length;
      g.text(modules.length+' residual sublayers',370,33,{size:14,width:372});
      g.text(count('Mamba-2')+' Mamba-2 · '+count('GA')+' GQA · '+count('MoE')+' LatentMoE',370,59,{size:11,width:385});
      g.text(ultra?'1–100   ·   4 × (9 + 7 + 9) sublayers':'1–27   ·   3 × 9 sublayers',325,99,{size:12,width:430});
    }
    g.line(rail,68,rail,91,{flow:'input'});
    const ops={
      'Mamba-2':{id:'mamba',label:'Mamba-2',detail:'mamba',sub:p.mambaHeads+' heads · state '+p.mambaStateDim},
      GA:{id:'attention',label:'GQA',detail:'attention',sub:'Global attention'},
      FFN:{id:'ffn',label:'MLP · ReLU²',detail:'mlp',sub:'Width '+p.ffnSize.toLocaleString('en-US')+' · no gate'},
      MoE:{id:'moe',label:'LatentMoE',detail:'moe',sub:p.moe&&p.moe.active+' of '+p.moe.experts+' routed + '+p.moe.shared+' shared'}
    };
    const slots=[],cells=[];
    let y=dense?103:122,slot=0;
    for(let i=0;i<(dense?rows.length:9);i++,slot++){
      const type=rows[i];
      slots[i]=slot;
      if(i>0&&type==='Mamba-2'&&['FFN','MoE'].includes(rows[i+1])){
        const final=dense&&i===11;
        if(final)y+=10;
        const label=dense?(final?'Tail · 4 × (Mamba-2 + MLP)':'Mamba-2 + MLP'):'Mamba-2 → LatentMoE';
        g.frame(18,y-5,544,50);
        g.node('pair-'+(i+1),label,73,y,472,39,{foldedPair:true,pairStart:dense?null:i});
        if(!dense){cells[i]=i;cells[i+1]=i+1;}
        if(!final)g.text((i+1)+'–'+(i+2),44,y+24,{size:9,width:52});
        slots[++i]=slot;
        y+=60;
        continue;
      }
      const op=ops[type],nodeId=rows.indexOf(type)===i?op.id:op.id+'-'+(i+1);
      const changed=changes.includes(op.detail)||(type==='MoE'&&changes.includes('latentMoe')),tone=changed?'blue':'orange';
      const h=type==='GA'?104:50,center=y+h/2,join=y+h+19;
      g.frame(18,y-6,544,h+41);
      g.text(String(i+1).padStart(2,'0'),43,center+5,{size:10,width:45});
      g.line(rail,center,140,center,{flow:'read'});
      g.node('norm-'+(i+1),'RMSNorm',140,center-25,140,50,{detail:'norm'});
      g.line(280,center,318,center,{flow:'read',tone});
      g.node(nodeId,op.label,318,y,228,h,{detail:op.detail,sub:op.sub,changed});
      g.path('M 432 '+(y+h)+' L 432 '+join+' L '+(rail+12)+' '+join,{flow:'write',tone});
      g.sum(rail,join,'+',true);
      y+=h+46;
    }
    for(const strip of strips){
      const {from,range,types}=strip;
      if(ultra?types.length===8:from===9){
        // This bracket delimits the repeated set without creating a new playback frame.
        g.shapes.unshift(`<rect class="hybrid-cycle" x="7" y="78" width="566" height="${y-77}" rx="14" fill="#eaf1fb" fill-opacity=".38" stroke="#99b6d5" stroke-dasharray="6 4"/>`);
        y+=14;
      }
      g.frame(18,y-4,544,60);
      g.node('run-'+from,range,73,y,472,52,{moduleStrip:strip});
      types.forEach((_,j)=>{slots[from+j]=slot;cells[from+j]=from+j;});
      slot++;y+=70;
    }
    g.hybridSlots=positions.map(i=>slots[i]);
    if(!dense)g.hybridCells=positions.map(i=>cells[i]);
    g.stream(rail,91,y-4,{width:30,label:false});
    g.line(rail,y-4,rail,y+22,{flow:'output'});
    g.node('finalnorm','Final RMSNorm',8,y+22,172,50,{detail:'norm'});
    g.line(180,y+47,318,y+47,{flow:'output'});
    g.node('head','LM head',318,y+22,228,50,{sub:dense?'Separate output weights':''});
    g.height=y+90;
    g.description=dense?'In each set, GQA sits between the fourth Mamba-2 and its MLP. Every row has its own pre-norm and residual addition. After four sets, four more Mamba-2 and MLP pairs bring the 8B stack to 52 layers.':
      (ultra?'Repeat the 9 + 7 + 9 pattern four times.':'Run three 9-step groups, four 11-step groups and one more 9-step group.')+
      ' Each group inserts GQA between its last Mamba-2 and LatentMoE. Finish with four pairs without attention. Each sublayer has its own rmsnorm and residual addition.';
    g.note=p.scope;
    return g;
  }
  function mamba(p,changes) {
    const g=graph('Mamba-2 · selective state-space mixer',900);
    g.node('input','Normalized input x',90,20,240,48,{sub:'Width '+p.hiddenSize.toLocaleString('en-US')});g.line(210,68,210,96);
    g.node('in','Input projection',55,96,310,62,{sub:'x, B, C, Δ and gate z'});
    g.path('M 210 158 L 210 180 L 120 180 L 120 218');
    g.path('M 210 180 L 320 180 L 320 520');
    g.node('conv','Causal conv + SiLU',15,218,220,70,{activation:true,sub:'x / B / C · kernel 4'});
    g.line(120,288,120,330);
    g.node('state','Selective state update',15,330,240,86,{sub:p.mambaHeads+' heads * 64 · state '+p.mambaStateDim,changed:changes.includes('mamba')});
    g.path('M 365 127 L 405 127 L 405 373 L 255 373',{dashed:true});
    g.text('Δ',378,298,{size:12});
    g.line(120,416,120,457);
    g.node('skip','State read + D * x',15,457,240,58,{sub:'Learned per-head skip'});
    g.path('M 15 253 L 6 253 L 6 486 L 15 486');
    g.node('gate','SiLU(z)',270,520,130,50,{activation:true});
    g.path('M 120 515 L 120 606 L 198 606');g.path('M 335 570 L 335 606 L 222 606');g.sum(210,606,'*');
    g.line(210,618,210,655);g.node('norm','Grouped RMSNorm',65,655,290,58,{sub:'8 groups · after gating'});
    g.line(210,713,210,753);g.node('out','Output projection',65,753,290,58,{projection:{widths:[p.mambaInnerSize,p.hiddenSize]},sub:[p.mambaInnerSize,p.hiddenSize].map(x=>x.toLocaleString('en-US')).join(' -> ')});
    g.description='The input projection produces x, grouped B/C, the time step Δ and gate z. Causal convolution and SiLU act on x/B/C. The selective state update/read and learned D * x skip are combined, gated, normalized in eight groups, and projected back to the residual width.';
    g.note='Code-based expansion of the Mamba-2 sublayer in Fig. 2. State recurrence is condensed into one operation; Δ discretization is represented by the dashed control path.';
    return g;
  }
  function sandwichOverview(p,original,layer,changes) {
    const g=graph(p.outputGainInit?'Depth-scaled sandwich norm':'Decoder · sandwich normalization',1190);
    const normChanged=changes.includes('normPlacement');
    const attnChanged=changes.includes('attention')||changes.includes('attentionSoftcap');
    const ffnChanged=changes.includes('moe')||changes.includes('activation')||changes.includes('latentMoe')||changes.includes('layerPattern');
    const ffnName=p.moe?'MoE':'FFN';
    g.node('embedding','Token embedding',8,20,220,65);
    if(p.embeddingMultiplier){
      g.line(118,85,118,101,{flow:'input'});
      g.node('embedding-scale','* '+p.embeddingMultiplier,8,101,220,42,{sub:'Embedding output'});
      g.line(118,143,118,160,{flow:'input'});
    }else g.path('M 118 85 L 118 160',{flow:'input'});
    g.stream(118,160,960);
    g.frame(28,222,384,725);
    g.text(layerDescription(original,layer),277,245,{size:10,width:245,changed:changes.includes('layerPattern')});
    function branch(prefix,read,normY,blockY,outY,write,label,sub,detail,changed) {
      const tone=changed?'blue':'orange';
      g.path(`M 118 ${read} C 180 ${read} 277 ${read-14} 277 ${normY}`,{flow:'read'});
      g.node(prefix+'-in',p.inferredBody?'RMSNorm †':'RMSNorm',158,normY,238,54,{detail:'norm',changed:normChanged,sub:detail==='attention'?'Attention input':ffnName+' input'});
      g.line(277,normY+54,277,blockY,{flow:'read',tone});
      g.node(detail==='attention'?'attention':'ffn',label,158,blockY,238,60,{detail,changed,sub});
      g.line(277,blockY+60,277,outY,{flow:'write',tone});
      const init=p.outputGainInit?.[detail];
      const outputLabel=detail==='attention'?'Attention output':p.moe?'Combined MoE output':'FFN output';
      g.node(prefix+'-out',p.inferredBody?'RMSNorm †':'RMSNorm',158,outY,238,54,{detail:'norm',changed:normChanged,
        sub:init==null?outputLabel:`γ init = ${init} / √${p.layers} ≈ ${(init/Math.sqrt(p.layers)).toFixed(4)}`});
      g.path(`M 277 ${outY+54} C 277 ${write} 180 ${write} 130 ${write}`,{flow:'write',tone:normChanged?'blue':tone});
      g.sum(118,write,'+',true);
    }
    branch('attn-norm',292,310,400,490,584,p.attention==='MLA'?'Multi-head Latent Attention':p.attentionVariants?'Local / global GQA':'GQA attention',p.attentionSummary || (p.attentionVariants?'5 local : 1 global · QK norm':`${p.heads} Q / ${p.kvHeads} KV · RoPE`),'attention',attnChanged);
    branch('moe-norm',622,640,730,820,914,p.moe?(p.latentMoe?'LatentMoE':'Mixture of Experts'):'Dense FFN',p.moe?`Top-${p.moe.active} of ${p.moe.experts} · ${p.activation}`:p.activation,p.moe?'moe':'mlp',ffnChanged);
    if(p.finalNorm!==null){
      g.path('M 118 960 L 118 1000',{flow:'output'});
      g.node('finalnorm',p.inferredBody?'Final RMSNorm †':'Final RMSNorm',8,1000,220,50,{detail:'norm'});
      g.line(118,1050,118,1090,{flow:'output'});
    } else g.path('M 118 960 L 118 1090',{flow:'output'});
    g.node('head','LM head',8,1090,220,70,{changed:changes.includes('tied'),sub:p.tied===null?'Tying unspecified':p.tied?'Tied with token embedding':'Separate output weights'});
    if(p.outputMultiplier){
      g.line(118,1160,118,1190,{flow:'output'});
      g.node('logit-scale','* '+p.outputMultiplier,8,1190,220,50,{sub:'LM logits'});
      g.height=1280;
    }
    if(p.finalLogitSoftcap){
      g.line(118,1240,118,1270,{flow:'output'});
      g.node('final-softcap',`${p.finalLogitSoftcap} * tanh(z / ${p.finalLogitSoftcap})`,8,1270,220,58,{activation:true,sub:'z = scaled LM logits'});g.height=1360;
    }
    if(p.residualMoe){
      const ffn=g.nodes.find(n=>n.id==='ffn');ffn.label='Dense + routed MoE';ffn.sub='(dense + top-2 of 8) / sqrt(2)';ffn.changed=true;
    }
    g.description=`Each branch applies RMSNorm before its sublayer and again to its output, then adds that normalized output to the residual stream. The ${ffnName} reads the updated state after attention.`+(p.moe?(p.latentMoe?' MoE output normalization follows expert combination and the latent up-projection.':' MoE output normalization follows the weighted expert combination.'):'');
    g.note=`Four branch RMSNorms: attention input/output and ${ffnName} input/output. Output normalization precedes each residual addition.`+(original.alternating?' Dense FFN and MoE blocks alternate; the first FFN is dense.':'')+(p.finalNorm===null?' Stack-boundary normalization is omitted because the report only specifies the body.':` A final RMSNorm follows the ${p.layers}-layer stack.`)+(p.inferredBody?' † Normalization layout is inferred from MAI-Base-1, as marked in the draft; MAI-Base-2 confirms the dimensions, routing and untied head.':'');
    if(p.outputGainInit){
      g.description='Each branch reads a normalized state. Its output RMSNorm sets the initial size of the update. The skip carries the original state unchanged. The MLP reads the sum after attention.';
      g.note='Pangu Ultra introduced DSSN in Fig. 1 and Eq. 1. The two γ values initialize trainable gains. TinyInit sets the weight scale. Final normalization and embedding tying are unspecified.';
    }
    return g;
  }
  function unresolvedNorm(p,changes) {
    const g=graph('LaMDA · verified components',600);
    g.node('embedding','Token embedding',100,25,220,44);
    g.frame(26,104,368,341);g.text('64 layers · norm / residual layout unresolved',210,127,{size:11});
    g.line(210,69,210,166,{dashed:true});
    g.node('attention','MHA · relative attention',70,166,280,60,{detail:'attention',sub:'T5 relative position',changed:changes.includes('position')});
    g.line(210,226,210,287,{dashed:true});
    g.node('ffn','MLP · GeGLU',70,287,280,60,{detail:'mlp',changed:changes.includes('activation')});
    g.text('Norm / residual wiring unresolved',210,403,{size:11});
    g.line(210,347,210,493,{dashed:true});g.node('head','LM output',100,493,220,48);
    g.description='Attention and MLP components follow §3. Normalization and residual connections are omitted where Fig. 2 does not establish them.';
    g.note='Dashed flow indicates a component overview. LaMDA Fig. 2 describes pre-training and does not establish exact normalization or residual placement.';
    return g;
  }
  function mlp(p, expert=false, changes=[]) {
    if(p.activationVariant==='gptoss')return clampedExpert(p,changes);
    const act=p.activation,g=graph(expert?'Expert feed-forward network':'MLP',590);
    const gated=['SwiGLU','GeGLU'].includes(act);
    g.node('input',expert?'Expert input x':'MLP input',100,30,220,46);g.line(210,76,210,105);
    if (!act) {
      g.node('unmapped','FFN internals · ?',65,160,290,125,{unknown:true,sub:p.ffnSize?`Intermediate width ${p.ffnSize.toLocaleString('en-US')} · activation / gating unverified`:'Activation / width not mapped'});
      g.line(210,105,210,160);g.line(210,285,210,355);g.node('output','Expert output',100,355,220,46);
      g.description='An unverified activation is left unspecified.';
    } else if(gated) {
      g.path('M 210 105 L 110 105 L 110 139');g.path('M 210 105 L 310 105 L 310 139');
      g.node('up','Up projection',30,139,160,50,{sub:p.hiddenSize&&p.ffnSize?`${p.hiddenSize.toLocaleString('en-US')} -> ${p.ffnSize.toLocaleString('en-US')}`:'d -> d_ff',changed:changes.includes('activation')});
      g.node('gate','Gate projection',230,139,160,50,{sub:p.hiddenSize&&p.ffnSize?`${p.hiddenSize.toLocaleString('en-US')} -> ${p.ffnSize.toLocaleString('en-US')}`:'d -> d_ff',changed:changes.includes('activation')});
      g.line(310,189,310,228);g.node('activation',act==='SwiGLU'?'SiLU':'GELU',230,228,160,46,{activation:true,changed:changes.includes('activation')});
      g.path('M 110 189 L 110 315 L 198 315');g.path('M 310 274 L 310 315 L 222 315');g.sum(210,315,'*');
      g.line(210,327,210,370);g.node('down','Down projection',100,370,220,50,{sub:p.hiddenSize&&p.ffnSize?`${p.ffnSize.toLocaleString('en-US')} -> ${p.hiddenSize.toLocaleString('en-US')}`:'d_ff -> d'});
      g.line(210,420,210,472);g.node('output','Branch output',100,472,220,46);g.text('Residual addition is outside this branch.',210,557,{size:11});
      g.description=act+' applies an activation to the gate projection, then multiplies it element-wise with the other projection.';
    } else {
      g.node('up','Up projection',100,129,220,50,{sub:p.hiddenSize&&p.ffnSize?`${p.hiddenSize.toLocaleString('en-US')} -> ${p.ffnSize.toLocaleString('en-US')}`:act==='GELU'?'d -> 4d':'d -> d_ff'});g.line(210,105,210,129);
      g.line(210,179,210,224);g.node('activation',act,100,224,220,46,{activation:true,changed:changes.includes('activation')});
      g.line(210,270,210,315);g.node('down','Down projection',100,315,220,50,{sub:p.hiddenSize&&p.ffnSize?`${p.ffnSize.toLocaleString('en-US')} -> ${p.hiddenSize.toLocaleString('en-US')}`:act==='GELU'?'4d -> d':'d_ff -> d'});
      g.line(210,365,210,422);g.node('output','Branch output',100,422,220,46);g.text('Residual addition is outside this branch.',210,510,{size:11});
      g.description=act+' is applied between two linear projections. Repeated layers have their own weights.';
      if(p.decoderVariant==='nemotronh'){
        g.nodes.find(n=>n.id==='activation').formula='f(u) = max(0, u)^2';
        g.description='The up projection feeds squared ReLU directly. Each positive channel scales the backward signal by twice its preactivation. Nonpositive channels pass zero gradient through the activation. The skip connection bypasses this branch.';
      }
    }
    for(const n of g.nodes){
      if(['up','gate'].includes(n.id))setProjection(n,[p.hiddenSize,p.ffnSize]);
      if(n.id==='down')setProjection(n,[p.ffnSize,p.hiddenSize]);
    }
    if(p.hiddenSize&&p.ffnSize){
      g.nodes.find(n=>n.id==='input').sub=`[B, T, ${p.hiddenSize}]`;
      g.nodes.find(n=>n.id==='output').sub=`[B, T, ${p.hiddenSize}]`;
      g.description+=' Shapes use [B, T, C] for batch, sequence and channel dimensions.';
      g.standardFFN=true;
    }
    return g;
  }
  function routedExpertFanout(g,{active,total,y,input,selection,output,changed=false,postExpert=null}) {
    // i1 ... ik are token-dependent selected IDs, not permanently active experts.
    const count=active===1?1:active===2?2:3;
    const xs=count===1?[245]:count===2?[100,390]:[20,210,440];
    xs.forEach((x,i)=>{
      const index=i===2?(active||'k'):i+1,c=x+75;
      g.node('expert'+i,'Expert i'+index,x,y,150,72,{detail:'expert',selectedExpert:true,changed,sub:'Selected for this token'});
      g.path(`M ${input.x} ${input.y} L ${input.x} ${y-42} L ${c+12} ${y-42} L ${c+12} ${y}`,{changed,expertFlow:'input'});
      if(selection)g.path(`M ${selection.x} ${selection.y}${selection.viaX?` L ${selection.viaX} ${selection.y}`:''} L ${selection.viaX||selection.x} ${y-68} L ${c-12} ${y-68} L ${c-12} ${y}`,{dashed:true});
      let bottom=y+72;
      if(postExpert){
        g.line(c,bottom,c,y+110);
        g.node('expert-norm'+i,postExpert.label,x,y+110,150,85,{...postExpert,detail:'expert',sub:'Before routing weight'});
        bottom=y+195;
      }
      const port=output.x+(i-(count-1)/2)*85;
      g.path(`M ${c} ${bottom} L ${c} ${bottom+40} L ${port} ${bottom+40} L ${port} ${output.y}`,{changed,expertFlow:'output'});
    });
    if(count===3&&active!==3)g.text('...',400,y+41,{size:18});
    g.node('unselected',Number.isFinite(total)&&Number.isFinite(active)?`${total-active} other experts`:'Other experts',650,y,180,72,{inactive:true,sub:'Not selected · not evaluated'});
  }
  function grok2Moe(p,changes){
    const g=graph('Grok-2 · dense + routed GeGLU',1375);g.width=940;
    g.node('input','Input RMSNorm',275,20,310,55,{sub:'Normalized FFN input x',detail:'norm'});
    g.path('M 430 75 L 430 95 L 170 95 L 170 120');g.path('M 430 95 L 615 95 L 615 120');
    g.node('router','Router projection',30,120,280,55,{sub:'8,192 -> 8 scores'});
    g.line(170,175,170,200);g.node('router-cap','30 * tanh(s / 30)',30,200,280,50,{activation:true});
    g.line(170,250,170,280);g.node('router-softmax','Softmax',30,280,280,50,{activation:true,sub:'Over all 8 experts'});
    g.line(170,330,170,360);g.node('select','Top-2 selection',30,360,280,55,{sub:'Keep original softmax weights'});
    g.node('token','Token input x',460,120,310,55,{sub:'Same normalized input for both paths'});
    routedExpertFanout(g,{active:2,total:8,y:500,input:{x:615,y:175},selection:{x:170,y:415},output:{x:320,y:700}});
    g.node('combine','Weighted routed sum',165,700,310,65,{sub:'2 selected GeGLU experts · width 16,384'});
    g.path('M 30 305 L 8 305 L 8 732 L 165 732',{dashed:true});
    g.path('M 615 175 L 845 175 L 845 852 L 770 852');
    g.node('shared','Always-active dense GeGLU',460,815,310,75,{detail:'shared-expert',changed:true,sub:'8,192 -> 32,768 -> 8,192'});
    g.line(320,765,320,930);g.path('M 615 890 L 615 960 L 475 960');
    g.node('branch-sum','Dense + routed MoE',165,930,310,60,{sub:'Add the two branch outputs'});
    g.line(320,990,320,1020);g.node('branch-scale','* 1 / sqrt(2)',165,1020,310,55,{fixedScale:true});
    g.line(320,1075,320,1105);g.node('output-norm','Output RMSNorm',165,1105,310,65,{detail:'norm',sub:'Normalize the combined branch'});
    g.line(320,1170,320,1210);g.node('residual-add','Residual addition',165,1210,310,65,{sub:'r + normalized branch output'});
    g.line(320,1275,320,1310);g.node('output','Updated residual state',165,1310,310,50);
    shiftGraphBelow(g,0,100);
    g.node('residual-input','Residual state r',275,20,310,55,{sub:'After attention residual addition'});
    g.line(430,75,430,120);
    g.path('M 585 47.5 L 915 47.5 L 915 1342.5 L 475 1342.5',{residual:true});
    g.description='The always-active dense branch and routed experts read the same normalized input. Add their outputs and divide by sqrt(2). Output RMSNorm is applied to this combined result before writing it to the residual stream.';
    g.note='Routed experts: 8,192 -> 16,384 -> 8,192 GeGLU. Dense branch: 8,192 -> 32,768 -> 8,192 GeGLU. Router probabilities are normalized across all eight experts, not renormalized over top-2. The common 1/sqrt(2) factor cancels in the following RMSNorm if epsilon is zero; with finite epsilon it changes only the effective epsilon, apart from rounding. Its original motivation is not documented in the linked inference code.';
    return g;
  }
  // Fig. 2 gives the shared/routed split; group scoring and *16 are from
  // the released V2 MoEGate / DeepseekV2MoE implementation and config.
  function deepseekV2Moe(p,changes){
    const m=p.moe,r=p.moeRouting,g=graph('DeepSeek-V2 · group-limited MoE',1060);g.width=860;
    g.node('input','MoE input x',275,20,310,55,{sub:'After prenorm'});
    g.path('M 430 75 L 430 95 L 170 95 L 170 120');
    g.path('M 430 95 L 615 95 L 615 120');
    g.node('router','Router projection',30,120,280,55,{sub:'Bias-free · FP32'});
    g.node('token','Token input x',460,120,310,55,{sub:'Same input for routed and shared paths'});
    g.line(170,175,170,205);g.node('softmax','Softmax',30,205,280,50,{activation:true,sub:`FP32 · all ${m.experts} experts`});
    g.line(170,255,170,285);g.node('groups',`Select ${r.selectedGroups} / ${r.groups} groups`,30,285,280,70,{changed:changes.includes('moe'),sub:`${m.experts/r.groups} experts per group · score = max`});
    g.line(170,355,170,385);g.node('select',`Top-${m.active} within selected groups`,30,385,280,65,{changed:changes.includes('moe'),sub:'IDs i1...i6 + original probabilities p_i'});
    routedExpertFanout(g,{active:m.active,total:m.experts,y:540,input:{x:615,y:175},selection:{x:170,y:450},output:{x:320,y:740},changed:changes.includes('moe')});
    g.node('combine','Weighted routed sum',165,740,310,65,{sub:'Selected probabilities are not renormalized'});
    g.path('M 30 417 L 8 417 L 8 772 L 165 772',{dashed:true});
    g.line(320,805,320,840);g.node('routed-scale',`* ${r.scale}`,195,840,250,55,{fixedScale:true,sub:'Fixed · routed path only'});
    g.path('M 430 95 L 845 95 L 845 877 L 770 877');
    g.node('shared',`${m.shared} shared experts`,460,840,310,75,{detail:'shared-expert',changed:changes.includes('moe'),sub:'Always active · no routed scale'});
    g.line(320,895,320,973);g.path('M 615 915 L 615 985 L 332 985');g.sum(320,985);
    g.line(320,997,320,1020);g.text('Combined MoE output',320,1040,{size:13});
    g.description=`Softmax scores all ${m.experts} experts. Rank each group by its largest expert score, keep ${r.selectedGroups} of ${r.groups} groups, then choose ${m.active} experts inside those groups. For each chosen ID i, multiply its expert output E_i(x) by the original softmax probability p_i. Sum these products, multiply the routed sum by ${r.scale}, then add the two shared-expert outputs. Selected probabilities are not renormalized.`;
    g.note='The code scales selected weights before combining expert outputs; the drawing factors the same fixed scalar outside the routed sum. Shared experts bypass it. Figure 2 supplies the branch topology; the released config/code supply group selection and scaling. Training may drop tokens when capacity runs out. This example shows an accepted token.';
    return g;
  }
  function deepseekV3Moe(p,changes){
    const m=p.moe,r=p.moeRouting,g=graph('DeepSeek-V3 · sigmoid routing',1280);g.width=860;
    g.node('input','MoE input x',275,20,310,55,{sub:'After prenorm · layers 4–61'});
    g.path('M 430 75 L 430 95 L 180 95 L 180 125');g.path('M 430 95 L 615 95 L 615 235');
    g.node('router','Router projection',30,125,300,55,{sub:'Bias-free · FP32'});
    g.line(180,180,180,210);g.node('scores','Sigmoid scores',30,210,300,55,{activation:true,sub:'Original scores s_i · 256 experts'});
    g.line(180,265,180,295);g.node('bias','Scores + correction bias',30,295,300,60,{gate:true,sub:'Selection only · s_i + b_i'});
    g.line(180,355,180,385);g.node('groups','Select 4 / 8 groups',30,385,300,65,{sub:'32 experts/group · sum of top-2 scores'});
    g.line(180,450,180,480);g.node('select','Top-8 within selected groups',30,480,300,60,{sub:'Rank by bias-corrected scores'});
    g.line(180,540,180,570);g.node('weights','Normalize original selected scores',30,570,300,85,{normalization:true,sub:'w_i = s_i / (sum_selected s + 1e-20)'});
    // Original affinities bypass correction bias; selected IDs gather them.
    g.path('M 30 237.5 L 8 237.5 L 8 612.5 L 30 612.5');
    g.node('token','Token input x',460,235,310,65,{sub:'Same input for routed and shared experts'});
    routedExpertFanout(g,{active:m.active,total:m.experts,y:750,input:{x:615,y:300},selection:{x:330,y:510,viaX:405},output:{x:320,y:950},changed:changes.includes('moe')});
    g.node('combine','Weighted routed sum',165,950,310,65,{sub:'Sum w_i * E_i(x) over 8 experts'});
    g.line(320,1015,320,1050);g.node('routed-scale',`* ${r.scale}`,165,1050,310,65,{fixedScale:true,sub:'Fixed · routed path only'});
    g.path('M 430 95 L 845 95 L 845 1082.5 L 810 1082.5');
    g.node('shared','1 shared SwiGLU expert',500,1050,310,65,{detail:'shared-expert',sub:'Always active · no routed scale'});
    g.line(320,1115,320,1188);g.path('M 655 1115 L 655 1200 L 332 1200');g.sum(320,1200);
    g.line(320,1212,320,1240);g.text('MoE output -> residual addition',320,1260,{size:13});
    g.description='Sigmoid produces the original affinity scores. Correction bias changes expert and group selection only. Rank each group by the sum of its two largest corrected scores, keep four groups, then select eight experts. Renormalize the selected original scores, weight each expert output, scale the routed sum by 2.5, and add the independent shared-expert output.';
    g.note='Figure 2 establishes the shared/routed topology. The released config and MoEGate / DeepseekV3MoE code establish the group rule, selected-score normalization and fixed scale. The code multiplies selected weights by 2.5 before combining; factoring it outside the sum is equivalent. This is prenorm: no branch-output RMSNorm between this MoE output and residual addition. Training bias updates and auxiliary losses are not operations in this inference path.';
    return g;
  }
  function moe(p,changes=[]) {
    if(p.routingPolicy==='deepseek-v2')return deepseekV2Moe(p,changes);
    if(p.routingPolicy==='deepseek-v3')return deepseekV3Moe(p,changes);
    if(p.residualMoe)return grok2Moe(p,changes);
    if(p.sharedScoreNormalization)return jointlyWeightedMoe(p,changes);
    if(p.latentMoe)return latentMoe(p,changes);
    const m=p.moe || {},shared=!!m.shared,g=graph('Mixture of Experts',shared?940:745);g.width=860;
    g.node('input','Hidden state',275,20,310,55);
    g.path('M 430 75 L 430 95 L 170 95 L 170 125');
    g.path('M 430 95 L 615 95 L 615 125');
    g.node('router','Router',30,125,280,60,{sub:'Expert scores / gate weights',changed:changes.includes('moe')});
    g.node('token','Token input x',460,125,310,60,{sub:'Same input sent to each selected expert'});
    g.line(170,185,170,220);g.node('select',`Top-${m.active || 'k'} selection`,30,220,280,65,{sub:`${m.experts || 'E'} routed experts`,changed:changes.includes('moe')});
    routedExpertFanout(g,{active:m.active,total:m.experts,y:390,input:{x:615,y:185},selection:{x:170,y:285},output:{x:320,y:590},changed:changes.includes('moe')});
    g.node('combine',m.active===1?'Gate * expert output':'Weighted combination',165,590,310,65,{sub:`${m.active || 'k'} selected outputs · routing weights`});
    g.path('M 30 155 L 8 155 L 8 622 L 165 622',{dashed:true});
    if(shared) {
      g.path('M 430 95 L 845 95 L 845 737 L 770 737');
      g.node('shared',`${m.shared} shared expert${m.shared>1?'s':''}`,460,700,310,75,{detail:p.sharedFfnSize?'shared-expert':'expert',sub:'Every token · original input x',changed:changes.includes('moe')});
      g.line(320,655,320,833);g.path('M 615 775 L 615 845 L 332 845');g.sum(320,845);
      g.line(320,857,320,895);
    } else g.line(320,655,320,700);
    g.text(shared?'Combined MoE output':'MoE output',320,shared?922:727,{size:13});
    g.description=`For each token, the router selects ${m.active || 'a subset of'} experts from ${m.experts || 'the pool of'} routed experts and computes gate weights. Experts receive the hidden state x.${shared?' Shared experts process x independently of routing selection.':''} The selected experts illustrate one routing example.`;
    if(p.normPlacement==='sandwich')g.description+=' The input RMSNorm precedes this MoE branch; the output RMSNorm follows the weighted combination. Both are shown in Overview.';
    g.note=p.kind==='partial'?'Schematic of documented routing settings. See the source for model-specific transformations such as latent projections.':'';
    if(p.decoderVariant==='mistral4'){
      const router=g.nodes.find(n=>n.id==='router');router.label='Router + Softmax';router.activation=true;router.sub='128 expert scores';
      g.nodes.find(n=>n.id==='combine').sub='Renormalized top-4 weights';
      g.nodes.find(n=>n.id==='shared').sub='Always active · width 6,144';
      g.note='Full-width experts: 6,144 -> 6,144 -> 6,144 SwiGLU. The shared expert has the same intermediate width; its output is added without the routed gate weights.';
    }
    if(p.decoderVariant==='qwen3'){
      g.nodes.find(n=>n.id==='router').label='Router + Softmax';
      g.nodes.find(n=>n.id==='router').sub='128 scores · no shared expert';
      g.nodes.find(n=>n.id==='combine').sub='Selected weights renormalized to sum to 1';
      g.note='Only the eight selected experts receive a token. The auxiliary load-balancing objective is separate from the mixture.';
    }
    if(p.routingPolicy){
      g.nodes.find(n=>n.id==='router').sub='Softmax over all experts';
      g.nodes.find(n=>n.id==='router').activation=true;
      g.nodes.find(n=>n.id==='select').label=p.routingPolicy==='gshard-top2'?'Up to 2 experts':'Top-1 selection';
      g.nodes.find(n=>n.id==='combine').sub=p.routingPolicy==='switch-top1'?'Original softmax gate * output':'Normalized top-2 gate weights';
      g.description=p.routingPolicy==='switch-top1'
        ? 'One token chooses its highest-probability expert. Its output is multiplied by the original softmax gate, which is not renormalized to one.'
        : 'Top-2 candidates use normalized gate weights. Group capacity and stochastic second-expert selection can reduce the executed expert count; the drawing illustrates two accepted experts.';
      g.note='Capacity overflow can skip the expert branch. A token with no accepted expert has zero MoE output and continues through the residual path shown in the block overview.';
      if(p.routingPolicy==='gshard-top2')g.note+=' GShard overview omits exact residual/norm wiring because the original-run placement is unresolved.';
    }
    return g;
  }
  function latentMoe(p,changes) {
    const shared=!!p.moe.shared,g=graph('LatentMoE',shared?1070:875),changed=changes.includes('latentMoe')||changes.includes('moe');g.width=860;
    g.node('input','Normalized hidden state x',245,20,370,55,{sub:`Width ${p.latentMoe.hidden}`});
    g.path('M 430 75 L 430 95 L 170 95 L 170 125');
    g.path('M 430 95 L 615 95 L 615 125');
    g.node('router','Router',30,125,280,60,{sub:'Original full-width representation x'});
    g.node('latent-down','Down projection',460,125,310,60,{sub:`${p.latentMoe.hidden} -> ${p.latentMoe.width}`,changed});
    g.line(170,185,170,220);
    g.node('select',`Top-${p.moe.active} selection`,30,220,280,65,{sub:`${p.moe.experts} routed experts`});
    g.line(615,185,615,220);
    g.node('dispatch','Dispatch latent input',460,220,310,65,{sub:'Same latent sent to each selected expert',changed});
    routedExpertFanout(g,{active:p.moe.active,total:p.moe.experts,y:390,input:{x:615,y:285},selection:{x:170,y:285},output:{x:320,y:570},changed});
    g.node('combine','Weighted combine',165,570,310,65,{sub:`${p.moe.active} selected latent outputs`,changed});
    g.path('M 30 155 L 8 155 L 8 602 L 165 602',{dashed:true});
    g.line(320,635,320,680);
    g.node('latent-up','Up projection',165,680,310,55,{sub:`${p.latentMoe.width} -> ${p.latentMoe.hidden}`,changed});
    if(shared){
      g.path('M 430 95 L 845 95 L 845 827 L 770 827');
      g.node('shared',`${p.moe.shared} shared expert`,460,800,310,55,{detail:p.sharedFfnSize?'shared-expert':'expert',sub:`Always active · full width ${p.latentMoe.hidden}`,changed:changes.includes('moe')});
      g.line(320,735,320,928);g.path('M 615 855 L 615 940 L 332 940');g.sum(320,940);
      g.line(320,952,320,990);g.node('output','MoE output',165,990,310,50);
    } else {g.line(320,735,320,800);g.node('output','MoE output',165,800,310,50);}
    g.description='The router reads the original normalized representation. A shared down-projection compresses token states before dispatch. Selected '+(p.activation||'FFN')+' experts operate in that latent space; their weighted outputs are combined and then projected back to the residual width.';
    g.description+=shared?' The shared expert reads the original full-width state, bypasses both latent projections, and joins the routed output after up-projection.':'';
    g.note=p.inferredBody?'Routed and shared paths follow the MAI-Base-2 comparison table. The overview marks inherited normalization as an inference.':'Fig. 2 and §2.1. The branch output RMSNorm follows the up-projection, before residual addition; both are shown in Overview.';
    if(p.latentMoe.norm===false){
      g.note='Super Fig. 3 and the released Nemotron implementation. No norm inside the latent path or after the MoE output. Router uses full-width x; sigmoid scores, biased top-k selection, normalized selected scores * 5.';
      g.nodes.find(n=>n.id==='combine').sub='Normalized scores * 5';
    }
    return g;
  }
  function periodicAttention(p) {
    const g=graph('Local / global GQA',920),mark=p.inferredBody?' †':'';
    g.node('input','Attention input',100,20,220,44);
    [70,210,350].forEach((x,i)=>{
      g.path(`M 210 64 L 210 85 L ${x} 85 L ${x} 110`);
      g.node(['q','k','v'][i],['Q proj.','K proj.','V proj.'][i],x-59,110,118,60,{sub:i===0?`${p.heads} Q heads`:p.localKvHeads?`${p.localKvHeads} local / ${p.kvHeads} global`:`${p.kvHeads} KV heads`});
    });
    [70,210].forEach((x,i)=>{
      g.line(x,170,x,210);
      g.node('rope'+i,(i?'K':'Q')+' RoPE'+mark,x-59,210,118,65,{sub:'SWA only; GA skips'});
      g.line(x,275,x,325);
      g.node('qknorm'+i,(i?'K':'Q')+' norm'+mark,x-59,325,118,65,{sub:'RMSNorm',changed:false});
    });
    g.path('M 70 390 L 70 425 L 160 425 L 160 460');g.line(210,390,210,460);
    g.node('scores','QK^T / scale',90,460,180,54,{sub:'128 dimensions / head'+mark});
    g.line(180,514,180,550);
    g.node('mask','Causal attention mask',45,550,270,65,{sub:'Local: 512 tokens'+mark+' · global: full context'});
    g.line(180,615,180,650);g.node('softmax','Softmax',100,650,160,38,{activation:true});
    g.line(180,688,180,725);g.node('weighted','Attention weights * V',65,725,230,44);
    g.path('M 350 170 L 350 747 L 295 747');g.line(180,769,180,805);
    g.node('out','Output projection',55,805,310,48);
    g.description='Q and K projections have separate RoPE and RMSNorm stages. Only SWA layers apply RoPE with a 512-token window; global layers use no positional encoding. Five local layers precede each global layer.';
    g.note='RoPE -> Q/K norm is the illustrative order requested for this figure; the MAI-Base-1 report does not specify their relative order.'+(p.inferredBody?' † Norm, head dimension and local positional settings are inherited from MAI-Base-1; the MAI-Base-2 report does not confirm them.':'');
    return g;
  }
  function attention(p,changes=[]) {
    if(p.shortConv)return inklingAttention(p,changes);
    if(p.attentionSink)return sinkAttention(p,changes);
    if(p.attentionVariants)return periodicAttention(p);
    if((p.kind==='partial'&&p.routingPolicy!=='gshard-top2') || !['MHA','MQA','GQA','MLA'].includes(p.attention)) {
      const g=graph('Attention · documented scope',460);
      g.node('input','Hidden state',100,30,220,44);g.line(210,74,210,129);
      g.node('attn',p.attention || 'Attention details · ?',40,129,340,100,{unknown:true,sub:'Component overview; wiring omitted',changed:changes.includes('attention')||changes.includes('position')});
      g.line(210,229,210,290);g.node('output','Attention output',100,290,220,44);
      g.description=p.scope || 'See the original source for attention details.';return g;
    }
    if(p.attention==='MLA')return mla(p,changes);
    if(p.attentionMaskComparison)return gpt3Attention(changes);
    const capExtra=p.logitSoftcap?90:0,temperatureExtra=p.attentionTemperatureLen?100:0,extra=capExtra+temperatureExtra,g=graph(p.attention+' attention',690+extra);
    const rope=p.position==='rope',relative=!p.crossAttention&&/^relative/.test(p.position || '');
    if(p.crossAttention){
      g.node('input','Decoder state',8,20,124,62);
      g.node('memory','Encoder output',166,20,228,62);
    } else g.node('input','Attention input',100,20,220,44);
    const centers=[70,210,350];
    centers.forEach((x,i)=>{
      if(p.crossAttention)g.path(i===0?'M 70 82 L 70 111':`M 280 82 L 280 95 L ${x} 95 L ${x} 111`);
      else g.path(`M 210 64 L 210 87 L ${x} 87 L ${x} 111`);
      const sub=i===0?(p.heads?p.heads+' Q heads':'Q heads'):(p.attention==='MQA'?'1 shared head':p.attention==='GQA'?(p.kvHeads || 'Grouped')+' KV heads':(p.heads || 'H')+' heads');
      g.node(['q','k','v'][i],['Q proj.','K proj.','V proj.'][i],x-59,111,118,56,{sub,changed:changes.includes('attention')});
    });
    if(rope) {
      const h=p.ropeDims?56:38;
      [70,210].forEach((x,i)=>{g.line(x,167,x,198);g.node('rope'+i,'RoPE',x-56,198,112,h,{changed:changes.includes('position'),sub:p.ropeDims?`${p.ropeDims} / ${p.headDim} dims`:null});});
      g.path(`M 70 ${198+h} L 70 274 L 160 274 L 160 304`);g.line(210,198+h,210,304);
    } else {
      g.path('M 70 167 L 70 274 L 160 274 L 160 304');g.line(210,167,210,304);
      if(relative)g.text('Relative position -> attention score',145,218,{size:10});
      else if(!p.crossAttention)g.note=p.position==='none'?'No positional embeddings in this model.':'Position encoding is added to the input embeddings, before the stack.';
    }
    g.node('scores',p.unscaledAttention?'QKᵀ':'QK^T / scale',90,304,180,44,{sub:p.unscaledAttention?'No explicit scaling':'scale = sqrt(head_dim)'});
    const fullSource=p.bidirectional||p.crossAttention;
    const maskHeight=p.window||p.alternatingWindow||fullSource?56:40;
    if(p.logitSoftcap){
      g.line(180,348,180,372);
      g.node('softcap','Logit softcap',65,372,230,56,{activation:true,sub:`${p.logitSoftcap} * tanh(logits / ${p.logitSoftcap})`,changed:changes.includes('attentionSoftcap')});
      g.line(180,428,180,372+capExtra);
    } else g.line(180,348,180,372);
    if(p.attentionTemperatureLen){
      g.node('temperature','* tau(query position)',35,372+capExtra,290,70,{fixedScale:true,sub:'i <= 1024: 1; else log(i) / log(1024)'});
      g.line(180,442+capExtra,180,372+extra);
    }
    g.node('mask',fullSource?'Padding mask':p.alternatingWindow?'Global / local causal mask':p.window?'Causal SWA mask':relative?'Position + causal mask':'Causal mask',65,372+extra,230,maskHeight,{sub:fullSource?'All source positions':p.alternatingWindow?`Odd: GA · even: local ${p.alternatingWindow}`:p.window?`${p.window.toLocaleString('en-US')} tokens`:null,changed:(relative && changes.includes('position'))||changes.includes('attentionPattern')});
    g.line(180,372+extra+maskHeight,180,436+extra);g.node('softmax','Softmax',100,436+extra,160,38,{activation:true});
    g.line(180,474+extra,180,505+extra);g.node('weighted','Attention weights * V',65,505+extra,230,44);
    g.path(`M 350 167 L 350 ${527+extra} L 295 ${527+extra}`);g.line(180,549+extra,180,582+extra);
    g.node('out','Merge heads -> output projection',35,582+extra,350,52);
    g.description=p.attention==='MQA'?'Multi-Query Attention shares one key/value head across all query heads.':p.attention==='GQA'?'Grouped-Query Attention shares a key/value head within each group of query heads.':'Multi-Head Attention computes queries, keys and values separately for each head.';
    const groups=p.attention==='MQA'?1:p.kvHeads;
    if(['GQA','MQA'].includes(p.attention)&&!p.projectionDimensionsUnconfirmed&&p.heads&&groups&&p.headDim&&p.heads%groups===0){
      const count=p.heads/groups,cache=2*groups*p.headDim;
      g.nodes.find(n=>n.id==='weighted').sub=count+' Q heads per KV head';
      g.description+=' Each query forms its own softmax row. The '+groups+' K/V '+(groups===1?'pair stores ':'pairs store ')+cache.toLocaleString('en-US')+' scalars per token in one layer.';
    }
    if(p.ropeDims)g.description+=` Only ${p.ropeDims} of ${p.headDim} dimensions in each Q/K head are rotated; the remaining dimensions pass through unchanged.`;
    if(p.crossAttention){g.title='Decoder cross-attention';g.description='Queries come from the decoder residual state. Keys and values come from the final encoder output. Each target position can attend to all non-padding source positions.';}
    else if(p.bidirectional){g.title='Encoder self-attention';g.description='Q, K and V come from the encoder state. Each source position can attend bidirectionally to all non-padding source positions.';}
    if(p.logitSoftcap)g.description+=' Attention logits are softcapped after scaling and before the causal mask and softmax.';
    if(p.attentionTemperatureLen)g.description+=' After softcapping, multiply each score row by tau(i): 1 through query index 1,024, then log(i)/log(1,024). The final logits can therefore exceed the original softcap at long positions. This order follows the released inference code.';
    if(p.residualMoe)g.note='Global causal attention in all 64 layers. Q/K RoPE uses theta 208,533,496 and the original frequency branch; the position cache extends from 8,192 to 131,072 positions. No QK norm is applied in the referenced implementation.';
    if(relative)g.note=p.position==='relative-xl'?'Includes Transformer-XL-style relative-position terms. The position stage simplifies the full attention-score decomposition.':'Relative-position terms contribute to attention scores. See the model source for the exact formulation.';
    if(p.routingPolicy==='gshard-top2'){
      g.note='16 heads × 128 channels. The MHA diagram shows the scaled dot product. The original run’s position encoding and normalization order are unresolved.';
      g.playbackScope='topology';
    }
    if(p.attentionPattern)g.note+=(g.note?' ':'')+p.attentionPattern+'.'+(/local|window/i.test(p.attentionPattern)?' Local layers restrict the attended range in addition to applying a causal mask.':'');
    return g;
  }
  function mla(p,changes) {
    const g=graph('MLA · Training',1000);g.width=850;
    g.node('input','Normalized hidden state',300,20,240,50);
    for(const x of [140,420,700])g.path(`M 420 70 L 420 95 L ${x} 95 L ${x} 130`);
    g.node('qcompress','Q down projection',20,130,240,65,{sub:'Compression · c_Q',changed:changes.includes('attention')});
    g.node('kvcompress','KV down projection',300,130,240,65,{sub:'Compression · c_KV',detail:'mla-cache',changed:changes.includes('attention')});
    for(const [id,x] of [['qnorm',140],['kvnorm',420]]){
      g.line(x,195,x,205);g.node(id,'RMSNorm',x-120,205,240,45,{detail:'norm'});g.line(x,250,x,260);
    }
    g.node('kpos','Positional K projection',580,130,240,65,{sub:'Shared across heads',changed:changes.includes('position')});
    g.node('qup','Q up-projection',20,260,240,65,{sub:'Content Q + positional Q',changed:changes.includes('attention')});
    g.node('kvup','KV up-projection',300,260,240,65,{sub:'Content K + V',changed:changes.includes('attention')});
    g.line(700,195,700,260);g.node('krope','RoPE on positional K',580,260,240,65,{sub:'k_R · cached per token',detail:'mla-cache',changed:changes.includes('position')});
    g.line(140,325,140,400);g.node('qrope','RoPE on positional Q',20,400,240,55,{changed:changes.includes('position')});
    g.node('qconcat','Concatenate Q',20,530,240,60,{sub:'[content Q ; RoPE Q]',changed:changes.includes('attention')});
    g.node('kconcat','Concatenate K',300,530,240,60,{sub:'[content K ; RoPE K]',changed:changes.includes('attention')});
    g.line(140,455,140,530);
    g.path('M 20 292 L 8 292 L 8 560 L 20 560');
    g.line(420,325,420,530);
    g.path('M 700 325 L 700 500 L 500 500 L 500 530');
    g.text('Content K',470,425,{size:10,width:150});
    g.path('M 140 590 L 140 615 L 210 615 L 210 640');
    g.path('M 420 590 L 420 615 L 350 615 L 350 640');
    g.node('scores','QK^T / scale',140,640,280,50,{sub:'Content + position scores'});
    g.line(280,690,280,730);g.node('softmax','Causal mask -> softmax',140,730,280,45,{activation:true});
    g.line(280,775,280,815);g.node('values','Weights * V',140,815,280,50);
    g.path('M 540 292 L 560 292 L 560 488 Q 574 500 560 512 L 560 840 L 420 840');
    g.line(280,865,280,910);g.node('out','Output projection',140,910,280,50);
    g.description='Expanded forward computation for training: form per-head content K and V, concatenate content and positional Q/K, then compute causal attention. Q and KV compression each include their own latent RMSNorm.';
    g.note='Training shows explicit K/V tensors. Inference switches to the equivalent compressed-cache path: move W^UK to the query side and W^UV to the output side. Prefill can also use the expanded form.';
    return g;
  }
  function mlaInference(p) {
    const H=p.heads,D=p.hiddenSize,Q=p.qRank,C=p.kvRank,R=p.qkRopeDim,K=p.qkNopeDim,V=p.valueDim;
    const g=graph('MLA · Inference with an absorbed KV path',1415);g.width=1170;
    g.node('input','Current attention input h[t]',395,20,340,65,{sub:`[B, 1, ${D}] · one new token`});
    for(const x of [285,705,985])g.path(`M 565 85 L 565 106 L ${x} 106 L ${x} 135`);
    g.node('query-down','Q down projection · W^DQ',160,135,250,70,{projection:{widths:[D,Q]},sub:`[B, 1, ${D}] -> [B, 1, ${Q}]`});
    g.node('latent-down','KV down projection · W^DKV',580,135,250,70,{projection:{widths:[D,C]},sub:`[B, 1, ${D}] -> [B, 1, ${C}]`});
    g.node('position-down','Positional K · W^KR',860,135,250,70,{projection:{widths:[D,R]},sub:`[B, 1, ${D}] -> [B, 1, ${R}]`});
    for(const [x,id] of [[285,'query-norm'],[705,'latent-norm']]){
      g.line(x,205,x,230);g.node(id,'RMSNorm',x-125,230,250,65,{sub:id==='query-norm'?'c_Q · current token only':'c_KV · normalize before caching'});
    }
    g.line(985,205,985,230);g.node('position-rope','RoPE at position t',860,230,250,65,{sub:`k_R[t] · ${R} channels`,changed:true});
    for(const x of [145,425])g.path(`M 285 295 L 285 345 L ${x} 345 L ${x} 365`);
    g.node('query-absorbed','W^UK absorbed into Q',20,365,250,100,{changed:true,projection:{widths:[Q,H*C]},formula:'W_Q,abs[h] = (W^UK[h])^T * W^UQ,C[h]',sub:`${Q} -> ${H} * ${C}; applied to c_Q`});
    g.node('query-position','Positional Q -> RoPE',300,365,250,100,{changed:true,projection:{widths:[Q,H*R]},formula:'q_R[h] = RoPE(W^QR[h] * c_Q)',sub:`${Q} -> ${H} * ${R}`});
    g.line(705,295,705,365);g.line(985,295,985,365);
    g.node('latent-cache','KV latent cache',580,365,250,100,{changed:true,cacheKind:'kv-latent',tensorShape:`[B, T, ${C}]`,sub:`Append c_KV[t] · [B, T, ${C}] · shared by all heads`});
    g.node('rope-cache','RoPE key cache',860,365,250,100,{changed:true,cacheKind:'rope-key',tensorShape:`[B, T, ${R}]`,sub:`Append k_R[t] · [B, T, ${R}] · shared by all heads`});
    for(const [x,id,dim] of [[145,'query-reshape',C],[425,'position-reshape',R]]){
      g.line(x,465,x,490);g.node(id,'Reshape into heads',x-125,490,250,70,{tensorOperation:true,tensorShape:`[B, ${H}, 1, ${dim}]`,sub:`[B, 1, ${H*dim}] -> [B, ${H}, 1, ${dim}]`});
    }
    g.path('M 145 560 L 145 615');
    g.path('M 705 465 L 705 585 L 430 585 L 430 615');
    g.path('M 425 560 L 425 600 L 700 600 L 700 615');
    g.line(985,465,985,615);
    g.node('content-scores','Content scores in latent space',60,615,440,75,{formula:'q_abs[h,t]^T * c_KV[j]',sub:`Contract ${C} channels -> [B, ${H}, 1, T]`});
    g.node('position-scores','Positional scores',610,615,440,75,{formula:'q_R[h,t]^T * k_R[j]',sub:`Contract ${R} channels -> [B, ${H}, 1, T]`});
    g.path('M 280 690 L 280 720 L 480 720 L 480 750');
    g.path('M 830 690 L 830 720 L 630 720 L 630 750');
    g.node('scores','Add scores; apply original scale',380,750,350,75,{fixedScale:true,formula:`(content + position) / sqrt(${K} + ${R})`,sub:'Original head width, not the KV latent width'});
    g.line(555,825,555,850);g.node('softmax','Softmax over cached tokens',380,850,350,65,{activation:true,sub:'j <= t · the cache contains no future keys'});
    g.line(555,915,555,950);g.node('latent-sum','Weighted sum of cached latents',380,950,350,80,{formula:'z[h] = sum_j p[h,j] * c_KV[j]',tensorShape:`[B, ${H}, 1, ${C}]`,sub:`[B, ${H}, 1, ${C}] · no historical V expansion`});
    g.path('M 705 465 L 705 480 L 1135 480 L 1135 990 L 730 990');
    g.line(555,1030,555,1060);g.node('latent-merge','Merge head latents',330,1060,450,75,{tensorOperation:true,tensorShape:`[B, 1, ${H*C}]`,sub:`[B, ${H}, 1, ${C}] -> [B, 1, ${H*C}]`});
    g.line(555,1135,555,1170);g.node('output-absorbed','W^UV absorbed into O',280,1170,550,110,{changed:true,projection:{widths:[H*C,D]},formula:'W_O,abs = [ W^O[h] * W^UV[h] ] over heads',sub:`${H*C} -> ${D}; equivalent factored path: ${C} -> ${V} per head, merge ${H*V}, then W^O`});
    g.line(555,1280,555,1320);g.node('output','Attention branch output',380,1320,350,65,{tensorShape:`[B, 1, ${D}]`,sub:`[B, 1, ${D}] · return to the residual stream`});
    g.description=`One decoding step. T includes the current token. Each layer stores B * T * (${C} + ${R}) = B * T * ${C+R} elements, with no head axis in either cache. Only the current query is transformed; full historical K and V are never materialized.`;
    g.note='Absorbed matrices show algebraic compositions, not a requirement to allocate larger fused weights. The official absorb implementation applies W^UK to the current content query, then W^UV after latent aggregation and W^O after head merge. Latent RMSNorm and the positional RoPE branch remain outside those compositions. Long-context scaling, when used, additionally modifies the displayed base attention scale.';
    return g;
  }
  function mlaCache(p) {
    const g=graph('MLA · what decoding stores',810);g.width=780;
    g.node('input','Current hidden state h[t]',260,20,260,55);
    for(const x of [220,560])g.path(`M 390 75 L 390 100 L ${x} 100 L ${x} 135`);
    g.node('latent','Compressed KV latent',80,135,280,70,{sub:'c_KV[t] · after latent RMSNorm'});
    g.node('position','Positional key',420,135,280,70,{sub:'k_R[t] · after RoPE'});
    g.path('M 220 205 L 220 245 L 315 245 L 315 285');
    g.path('M 560 205 L 560 245 L 465 245 L 465 285');
    g.node('append','Append this token',165,285,450,65,{sub:'[ c_KV[t] ; k_R[t] ]'});
    g.line(390,350,390,395);
    g.node('history','Compressed history',165,395,450,90,{sub:'One pair per token and layer · grows with T'});
    g.line(390,485,390,535);
    g.node('attend','Attention over cached tokens',165,535,450,75,{sub:'Current Q reads this history; Q is not stored'});
    g.node('size','MLA cache: T * (d_c + d_R)',100,665,580,85,{sub:'MHA: 2T * H * d_h · GQA: 2T * H_KV * d_h'});
    g.description='MLA reduces stored width through compression. MHA/GQA instead store explicit keys and values; GQA shares them across query heads. These are element counts per layer and sequence, assuming equal K/V head widths for the MHA/GQA comparison. Multiply by batch size and bytes per element for memory.';
    g.note='This is the compressed-cache decoding form. Reference implementations may cache expanded K/V. In the efficient form, K up-projection is absorbed into Q and V up-projection is applied after the weighted latent sum. Unlike a ShortConv buffer, the history still grows with context length.';
    return g;
  }
  function norm(p,changes=[]) {
    if(p.outputGainInit){
      const g=graph('DSSN · one residual write',604);
      g.node('input','Branch output z',55,22,310,56,{sub:'After attention or SwiGLU and projection'});
      g.line(210,78,210,126);
      g.node('operation','RMSNorm',45,126,330,76,{normGain:'none',sub:'u = z / √(mean(z²) + ε)'});
      g.line(210,202,210,250);
      g.node('gain','u ⊙ γ',45,250,330,74,{learnedScale:true,sub:'Learned output gain · one per channel'});
      g.line(210,324,210,370);
      g.node('out','Residual update',45,370,330,60,{sub:'Add this vector to the unchanged skip'});
      g.frame(28,463,364,124);
      g.text('Initial value of γ',210,489,{size:13,width:340});
      for(const [i,kind] of ['attention','mlp'].entries()){
        const c=p.outputGainInit[kind];
        g.text(`${i?'FFN':'Attention'}   ${c} / √${p.layers}  ≈  ${(c/Math.sqrt(p.layers)).toFixed(4)}`,210,523+32*i,{size:14,width:340});
      }
      g.description='The input norm precedes each module. Here the output norm removes its raw scale before the learned gain controls the write to the stream.';
      g.note='At initialization, uncorrelated, centered updates would contribute a total variance of 0.283² + 0.432² ≈ 0.267 per coordinate over 94 layers. Correlations and learned gains can change that estimate.';
      return g;
    }
    const g=graph('Normalization',470),rms=p.norm==='RMSNorm';
    g.node('input','Input x',100,30,220,46);g.line(210,76,210,118);
    g.node('operation',p.norm || 'Normalization · ?',40,118,340,95,{unknown:!p.norm,changed:changes.includes('norm'),tone:'green',sub:p.norm?(rms?'Divide by the root mean square':'Center and divide by the standard deviation'):'Exact normalization not mapped'});
    g.line(210,213,210,269);g.node('scale',p.norm?'Learned scale'+(rms || p.normBias===false?'':' + bias'):'Learned parameters · ?',60,269,300,48,{unknown:!p.norm,changed:changes.includes('norm')||changes.includes('normBias'),tone:'green'});
    g.line(210,317,210,365);g.node('out','Normalized output',100,365,220,46);
    g.description=p.norm?(rms?'RMSNorm scales features by their root mean square without subtracting the mean.':'LayerNorm normalizes using the mean and variance across the feature dimension.'):'Normalization details have not been established for this figure.';
    g.note='The normalization and learned gain are expanded into separate operations. '+(p.rmsNormEps?`Released RMSNorm epsilon: ${p.rmsNormEps}.`:'Epsilon values and gain initialization are model-specific.');return g;
  }
  function clampedExpert(p,changes){
    const g=graph('GPT-OSS · clamped SwiGLU',740);
    g.node('input','Expert input',100,20,220,50,{sub:'Width 2,880'});
    for(const [x,id,label] of [[110,'up','Up projection + bias'],[310,'gate','Gate projection + bias']]){
      g.path(`M 210 70 L 210 90 L ${x} 90 L ${x} 120`);g.node(id,label,x-90,120,180,60,{projection:{widths:[2880,2880]},sub:'2,880 -> 2,880'});
    }
    g.line(110,180,110,225);g.node('up-clamp','Clamp [-7, 7]',20,225,180,55,{activation:true,changed:true});
    g.line(310,180,310,225);g.node('gate-clamp','Upper clamp 7',220,225,180,55,{activation:true,changed:true});
    g.line(110,280,110,330);g.node('offset','Add 1',20,330,180,50,{changed:true});
    g.line(310,280,310,330);g.node('activation','g ⊙ σ(1.702 · g)',220,330,180,65,{activation:true,changed:true});
    g.path('M 110 380 L 110 440 L 198 440');g.path('M 310 395 L 310 440 L 222 440');g.sum(210,440,'*');
    g.line(210,452,210,500);g.node('down','Down projection + bias',70,500,280,60,{projection:{widths:[2880,2880]},sub:'2,880 -> 2,880'});
    g.line(210,560,210,610);g.node('output','Expert output',100,610,220,50);
    g.description='The gate is upper-clamped; the up branch is clamped on both sides and offset by one. The gate uses sigmoid scale 1.702. Each expert has biased input and output projections.';
    return g;
  }
  function sinkAttention(p,changes){
    const g=attention({...p,attentionSink:false,window:null},changes);
    const mask=g.nodes.find(n=>n.id==='mask');mask.label='Local / global causal mask';mask.sub='128-token SWA / full context';mask.h=55;
    // Insert a sink before softmax; the sink never supplies a value vector.
    for(const n of g.nodes)if(n.y>=436)n.y+=110;
    g.edges=g.edges.filter(e=>e.d!=='M 180 412 L 180 436');
    g.edges=g.edges.map(e=>({...e,d:e.d.replace(/([MLCQ])([^MLCQ]+)/g,(_,command,coordinates)=>{
      const a=coordinates.match(/-?\d*\.?\d+/g).map(Number);for(let i=1;i<a.length;i+=2)if(a[i]>=436)a[i]+=110;return command+' '+a.join(' ');
    })}));
    g.line(180,427,180,455);g.node('sink','Append learned sink logit',45,455,270,60,{changed:changes.includes('attentionSink'),sub:'One scalar per head · no value'});
    g.line(180,515,180,546);g.nodes.find(n=>n.id==='weighted').sub='Discard sink probability before V';
    g.height+=110;g.note='SWA and global layers alternate. Softmax includes the learned sink; only real-token probabilities multiply V. RoPE uses the released YaRN configuration.';
    return g;
  }
  function shortConvOverview(p,original,layer,changes){
    const g=graph('Inkling · residual stream',1225),rail=118;
    g.node('embedding','Token embedding',8,20,220,50);g.line(rail,70,rail,100);
    g.node('embed-norm','RMSNorm',8,100,220,50,{detail:'norm',sub:'Normalize embeddings'});g.line(rail,150,rail,195,{flow:'input'});
    g.stream(rail,195,910);g.frame(28,225,384,640);g.text(layerDescription(original,layer),277,247,{size:10,width:245});
    for(const [index,read,start,write,label,detail] of [[0,285,310,540,'Local / global GQA','attention'],[1,585,610,840,p.moe?'Mixture of Experts':'Dense SwiGLU','mlp']]){
      g.path(`M 118 ${read} C 180 ${read} 277 ${read-10} 277 ${start}`,{flow:'read'});
      g.node('norm'+(index+1),'RMSNorm',158,start,238,40,{detail:'norm'});g.line(277,start+40,277,start+70);
      g.node(index?'ffn':'attention',label,158,start+70,238,60,{detail:index&&p.moe?'moe':detail,sub:index?(p.moe?'6 / 256 routed + 2 shared':'First two layers'):'5 SWA : 1 GA · relative bias'});
      g.line(277,start+130,277,start+155);g.node('sconv'+index,index?'MLP ShortConv':'Attention ShortConv',158,start+155,238,50,{detail:'shortconv',sub:'x + Conv(x) · kernel 4',changed:changes.includes('shortConv')});
      g.path(`M 277 ${start+205} C 277 ${write} 180 ${write} 130 ${write}`,{flow:'write'});g.sum(rail,write,'+',true);
    }
    g.line(rail,910,rail,950,{flow:'output'});g.node('finalnorm','Final RMSNorm',8,950,220,50,{detail:'norm'});
    g.line(rail,1000,rail,1030);g.node('head-scale','* 1/24',8,1030,220,55,{fixedScale:true,detail:'lm-head',sub:'Fixed readout multiplier'});
    g.line(rail,1085,rail,1120);g.node('head','lmhead',8,1120,220,65,{detail:'lm-head',sub:'Untied · no bias or softcap'});
    g.description='Both sublayers read the current residual stream through RMSNorm. Attention and FFN outputs each pass through a kernel-4 residual ShortConv before the main residual addition.';
    g.note='Four separate ShortConv modules in each of 66 layers: K, V, attention output and FFN output. The first two FFNs are dense; the other 64 are MoEs. Click ShortConv to inspect its internal residual, which is separate from the main stream addition.';
    return g;
  }
  function inklingHead(p){
    const g=graph('Inkling 1 · lmhead',600);g.width=560;
    g.node('input','Final residual state',100,20,360,55,{sub:'[B, T, 6,144]'});
    g.line(280,75,280,110);g.node('norm','Final RMSNorm',100,110,360,75,{normGain:'learned',sub:'Learned channel gain'});
    g.line(280,185,280,220);g.node('head-scale','* 1/24',100,220,360,60,{fixedScale:true,sub:'Fixed · logits_mup_width_multiplier = 24'});
    g.line(280,280,280,320);g.node('head','lmhead',100,320,360,75,{projection:{widths:[p.hiddenSize,p.vocabSize]},sub:'Untied · bias-free'});
    g.line(280,395,280,435);g.node('trim','Keep vocabulary logits',100,435,360,65,{sub:'201,024 padded -> 200,058 real tokens'});
    g.description='logits = lmhead(rmsnorm(x) / 24). The released forward scales the normalized hidden state before the linear projection; multiplying the logits by 1/24 is algebraically equivalent.';
    g.note='No final logit softcap. The readout multiplier is fixed, while the final rmsnorm channel gain is learned. The config name alone does not establish the complete muP training parameterization.';
    return g;
  }
  // The query-side input predicts signed coefficients. The bank is learned once per layer.
  function inklingBias(p) {
    const legacy=p.position==='relative-input',global=legacy?p.inkGlobal:!p.window;
    const L=legacy&&!global?512:1024,H=legacy?64:p.heads,D=p.hiddenSize;
    const count=D*H*16+(legacy?0:H*16)+16*L;
    const g=graph('Input-dependent position bias · '+(global?'global':'sliding window'));
    g.width=736;
    g.biasSpec={L,H,D,global,legacy,count};
    const left=182,right=554;
    const box=(id,x,y,label,sub,opts={})=>g.node('bias-'+id,label,x-163,y,326,62,{sub,...opts});
    const down=(x,y)=>g.line(x,y+62,x,y+94);
    const join=y=>g.line(right-163,y+31,left+163,y+31);
    let y=22;
    box('input',left,y,'Normalized query-side input',`[B, T, ${D}] · before Q projection`,{normalization:true});
    down(left,y);y+=94;
    box('proj',left,y,'Predict 16 weights per head',`Wᵣ · ${D} → ${H} × 16 · no bias`,{changed:true});
    if(!legacy){
      down(left,y);y+=94;
      box('clip',left,y,'Learned gain, then L2 clip','16 channels per head · cap 8',{normalization:true});
    }
    if(global&&!legacy){
      down(left,y);y+=94;
      box('tau',left,y,'Scale the mixing weights','τ(i) · beyond position 8,192',{fixedScale:true});
    }
    down(left,y);y+=94;join(y);
    box('bank',right,y,'Learned distance profiles',`P [16, ${L}] · shared across heads`,{changed:true});
    box('mix',left,y,'Mix the 16 profiles',`[B, ${H}, T, ${L}] · signed sum`,{changed:true});
    down(left,y);y+=94;join(y);
    box('distance',right,y,'Query i and key j','Distance δ = i − j');
    box('gather',left,y,'Read the bias at distance δ',global?`δ ≥ ${L} → zero bias · key stays visible`:`Distances 0 to ${L-1} in the window`);
    if(legacy&&global){
      down(left,y);y+=94;
      box('tau',left,y,'Scale the position bias','τ(i) · beyond position 128,000',{fixedScale:true});
    }
    down(left,y);y+=94;join(y);
    box('content',right,y,'Content scores',(global?'τ(i) · ':'')+'QKᵀ / '+(legacy?'128':'√128'));
    box('add',left,y,'Add the position bias','One logit per head and key',{changed:true});
    down(left,y);y+=94;
    box('probs',left,y,'Mask and apply softmax',legacy?'Causal attention over visible keys':'Include the sink logit · no sink V',{activation:true});
    // Align the key and content examples with their first use in playback.
    g.forwardDependencies=[['bias-proj','bias-bank'],['bias-mix','bias-distance'],['bias-gather','bias-content']];
    g.description='Each token predicts how to mix 16 learned distance profiles for each head. Two queries can assign different biases to the same distance.';
    g.note=`${count.toLocaleString('en-US')} learned parameters per layer · projection + ${legacy?'':'gain + '}shared profile bank.`;
    g.height=y+86;
    return g;
  }


  function inklingAttention(p,changes){
    const g=graph('Inkling · local / global attention',1030);g.width=740;
    g.node('input','Normalized attention input',230,20,240,50);
    for(const [i,x] of [120,350,580].entries()){
      g.path(`M 350 70 L 350 90 L ${x} 90 L ${x} 120`);
      g.node(['q','k','v'][i],['Q projection','K projection','V projection'][i],x-100,120,200,60,{sub:i?'16 local / 8 global KV heads':'64 query heads'});
    }
    for(const [i,x] of [[1,350],[2,580]]){g.line(x,180,x,215);g.node('kvconv'+i,(i===1?'K':'V')+' ShortConv',x-100,215,200,65,{detail:'shortconv',sub:'x + Conv(x) · k=4',changed:changes.includes('shortConv')});}
    g.line(120,180,120,315);g.line(350,280,350,315);
    for(const [i,x] of [[0,120],[1,350]])g.node('qknorm'+i,(i?'K':'Q')+' norm',x-100,315,200,55,{sub:'RMSNorm · per head'});
    g.path('M 120 370 L 120 400 L 205 400 L 205 425');g.path('M 350 370 L 350 400 L 305 400 L 305 425');
    g.node('scores','QKᵀ / 128',130,425,250,55);
    g.line(255,480,255,515);g.node('relative','Add input-dependent bias',55,515,400,70,{sub:'16 basis mixtures · bounded relative distances',changed:changes.includes('position')});
    g.path('M 470 45 L 720 45 L 720 550 L 455 550',{dashed:true});
    g.line(255,585,255,620);g.node('mask','Causal mask',55,620,400,55,{sub:'SWA: 512 · global: full context'});
    g.line(255,675,255,715);g.node('softmax','Softmax',135,715,240,45,{activation:true});
    g.line(255,760,255,800);g.node('weighted','Attention weights * V',55,800,400,50);g.path('M 580 280 L 580 538 Q 594 550 580 562 L 580 825 L 455 825');
    g.line(255,850,255,890);g.node('out','Output projection',55,890,400,55);
    g.description='K and V receive residual depthwise ShortConv before attention. Q and K then receive headwise RMSNorm. Input-dependent relative position bias replaces RoPE. Global attention additionally applies the released length-dependent logit scale.';
    g.note='Q has no ShortConv. K/V convolution uses FP32 with no activation, before K normalization and attention. Local/global layers use 16/8 KV heads. Attention-output and FFN-output convolutions appear in Overview.';
    return g;
  }
  function shortConv(p,changes) {
    const g=graph('Inkling 1 · inside ShortConv',760);g.width=800;
    g.text('One channel c · four token positions',390,30,{size:13,width:720});
    for(const [index,x] of [100,290,480,670].entries()){
      const lag=3-index;
      g.node('tap'+lag,lag?`x[t−${lag}, c]`:'x[t, c]',x-80,70,160,50);
      g.line(x,120,x,165);
      g.node('weight'+lag,`* w[${lag}, c]`,x-80,165,160,55,{changed:changes.includes('shortConv')});
      g.path(`M ${x} 220 L ${x} 260 L 390 260 L 390 305`);
    }
    g.node('conv','Sum four weighted taps',230,305,320,60,{sub:'No channel mixing · no activation'});
    g.line(390,365,390,423);g.sum(390,435);
    g.path('M 750 95 L 780 95 L 780 435 L 402 435',{residual:true});
    g.text('Module residual: x[t, c]',620,405,{size:10,width:310});
    g.line(390,447,390,490);
    g.node('output','Output y[t, c]',210,490,360,60,{sub:'x[t, c] + convolution result'});
    g.node('buffer','Fixed-size local history',70,620,660,90,{sub:'Only the preceding 3 inputs are needed; sequence-start history is zero-padded.'});
    g.description='Each channel has four learned weights shared across token positions. Unlike QK-based attention weights, these offset-specific taps can be negative and are not softmax-normalized. The current input and previous three inputs are weighted and summed, then the current input is added through a separate module residual. Inkling 1 computes this in FP32, without an activation, and casts back to the input dtype.';
    g.note='This detail is specific to Inkling 1. The module residual is not the Transformer block skip connection. Convolution work is O(T * d * 4); the rolling buffer is O(d * 4), independent of context length. The surrounding softmax attention still has its own KV cache.';
    return g;
  }
  function jointlyWeightedMoe(p,changes){
    const g=graph('Inkling · routed + shared MoE',1350);g.width=860;
    g.node('input','Normalized token x',275,20,310,55,{sub:'Full width 6,144'});
    g.path('M 430 75 L 430 95 L 200 95 L 200 125');
    g.node('router','Router projection',30,125,340,55,{gate:true,sub:'256 routed + 2 shared logits · FP32'});
    g.line(200,180,200,210);g.node('router-activation','Sigmoid',30,210,340,55,{activation:true,sub:'Original scores s_i = sigmoid(z_i)'});
    g.line(200,265,200,300);g.node('select','Top-6 routed experts',30,300,340,65,{sub:'Rank routed s_i + bias; shared 2 always included'});
    g.line(200,365,200,400);g.node('weights','Joint score normalization',30,400,340,75,{normalization:true,sub:'a_i = s_i / sum_S(s) · S = routed 6 + shared 2'});
    g.path('M 30 237.5 L 8 237.5 L 8 437.5 L 30 437.5',{routingRole:'original-score'});
    g.line(200,475,200,505);g.node('route-scale','* 8',30,505,340,50,{fixedScale:true,sub:'Fixed route_scale · both groups'});
    g.line(200,555,200,585);g.node('scaled-weights','* g · learned scalar',30,585,340,65,{learnedScale:true,sub:'w_i = 8 * g * a_i · same g for all 8 weights'});
    g.routingWeightsNode='scaled-weights';
    g.path('M 430 95 L 615 95 L 615 235');g.node('token','Token input x',460,235,310,65,{sub:'SwiGLU · each expert hidden width 3,072'});
    routedExpertFanout(g,{active:6,total:256,y:800,input:{x:615,y:300},selection:{x:370,y:332.5,viaX:405},output:{x:320,y:1170}});
    g.path('M 430 95 L 845 95 L 845 1032.5 L 770 1032.5');
    g.node('shared','2 shared experts',460,1000,310,65,{detail:'shared-expert',sub:'Always active · separate weights w_s1, w_s2'});
    g.path('M 615 1065 L 615 1202.5 L 475 1202.5');
    g.node('combine','Joint weighted combination',165,1170,310,65,{sub:'6 routed + 2 shared outputs'});
    g.line(320,1235,320,1270);g.node('output','MoE output',165,1270,310,55);
    g.description='Select routed experts with bias-corrected sigmoid scores, then gather their original scores together with both shared scores. Normalize these eight scores jointly, multiply by fixed route_scale = 8 and a learned scalar g, and use the resulting weights on both routed and shared outputs. Both groups read the same full-width token representation.';
    g.note='The selection bias never enters the combination weights. Shared experts always run but have token-dependent weights. g is one learned scalar per MoE router, shared across its expert weights; it is not an input-dependent gate by itself. The code uses log-sigmoid and log-sum-exp for stable joint normalization.';
    return g;
  }
  // V4 Figures 2–4 (PDF pp. 6, 9, 11), checked against the released Block,
  // Attention, Compressor, Indexer and Gate implementations (pinned in data).
  // A single routed path visits each rail. Playback uses the same vertices as
  // the drawing. Four coincident paths would hide the middle arrowheads.
  function readStreams(g,xs,y,tail,options={}){
    g.path('M '+xs.map(x=>x+' '+y).join(' L ')+' '+tail,{flow:'read',taps:xs.length,...options});
  }
  function writeStreams(g,xs,y,x,bottom){
    g.path(`M ${x} ${bottom} L ${x} ${y} L `+[...xs].reverse().map(x=>x+' '+y).join(' L '),{flow:'write',taps:xs.length});
  }
  function streamBundle(g,xs,start,end){
    for(const x of xs){
      g.stream(x,start,end,{width:17,label:false});
      g.line(x,end-14,x,end,{flow:'residual'});
    }
  }
  // One token, streams stacked by row. A reads, B carries, C writes.
  // Keep plain text in the SVG until the local MathJax renderer is ready.
  const streamEq=formula=>({formula,formulaSize:13});
  const mhcRead=streamEq('z = A_l X_l'),mhcCarry=streamEq('Y = B_l X_l');
  const mhcWrite=streamEq('U = C_l h'),mhcAdd=streamEq('X_next = Y + U');
  const shiftedRead=streamEq('z = A_(l-1) X_l'),mhcUpdate=streamEq('X_next = B_l X_l + C_l h');
  // Reflection describes a learned combination and an FP32 rotation. Scalar
  // weights illustrate the read. The write is an identity for unit endpoints.
  const beamRead=streamEq('z = a^T R = sum_i a_i r_i');
  const beamWrite=streamEq("r_i' = cos(θ_i) r_i + sin(θ_i) u_i");
  function deepseekV4Overview(p){
    const g=graph('DeepSeek-V4 Pro · four-stream mHC',1155);g.width=720;g.compact=true;g.preserveGeometry=true;
    g.mixerRoutes=['HCA','CSA'];
    g.mixerMechanisms={HCA:'Shared K = V MQA',CSA:'Shared K = V MQA'};
    g.mixerContexts={HCA:'128-token local KV',CSA:'128-token local KV'};
    g.mixerDetails={HCA:'+ all 128:1 compressed KV',CSA:'+ top-1,024 of 4:1 compressed KV'};
    g.node('embed','Token embedding',25,15,220,52,{sub:'[B, T, 7,168]'});
    g.line(135,67,135,90);g.node('expand','Expand to 4 streams',25,90,220,58,{sub:'[B, T, 4, 7,168]'});
    const rails=[81,117,153,189];
    g.frame(15,176,690,714);g.text('Decoder layer · repeat 61 times',458,202,{size:12,width:450});
    for(const [i,kind,detail] of [[0,p.attention,'attention'],[1,'DeepSeekMoE','moe']]){
      const y=250+i*340,id=i?'ffn':'attn';
      g.node(id+'-read','mHC read · 4 -> 1',305,y,320,52,{detail:'mhc',gate:true,...mhcRead});
      streamBundle(g,rails,i?y-63:148,y+65);
      readStreams(g,rails,y-26,`L 465 ${y-26} L 465 ${y}`);
      g.node(id+'-mix','Mix 4 residual streams',25,y+65,220,64,{detail:'mhc',architecturalRule:true,...mhcCarry,sub:'4 × 4 Sinkhorn map'});
      g.line(465,y+52,465,y+73);g.node(id+'-norm','RMSNorm',305,y+73,320,52);
      g.line(465,y+125,465,y+146);g.node(i?'ffn':'attention',kind,275,y+146,380,64,{detail,changed:true,sub:i?(p.hashRouting?'Hash-routed · 6 / 384 + 1 shared':'Learned router · 6 / 384 + 1 shared'):'128 Q heads · shared K = V'});
      g.line(465,y+210,465,y+229);g.node(id+'-write','mHC write · 1 -> 4',305,y+229,320,48,{detail:'mhc',gate:true,...mhcWrite});
      streamBundle(g,rails,y+129,y+229);g.node(id+'-merge','Add to mixed streams',25,y+229,220,48,{detail:'mhc',architecturalRule:true,...mhcAdd});
      g.line(305,y+253,245,y+253,{flow:'write'});
    }
    streamBundle(g,rails,867,950);
    // MTPBlock.forward projects all four states *before* the main hc_head.
    readStreams(g,rails,919,'L 520 919 L 520 950',{tone:'blue',playbackExcluded:true});
    g.node('mtp','MTP · auxiliary training branch',350,950,340,86,{playbackExcluded:true,sub:'Project the four states and add the projected next-token embedding to each. Run one extra block.'});
    g.node('readout','Final mHC read · 4 -> 1',25,950,220,58,{detail:'mhc',gate:true,...streamEq('z = A_head X'),sub:'Separate sigmoid weights'});
    g.line(135,1008,135,1030);g.node('finalnorm','RMSNorm',25,1030,220,48);
    g.line(135,1078,135,1100);g.node('head','LM head',25,1100,220,48,{sub:'Untied'});
    g.description='Each sublayer reads one vector z from the four rows of X. Its output h is written back as four scaled copies U. The carry Y mixes the original streams in parallel. Attention and MoE each predict their own A, B and C.';
    g.note='The layer schedule selects HCA / CSA and Hash-routed / Learned-router MoE independently. Hash routing fixes expert IDs in layers 1–3. Both MoE routes learn mixture weights. The blue tap supplies all four final states to MTP outside backbone playback.';
    return g;
  }
  function fourStreamDetail(){
    const g=graph('DeepSeek-V4 Pro · mHC read, carry and write',690);
    g.width=920;g.compact=true;g.preserveGeometry=true;
    g.node('input','Four residual streams X',285,15,350,60,{sub:'[B, T, 4, 7,168]'});
    g.line(460,75,460,110);
    g.node('maps','Input-dependent mixing maps',280,110,360,68,{gate:true,sub:'Flatten X -> RMS scale -> projection, scale and bias'});
    for(const [id,x,label,sub] of [
      ['resmix',155,'Residual map B','4 × 4 · 20 Sinkhorn iterations'],
      ['read',460,'Read weights A','4 sigmoid gates'],
      ['write',765,'Write weights C','4 gates · 2 × sigmoid']
    ]){
      const port=460+(x-460)*.4;
      if(x===460)g.line(x,178,x,230,{dashed:true});
      else g.path(`M ${port} 178 L ${port} 203 L ${x} 203 L ${x} 230`,{dashed:true});
      g.node(id,label,x-125,230,250,62,{gate:true,sub});
    }
    g.node('mix','Mix the original streams',30,342,250,68,{architecturalRule:true,...mhcCarry,sub:'One sum per destination stream'});
    g.line(155,292,155,342,{dashed:true});
    g.path('M 285 45 L 14 45 L 14 316 L 14 376 L 30 376');
    g.node('read-sum','Weighted read',335,342,250,68,{gate:true,...streamEq('z = sum_i a_i X_i'),sub:'a is the row of A'});
    g.line(460,292,460,342,{dashed:true});
    g.path('M 14 316 L 143 316 Q 155 302 167 316 L 303 316 L 303 376 L 335 376');
    g.line(460,410,460,434);
    g.node('norm','RMSNorm',335,434,250,48);
    g.line(460,482,460,506);
    g.node('branch','Attention or MoE',335,506,250,65,{...streamEq('h = F(RMSNorm(z))'),sub:'HCA / CSA or DeepSeekMoE'});
    g.node('broadcast','Broadcast update',640,506,250,65,{gate:true,...streamEq('U_i = c_i h'),sub:'c is the column of C'});
    g.line(765,292,765,506,{dashed:true});g.line(585,538,640,538);
    g.node('output','Add per stream',270,600,380,72,{architecturalRule:true,...mhcUpdate,sub:'The next sublayer predicts fresh maps'});
    g.path('M 155 410 L 155 636 L 270 636');g.path('M 765 571 L 765 636 L 650 636');
    g.description='All three maps come from the same incoming streams. The carry branch mixes X independently of the sublayer. The write scales its output h for each destination. Only the two four-stream results are added.';
    g.note='B is indexed by destination then source (comb transposed in code). Finite Sinkhorn iterations approximate unit row and column sums. Paper §2.2, Eqs. 1–8. A separate learned read reduces the final four streams before the last RMSNorm.';
    return g;
  }
  function deepseekV4Attention(p){
    const csa=p.attention==='CSA',ratio=csa?4:128,g=graph(`DeepSeek-V4 · ${p.attention}`,1155);g.width=1020;g.compact=true;g.explicitHeads=true;
    g.node('input','Normalized mHC read',335,15,350,55,{sub:'[B, T, 7,168]'});
    for(const x of [125,380,635])g.path(`M 510 70 L 510 90 L ${x} 90 L ${x} 110`);
    const chain=(x,items)=>{items.forEach(([id,label,sub,opts],i)=>{g.node(id,label,x,110+i*82,230,60,{sub,...opts});if(i)g.line(x+115,110+(i-1)*82+60,x+115,110+i*82);});};
    chain(10,[['q-down','Q down projection','7,168 -> 1,536',{projection:{widths:[7168,1536]}}],['q-latent-norm','RMSNorm','1,536 latent channels'],['q-up','Q up projection','1,536 -> 65,536',{projection:{widths:[1536,65536]}}],['q-heads','Split heads','[B, T, 65,536] -> [B, 128, T, 512]'],['q-norm','Gain-free Q RMSNorm','Per head',{normGain:'none'}],['q-rope','Q RoPE','Last 64 / 512 channels']]);
    chain(265,[['local-kv','Shared K = V projection','7,168 -> 512',{projection:{widths:[7168,512]}}],['local-norm','RMSNorm','512 channels'],['local-rope','KV RoPE','Last 64 / 512 channels'],['local-window','Local KV window','128 most recent causal positions']]);
    chain(520,[['compress','Token compressor',`One 512-dim entry / ${ratio} tokens`,{detail:'kv-compressor',changed:true}],['compressed-norm','RMSNorm','512 channels'],['compressed-rope','Compressed KV RoPE','64 channels · compressed-block position'],['selection',csa?'Select compressed KV':'All completed compressed KV',csa?'Top-1,024 causal entries':'No indexer / top-k',{changed:true}]]);
    if(csa){
      g.node('indexer','Lightning indexer',780,190,230,130,{detail:'csa-indexer',changed:true,sub:'Separate compressed keys; shares Q latent. Returns selected positions.'});
      g.path('M 685 42 L 895 42 L 895 190');
      g.path('M 240 222 L 252 222 L 252 178 L 765 178 L 765 245 L 780 245');
      g.path('M 895 320 L 895 385 L 750 385',{dashed:true});
    }
    g.node('kv','Local + compressed KV',390,465,370,65,{changed:true,sub:'One shared K = V head · [B, S, 512]'});
    g.path('M 380 416 L 380 447 L 490 447 L 490 465');g.path('M 635 416 L 635 465');
    g.node('scores','QK^T / sqrt(512)',280,615,350,60,{sub:'Real logits z_j · selected causal entries'});g.path('M 125 580 L 125 645 L 280 645');g.path('M 540 530 L 540 615');
    g.text('K · score lookup',625,575,{size:11,width:160});
    // Eq. 27: the sink contributes to Z only. It has no corresponding K/V
    // entry, and the probabilities passed to the value sum exclude the sink.
    g.node('sink','Learned sink logit b_h',760,610,220,65,{learnedScale:true,sub:'One per Q head · no K / V tensor'});
    g.line(870,675,870,705,{dashed:true});
    g.node('denominator','Softmax denominator Z',760,705,220,80,{activation:true,sub:'sum_j exp(z_j) + exp(b_h)'});
    g.path('M 630 645 L 690 645 L 690 727 L 760 727');
    g.line(455,675,455,705);g.node('softmax','Real KV probabilities P',280,705,350,80,{activation:true,sub:'p_j = exp(z_j) / Z; sum_j p_j <= 1'});
    g.line(760,765,630,765);
    g.line(455,785,455,820);g.node('weighted','Weighted sum · P * K',280,820,350,60,{sub:'V reuses K · [B, 128, T, 512]'});
    g.path('M 760 498 L 1000 498 L 1000 850 L 630 850');
    g.text('V = K · same tensor',860,565,{size:11,width:245});
    g.text('Sink has no value-sum branch',825,810,{size:10,width:290});
    g.line(455,880,455,905);g.node('inverse-rope','Inverse RoPE on output',280,905,350,55,{sub:'Subtract query position i -> relative j - i · last 64 channels'});
    g.line(455,960,455,980);g.node('group-out','Group heads -> low-rank O',210,980,490,65,{projection:{widths:[4096,1024]},sub:'16 groups: 8 heads * 512 -> 1,024 per group'});
    g.line(455,1045,455,1065);g.node('out','Merge groups -> output projection',210,1065,490,60,{projection:{widths:[16384,7168]},sub:'[B, T, 16,384] -> [B, T, 7,168]'});
    const local=g.nodes.find(n=>n.id==='local-window');local.label='Local KV ring cache';local.sub='Up to 128 causal tokens · [B, 128, 512]';
    insertAfterBand(g,[{id:'compressed-rope',steps:[{label:'Compressed KV cache',sub:`[B, floor(L / ${ratio}), 512] · L = cached tokens`}]}]);
    const cache=g.nodes.find(n=>n.id==='compressed-rope-shape-0');cache.id='compressed-cache';
    g.description=csa?'CSA combines a raw 128-token local window with selected compressed history. The indexer selects at most 1,024 compressed entries, not raw tokens. Both branches supply one shared K = V tensor to all 128 Q heads.':'HCA combines the same local window with every completed 128-token compressed entry. It has no Lightning indexer. The head dimension stays 512; compression reduces sequence length.';
    g.description+=' The same K tensor supplies both the scores and the value sum P * K. The learned sink enters only the softmax denominator; it contributes no value to that sum.';
    g.note='The cache stores actual shared K = V vectors, including their 64 rotary channels; no KV up projection follows. '+(csa?'The indexer also caches [B, floor(L / 4), 128] keys. Top-1,024 selection limits reads, not stored history. ':'HCA has no indexer cache. ')+'L is cached token count; S is local + selected compressed entries for attention. Cache shapes exclude compressor working buffers and quantization metadata. Paper Figures 3–4 plus official Attention code; sink wiring follows §2.3.3 Eq. 27 (PDF p.13), omitted from the architecture figures.';return g;
  }
  function deepseekV4Compressor(p,indexer=false){
    const csa=indexer||p.attention==='CSA',width=indexer?128:512,g=graph(`${indexer?'Indexer':p.attention} · token compressor`,650);g.width=800;g.compact=true;
    g.node('input','Normalized hidden states',240,15,320,55,{sub:'[B, T, 7,168]'});
    for(const x of [200,600])g.path(`M 400 70 L 400 90 L ${x} 90 L ${x} 110`);
    g.node('values','Compression value projection',40,110,320,70,{projection:{widths:[7168,(csa?2:1)*width]},sub:csa?`Two ${width}-channel halves`:`${width} channels`});
    g.node('logits','Compression gate projection',440,110,320,70,{gate:true,projection:{widths:[7168,(csa?2:1)*width]},sub:'Per-token, per-channel scores + position bias'});
    g.line(600,180,600,220);g.node('softmax','Softmax over token window',440,220,320,65,{activation:true,sub:csa?'8 positions: previous 4 + current 4':'128 consecutive positions'});
    g.node('pool','Weighted sum over tokens',240,340,320,75,{changed:true,sub:csa?'8 -> 1, stride 4; one entry per 4 tokens':'128 -> 1, stride 128'});
    g.path('M 200 180 L 200 377 L 240 377');g.path('M 600 285 L 600 377 L 560 377');
    g.line(400,415,400,445);g.node('norm','RMSNorm',240,445,320,60,{sub:`Output width remains ${width}`});
    g.line(400,505,400,535);g.node('rope','Compressed KV RoPE',240,535,320,60,{sub:indexer?'64 rotary channels; then Hadamard rotation':'Last 64 channels · block start position'});
    g.description=csa?'The two projection halves are aligned across adjacent four-token chunks. A channelwise softmax pools the previous and current chunks; the first chunk masks the missing predecessor.':'Each 128-token chunk has a learned channelwise pooling distribution. It produces one compressed entry after the chunk is complete.';
    g.note='This is token-axis compression, not an MLA channel bottleneck. The CSA indexer uses a separate compressor with width 128 instead of 512, followed by Hadamard rotation for quantized scoring.';return g;
  }
  function deepseekV4Indexer(){
    const g=graph('CSA · Lightning indexer',610);g.width=900;g.compact=true;
    g.node('input','Normalized layer input',320,15,290,55,{sub:'[B, T, 7,168]'});
    g.node('q-latent','Shared normalized Q latent',20,115,260,70,{sub:'1,536 channels · main Q bottleneck'});
    g.node('k','Separate token compressor',320,115,290,70,{detail:'index-compressor',sub:'Width 128 · stride 4, overlap 8'});
    g.node('weights','Head-weight projection',650,115,230,70,{sub:'64 head weights / sqrt(64)',gate:true});
    g.line(465,70,465,115);g.path('M 610 42 L 765 42 L 765 115');
    g.node('q','Indexer Q projection',20,215,260,70,{projection:{widths:[1536,8192]},sub:'Split heads -> [B, 64, T, 128]'});g.line(150,185,150,215);
    g.node('q-rotate','RoPE -> Hadamard rotation',20,315,260,65,{sub:'64 rotary channels · quantized scoring'});g.line(150,285,150,315);
    g.node('k-rotate','RMSNorm -> RoPE -> Hadamard',320,215,290,70,{sub:'Compressed index keys · width 128'});g.line(465,185,465,215);
    g.node('score','ReLU(QK^T / sqrt(128))',320,340,290,65,{activation:true});g.line(465,285,465,340);g.path('M 280 348 L 320 348');
    g.line(465,405,465,435);g.node('sum','Weighted sum over 64 heads',320,435,290,60,{sub:'Causal completed chunks only'});g.path('M 765 185 L 765 465 L 610 465');
    g.line(465,495,465,525);g.node('select','Top-1,024 compressed positions',320,525,390,60,{changed:true,sub:'Indices select the main 512-channel compressed KV'});
    g.description='The main attention and indexer share the normalized low-rank Q latent, but use different Q up projections and separate compressed KV tensors. Indexer scores choose positions only; they are not the final attention probabilities.';return g;
  }
  function deepseekV4Moe(p){
    const g=moe({...p,decoderVariant:null},[]);g.title=p.hashRouting?'V4 · Hash-routed MoE':'V4 · Learned-router MoE';g.compact=true;
    const router=g.nodes.find(n=>n.id==='router');router.label='Router projection';router.sub='FP32 · 384 scores';
    insertAfterBand(g,[{id:'router',steps:[{label:'sqrt(softplus(logits))',sub:'Original affinity scores s_i'}]}]);
    const act=g.nodes.find(n=>n.id==='router-shape-0');act.activation=true;delete act.tensorOperation;
    const sel=g.nodes.find(n=>n.id==='select');sel.label=p.hashRouting?'Token-ID hash lookup':'Top-6 of s_i + correction bias';sel.sub=p.hashRouting?'Fixed token ID -> 6 expert IDs':'Bias affects selection only';
    if(p.hashRouting){g.node('token-id','Input token ID',460,sel.y,310,65,{sub:'Hash routing only · layers 1–3'});g.line(460,sel.y+32,310,sel.y+32,{dashed:true});g.edges=g.edges.filter(e=>e.d!==`M 170 ${act.y+act.h} L 170 ${sel.y}`);}
    insertAfterBand(g,[{id:'select',steps:[{label:'Normalize selected original scores',sub:'w_i = 2.5 * s_i / sum_selected s'}]}]);
    const w=g.nodes.find(n=>n.id==='select-shape-0');w.id='weights';w.gate=true;delete w.tensorOperation;g.path(`M 30 ${act.y+act.h/2} L 15 ${act.y+act.h/2} L 15 ${w.y+w.h/2} L 30 ${w.y+w.h/2}`);
    if(p.hashRouting)for(const e of g.edges.filter(e=>e.expertFlow==='input'))e.d=e.d.replace('M 615 185 L 615','M 615 185 L 795 185 L 795');
    g.description='Every token executes six routed experts plus one shared expert. Hash routing fixes expert IDs in layers 1–3; later layers rank bias-corrected scores. In both cases the original selected scores determine the mixture weights, normalized to sum to 2.5. The shared expert bypasses routing weights.';
    g.note='Routed and shared experts use 7,168 -> 3,072 -> 7,168 clamped SwiGLU. No dense prefix. Selection and multiplication by routing weights are different operations.';return g;
  }
  function mistralOverview(original,layer,changes){
    const p=resolvedProfile(original,layer),g=graph('Mistral Large 4 · released architecture',880);g.width=640;g.compact=true;
    g.node('embed','Token embedding',25,18,220,56,{sub:'Text / image embeddings'});
    {g.node('vision-detail','Vision encoder + projection',300,18,310,56,{detail:'vision',sub:'Image features inserted at image positions'});g.line(300,46,245,46);}
    g.line(135,74,135,108);g.stream(135,108,625,{label:false});g.line(135,108,135,625,{flow:'residual',arrow:false});
    g.frame(20,125,600,490);g.text('Decoder layer · repeat 72 times',320,145,{size:12});
    g.path('M 135 170 L 455 170 L 455 192',{flow:'read'});g.node('norm1','RMSNorm',300,192,310,52,{detail:'norm'});
    g.line(455,244,455,265);const attn=g.node('attention','MLA + DSA',300,265,310,100,{detail:'attention',changed:true,sub:[p.useRope?'LeRoPE ON · NoPE OFF':'LeRoPE OFF · NoPE ON',p.reuseKV?`YOCO ON · KV from layer ${p.kvSource}`:'YOCO OFF · own KV',p.reuseIndices?`Shared indices ON · from ${p.indexSource||17}`:'Shared indices OFF · own indexer'].join(' / ')});
    if(p.reuseKV)attn.cacheSource=p.kvSource;
    g.path('M 455 365 L 455 390 L 147 390',{flow:'write'});g.sum(135,390,'+',true);
    g.path('M 135 420 L 455 420 L 455 442',{flow:'read'});g.node('norm2','RMSNorm',300,442,310,52,{detail:'norm'});
    g.line(455,494,455,515);g.node('ffn',p.moe?'Mixture of Experts':'Dense SwiGLU',300,515,310,60,{detail:p.moe?'moe':'mlp',sub:p.moe?'4 / 128 routed + 1 shared':'Layer 1 · intermediate width 24,576'});
    g.path('M 455 575 L 455 600 L 147 600',{flow:'write'});g.sum(135,600,'+',true);
    g.line(135,625,135,650);g.node('finalnorm','Final RMSNorm',25,650,220,54);
    g.line(135,704,135,725);g.node('head','LM head',25,725,220,60,{sub:'Untied'});
    {g.line(135,785,135,807);g.node('softcap','Logit softcap',25,807,270,56,{activation:true,sub:'30 * tanh(logits / 30)'});}
    g.description='A prenorm decoder: RMSNorm -> attention -> add, then RMSNorm -> dense FFN / MoE -> add. The overview shows only the active layer; click attention for Q, compressed KV, index selection and cache paths.';
    g.note='Final release: DSA in all layers, LeRoPE:NoPE = 3:1, YOCO KV sharing retained. No SWA or CLA. KV reuse and index reuse are distinct; neither is an additional residual branch.';return g;
  }
  function mistralAttention(p,inference=false,absorbed=false){
    const rope=!!p.useRope,shared=!!p.reuseKV,reuse=!!p.reuseIndices,rd=rope?64:0,kd=128-rd;
    const layer=p.currentLayer||(shared?40:reuse?18:rope?5:4),anchor=layer===36;
    const indexSource=p.indexSource||(layer>=17?layer-(layer-1)%4:17),indexOwner=layer>=17&&layer===indexSource&&layer<=69;
    const g=graph(absorbed?'MLA + DSA · equivalent absorbed form':`MLA + DSA · ${inference?'inference':'expanded forward'}`,1200);
    g.width=1000;g.compact=true;g.explicitHeads=true;g.playbackScope='layer-module';g.blockLabel='Attention layer';
    const node=(id,label,x,y,w,h,opts={})=>g.node(id,label,x,y,w,h,{forwardGroup:1,...opts});
    const wire=(d,on=true,opts={})=>g.path(d,{inactive:!on,...opts});
    const gate=(on,sub)=>(on?'ON':'OFF')+' · '+sub;
    node('input',rope?'Attention input · Q/K LeRoPE':'Attention input · Q/K NoPE',320,18,360,54,{sub:`After prenorm · layer ${layer} / 72 · [B, T, 6,144]`});
    wire('M 500 72 L 500 92 L 130 92 L 130 112');
    node('q','Direct Q projection',20,112,220,62,{projection:{widths:[6144,8192]},sub:'6,144 -> 8,192 · no Q bottleneck'});
    wire('M 130 174 L 130 198');node('q-heads','Split heads',20,198,220,66,{sub:'[B, T, 8,192] -> [B, 64, T, 128]'});
    node('q-position','Q LeRoPE',20,288,102,76,{changed:true,inactive:!rope,sub:gate(rope,'64 rotary + 64 content')});
    node('q-nope','Q NoPE bypass',138,288,102,76,{changed:true,inactive:rope,sub:gate(!rope,'128 content; no rotation')});
    wire('M 130 264 L 130 276 L 71 276 L 71 288',rope);wire('M 130 264 L 130 276 L 189 276 L 189 288',!rope);
    wire('M 71 364 L 71 380 L 130 380 L 130 400',rope);wire('M 189 364 L 189 380 L 130 380 L 130 400',!rope);
    node('ssmax','SSMax · MLA Q',20,400,220,64,{learnedScale:true,formula:'Q * (a_h * ln(p + 1) + b_h)',sub:'64 heads · separate from indexer'});
    wire('M 500 92 L 495 92 L 495 112',!shared);
    node('kv-down','KV down projection',290,112,410,62,{inactive:shared,projection:{widths:[6144,512+rd]},sub:shared?'OFF · YOCO bypasses this layer’s KV producer':rope?'6,144 -> 576 = latent 512 + position 64':'6,144 -> 512 latent channels'});
    wire('M 495 174 L 495 198',!shared);
    node('kv-split',rope?'Split latent / positional key':'Latent KV',290,198,410,66,{inactive:shared,sub:rope?'[B, T, 512] + [B, T, 64]':'[B, T, 512]'});
    wire('M 410 264 L 410 288',!shared);
    node('kv-norm','KV RMSNorm',290,288,240,76,{inactive:shared,sub:shared?'OFF · normalized at layer 36':'Only the 512 latent channels'});
    node('k-position','K LeRoPE',550,288,150,76,{inactive:!rope||shared,changed:true,sub:gate(rope&&!shared,'64 positional channels')});
    wire('M 620 264 L 620 288',rope&&!shared);
    node('kv-source','Layer 36 · shared KV latent',750,112,230,80,{changed:true,inactive:!shared&&!anchor,sub:inference?'Saved KV cache · [B, 1, S, 512]':'Normalized latent · cache in inference',formula:anchor?'STORE for layers 40, 44, …, 72':shared?'Already produced at layer 36':'OFF · used at layers 40, 44, …, 72'});
    node('yoco-read','YOCO read',750,288,230,76,{changed:true,inactive:!shared,sub:gate(shared,`layer 36 -> layer ${layer}`)});
    wire('M 865 192 L 865 288',shared,{changed:true});
    wire('M 750 326 L 728 326 L 728 434 L 700 434',shared,{changed:true});
    wire('M 410 364 L 410 380 L 445 380 L 445 400',!shared);
    wire('M 625 364 L 625 400',rope&&!shared);
    node('cache',inference?(shared?'Read shared compressed KV cache':'Append to own compressed KV cache'):'KV latent for this layer',290,400,410,68,{changed:true,sub:`[B, 1, S, 512]${rope?' + positional key [B, 1, S, 64]':''}`,formula:shared?'FROM layer 36 · no new KV down projection':inference?'Cache before K/V expansion':'Own normalized latent'+(rope?' + rotated positional key':'')});
    wire('M 700 420 L 738 420 L 738 152 L 750 152',anchor,{changed:true});
    // Only the query branch is scaled. Both indexer inputs come from the same prenorm state as MLA.
    const indexPath={detail:'dsa-indexer',inactive:reuse};
    wire('M 680 45 L 740 45 L 740 380 L 809 380 L 809 400',!reuse);
    wire('M 809 380 L 934 380 L 934 400',!reuse);
    node('index-q','Indexer Q',750,400,118,60,{...indexPath,sub:'LayerNorm -> Q'});
    node('index-kw','K + weights',888,400,92,84,{...indexPath,sub:'1 key, 32 weights'});
    wire('M 809 460 L 809 480',!reuse);
    node('index-ssmax','SSMax',750,480,118,58,{...indexPath,learnedScale:true,sub:'32 indexer heads'});
    wire('M 809 538 L 809 558',!reuse);
    wire('M 934 484 L 934 558',!reuse);
    node('indexer','DSA indexer',750,558,230,64,{...indexPath,changed:true,sub:gate(!reuse,(rope?'LeRoPE':'NoPE')+' · top-2,048'),formula:'ReLU -> weighted sum -> select'});
    node('index-source',`Layer ${indexSource} · selected indices`,750,644,230,58,{changed:true,inactive:!reuse&&!indexOwner,sub:indexOwner?'STORE for the next two layers':'Token positions only · no KV values'});
    node('index-reuse','Shared indices',750,724,230,58,{changed:true,inactive:!reuse,sub:gate(reuse,`layer ${indexSource} -> layer ${layer}`)});
    wire('M 865 622 L 865 644',indexOwner,{dashed:true,changed:true});
    wire('M 865 702 L 865 724',reuse,{dashed:true,changed:true});
    wire('M 980 590 L 990 590 L 990 804 L 865 804',!reuse,{dashed:true});
    wire('M 865 782 L 865 804',reuse,{dashed:true,changed:true});
    wire('M 865 804 L 865 847 L 700 847',true,{dashed:true});
    if(!absorbed){
      wire('M 495 468 L 495 495');
      node('kv-up','KV up projection',290,495,410,65,{projection:{widths:[512,64*(kd+128)]},sub:`512 -> ${(64*(kd+128)).toLocaleString('en-US')} = 64 * (${kd} + 128)${shared?' · this layer’s weights':''}`});
      wire('M 495 560 L 495 580');
      node('kv-heads','Split heads -> split K / V',290,580,410,65,{sub:`K content: [B, 64, S, ${kd}]; V: [B, 64, S, 128]`});
      wire('M 495 645 L 495 665');
      node('k',rope?'Concat content + positional K':'K NoPE bypass',290,665,410,60,{changed:!rope,sub:rope?'Content 64 + positional 64 -> [B, 64, S, 128]':'ON · [B, 64, S, 128] · no rotation, same as Q'});
      wire('M 700 450 L 716 450 L 716 695 L 700 695',rope);
      wire('M 495 725 L 495 745');wire('M 130 464 L 130 774 L 290 774');
    }else{
      node('q-content','Q content * W_UK',20,495,220,82,{changed:true,sub:`${kd} -> 512 per head${rope?'; keep Q rotary 64 separate':''}`});
      wire('M 130 464 L 130 495');wire('M 130 577 L 130 774 L 290 774');
      wire('M 495 468 L 495 745');
    }
    node('qk',absorbed?'Latent scores / scale':'QK^T / scale',290,745,410,54,{sub:absorbed?`Q_abs * c_KV${rope?' + Q_R * K_R':''}; original scaling retained`:'scale = sqrt(128) / rotary scaling correction'});
    wire('M 495 799 L 495 820');node('mask','Sparse causal mask',290,820,410,54,{changed:true,sub:'At most 2,048 selected causal keys'});
    node('mask-preview','Causal boundary',20,820,150,150,{maskThumbnail:{size:6,window:null,sparse:true},sub:'Before sparse selection',attentionMask:true});
    wire('M 495 874 L 495 895');node('softmax','Softmax',290,895,410,42,{activation:true});
    wire('M 495 937 L 495 960');node('weighted',absorbed?'Attention weights * cached latent':'Attention weights * V',290,960,410,54,{sub:`[B, 64, T, ${absorbed?512:128}]`});
    wire(`M 700 ${absorbed?450:612} L 732 ${absorbed?450:612} L 732 987 L 700 987`);
    wire('M 495 1014 L 495 1035');node('out-merge','Merge heads',290,1035,410,55,{sub:`[B, 64, T, ${absorbed?512:128}] -> [B, T, ${absorbed?'32,768':'8,192'}]`});
    wire('M 495 1090 L 495 1110');node('out',absorbed?'W_UV absorbed into O':'Output projection',290,1110,410,60,{changed:absorbed,projection:{widths:[absorbed?32768:8192,6144]},sub:absorbed?'32,768 -> 6,144 · W_O,abs,h = W_O,h * W_UV,h':'8,192 -> 6,144'});
    g.description='MLA scales Q after the optional rotation. The indexer uses its own SSMax before rotation. '+(reuse?'This layer reads earlier token indices and runs only MLA SSMax.':'Open the DSA indexer to follow a 4,096-token example.')+' YOCO shares a normalized KV latent. Index sharing passes only token positions.';
    g.note=absorbed?'Equivalent contractions, not the reviewed forward implementation: W_UK moves to Q and W_UV to O. Preserve SSMax, rotary channels and original score scaling.':inference?'YOCO receivers read layer 36’s compressed cache, then expand it with their own K/V weights. They do not run another KV down projection or RMSNorm. The reference forward does not absorb W_UK / W_UV into Q/O.':'The shared tensor is the normalized 512-channel KV latent; during inference it is cached before K/V expansion. Each YOCO receiver keeps its own expansion weights. Inactive paths do not execute.';
    return g;
  }
  function mistralInference(p,absorbed=false){return mistralAttention(p,true,absorbed);}
  function mistralIndexer(p){
    // Single unpadded prefill, with no earlier cache. These are the axes in
    // MistralLarge4TextIndexer.forward, including its time-major head layout.
    const rope=!!p.useRope,owner=p.indexSource||17;
    const g=graph('DSA indexer · '+(p.reuseIndices?'indices from layer '+owner:'token selection'),1092);
    g.width=890;g.compact=true;g.explicitHeads=true;
    g.exampleTokenAxes=[1,4096];
    const block=(id,label,cx,y,shape,caption='',opts={})=>{
      const {width=270,...style}=opts;
      g.node(id,label,cx-width/2,y,width,64,{tensorShape:shape,formula:shape,formulaSize:13,sub:caption,...style});
    };
    const down=(cx,y)=>g.line(cx,y+64,cx,y+80);
    const q=155,k=445,w=735,pair=300;
    const tokens='[1, 4096, 6144]',queries='[1, 4096, 32, 128]',keys='[1, 4096, 128]';
    const singleKey='[1, 4096, 1, 128]',weights='[1, 4096, 32]';
    const scores='[1, 4096, 32, 4096]',ranking='[1, 4096, 4096]',indices='[1, 4096, 2048]';
    block('input','Prefill example · [B, T, C] = [1, 4096, 6144]',445,12,tokens,
      p.reuseIndices?'Layer '+owner+' computes these indices for reuse':'Batch 1 · 4096 time steps · 6144 channels · no padding',
      {width:534,formula:'Attention input after prenorm'});
    g.path('M 445 76 L 445 96 L 155 96 L 155 116');
    g.line(445,96,445,116);
    g.path('M 445 96 L 735 96 L 735 116');

    block('q-input-norm','Q input LayerNorm',q,116,tokens,'Normalize the 6144 channels');
    block('q','Q projection',q,196,'[1, 4096, 4096]','6144 -> 4096');
    block('q-heads','Split heads',q,276,queries,'4096 channels -> 32 heads * 128');
    block('ssmax','SSMax · indexer Q',q,356,queries,'Q * (a_h * ln(p + 1) + b_h)',{learnedScale:true});
    block(rope?'q-rope':'q-nope',rope?'Q LeRoPE':'Q NoPE bypass',q,436,queries,
      rope?'Rotate 64 channels and keep 64':'Keep all 128 channels',{changed:true});

    block('k','K projection',k,116,keys,'6144 -> 128');
    block('k-norm','Key LayerNorm',k,196,keys,'Normalize the 128 channels');
    block('k-head','Insert one head axis',k,276,singleKey,'One key shared by all 32 queries');
    block(rope?'k-rope':'k-nope',rope?'K LeRoPE':'K NoPE bypass',k,356,singleKey,
      rope?'Rotate 64 channels and keep 64':'Keep all 128 channels',{changed:true});
    block('k-compact','Squeeze head axis',k,436,keys,'All 4096 key positions are valid');
    for(const y of [116,196,276,356]){down(q,y);down(k,y);}

    block('head-weights','Weight projection',w,116,weights,'6144 -> 32');
    down(w,116);
    block('weight-scale','Divide by sqrt(32)',w,196,weights,'Signed weights · no softmax',{fixedScale:true});
    down(w,196);
    block('weight-row','Insert row axis',w,276,'[1, 4096, 1, 32]','One weight per query head');
    g.path('M 155 500 L 155 518 L 210 518 L 210 536');
    g.path('M 445 500 L 445 518 L 390 518 L 390 536');
    block('scores','QK^T / sqrt(128)',pair,536,scores,'Batch · query token · head · key token',{width:416});
    down(pair,536);
    block('relu','ReLU',pair,616,scores,'Clamp negative scores to zero',{activation:true,width:416});
    g.line(pair,680,pair,696);
    g.path('M 735 340 L 735 728 L 686 728');
    block('weighted','Weighted sum over 32 heads',445,696,'[1, 4096, 1, 4096]',
      '[1, 32] * [32, 4096] per query token',{width:482});
    down(445,696);
    block('squeeze','Squeeze row axis',445,776,ranking,'One score per query and key',{width:482});
    down(445,776);
    block('causal','Causal mask',445,856,ranking,'Set future scores to -inf before top-2,048 selection',{width:482,changed:true});
    down(445,856);
    block('topk','Top-2,048 per query',445,936,indices,'Keep up to min(p + 1, 2048) valid positions',{width:482,changed:true});
    down(445,936);
    block('positions','Map to KV positions',445,1016,indices,'int32 · -1 fills unused slots · send to the MLA mask',{width:482,changed:true});
    g.description='One sequence, no padding or past cache. The indexer scales its 32 query heads before optional LeRoPE. MLA scales its own 64 heads after optional LeRoPE.';
    g.note='The last query selects 2,048 of 4,096 positions. Only indices reach the MLA mask. MLA scores those keys with its own Q and K and applies softmax. Shapes show logical tensors in the reference forward.';
    return g;
  }
  function mistralCache(p){
    const g=graph('Released · YOCO and index sharing',850);g.width=800;
    g.text('All layer numbers below are 1-based.',400,30,{width:760});
    g.node('anchor','Layer 36 · global KV producer',30,100,340,76,{sub:'Own normalized latent KV',changed:true});
    g.node('receivers','Layers 40, 44, ..., 72',440,100,330,76,{sub:'Reuse layer 36 latent KV',changed:true});
    g.line(370,138,440,138,{dashed:true});
    g.node('expand','Each receiver expands K / V',440,235,330,70,{sub:'Its own KV expansion weights'});g.line(605,176,605,235);
    g.node('remaining','Other layers keep their own KV',30,235,340,70,{sub:'63 producers, including layer 36'});
    {
      g.node('index-source','Layer 17 · DSA indexer',30,415,340,76,{sub:'Produces selected key indices',changed:true});
      g.node('index-receivers','Layers 18 and 19',440,415,330,76,{sub:'Reuse layer 17 indices',changed:true});g.line(370,453,440,453,{dashed:true});
      g.text('The next triplet is 21 -> 22, 23; this pattern continues through 69 -> 70, 71.',400,580,{width:740,size:12});
      g.text('Index sharing does not share K/V. YOCO shares latent KV at the NoPE positions.',400,700,{width:740,size:12});
    }
    g.description='YOCO remains only at nine second-half NoPE positions. Separately, 28 layers reuse DSA selections within former SWA triplets, leaving 44 index producers. Index sharing and KV sharing are distinct operations.';
    g.note='Figure 3 labels the layers 35 -> 39, 43, ...; this interface labels them 36 -> 40, 44, ...';return g;
  }
  function mistralVision(){
    const g=graph('Mistral Large 4 · vision input',840);
    const rows=[['image','Image patches','Native aspect ratio · patch 14',false],['encoder','1.6B vision encoder','Pretrained from scratch · 8T tokens',false],['merge','2 * 2 patch merger','Concatenate four patches + projection',false],['projector','MLP projector','Map to width 6,144',false],['interleave','Image + text embeddings','Interleaved decoder input',false]];
    rows.forEach(([id,label,sub],i)=>{const y=25+i*145;g.node(id,label,35,y,350,82,{sub});if(i<rows.length-1)g.line(210,y+82,210,y+145);});
    g.description='The vision encoder is pretrained separately with a captioning objective; the captioner is then discarded. The encoder is frozen during backbone pretraining and unfrozen for SFT.';
    g.note='The encoder’s 8T-token workload is separate from the undisclosed backbone token horizon. The vision pathway produces decoder inputs; it is not repeated inside each of the 72 blocks.';return g;
  }
  // Glimmer wiring is verified independently against the pinned TextDecoderLayer:
  // centered branch norms and plain addition; no Spark residual gates or output norm inside attention.
  function glimmerOverview(p) {
    const g=graph('Muse Glimmer · dense residual stream',1190),rail=148,cx=418;g.width=600;
    g.node('embedding','Token embedding',18,20,260,50,{sub:'Lookup -> [B, T, 6,656]'});
    g.line(rail,70,rail,95,{flow:'input'});
    g.node('embed-norm','RMSNorm',18,95,260,55,{detail:'norm',normGain:'none',sub:'Gain-free embedding norm'});
    g.line(rail,150,rail,180,{flow:'input'});g.stream(rail,180,875);
    g.frame(28,210,560,650);g.text('Residual block * 52',418,233,{size:11,width:330});
    for(const [id,read,y,write,label,sub,detail] of [
      ['attn',250,270,500,p.attentionWindow?'Gated SWA GQA':'Gated global GQA',p.attentionWindow?'Window 2,048 · RoPE':'Full context · NoPE','attention'],
      ['mlp',545,565,795,'Dense SwiGLU','6,656 -> 19,968 -> 6,656','mlp']
    ]){
      g.path(`M ${rail} ${read} C 230 ${read} ${cx} ${read-12} ${cx} ${y}`,{flow:'read'});
      g.node(id+'-pre','RMSNorm',260,y,316,50,{detail:'norm',normGain:'zero-centered',sub:'Read norm · eps 1e-5'});
      g.line(cx,y+50,cx,y+68,{flow:'read'});
      g.node(id==='attn'?'attention':'ffn',label,260,y+68,316,65,{detail,sub});
      g.line(cx,y+133,cx,y+151,{flow:'write'});
      g.node(id+'-post','RMSNorm',260,y+151,316,55,{detail:'norm',normGain:'zero-centered',sub:'Write norm · eps 1e-8'});
      g.path(`M ${cx} ${y+206} C ${cx} ${write} 230 ${write} 160 ${write}`,{flow:'write'});g.sum(rail,write,'+',true);
    }
    g.line(rail,875,rail,900,{flow:'output'});
    const rows=[['finalnorm','Final RMSNorm','Learned gain','norm'],['head','LM head','Untied · 6,656 -> 202,048','lm-head'],['logit-scale','* 0.1961161351','1 / sqrt(26)','lm-head'],['softcap','20 * tanh(z / 20)','z = scaled logits','lm-head']];
    rows.forEach(([id,label,sub,detail],i)=>{const y=900+i*70;g.node(id,label,18,y,260,55,{sub,detail,normGain:id==='finalnorm'?'learned':undefined,fixedScale:id==='logit-scale',activation:id==='softcap'});if(i<3)g.line(rail,y+55,rail,y+70,{flow:'output'});});
    g.description='Each sublayer reads a normalized stream, computes attention or a dense SwiGLU update, normalizes that update, and adds it back. All four branch norms use rms(x) * (1 + W_g). The residual merge is ordinary addition.';
    g.note='Text decoder: 39 SWA/RoPE layers and 13 global/NoPE layers. Embedding norm is gain-free; final norm has a learned gain. The frozen perception encoder is outside this view. Wiring comes from released code; the report provides an architecture table, not an internal block figure.';
    return g;
  }
  function glimmerAttention(p){
    const g=graph('Muse Glimmer · '+(p.attentionWindow?'SWA + RoPE':'global + NoPE'),1120);g.width=820;
    g.node('input','Pre-normalized input',270,20,260,55,{sub:'[B, T, 6,656]'});
    for(const [i,x] of [110,310,510,710].entries()){
      g.path(`M 400 75 L 400 95 L ${x} 95 L ${x} 120`);
      g.node(['q','k','v','gate-proj'][i],['Q projection','K projection','V projection','Gate projection'][i],x-90,120,180,60,{sub:i===0?'32 heads * 128':i<3?'2 heads * 128':'6,656 -> 4,096',projection:{widths:[6656,i===0||i===3?4096:256]}});
    }
    for(const [id,x] of [['q',110],['k',310]]){g.line(x,180,x,215);g.node(id+'-norm',id.toUpperCase()+' RMSNorm',x-90,215,180,55,{normGain:'none',sub:'Per head · no gain'});}
    g.line(110,270,110,300);g.node('q-scale','Q * 3.87',20,300,180,50,{fixedScale:true});
    if(p.attentionWindow){
      g.line(110,350,110,385);g.line(310,270,310,385);
      for(const [id,x] of [['q',110],['k',310]])g.node(id+'-rope',id.toUpperCase()+' RoPE',x-90,385,180,50,{sub:'theta = 500,000'});
    }
    g.path(`M 110 ${p.attentionWindow?435:350} L 110 465 L 210 465 L 210 490`);
    g.path(`M 310 ${p.attentionWindow?435:270} L 310 465 L 330 465 L 330 490`);
    g.node('scores','QK^T / sqrt(128)',70,490,400,55,{sub:p.attentionWindow?'Q/K norm -> Q scale -> RoPE':'NoPE · no rotary operation'});
    g.line(270,545,270,575);g.node('mask','Causal mask',70,575,400,50,{sub:p.attentionWindow?'Sliding window: 2,048':'Full context'});
    g.line(270,625,270,655);g.node('softmax','Softmax',70,655,400,50,{activation:true});
    g.line(270,705,270,735);g.node('weighted','Attention weights * V',70,735,400,55);
    g.path('M 510 180 L 510 762 L 470 762');
    g.line(270,790,270,825);g.node('context-merge','Merge heads',70,825,400,65,{tensorOperation:true,sub:'[B, 32, T, 128] -> [B, T, 4,096]',tensorShape:'[B, T, 4,096]'});
    g.line(710,180,710,825);g.node('sigmoid','Sigmoid',620,825,180,55,{activation:true,sub:'Input-dependent gate'});
    g.line(270,890,270,963);g.path('M 710 880 L 710 975 L 282 975');g.sum(270,975,'*');
    g.line(270,987,270,1035);g.node('out','Output projection',70,1035,400,60,{projection:{widths:[4096,6656]},sub:'4,096 -> 6,656'});
    g.description='Q/K projections are split into heads, normalized without a gain, and Q is multiplied by 3.87. Local layers then apply RoPE. After causal attention, an elementwise sigmoid gate filters the context before the output projection.';
    g.note='Both paths use 32 Q / 2 KV heads of width 128. Global layers 4, 8, ..., 52 use NoPE (one-based). There is no per-head attention-output RMSNorm here; the full-width write norm follows O projection in Overview.';
    return g;
  }
  function glimmerHead(p){
    const g=graph('Muse Glimmer · LM output',650);g.width=520;
    [['norm','Final RMSNorm','[B, T, 6,656]'],['head','LM head','Untied · 6,656 -> 202,048'],['scale','* 0.1961161351','1 / sqrt(6,656 / 256) = 1 / sqrt(26)'],['softcap','20 * tanh(z / 20)','z = scaled logits'],['output','Output logits','[B, T, 202,048]']].forEach(([id,label,sub],i)=>{const y=20+i*125;g.node(id,label,60,y,400,75,{sub,normGain:id==='norm'?'learned':undefined,fixedScale:id==='scale',activation:id==='softcap'});if(i<4)g.line(260,y+75,260,y+125);});
    g.description='Final learned-gain RMSNorm -> untied LM head -> fixed multiplier -> tanh softcap.';g.note='The scalar is applied to logits, not the input embedding.';return g;
  }
  function glimmerNorm(p){
    const g=graph('Muse Glimmer · normalization',590);g.width=760;
    [['embed','Embedding / Q / K','none','eps = 1e-5'],['branch','Sublayer read / write','zero-centered','read eps 1e-5; write eps 1e-8'],['final','Final decoder norm','learned','eps = 1e-5']].forEach(([id,label,gain,sub],i)=>{const x=130+i*250;g.text(label,x,40,{size:12,width:240});g.node(id+'-input','Input x',x-110,105,220,50);g.line(x,155,x,210);g.node(id+'-norm','RMSNorm',x-110,210,220,90,{normGain:gain,sub});g.line(x,300,x,355);g.node(id+'-output','Output',x-110,355,220,50);});
    g.description='Zero-centered gain means rms(x) * (1 + W_g). Both read and write norms use this order. Embedding and Q/K norms have no gain; the final norm uses rms(x) * W_g.';
    return g;
  }
  function museOverview(p) {
    const g=graph('Muse Spark Open · gated residual stream',1450),rail=148,cx=418;
    g.width=600;
    g.node('embedding','Token embedding',18,20,260,50,{sub:'Lookup · width 8,192'});
    g.line(rail,70,rail,100,{flow:'input'});
    g.node('embed-norm','Gain-free RMSNorm',18,100,260,58,{detail:'norm',normGain:'none',sub:'Embedding · no scalar'});
    g.line(rail,158,rail,185,{flow:'input'});g.stream(rail,185,1090);
    g.frame(28,215,560,855);g.text('Residual block * 62',418,237,{size:11,width:330});
    for(const [id,read,y,write,label,sub,detail] of [
      ['attn',250,270,610,p.attentionWindow?'Sliding-window GQA':'Global GQA',p.attentionWindow?'Window 2,048 · RoPE':'Full context · NoPE','attention'],
      ['moe',660,680,1020,'Latent MoE','8 / 256 routed · no shared','moe']
    ]) {
      const suffix=id==='attn'?'A':'M';
      g.path(`M ${rail} ${read} C 230 ${read} ${cx} ${read-12} ${cx} ${y}`,{flow:'read'});
      g.node(id+'-pre','Zero-centered RMSNorm',260,y,316,54,{detail:'norm',normGain:'zero-centered',changed:true,sub:id==='attn'?'Attention prenorm':'MLP / MoE prenorm'});
      g.line(cx,y+54,cx,y+80,{flow:'read'});
      g.node(id==='attn'?'attention':'ffn',label,260,y+80,316,58,{detail,sub});
      g.line(cx,y+138,cx,y+160,{flow:'write'});
      g.node(id+'-post',id==='attn'?'Gain-free RMSNorm':'Input-scaled RMSNorm',260,y+160,316,58,{detail:'norm',normGain:id==='attn'?'none':'input-scaled',changed:id==='moe',sub:id==='attn'?'Attention postnorm':'MLP / MoE postnorm'});
      g.line(cx,y+218,cx,y+240,{flow:'write',tone:'blue'});
      g.node(id+'-beta','* beta_'+suffix,260,y+240,316,55,{detail:'residual-gate',changed:true,sub:'Derived [C] · from learned u_'+suffix});
      g.node(id+'-alpha','* alpha_'+suffix,70,y+250,156,45,{detail:'residual-gate',changed:true,sub:'Derived [C]'});
      g.path(`M ${cx} ${y+295} C ${cx} ${write} 230 ${write} 160 ${write}`,{flow:'write',tone:'blue'});
      g.sum(rail,write,'+',true);
    }
    g.line(rail,1090,rail,1120,{flow:'output'});
    g.node('finalnorm','Learned-gain RMSNorm',18,1120,260,55,{detail:'norm',normGain:'learned',sub:'Final norm · before LM head'});
    g.line(rail,1175,rail,1200,{flow:'output'});
    g.node('head','LM head',18,1200,260,55,{detail:'lm-head',sub:'Untied linear projection'});
    g.line(rail,1255,rail,1280,{flow:'output'});
    g.node('logit-scale','* 0.1767767',18,1280,260,55,{detail:'lm-head',changed:true,sub:'Logits * 1 / sqrt(32)'});
    g.line(rail,1335,rail,1360,{flow:'output'});
    g.node('softcap','20 * tanh(z / 20)',18,1360,260,60,{detail:'lm-head',activation:true,sub:'z = scaled logits'});
    g.description='Alpha and beta are channel vectors [C], with C = 8,192, derived from one learned vector u per branch / layer. Both broadcast over batch and token positions in [B, T, C]. The stream is multiplied elementwise by alpha and the normalized branch by beta before addition. Attention and MoE use separate u_A and u_M parameters. Final RMSNorm is followed by the LM head, logit multiplier, then tanh softcapping.';
    g.note='Code reconstruction of the text backbone; dimensions use the pinned reference config. Click a residual multiplier for its gate formula. This gate is separate from the input-dependent attention gate. The design aims to preserve unit RMS in the residual stream, but does not guarantee it.';
    return g;
  }
  function museResidualGate(p) {
    const g=graph('Muse Spark · residual gate',910);g.width=800;
    g.node('parameter','Learned vector u [C]',250,20,300,55,{changed:true,sub:'self.gate · C = 8,192'});
    g.line(400,75,400,105);g.node('temperature','s = u / 0.3',250,105,300,50,{changed:true,sub:'Fixed temperature · not learned'});
    g.line(400,155,400,185);g.node('sigmoid','beta = sigmoid(s)',250,185,300,55,{activation:true});
    g.path('M 400 240 L 400 260 L 210 260 L 210 290');
    g.path('M 400 260 L 610 260 L 610 290');
    g.node('alpha','alpha = sqrt(max(1 - beta^2, 0.001))',35,290,350,75,{changed:true,sub:'Derived [C] · fixed floor 0.001'});
    g.node('beta','beta [C]',435,290,350,75,{changed:true,sub:'Derived from u · each value in [0, 1]'});
    g.node('stream-input','Stream x',35,435,300,50,{sub:'[B, T, C]'});
    g.node('branch-input','Post-normalized branch h',465,435,300,50,{sub:'[B, T, C]'});
    g.line(185,485,185,530);g.node('stream-scale','alpha * x',35,530,300,55,{changed:true,sub:'[C] * [B, T, C] -> [B, T, C]'});
    g.line(615,485,615,530);g.node('branch-scale','beta * h',465,530,300,55,{changed:true,sub:'[C] * [B, T, C] -> [B, T, C]'});
    g.path('M 210 365 L 210 395 L 15 395 L 15 557 L 35 557',{dashed:true});
    g.path('M 610 365 L 610 395 L 785 395 L 785 557 L 765 557',{dashed:true});
    g.path('M 185 585 L 185 640 L 388 640');g.path('M 615 585 L 615 640 L 412 640');g.sum(400,640);
    g.line(400,652,400,695);g.node('output','Updated stream',250,695,300,60,{architecturalRule:true,changed:true,sub:'alpha * x + beta * h'});
    g.text('Channel vectors [C] · shared across batch and token positions',400,780,{size:12,width:740});
    g.text('alpha^2 + beta^2 = 1, except when the floor is active',400,810,{size:12,width:740});
    g.description='u (self.gate) is the directly learned [C] parameter, not a function of the current token. Alpha and beta are derived [C] vectors, not independently learned parameters; both paths backpropagate to u. Temperature 0.3 and floor 0.001 are fixed. Both coefficients multiply [B, T, C] tensors elementwise, broadcasting over batch and token positions. Attention and MoE have independent u vectors in every layer. In code, alpha is sqrt(max(sigmoid(-s) * (1 + beta), 0.001)), algebraically equivalent to the expression shown.';
    g.note='TorchTitan initialization: beta_init = 1 / (2 * l), u_init = 0.3 * log(beta_init / (1 - beta_init)); decoder layer l = 1, ..., 62. Attention and MoE start at the same value per layer, with separate parameters. This describes the public training implementation. Like EDM2 MP-Sum (Eq. 88), squared coefficients sum to one, except when the Muse floor is active. Equal input variances and zero covariance give variance preservation; correlated branches can still change the norm. Code and paper links are in Diagram evidence; direct adoption of EDM2 is not established.';
    return g;
  }
  function museAttention(p) {
    const g=graph('Muse Spark · '+(p.attentionWindow?'local attention':'global attention'),1150);g.width=820;
    g.node('input','Pre-normalized input x',270,20,260,55);
    for(const [i,x] of [110,310,510,710].entries()) {
      g.path(`M 400 75 L 400 95 L ${x} 95 L ${x} 120`);
      g.node(['q','k','v','gate-proj'][i],['Q projection','K projection','V projection','Gate projection'][i],x-90,120,180,60,{sub:i===0?'128 heads * 64':i<3?'16 heads * 64':'8,192 -> 8,192'});
    }
    for(const [id,x] of [['q',110],['k',310]]) {
      g.line(x,180,x,215);g.node(id+'-norm','Gain-free RMSNorm',x-90,215,180,60,{normGain:'none',sub:id.toUpperCase()+' · per head'});
    }
    g.line(110,275,110,310);g.node('q-scale','Q * 5.473006',20,310,180,55);
    if(p.attentionWindow){
      g.line(110,365,110,400);g.line(310,275,310,400);
      for(const [id,x] of [['q',110],['k',310]])g.node(id+'-rope',id.toUpperCase()+' RoPE',x-90,400,180,55,{sub:'theta = 500,000'});
    }
    const qEnd=p.attentionWindow?455:365,kEnd=p.attentionWindow?455:275;
    g.path(`M 110 ${qEnd} L 110 490 L 210 490 L 210 520`);
    g.path(`M 310 ${kEnd} L 310 490 L 330 490 L 330 520`);
    g.node('scores','QK^T / sqrt(64)',70,520,400,55,{sub:p.attentionWindow?'After Q/K RoPE':'NoPE · no rotary operation'});
    g.line(270,575,270,605);g.node('mask','Causal mask',70,605,400,50,{sub:p.attentionWindow?'Sliding window: 2,048':'Full context'});
    g.line(270,655,270,685);g.node('softmax','Softmax',70,685,400,50,{activation:true});
    g.line(270,735,270,765);g.node('weighted','Attention weights * V',70,765,400,55);
    g.path('M 510 180 L 510 792 L 470 792');
    g.line(270,820,270,850);g.node('output-norm','Gain-free RMSNorm',70,850,400,60,{normGain:'none',sub:'Per-head context · before attention gate'});
    g.line(710,180,710,850);g.node('sigmoid','Sigmoid',620,850,180,60,{activation:true,sub:'Input-dependent gate'});
    g.path('M 270 910 L 270 980');g.path('M 710 910 L 710 992 L 282 992');g.sum(270,992,'*');
    g.line(270,1004,270,1040);g.node('out','Output projection',70,1040,400,60,{projection:{widths:[8192,8192]},sub:'8,192 -> 8,192'});
    g.description='The released code applies Q/K RMSNorm first, then the query multiplier, then optional RoPE. Causal attention uses an additional 1/sqrt(64) score scale. The result is normalized per head, multiplied by sigmoid(W_gate * input), and projected back to the residual width.';
    g.note='The attention gate depends on the input token. The residual gate in Overview instead uses a learned channel vector shared across tokens. Reference config: 46 SWA/RoPE layers and 16 global/NoPE layers; global positions are 2, 6, ..., 62.';
    return g;
  }
  function museMoe(p) {
    const g=graph('Muse Spark · normalized LatentMoE',1210);g.width=860;
    g.node('input','Normalized token x',275,20,310,55,{sub:'Full model width 8,192'});
    g.path('M 430 75 L 430 95 L 180 95 L 180 125');g.path('M 430 95 L 615 95 L 615 125');
    g.node('router','Router projection',30,125,300,55,{projection:{widths:[8192,256]},sub:'8,192 -> 256 · FP32'});
    g.line(180,180,180,210);g.node('router-scale','* 0.1767767',30,210,300,55,{changed:true,sub:'Router logits * 1 / sqrt(32)'});
    g.line(180,265,180,295);g.node('sigmoid','Sigmoid scores',30,295,300,50,{gate:true});
    g.line(180,345,180,375);g.node('select','Top-8(scores + bias)',30,375,300,65,{sub:'Correction bias affects selection only'});
    g.line(180,440,180,475);g.node('weights','Renormalize selected scores',30,475,300,75,{gate:true,sub:'Original scores / (sum + 1e-15) · * 1.0'});
    g.node('latent-down','Down projection',460,125,310,55,{projection:{widths:[8192,4096]},sub:'8,192 -> 4,096'});
    g.line(615,180,615,210);g.node('latent-norm','Zero-centered RMSNorm',460,210,310,65,{detail:'norm',normGain:'zero-centered',changed:true,sub:'Latent prenorm · width 4,096'});
    g.line(615,275,615,320);g.node('dispatch','Dispatch latent token',460,320,310,65,{sub:'SwiGLU · each expert hidden width 4,096'});
    routedExpertFanout(g,{active:8,total:256,y:640,input:{x:615,y:385},selection:{x:330,y:407,viaX:405},output:{x:320,y:925},postExpert:{label:'Input-scaled RMSNorm',normGain:'input-scaled',changed:true}});
    g.path('M 30 512 L 8 512 L 8 960 L 165 960',{dashed:true});
    g.node('combine','Weighted sum of 8 outputs',165,925,310,70,{sub:'Latent width 4,096 · no shared expert'});
    g.line(320,995,320,1035);g.node('latent-up','Up projection',165,1035,310,55,{projection:{widths:[4096,8192]},sub:'4,096 -> 8,192'});
    g.line(320,1090,320,1130);g.node('output','MoE branch output',165,1130,310,65,{sub:'Input-scaled postnorm + residual gate in Overview'});
    g.description='Routing reads the full-width input while experts process the projected, normalized latent token. Each selected expert is normalized before routing weights are applied. The weighted sum is projected back to the model width. The router uses the same scalar as the LM logits, at a separate location.';
    g.note='No shared expert. Correction bias changes top-k selection only; combination weights use the original sigmoid scores. The outer MoE post-norm is separate from the per-expert post-norm shown here.';
    return g;
  }
  function museExpert(p) {
    const g=graph('Muse Spark · one normalized expert',810);g.width=520;
    g.node('input','Normalized latent input',110,20,300,55,{sub:'Width 4,096'});
    g.path('M 260 75 L 260 95 L 130 95 L 130 125');g.path('M 260 95 L 390 95 L 390 125');
    g.node('up','Up projection',20,125,220,55,{projection:{widths:[4096,4096]},sub:'4,096 -> 4,096'});g.node('gate','Gate projection',280,125,220,55,{projection:{widths:[4096,4096]},sub:'4,096 -> 4,096'});
    g.line(390,180,390,215);g.node('activation','SiLU',280,215,220,50,{activation:true});
    g.path('M 130 180 L 130 310 L 248 310');g.path('M 390 265 L 390 310 L 272 310');g.sum(260,310,'*');
    g.line(260,322,260,360);g.node('down','Down projection',110,360,300,55,{projection:{widths:[4096,4096]},sub:'4,096 -> 4,096'});
    g.line(260,415,260,450);g.node('gain','* (1 + W_g)',110,450,300,55,{changed:true,sub:'Input scaling before normalization'});
    g.line(260,505,260,540);g.node('norm','Gain-free RMSNorm',110,540,300,55,{normGain:'none',changed:true,sub:'After input scaling · eps = 1e-8'});
    g.line(260,595,260,635);g.node('weight','* selected routing weight',110,635,300,55);
    g.line(260,690,260,725);g.node('output','Add to latent weighted sum',110,725,300,55);
    g.description='SwiGLU uses two input projections, SiLU on the gate branch, elementwise multiplication, then a down projection. The channel gain followed by gain-free RMSNorm implements input-scaled RMSNorm: rms(x * (1 + W_g)). This happens before the routing weight is applied.';
    g.note='The reference implementation stores one post-expert norm gain shared across the experts in a MoE layer. The combined output is up-projected to width 8,192, then separately post-normalized before the outer residual gate.';
    return g;
  }
  function museNorm(p) {
    const g=graph('Muse Spark · normalization order',650);g.width=810;
    const columns=[
      {x:140,title:'Zero-centered prenorm',ops:[['Gain-free RMSNorm','Attention / MoE / latent input'],['* (1 + W_g)','Learned channel offset W_g']]},
      {x:405,title:'Gain-free attention postnorm',ops:[['Gain-free RMSNorm','Full-width attention output'],['No learned gain','Output goes to residual gate']]},
      {x:670,title:'Input-scaled postnorm',ops:[['* (1 + W_g)','MoE / each expert output'],['Gain-free RMSNorm','Normalize after input scaling']]}
    ];
    for(const [i,c] of columns.entries()) {
      g.text(c.title,c.x,35,{size:12,width:250});
      g.node('input'+i,'Input x',c.x-115,85,230,50);
      c.ops.forEach(([label,sub],j)=>{const y=195+j*125;g.line(c.x,j?260:135,c.x,y);g.node('op'+i+'-'+j,label,c.x-115,y,230,65,{sub,changed:i!==1});});
      g.line(c.x,385,c.x,445);g.node('output'+i,'Output',c.x-115,445,230,50);
    }
    g.text('Embedding, Q/K and per-head attention output: gain-free RMSNorm, eps = 1e-5',405,555,{size:11,width:760});
    g.text('Final decoder norm: RMSNorm -> learned gain, eps = 1e-5',405,610,{size:11,width:760});
    g.description='Attention, MoE and latent prenorm each compute rms(x) * (1 + W_g), with separate learned channel gains. Zero-centered refers to the offset W_g in the gain. MoE and per-expert postnorm instead compute rms(x * (1 + W_g)): scale channels first, then normalize. Attention postnorm computes rms(x) without a learned gain.';
    g.note='RMSNorm computes x / sqrt(mean(x^2) + eps). The input-scaled implementation rounds the scaled tensor to the input dtype before the FP32 norm. Per-head attention output normalization is separate from the full-width attention post-norm.';
    return g;
  }
  function museHead(p) {
    const g=graph('Muse Spark · LM output scaling',700);g.width=520;
    const rows=[
      ['input','Final decoder state','Width 8,192',false],
      ['norm','Learned-gain RMSNorm','Learned channel gain W_g',false],
      ['head','LM head','Untied · 8,192 -> 202,048',false],
      ['scale','* 0.1767766953','1 / sqrt(8,192 / 256) = 1 / sqrt(32)',false],
      ['softcap','20 * tanh(z / 20)','z = LM logits * output multiplier',true],
      ['output','Output logits','Softcapped at +/-20',false]
    ];
    rows.forEach(([id,label,sub,activation],i)=>{const y=20+i*110;g.node(id,label,60,y,400,70,{sub,activation,changed:id==='scale'});if(i<rows.length-1)g.line(260,y+70,260,y+110);});
    g.description='The multiplier acts after the LM head and before tanh softcapping. The effective formula is 20 * tanh((W_head * final_norm(h)) * 0.1767766953 / 20).';
    g.note='NeMo MetaP computes 1 / sqrt(8,192 / 256) = 1 / sqrt(32). This may scale from a small width-256 proxy to the width-8,192 target, similar in spirit to muP; the actual proxy setup is not confirmed.';
    return g;
  }
  // K3 Fig. 2 (p. 3) and Fig. 4 (p. 7): https://arxiv.org/pdf/2607.24653v2
  // K3.1 Pro keeps the depth, KDA and expert paths. Each former MLA layer
  // gains its own indexer per https://huggingface.co/moonshotai/Kimi-K3.1-Pro
  const kimiFamily=p=>p.decoderVariant==='kimik3'||p.decoderVariant==='kimik31';
  const kimiName=p=>p.decoderVariant==='kimik31'?'Kimi K3.1 Pro':'Kimi K3';
  function kimiOverview(p) {
    const first=p.id==='dense',g=graph(kimiName(p)+' · block attention residuals',1290);g.width=880;
    const sparse=p.attention==='DSA',mixer=sparse?'Gated DSA':p.attention==='MLA'?'Gated MLA':'Kimi Delta Attention';
    const mixerSub=sparse?'Top 2,048 · sparse MLA · NoPE':p.attention==='MLA'?'Global causal · NoPE':'Q/K/V ShortConv · NoPE';
    const rail=160,branch=440;
    g.node('embedding','Token embedding',30,20,260,55,{sub:'Width 7,168 · untied head'});
    g.path('M 160 75 L 160 95 L 732 95 L 732 120',{flow:'store-embedding',tone:'blue'});
    g.node('depth-bank','Stored depth sources',610,120,245,85,{sub:first?'Embedding only at layer 1':'Embedding + available block sums',detail:'attnres',changed:true});
    g.node('block-input',first?'Start with an empty sum':'Current block sum',30,150,260,70,{sub:first?'Layer 1 · embedding is stored separately':'Outputs accumulated in this block'});
    g.frame(12,240,580,670);
    g.text(p.label||'Representative layer',305,238,{size:10,width:540});
    g.stream(rail,first?550:220,885,{label:false});
    for(const [i,read,normY,opY,write] of [[0,292,350,435,550],[1,637,695,780,885]]){
      g.node('attnres'+i,first&&!i?'Read embedding':'Block AttnRes',310,read-32,260,65,{detail:i?'attnres-mlp':'attnres',changed:!first||!!i,sub:first&&!i?'One source · no depth mixing':i?'Read updated block sum':'Select inputs across depth'});
      if(!first||i)g.line(rail,read,310,read,{flow:'read-current-'+i});
      g.path(`M 732 205 L 840 220 L 840 ${read} L 570 ${read}`,{flow:'read-depth-'+i,tone:'blue'});
      if(first&&!i)g.text('Embedding only',217,292,{size:10,width:160});
      g.line(branch,read+33,branch,normY);
      g.node('norm'+i,'RMSNorm',310,normY,260,50,{sub:'Pre-norm for this sublayer'});
      g.line(branch,normY+50,branch,opY);
      g.node(i?'ffn':'attention',i?(first?'Dense SiTU-GLU':'Stable LatentMoE'):mixer,310,opY,260,80,{detail:i?(first?'mlp':'moe'):'attention',changed:!i||!first,sub:i?(first?'First FFN · hidden 33,792':'16/896 routed + 2 shared'):mixerSub});
      g.path(`M ${branch} ${opY+80} L ${branch} ${write} L ${rail+12} ${write}`,{flow:'write-'+i});
      g.sum(rail,write,'+',true);
    }
    g.text('Add outputs to the block sum',160,595,{size:10,width:270});
    g.line(rail,885,rail,930,{flow:'continue-block'});
    g.node('block-end','Continue within block',30,930,260,60,{detail:'attnres',sub:'Store / reset only at a block boundary'});
    g.text('7 * 12 layers + 1 * 9 layers',610,953,{size:12,width:430});
    g.text('After all 93 layers',440,1025,{size:12,width:700});
    g.node('all-sources','Embedding + 8 block sums',610,1050,245,65,{detail:'attnres',changed:true,sub:'9 sources at the final read'});
    g.node('final-attnres','Final Block AttnRes',30,1050,260,65,{detail:'attnres-final',changed:true,sub:'Learned final depth weighting'});
    g.line(610,1082,290,1082,{flow:'final-depth-read',tone:'blue'});
    g.line(rail,1115,rail,1150);
    g.node('finalnorm','Final RMSNorm',30,1150,260,45);
    g.line(rail,1195,rail,1225);g.node('head','LM head',30,1225,260,45,{projection:{widths:[7168,163840]},sub:'7,168 -> 163,840'});
    g.forwardDependencies=[['embedding','block-input'],['block-end','all-sources']];
    g.description='Orange flow accumulates sublayer outputs within one AttnRes block. Each sublayer reads a learned mixture of the stored depth sources and the current partial sum, then applies its own RMSNorm. The mixture is not added back as the residual. A separate final AttnRes read precedes the final norm and LM head.';
    const fourth=p.decoderVariant==='kimik31'?'gated DSA':'gated MLA';
    g.note=`93 layers: (KDA, KDA, KDA, ${fourth}) * 23, then one ${fourth}. AttnRes groups span 12 decoder layers, independently of the 4-layer attention pattern. First FFN dense; layers 2-93 use LatentMoE. The source bank is retained across groups; the orange sum resets at group boundaries.`;
    return g;
  }
  // Fig. 2 and Eqs. 8–10 of the K3 report. Only draw sources present at this read.
  function k3Detail(c,modelName){
    const {layer,first,block,completed,final,partial,mlp,direct,count,size,op,n}=c;
    const g=graph(modelName+' · '+(final?'final depth read':'L'+layer+' · '+op+' read'),direct?530:final?850:970);
    g.width=800;
    const branch=(mlp?'M':'A')+layer;
    const inputs=[['source0','Token embedding','e']];
    if(completed)inputs.push(['source1',completed===1?'Completed block':'Completed blocks',completed===1?'B1':'B1 through B'+completed]);
    if(partial)inputs.push(['source2','Partial sum P',count+(count===1?' output':' outputs')+' since L'+first]);
    for(const [i,[id,name,sub]] of inputs.entries()){
      const x=400+(i-(inputs.length-1)/2)*258;
      g.node(id,name,x-118,16,236,66,{sub,changed:id!=='source2'});
      if(!direct)g.path(`M ${x} 82 L ${x} 106 L 400 106 L 400 137`);
    }
    if(!direct){
      g.node('sources','Stack values V',245,137,310,60,{sub:n+' sources × 7,168 channels'});
      for(const x of [200,600])g.path(`M 400 197 L 400 223 L ${x} 223 L ${x} 248`);
      g.node('keys','rmsnorm per source',38,248,324,60,{sub:'Keys only · learned gain'});
      g.node('values','Original values V',438,248,324,60,{sub:'Preserve each source’s magnitude'});
      g.line(200,308,200,342);
      const parameter='w'+(final?'out':branch);
      g.node('depth-query','Learned query',396,342,179,60,{depthQuery:true,sub:parameter+' · [7,168]'});
      g.line(396,372,362,372);
      g.node('query','Depth score',38,342,324,60,{sub:'sᵢ = '+parameter+' · Kᵢ',changed:true});
      g.line(200,402,200,436);
      g.node('weights','Softmax across depth',38,436,324,60,{sub:'α = softmax(s) · '+n+' weights',activation:true});
      g.path('M 200 496 L 200 525 L 400 525 L 400 555');
      g.path('M 600 308 L 600 525 L 400 525');
      g.node('mixture','Weighted sum of V',245,555,310,60,{sub:'r = Σᵢ αᵢ Vᵢ',changed:true});
    }
    const y=direct?126:652;
    g.line(400,direct?82:615,400,y);
    g.node('pre-norm',final?'Final rmsnorm':'Sublayer rmsnorm',245,y,310,60,{sub:direct?'Read e directly':'Normalize r after mixing'});
    g.line(400,y+60,400,y+94);
    g.node('sublayer',op,245,y+94,310,64,{detail:final?null:mlp?(layer===1?'mlp':'moe'):'attention',
      sub:final?'Output logits':mlp?'Output '+branch:'One input for Q, K and V'});
    if(!final){
      g.line(400,y+158,400,y+200);
      const save=count+1===size;
      const nextRead=mlp?'L'+(layer+1)+' A':'L'+layer+' M';
      g.node('write',save?'Save B'+block:partial?'Update partial sum':'Start B'+block,245,y+200,310,66,
        {sub:(save?'B'+block+' = ':'')+'P′ = '+(partial?'P + ':'')+branch+(save?'':' → '+nextRead)});
      if(partial){
        const x=400+(inputs.length-1)*129;
        g.path(`M ${x+118} 49 L 788 49 L 788 ${y+233} L 555 ${y+233}`,{tone:'orange'});
        g.text('Carry P',708,y+213,{size:12,width:112});
      }
    }
    g.description=direct?'The first attention layer reads the embedding directly. Its output starts the first block sum.':
      'At a single token position, a learned query scores normalized keys. The resulting depth weights mix the original source vectors.';
    g.note=final?'The last block contains nine layers. All eight blocks and the embedding enter the final read.':
      'A is the token mixer output and M is the FFN or MoE output. Only those outputs accumulate in P.';
    return g;
  }

  function kimiAttnRes(p,read='attention') {
    if(p.k3Read)return k3Detail(p.k3Read,kimiName(p));
    const g=graph(kimiName(p)+' · selective reads across depth',1070);g.width=880;
    for(const [i,x,label,sub] of [[0,15,'Embedding e','Always available'],[1,310,'Completed block sums','b1, ..., b(n-1)'],[2,605,'Current partial sum','b_n · omit when empty']]){
      g.node('source'+i,label,x,25,250,75,{sub,changed:i!==2});
      g.path(`M ${x+125} 100 L ${x+125} 140 L 435 140 L 435 180`);
    }
    g.node('sources','Stack source vectors V',265,180,340,65,{sub:'Each token has its own source vectors'});
    g.path('M 435 245 L 435 270 L 225 270 L 225 310');g.path('M 435 270 L 665 270 L 665 310');
    g.node('keys','RMSNorm on each source',65,310,320,60,{sub:'Keys only · scale + eps 1e-5'});
    g.node('values','Original source values',505,310,320,60,{sub:'Values stay unnormalized'});
    g.line(225,370,225,410);g.node('query','Dot with learned w',65,410,320,60,{sub:'Separate pseudo-query per sublayer',changed:true});
    g.line(225,470,225,510);g.node('weights','Softmax across depth',65,510,320,55,{sub:'Token-dependent source weights',activation:true});
    g.path('M 225 565 L 225 630 L 435 630 L 435 665');g.path('M 665 370 L 665 630 L 435 630');
    g.node('mixture','Weighted sum of V',265,665,340,65,{sub:'h = sum_i alpha_i * V_i',changed:true});
    g.line(435,730,435,765);g.node('pre-norm','Sublayer RMSNorm',265,765,340,55,{sub:'A separate norm after the depth read'});
    g.line(435,820,435,855);g.node('sublayer',read==='final'?'LM head':read==='mlp'?(p.moe?'LatentMoE':'Dense FFN'):'Shared input to Q / K / V',265,855,340,55,{detail:read==='final'?null:read==='mlp'?(p.moe?'moe':'mlp'):'attention',sub:read==='final'?'One final depth mixture':read==='mlp'?'Only the FFN output updates b_n':'One mixture feeds all attention projections'});
    if(read==='final'){g.nodes.find(n=>n.id==='pre-norm').label='Final RMSNorm';g.nodes.find(n=>n.id==='source2').label='Final block sum';}
    g.text('Block boundary: save the completed sum, then start the new sum with its first attention output.',440,965,{size:11,width:800});
    g.text('Final read: embedding + all 8 block sums -> final RMSNorm -> LM head.',440,1030,{size:11,width:800});
    g.description='This attention runs over depth sources at the same token position, not over sequence positions. The learned pseudo-query is static; its scores and softmax weights depend on each token. Source values are not normalized. Attention and FFN have separate depth selectors, as does the final output.';
    g.note='Blocks are layers 1-12, 13-24, 25-36, 37-48, 49-60, 61-72, 73-84 and 85-93. At the first layer, the attention input is the embedding itself. No empty block or duplicate completed sum is included in a source list.';
    return g;
  }
  function kimiKda(p) {
    const g=graph(kimiName(p)+' · KDA paths and gates',1140);g.width=1000;
    g.node('input','Normalized sublayer input x',290,20,420,60,{sub:'Width 7,168'});
    g.path('M 500 80 L 500 100 L 975 100 L 975 760');
    for(const [i,x,key] of [[0,20,'q'],[1,215,'k'],[2,410,'v']]){
      const c=x+85;g.path(`M 500 100 L ${c} 100 L ${c} 135`);
      g.node(key+'-proj',key.toUpperCase()+' projection',x,135,170,60,{projection:{widths:[7168,12288]},sub:'7,168 -> 12,288'});
      g.line(c,195,c,235);g.node(key+'-conv','ShortConv',x,235,170,60,{detail:'shortconv',sub:'Depthwise · kernel 4',changed:true});
      g.line(c,295,c,330);g.node(key+'-silu','SiLU',x,330,170,45,{activation:true});
      if(i<2){g.line(c,375,c,415);g.node(key+'-l2','L2 norm',x,415,170,45,{sub:'Per 128-dim head'});}
      g.line(c,i<2?460:375,c,560);
    }
    g.path('M 975 170 L 940 170');g.node('decay-proj','Decay projection + bias',640,135,300,70,{projection:{widths:[7168,128,12288]},sub:'7,168 -> 128 -> 12,288; z'});
    g.line(790,205,790,245);g.node('decay','-5 * sigmoid(exp(A) * z)',640,245,300,75,{sub:'Bounded log-decay g',activation:true});
    g.line(790,320,790,365);g.node('retention','alpha = exp(g)',640,365,300,55,{sub:'One retention factor per key channel'});
    g.path('M 790 420 L 615 440 L 615 590 L 580 590');
    g.path('M 975 495 L 940 495');g.node('beta-proj','Write-strength projection',640,460,300,65,{projection:{widths:[7168,96]},sub:'7,168 -> 96'});
    g.line(790,525,790,555);g.node('beta','Sigmoid',640,555,300,45,{sub:'beta · one per head',activation:true});
    g.path('M 790 600 L 790 635 L 580 635');
    g.node('state','Gated delta-rule recurrence',50,560,530,95,{detail:'kda-state',sub:'96 heads · state per head 128 * 128',changed:true});
    g.line(315,655,315,730);g.node('output-norm','Head-wise RMSNorm',150,730,330,65,{sub:'Normalize each 128-dim output'});
    g.path('M 975 760 L 940 760');g.node('output-gate-proj','Full-rank gate projection',640,730,300,65,{projection:{widths:[7168,12288]},sub:'7,168 -> 12,288'});
    g.line(790,795,790,835);g.node('output-gate','Sigmoid',640,835,300,45,{sub:'Input-dependent channel gate',activation:true});
    g.line(315,795,315,878);g.path('M 790 880 L 790 890 L 327 890');g.sum(315,890,'*');
    g.line(315,902,315,950);g.node('output-proj','Output projection',150,950,330,65,{projection:{widths:[12288,7168]},sub:'12,288 -> 7,168'});
    g.line(315,1015,315,1060);g.node('output','Add to current block sum',150,1060,330,60);
    g.description='Separate Q/K/V projections each feed a causal depthwise ShortConv and SiLU. Q and K are then L2-normalized. Channel-wise alpha and per-head beta control the recurrent update. A third, full-rank sigmoid gate acts after head-wise output RMSNorm and before the output projection.';
    g.note='KDA uses NoPE. The diagram shows SiLU after ShortConv, L2 normalization of Q and K, bounded decay and the sigmoid for beta. Click ShortConv or the recurrent state for details.';
    return g;
  }
  function kimiShortConv(p) {
    const g=graph(kimiName(p)+' · causal depthwise ShortConv',690);g.width=840;
    const taps=['t - 3','t - 2','t - 1','t'];
    for(let i=0;i<4;i++){
      const x=20+i*205,c=x+85;
      g.node('tap'+i,'z['+taps[i]+', c]',x,45,170,60,{sub:'Projected Q, K or V'});
      g.line(c,105,c,170);g.node('weight'+i,'* kernel weight',x,170,170,55,{sub:'Same channel c'});
      g.path(`M ${c} 225 L ${c} 285 L 412 285 L 412 325`);
    }
    g.node('sum','Sum four causal taps',242,325,340,60,{sub:'No mixing across channels'});
    g.line(412,385,412,425);g.node('silu','SiLU',242,425,340,50,{activation:true});
    g.line(412,475,412,515);g.node('output','Q/K -> L2 norm; V -> state',242,515,340,70,{normalization:false,sub:'Independent kernels for Q, K and V'});
    g.description='A kernel-4 depthwise convolution mixes the current projected token with its three predecessors. Each channel has its own learned kernel. Q, K and V use separate modules; no output residual branch is added inside this ShortConv.';
    g.note='The convolution provides local sequence mixing before the KDA recurrence. Past taps come from the causal convolution cache during decoding; sequence starts are padded. This is not the attention-output / FFN-output ShortConv used by Inkling.';
    return g;
  }
  function deltaRuleState(modelName) {
    const g=graph(modelName+' · one-head delta-rule update',980);g.width=880;
    g.node('previous','Previous state S_prev',30,25,350,65,{sub:'128 key channels * 128 value channels'});
    g.node('alpha','Channel retention alpha',500,25,350,65,{sub:'exp(-5 * sigmoid(exp(A) * z))'});
    g.path('M 205 90 L 205 140 L 440 140 L 440 180');g.path('M 675 90 L 675 140 L 440 140');
    g.node('decayed','S_bar = diag(alpha) * S_prev',220,180,440,70,{sub:'Decay the previous state'});
    g.line(440,250,440,305);g.node('prediction','Read the old prediction',220,305,440,65,{sub:'prediction = transpose(S_bar) * k'});
    g.line(440,370,440,425);g.node('delta','Compute the correction',220,425,440,70,{sub:'delta = beta * (v - prediction)'});
    g.line(440,495,440,550);g.node('update','S = S_bar + k * transpose(delta)',220,550,440,75,{sub:'Rank-one write to the decayed state',changed:true});
    g.path('M 660 215 L 790 215 L 790 587 L 660 587',{dashed:true});
    g.line(440,625,440,690);g.node('read','o = transpose(S) * q',220,690,440,65,{sub:'Read after the current-token update'});
    g.path('M 660 587 L 835 587 L 835 800 L 660 800');g.node('next','Carry S to the next token',220,775,440,55);
    g.text(modelName==='GLM-5.3-Flash'?'q = L2Norm(Q) / √128 · k = L2Norm(K) · one sigmoid β per head':'Q and K are L2-normalized; beta is a sigmoid scalar per head.',440,900,{size:11,width:800});
    g.description='The state predicts a value for the current key after channelwise decay. Only the remaining error enters the beta-scaled update. A perfect prediction gives a zero write.';
    g.note=modelName==='GLM-5.3-Flash'?'The GLM5-Next recurrence applies channel decay before predicting the value. It reads the corrected state with the scaled query.':'Single-head recurrence follows the report equation convention. Training and prefill process chunks of tokens. Single-token decoding uses the equivalent recurrence. State tensor transposes in the implementation do not change this computation.';
    return g;
  }
  function kimiMla() {
    const g=graph('Kimi K3 · gated MLA without RoPE',1330);g.width=1000;
    g.node('input','Normalized sublayer input x',330,20,400,60,{sub:'Width 7,168'});
    g.path('M 530 80 L 530 100 L 140 100 L 140 135');g.line(530,100,530,135);
    g.path('M 530 100 L 985 100 L 985 870 L 960 870');
    g.node('q-down','Q down projection',20,135,240,60,{projection:{widths:[7168,1536]},sub:'7,168 -> 1,536'});
    g.line(140,195,140,235);g.node('q-norm','Q latent RMSNorm',20,235,240,55,{sub:'Normalize rank-1,536 latent'});
    g.line(140,290,140,330);g.node('q-up','Q up projection',20,330,240,60,{projection:{widths:[1536,18432]},sub:'1,536 -> 96 * 192'});
    g.line(140,390,140,435);g.node('q','Q per head',20,435,240,60,{sub:'128 + 64 dims · no rotation'});
    g.node('kv-down','KV down projection',330,135,400,60,{projection:{widths:[7168,576]},sub:'7,168 -> 512 + 64'});
    g.path('M 530 195 L 530 215 L 475 215 L 475 245');g.path('M 530 215 L 835 215 L 835 245');
    g.node('kv-latent','Compressed KV',350,245,250,55,{sub:'512 dims'});
    g.node('k-shared','Shared K component',700,245,270,60,{sub:'64 dims · no rotation'});
    g.line(475,300,475,340);g.node('kv-norm','KV latent RMSNorm',350,340,250,55,{sub:'Normalize rank-512 latent'});
    g.line(475,395,475,435);g.node('kv-up','KV up projection',350,435,250,65,{projection:{widths:[512,24576]},sub:'512 -> 96 * (128 + 128)'});
    g.path('M 475 500 L 475 520 L 415 520 L 415 555');g.path('M 475 520 L 635 520 L 635 555');
    g.node('k-content','K content',330,555,170,60,{sub:'128 dims / head'});
    g.node('v','V',550,555,170,60,{sub:'128 dims / head'});
    g.line(415,615,415,660);g.path('M 835 305 L 835 625 L 540 625 L 540 690');
    g.node('k','Concatenate K',330,660,210,65,{sub:'128 + shared 64 = 192'});
    g.line(140,495,140,790);g.line(415,725,415,790);
    g.node('scores','QK scores + causal mask',100,790,390,70,{sub:'Scale by 1 / sqrt(192)'});
    kimiGatedReadout(g,0);
    g.description='The released code normalizes the compressed Q and KV latents before their up-projections. It retains a separate shared 64-dimensional key component but applies no RoPE. The channel-wise sigmoid gate multiplies the global attention output before its output projection.';
    g.note='Code-specific expansion of the report\'s Gated MLA. Q/K head width is 192, V width is 128; a legacy rope-dimension config field does not mean RoPE is used. Unlike KDA, this MLA has no per-head output RMSNorm or ShortConv. The two latent norms are not additional head-wise Q/K norms.';
    return g;
  }
  function kimiGatedReadout(g,dy) {
    g.line(295,860+dy,295,890+dy);g.node('softmax','Softmax',100,890+dy,390,50,{activation:true});
    g.line(295,940+dy,295,980+dy);g.node('weighted','Weighted sum of V',100,980+dy,390,70,{sub:'96 * 128 output channels'});
    g.path(`M 635 ${615+dy} L 635 ${1015+dy} L 490 ${1015+dy}`);
    g.node('gate-proj','Full-rank gate projection',700,840+dy,260,65,{projection:{widths:[7168,12288]},sub:'7,168 -> 12,288'});
    g.line(830,905+dy,830,960+dy);g.node('gate','Sigmoid',700,960+dy,260,50,{sub:'One gate per output channel',activation:true});
    g.line(295,1050+dy,295,1088+dy);g.path(`M 830 ${1010+dy} L 830 ${1100+dy} L 307 ${1100+dy}`);g.sum(295,1100+dy,'*');
    g.line(295,1112+dy,295,1160+dy);g.node('output-proj','Output projection',100,1160+dy,390,65,{projection:{widths:[12288,7168]},sub:'12,288 -> 7,168'});
    g.line(295,1225+dy,295,1260+dy);g.node('output','Add to current block sum',100,1260+dy,390,55);
  }
  // Selection topology: DeepSeek-V3.2 Fig. 2 (p. 4), https://arxiv.org/pdf/2512.02556#page=4.
  // K3.1-specific projection sources, norms, no RoPE and output gate:
  // https://github.com/vllm-project/vllm/blob/1491f68cfca1b9133ca863a9d885ca8763be23cc/vllm/models/kimi_k3/nvidia/dsa.py
  function kimiDsa(p) {
    const g=graph(kimiName(p)+' · gated DSA',1550);g.width=1000;
    const count=(p.indexTopK??2048).toLocaleString('en-US');
    const detail='dsa-indexer';
    g.node('input','Normalized sublayer input x',330,20,400,60,{sub:'Width 7,168'});
    g.path('M 530 80 L 530 100 L 140 100 L 140 135');
    g.path('M 530 100 L 985 100 L 985 1090 L 960 1090');
    g.line(790,100,790,135);
    g.node('q-down','Q down projection',20,135,240,60,{projection:{widths:[7168,1536]},sub:'7,168 -> 1,536'});
    g.line(140,195,140,235);g.node('q-norm','Q latent rmsnorm',20,235,240,55,{sub:'Normalize rank-1,536 latent'});
    g.line(140,290,140,330);g.node('q-up','Q up projection',20,330,240,65,{projection:{widths:[1536,18432]},sub:'1,536 -> 96 * 192'});
    g.line(140,395,140,435);g.node('q','Q per head',20,435,240,65);
    g.node('kv-down','KV down projection',620,135,340,60,{projection:{widths:[7168,576]},sub:'7,168 -> 512 + 64'});
    g.path('M 790 195 L 790 215 L 700 215 L 700 235');g.path('M 790 215 L 880 215 L 880 235');
    g.node('kv-latent','Compressed KV',620,235,160,55,{sub:'512 dims'});
    g.node('k-shared','Shared K component',800,235,160,55,{sub:'64 dims · no rotation'});
    g.line(700,290,700,330);g.node('kv-norm','KV latent rmsnorm',598,330,204,65,{sub:'512 dims'});
    g.line(700,395,700,435);g.line(880,290,880,435);
    g.node('cache','MLA cache',620,435,340,65,{sub:'512 + 64 per position · NoPE'});
    g.line(430,100,430,330);g.path('M 140 310 L 300 310 L 300 362 L 320 362');
    g.node('indexer','DSA indexer',320,330,240,65,{detail,changed:true,sub:'32 heads · one score per token'});
    g.line(440,395,440,435);g.node('topk','Top '+count,320,435,240,65,{detail,changed:true,sub:'Causal position IDs per query'});
    g.line(440,500,440,545,{tone:'blue',dashed:true});g.line(790,500,790,545);
    g.node('selected','Gather selected KV entries',320,545,535,70,{detail,changed:true,sub:'Same k positions for all 96 heads · keep 512 + 64'});
    g.line(475,615,475,655);g.node('kv-up','KV up projection',350,655,250,65,{projection:{widths:[512,24576]},tokenAxis:'k',sub:'512 -> 96 * (128 + 128)'});
    g.path('M 475 720 L 475 740 L 415 740 L 415 775');g.path('M 475 740 L 635 740 L 635 775');
    g.node('k-content','K content',330,775,170,60,{sub:'128 dims / head'});
    g.node('v','V',550,775,170,60,{sub:'128 dims / head'});
    g.line(415,835,415,880);g.path('M 340 615 L 340 635 L 293 635 L 293 910 L 330 910');
    g.text('Shared K · 64',218,806,{size:12,width:134});
    g.node('k','Concatenate K',330,880,210,65);
    g.line(140,500,140,1010);g.line(415,945,415,1010);
    g.node('scores','QK scores over selected positions',100,1010,390,70,{sub:'Scale by 1 / sqrt(192)'});
    kimiGatedReadout(g,220);
    g.description='The indexer ranks causal positions. Its top-k IDs select whole MLA cache entries, including the shared key channels. The 96 attention heads then compute their own scores and softmax weights over those positions.';
    g.note='Logical expansion for one query. All 24 gated DSA layers select independently. Both the main path and indexer use NoPE. The output gate still acts before the output projection.';
    return g;
  }
  function kimiDsaIndexer(p) {
    const g=graph(kimiName(p)+' · DSA indexer',1100);g.width=960;
    const h=p.indexHeads??32,d=p.indexHeadDim??128,k=p.indexTopK??2048;
    const top=k.toLocaleString('en-US');
    g.node('q-norm','Normalized Q latent',20,26,280,64,{sub:'[B, T, 1536] · shared with main Q'});
    g.node('input','Normalized sublayer input x',386,26,460,64,{sub:'[B, T, 7168]'});
    g.line(160,90,160,150);g.path('M 616 90 L 616 120 L 480 120 L 480 150');g.path('M 616 120 L 800 120 L 800 150');
    g.node('index-q','Index Q projection',20,150,280,72,{projection:{widths:[p.qRank,h*d]},changed:true});
    g.node('index-k','Index K projection',340,150,280,72,{projection:{widths:[p.hiddenSize,d]},changed:true});
    g.node('index-weights','Head-weight projection',660,150,280,72,{projection:{widths:[p.hiddenSize,h]},changed:true});
    g.line(160,222,160,263);g.line(480,222,480,263);g.line(800,222,800,263);
    g.node('split','Split heads',20,263,280,66,{sub:`[B, ${h}, T, ${d}] · NoPE`,tensorOperation:true});
    g.node('key-norm','LayerNorm',340,263,280,66,{sub:'Per token · learned gain and bias'});
    g.node('weight','Per-query weights',660,263,280,66,{sub:`[B, T, ${h}] · one per index head`});
    g.line(480,329,480,370);g.node('key-cache','Index key cache',340,370,280,66,{sub:`[B, S, ${d}] · one shared key`});
    g.line(160,329,160,479);g.line(480,436,480,479);
    g.node('dot','ReLU(Q[i] · K[j] / √'+d+')',74,479,496,68,{sub:`[B, ${h}, T, S] · logical scores before reduction`,activation:true});
    g.line(322,547,322,595);g.line(800,329,800,595);
    g.node('reduce','Weighted sum over index heads / √'+h,174,595,677,72,{sub:'[B, T, S] · rank only positions j ≤ i',changed:true});
    g.line(512,667,512,715);g.node('topk','Top '+top+' causal positions',274,715,476,74,{sub:'[B, T, k] · k = min(visible positions, '+top+')',changed:true});
    g.line(512,789,512,859,{tone:'blue',dashed:true});
    g.node('cache','MLA cache',20,856,304,80,{sub:'[B, S, 576] · 512 latent + 64 key'});
    g.line(324,896,398,896);
    g.node('selected','Gather by ID',398,859,444,74,{sub:'[B, T, k, 576] · shared across attention heads',changed:true});
    g.line(620,933,620,979);
    g.node('output','Sparse MLA',398,979,444,74,{sub:'Compute new attention weights over k entries'});
    g.description='The indexer shares the 1,536-channel Q latent with the main attention path. A separate projection of x supplies one index key and 32 mixing weights. The indexer returns position IDs. Sparse MLA uses those IDs to read the main cache.';
    g.note='T counts queries, S counts cached positions. The indexer scores all causal candidates. The top-k cap applies to main attention. Shapes show logical axes and omit any implementation-specific packing.';
    return g;
  }
  function kimiMoe(p) {
    const g=graph(kimiName(p)+' · normalized LatentMoE',1250);g.width=860;
    g.node('input','Normalized FFN input x',240,20,380,60,{sub:'Full model width 7,168'});
    g.path('M 430 80 L 430 105 L 170 105 L 170 145');g.path('M 430 105 L 615 105 L 615 145');
    g.node('router','Router projection',30,145,280,60,{projection:{widths:[7168,896]},sub:'7,168 -> 896'});
    g.line(170,205,170,245);g.node('scores','Sigmoid scores',30,245,280,55,{gate:true});
    g.line(170,300,170,340);g.node('selection','Top-16(scores + bias)',30,340,280,70,{changed:true,sub:p.decoderVariant==='kimik31'?'Bias affects selection only':'Quantile balancing · choice only'});
    g.line(170,410,170,455);g.node('weights','Normalize selected scores',30,455,280,70,{gate:true,sub:'Original scores; sum to 1'});
    g.path('M 30 272 L 8 272 L 8 490 L 30 490');
    g.node('down','Latent down projection',460,145,310,65,{projection:{widths:[7168,3584]},sub:'7,168 -> 3,584',changed:true});
    g.line(615,210,615,250);g.node('token','Latent token',460,250,310,70,{sub:'SiTU-GLU · each expert hidden width 3,072'});
    routedExpertFanout(g,{active:16,total:896,y:620,input:{x:615,y:320},selection:{x:310,y:375,viaX:405},output:{x:320,y:815},changed:true});
    g.path('M 30 505 L 18 505 L 18 850 L 165 850',{dashed:true});
    g.node('weighted','Weighted expert sum',165,815,310,70,{sub:'Still in the 3,584-dim latent'});
    g.line(320,885,320,925);g.node('latent-norm','RMSNorm',165,925,310,55,{sub:'Normalize the aggregate',changed:true});
    g.line(320,980,320,1020);g.node('up','Latent up projection',165,1020,310,65,{projection:{widths:[3584,7168]},sub:'3,584 -> 7,168',changed:true});
    g.path('M 430 105 L 845 105 L 845 1052 L 810 1052');
    g.node('shared','2 shared experts',500,1010,310,85,{detail:'shared-expert',sub:'Always active · full-width input · hidden 3,072 each'});
    g.line(320,1085,320,1138);g.path('M 655 1095 L 655 1150 L 332 1150');g.sum(320,1150);
    g.line(320,1162,320,1200);g.node('output','FFN output',165,1200,310,40,{sub:'Add to current block sum'});
    g.description='The router and two shared experts read the full-width input. Only the routed experts use the 3,584-dimensional latent. Their weighted sum is RMS-normalized before the up-projection; the shared output is then added at width 7,168. Routing bias affects selection, not the mixture weights.';
    g.note='Layers 2-93 use this block. The first layer uses a dense SiTU-GLU FFN of intermediate width 33,792. All expert variants use the same bounded SiTU activation; click a routed or shared expert to inspect its distinct dimensions.';
    return g;
  }
  function kimiFfn(p,view) {
    const shared=view==='shared-expert',routed=view==='expert';
    const width=routed?3584:7168,hidden=routed?3072:shared?6144:33792;
    const g=graph(kimiName(p)+' · '+(routed?'routed expert':shared?'shared experts':'first dense FFN'),790);g.width=800;
    g.node('input','FFN input',220,20,360,55,{sub:'Width '+width.toLocaleString('en-US')});
    g.path('M 400 75 L 400 100 L 200 100 L 200 140');g.path('M 400 100 L 600 100 L 600 140');
    g.node('gate-proj','Gate projection',40,140,320,65,{projection:{widths:[width,hidden]},sub:width.toLocaleString('en-US')+' -> '+hidden.toLocaleString('en-US')});
    g.node('up-proj','Up projection',440,140,320,65,{projection:{widths:[width,hidden]},sub:width.toLocaleString('en-US')+' -> '+hidden.toLocaleString('en-US')});
    g.line(200,205,200,255);g.node('situ','4 * tanh(g / 4) * sigmoid(g)',40,255,320,90,{activation:true,sub:'Bounded gate branch'});
    g.line(600,205,600,255);g.node('up-softcap','25 * tanh(u / 25)',440,255,320,90,{activation:true,sub:'Bounded up branch'});
    g.path('M 200 345 L 200 410 L 388 410');g.path('M 600 345 L 600 410 L 412 410');g.sum(400,410,'*');
    g.line(400,422,400,470);g.node('product','SiTU-GLU product',220,470,360,65,{sub:'Magnitude bounded by 100',activation:true});
    g.line(400,535,400,580);g.node('down-proj','Down projection',220,580,360,60,{projection:{widths:[hidden,width]},sub:hidden.toLocaleString('en-US')+' -> '+width.toLocaleString('en-US')});
    g.line(400,640,400,680);g.node('output',routed?'Routed expert output':'FFN output',220,680,360,60,{sub:routed?'Apply routing weight before aggregation':shared?'Sum of two shared experts':'Layer 1 only'});
    g.description='SiTU-GLU smoothly bounds both multiplicative branches, then applies the down projection. The sigmoid and tanh terms use the same gate-projection value g. No normalization is inserted inside an individual routed expert; the aggregate is normalized by the parent MoE.';
    g.note=shared?'Two full-width shared experts of intermediate width 3,072 are implemented as one width-6,144 FFN. They bypass the latent down/up projections and are always active.':routed?'Each routed expert maps 3,584 -> 3,072 -> 3,584. Only 16 of 896 experts run for a token.':'The first decoder layer uses a full-width dense FFN, with intermediate width 33,792 and SiTU-GLU activation.';
    return g;
  }
  // MiniMax wiring is checked independently against Fig. 3 (01), Fig. 2 (M2),
  // Fig. 1 (MSA), and the pinned released implementations in diagramReviews.
  // M4: visually reviewed report Fig. 3, p.5; equations (1)-(6), (9)-(10).
  // Do not inherit M3's dense width, clamped activation, router scale or head tying.
  function minimaxM4Overview(p,original,layer){
    const g=graph('MiniMax-M4 · residual stream',1285);g.width=770;g.compact='overview';
    g.node('embedding','Token embedding',10,20,220,55,{sub:'[B, T, 7,168]'});
    g.node('vision','MiniMax ViT + projector',300,20,300,55,{sub:'Image / video tokens · 32-layer encoder'});
    g.path('M 450 75 L 450 105 L 120 105 L 120 130',{flow:'input'});g.line(120,75,120,130,{flow:'input'});
    g.stream(120,130,1160);g.frame(25,155,500,490);
    g.text('Layer n · '+layerDescription(original,layer),350,178,{size:12,width:460});
    g.path('M 120 202 L 370 202 L 370 220',{flow:'read'});
    g.node('norm1','rmsnorm',230,220,280,48,{detail:'norm',normGain:'zero-centered'});
    g.line(370,268,370,294,{flow:'read'});
    g.node('attention','MSA2',230,294,280,66,{detail:'attention',changed:true,sub:'Current input -> sparse attention'});
    g.path('M 370 360 L 370 388 L 132 388',{flow:'write',tone:'blue'});g.sum(120,388,'+',true);
    g.text('Layer n · after attention addition',320,425,{size:11,width:350});
    g.node('lookahead','Layer n + 2 indexer',550,436,200,70,{detail:'msa2-lookahead',changed:true,forwardGroup:1,sub:'Prepare block IDs early'});
    g.path('M 120 471 L 550 471',{dashed:true,tone:'blue',flow:'read'});
    g.path('M 120 480 L 370 480 L 370 490',{flow:'read'});
    g.node('norm2','FFN / MoE prenorm',230,490,280,38,{normalization:true});
    g.line(370,528,370,550,{flow:'read'});
    g.node('ffn',p.moe?'MoE':'Dense FFN',230,550,280,48,{detail:p.moe?'moe':'mlp',sub:p.moe?'Text: 4 / 384 routed + 1 shared':'Layers 1-4 · width not disclosed'});
    g.path('M 370 598 L 370 617 L 132 617',{flow:'write'});g.sum(120,617,'+',true);
    // Expand the destination along the same stream. These context nodes are not
    // extra executions of the current layer in the 68-layer playback sequence.
    for(const [offset,top] of [[1,660],[2,900]]){
      g.shapes.push(`<rect class="frame depth-context" x="25" y="${top}" width="500" height="220" rx="10"/>`);
      g.text('Layer n + '+offset,350,top+23,{size:12,width:400});
      for(const [kind,y] of [['attn',top+50],['ffn',top+140]]){
        const id=offset===2&&kind==='attn'?'lookahead-target':`next-${offset}-${kind}`;
        g.node(id,kind==='attn'?'MSA2':'FFN / MoE',230,y,280,42,{inactive:true,detail:kind==='attn'?'attention':undefined});
        g.path(`M 120 ${y-12} L 370 ${y-12} L 370 ${y}`,{flow:'read',playback:'next-block'});
        g.path(`M 370 ${y+42} L 370 ${y+66} L 135 ${y+66}`,{flow:'write',playback:'next-block'});
        g.node(id+'-sum','+',105,y+51,30,30,{inactive:true});
      }
    }
    g.path('M 650 506 L 650 530 L 750 530 L 750 971 L 510 971',{dashed:true,tone:'blue',playback:'next-block'});
    g.text('Selected block IDs',650,680,{size:11,width:190});
    g.text('Overlap: 2 FFNs + 1 attention',650,720,{size:10,width:190});
    g.text('... continue through all 68 layers ...',355,1150,{size:11,width:410});
    g.line(120,1160,120,1210,{flow:'output'});
    g.node('head','lmhead',10,1210,220,55,{sub:'Tying / final norm not specified'});
    g.node('mtp','One MTP module',300,1210,280,55,{sub:'Joint training · auxiliary objective'});
    g.path('M 120 1180 L 440 1180 L 440 1210',{dashed:true});
    g.description='After layer n adds its attention output, the updated stream forks: the main path continues through FFN n, MSA2 n+1 and FFN n+1, while the side path prepares block IDs. The long dashed connection delivers those IDs to the actual MSA2 branch at layer n+2, which reads its own current residual state.';
    g.note='Gray blocks expand the next two layers on the same stream. The index path carries block IDs, not main Q/K/V or a residual update. MSA2 Figure 1 (PDF p.1) shows separate attention and MoE prenorms; the MoE gain convention and final-normalization placement remain unspecified. Four dense FFNs precede 64 MoE FFNs; one MTP module is jointly trained.';
    return g;
  }
  function minimaxM4Attention(){
    const g=graph('MiniMax-M4 · shared-KV MQA',1115);g.width=830;g.explicitHeads=true;
    g.node('input','Normalized current-layer input',195,20,430,55,{sub:'[B, T, 7,168]'});
    g.path('M 410 75 L 410 96 L 155 96 L 155 125');g.path('M 410 96 L 475 96 L 475 125');
    g.node('main-q','Q projection',25,125,260,62,{projection:{widths:[7168,32768]}});
    g.node('shared-kv','Shared KV projection',345,125,260,62,{projection:{widths:[7168,256]},changed:true});
    g.line(155,187,155,215);g.node('q-split','Split heads',25,215,260,55,{sub:'[B, 128, T, 256]',tensorOperation:true});
    g.line(475,187,475,215);g.node('kv-split','One shared head',345,215,260,55,{sub:'[B, 1, T, 256]',tensorOperation:true});
    for(const [id,c] of [['q',155],['kv',475]]){
      g.line(c,270,c,300);g.node(id+'-head-norm','Q/K norm',c-130,300,260,55,{normalization:true,sub:'Per head · gain convention unspecified'});
    }
    g.line(155,355,155,400);g.node('main-q-rope','Partial RoPE',25,400,260,60,{sub:'Rotate 64 / 256 channels'});
    g.line(475,355,475,400);g.node('kv-parts','Split shared channels',345,400,260,60,{changed:true,sub:'64 rotary + 192 non-rotary'});
    g.line(475,460,475,500);g.node('main-k','Cached shared KV · K',345,500,260,65,{sub:'[B, 1, S, 256]'});
    g.line(605,532.5,630,532.5);g.node('main-v','V · rotary-free slice',630,500,185,65,{sub:'[B, 1, S, 192]',changed:true});
    g.path('M 155 460 L 155 615 L 280 615 L 280 650');g.path('M 475 565 L 475 615 L 410 615 L 410 650');
    g.node('indexer','Compressed indexer',595,650,210,75,{detail:'msa2-indexer',changed:true,sub:'Earlier input · select block IDs'});
    g.path('M 595 687 L 555 687',{dashed:true,tone:'blue'});
    g.node('main-scores','QK^T / sqrt(256)',205,650,350,70,{fixedScale:true,sub:'Selected blocks + exact causal mask'});
    g.line(380,720,380,750);g.node('main-softmax','Softmax',205,750,350,45,{activation:true});
    g.line(380,795,380,825);g.node('value-mix','Attention weights * V',205,825,350,58,{sub:'[B, 128, T, 192]'});
    g.path('M 722.5 565 L 722.5 595 L 820 595 L 820 854 L 555 854');
    g.line(380,883,380,913);g.node('head-merge','Merge heads',205,913,350,55,{tensorOperation:true,sub:'[B, 128, T, 192] -> [B, T, 24,576]'});
    g.line(380,968,380,1000);g.node('main-output','Output projection',205,1000,350,65,{projection:{widths:[24576,7168]}});
    g.description='All 128 Q heads share one cached 256-channel vector: 64 rotated key channels plus 192 non-rotary channels. Values reuse only its 192 non-rotary channels, so the merged output is 24,576 channels, not 32,768. No independent V projection or inverse output rotation is needed.';
    g.note='Top-128 blocks * 16 tokens = 2,048-token budget, including the first sequence block and local blocks. Early queries have fewer causal keys. S denotes candidate key positions; only selected causal keys enter softmax. Q/K norm precedes RoPE (Fig. 3 / Eq. 2); its exact gain convention is not separately disclosed.';
    return g;
  }
  function minimaxM4Indexer(){
    const g=graph('MiniMax-M4 · compressed block indexer',1190);g.width=820;g.explicitHeads=true;
    g.node('input','Stop gradient · earlier state',200,20,420,65,{detail:'msa2-lookahead',changed:true,sub:'Post-attention n-2; own input for layers 1-2'});
    g.line(410,85,410,115);g.node('idx-prenorm','Layer n attention-input rmsnorm',200,115,420,55,{normGain:'zero-centered'});
    for(const [id,c,heads] of [['index-q',190,16],['index-k',630,1]]){
      g.path(`M 410 170 L 410 195 L ${c} 195 L ${c} 220`);
      g.node(id,id==='index-q'?'Index Q projection':'Index K projection',c-165,220,330,65,{projection:{widths:[7168,heads*128]}});
      g.line(c,285,c,315);g.node(id+'-heads','Split heads',c-165,315,330,50,{tensorOperation:true,sub:`[B, ${heads}, T, 128]`});
      g.line(c,365,c,395);g.node(id+'-norm','Head normalization',c-165,395,330,50,{normalization:true,sub:'Exact gain convention unspecified'});
      g.line(c,445,c,475);g.node(id+'-rope','Partial RoPE',c-165,475,330,50,{sub:'64 / 128 channels · same frequencies as main branch'});
    }
    g.line(630,525,630,565);g.node('key-pool','Learned-query attention pooling',465,565,330,95,{changed:true,detail:'msa2-pooling',sub:'4 consecutive keys -> 1 key; width stays 128'});
    g.path('M 190 525 L 190 695 L 340 695 L 340 730');g.path('M 630 660 L 630 695 L 480 695 L 480 730');
    g.node('index-scores','Index QK^T / sqrt(128)',200,730,420,60,{fixedScale:true});
    g.line(410,790,410,820);g.node('block-score','Raw-logit Max-Max',200,820,420,65,{changed:true,sub:'16 heads * 4 keys per block · no softmax'});
    g.line(410,885,410,915);g.node('selection','Top-128 causal blocks',200,915,420,65,{changed:true,sub:'Always include first block + local blocks'});
    g.line(410,980,410,1010);g.node('output','Block IDs -> main attention',200,1010,420,60,{changed:true,sub:'Main K/V stay uncompressed'});
    g.node('training','Training only · shared-LSE KL',200,1100,420,60,{detail:'msa2-training',normalization:true,playbackExcluded:true,sub:'How raw logits stay comparable across heads'});
    g.description='Compression reduces the index key sequence length by four; it does not reduce the main KV width or replace main tokens with pooled values. Every main Q head uses the same selected blocks.';
    g.note='MSA2 Figures 1, 2 and 8. Softmax Pool uses a local softmax, but block ranking uses raw-logit maxima. Training uses window-level KL with a shared LSE across index heads; the teacher and earlier-state input are detached. First/local blocks obey token-level causal masking in main attention.';
    return g;
  }
  function minimaxM4Pooling(){
    const g=graph('MSA2 · four keys become one index key',570);g.width=660;
    g.node('keys','Four consecutive index keys',20,25,290,65,{sub:'Same document · each width 128'});
    g.node('query','Learned per-layer probe',360,25,280,65,{learnedScale:true,sub:'One 128-channel vector'});
    g.path('M 165 90 L 165 125 L 330 125 L 330 155');g.path('M 500 90 L 500 125 L 330 125');
    g.node('scores','Query * key / sqrt(128)',155,155,350,55,{fixedScale:true});
    g.line(330,210,330,250);g.node('softmax','Softmax',155,250,350,50,{activation:true,sub:'Across these four keys only'});
    g.line(330,300,330,350);g.node('weighted','Weighted sum of four keys',155,350,350,65,{changed:true,sub:'Output: one 128-channel key'});
    g.path('M 20 58 L 5 58 L 5 382 L 155 382');
    g.line(330,415,330,465);g.node('output','Compressed index cache',155,465,350,55,{sub:'Sequence length / 4 · not main K/V'});
    g.note='MSA2 Eq. (17), Figure 8 (PDF pp.19-20). The probe is shared within a layer; weights depend on four post-RoPE keys from the same document. It is initialized from calibration index queries. Weighted pooling avoids diluting a salient key with uniform averaging. This cache is distinct from the main KV cache.';return g;
  }
  function minimaxM4Training(){
    const g=graph('MSA2 · training the compressed indexer',790);g.width=820;
    g.node('teacher','Main attention · 128 Q heads',15,25,370,60,{sub:'Selected causal tokens only'});
    g.node('student','Detached earlier state',435,25,370,60,{sub:'Layer n attention prenorm -> indexer'});
    g.line(200,85,200,125);g.node('teacher-softmax','Softmax per main head',15,125,370,50,{activation:true});
    g.line(620,85,620,125);g.node('student-keys','Softmax Pool + index Q/K',435,125,370,50,{detail:'msa2-pooling',changed:true,sub:'Pool keys before attention scoring'});
    g.line(200,175,200,220);g.node('teacher-group','Average groups of 8 heads',15,220,370,60,{tensorOperation:true,sub:'128 main heads -> 16 teacher groups'});
    g.line(620,175,620,220);g.node('student-logits','Compressed-window logits',435,220,370,60,{fixedScale:true,sub:'Index QK^T / sqrt(128)'});
    g.line(200,280,200,325);g.node('teacher-pool','Sum probabilities in each window',15,325,370,65,{sub:'4 tokens per window · after softmax'});
    g.line(620,280,620,325);g.node('student-lse','One shared LSE across 16 heads',435,325,370,65,{normalization:true,sub:'Lbar = log(mean_h(exp(L_h)))'});
    g.line(200,390,200,435);g.node('teacher-stop','Stop gradient',15,435,370,55,{sub:'Fixed teacher targets'});
    g.line(620,390,620,435);g.node('student-exp','exp(logit - Lbar)',435,435,370,55,{activation:true,sub:'Common normalization for all index heads'});
    g.path('M 200 490 L 200 530 L 340 530 L 340 565');
    g.path('M 620 490 L 620 530 L 480 530 L 480 565');
    g.node('loss','Window-level KL loss',225,565,370,65,{changed:true,sub:'Exclude the query\'s local block from this loss'});
    g.line(410,630,410,680);g.node('updates','Update indexer + pool probe only',165,680,490,60,{normalization:true,sub:'No backbone gradient from this KL objective'});
    g.description='A separate softmax for each head hides head-specific logit offsets. Sharing the normalizer penalizes those offsets, making the raw logits used by Max-Max comparable across heads. The teacher pools probabilities after softmax; the student pools keys before scoring.';
    g.note='Training-only view: MSA2 Figures 2 (PDF p.11) and 8 (p.20), Eqs. (12), (17)-(18). L_h is logsumexp over selected windows for head h. The query\'s local block is excluded from KL because pooled keys could include future tokens; main attention still uses that block with its exact causal mask. Forward block ranking has no shared-LSE/exp stage.';
    return g;
  }
  function minimaxM4Lookahead(){
    const g=graph('MSA2 · look ahead by two layers',780);g.width=710;
    g.stream(120,20,760);
    for(const [id,label,y] of [['early-attn','Layer n · Attention',55],['early-ffn','Layer n · FFN',205],['mid-attn','Layer n+1 · Attention',355],['mid-ffn','Layer n+1 · FFN',505]]){
      g.path(`M 120 ${y-20} L 340 ${y-20} L 340 ${y}`,{flow:'read'});
      g.node(id,label,210,y,260,55);
      g.path(`M 340 ${y+55} L 340 ${y+80} L 132 ${y+80}`,{flow:'write'});g.sum(120,y+80,'+',true);
    }
    g.node('indexer','Layer n+2 indexer',490,155,205,80,{detail:'msa2-indexer',changed:true,sub:'Uses layer n+2 weights'});
    g.path('M 120 145 L 592 145 L 592 155',{dashed:true,tone:'blue'});
    g.path('M 120 625 L 340 625 L 340 655',{flow:'read'});
    g.node('attention','Layer n+2 · MSA2',210,655,260,65,{detail:'attention',changed:true,sub:'Main branch reads current state'});
    g.path('M 592 235 L 592 687 L 470 687',{dashed:true,tone:'blue'});
    g.path('M 340 720 L 340 745 L 132 745',{flow:'write'});g.sum(120,745,'+',true);
    g.description='Read after attention of layer n, before its FFN. Index selection can overlap two FFNs and one attention branch before layer n+2 consumes the selected blocks. Layers 1-2 instead use their own inputs.';
    g.note='The earlier tensor supplies only the indexer. Main attention uses its current-layer representation; this is neither shared main KV across layers nor an attention residual.';return g;
  }
  function minimaxM4Moe(p,visual=false){
    const g=minimaxMoe(p);g.title='MiniMax-M4 · '+(visual?'visual expert choice':'text token choice');
    const n=id=>g.nodes.find(v=>v.id===id);
    n('routed-scale').label='* gamma';n('routed-scale').sub='Value not disclosed';n('routed-scale').fixedScale=false;n('routed-scale').gate=true;
    n('shared').sub='Always active · 7,168 -> 5,120 -> 7,168';
    n('weights').sub='Original sigmoid scores; exclude selection bias';
    if(visual){
      n('input').label='Contiguous visual-token block';
      n('choice').label='Each expert selects tokens';n('choice').sub='c = min(ceil(4 * block_tokens / 384), block_tokens)';n('choice').changed=true;
      n('weights').sub='Normalize over experts accepting each token';n('token').label='Tokens accepted by experts';
      n('unselected').label='Unselected token/expert pairs';n('unselected').sub='Zero routing weight';
      for(const node of g.nodes.filter(v=>v.selectedExpert)){node.label='Expert e'+(Number(node.id.slice(-1))+1);node.sub='Its top-c visual tokens';node.selectedExpert=false;}
      g.texts=g.texts.filter(t=>t.text!=='...');
      g.description='Experts choose tokens within each visual block, rather than each visual token choosing exactly four experts. Normalize the accepted scores per token, combine expert outputs and add the shared expert. Only text contributes to balancing statistics.';
      g.note='Eq. (10). Expert rows are illustrative, not a fixed three-expert activation count. Each token may be accepted by a different number of experts; gamma is not numerically disclosed.';
    }else{
      g.description='For each text token, sigmoid score plus correction bias selects four of 384 experts. Original selected scores set the normalized mixture weights; the shared expert always runs. Gamma is specified symbolically in Eq. (9).';
      g.note='Stateful bias updates increase the step size for persistent imbalance, with a cap. Visual tokens use a separate block-wise expert-choice rule and do not update text balancing statistics.';
    }
    // A navigation card sits outside the data path; it is not a routing operator.
    shiftGraphBelow(g,0,95);
    g.node('routing-mode',visual?'Explore text token choice':'Explore visual expert choice',440,15,390,60,{detail:visual?'moe':'msa2-visual-moe',changed:true});
    return g;
  }
  function minimaxPostnorm(p,changes=[]) {
    const g=graph('MiniMax-01 · normalized residual stream',1240),rail=118;
    g.width=560;
    g.node('embedding','Token embedding',8,20,220,60,{sub:'Width 6,144 · untied'});
    g.line(rail,80,rail,132,{flow:'input'});g.stream(rail,132,1010);
    g.frame(0,155,548,820);
    g.text(p.attention==='Lightning'?'Lightning layer · 70 / 80':'Global layer · 10 / 80',295,180,{size:11,width:450});
    for(const [i,id,label,detail] of [[0,'attention',p.attention==='Lightning'?'Lightning Attention':'Global GQA','attention'],[1,'ffn','MoE · top-2 / 32','moe']]){
      const y=210+i*395,read=y+108,write=y+285;
      g.node(id+'-norm','RMSNorm',8,y,220,76,{detail:'norm',sub:'Normalize the stream'});
      g.path(`M 118 ${read} L 410 ${read} L 410 ${read+28}`,{flow:'read-'+id});
      g.node(id,label,285,read+28,250,84,{detail,changed:id==='attention'&&p.attention==='Lightning',sub:id==='ffn'?'SwiGLU · width 9,216':p.attention==='Lightning'?'64 heads · 128 dimensions':'64 Q / 8 KV · partial RoPE'});
      g.node(id+'-scale','* 3.5566',8,read+38,220,60,{fixedScale:true,architecturalRule:changes.includes('deepNorm'),changed:changes.includes('deepNorm'),sub:'Fixed DeepNorm alpha'});
      g.path(`M 410 ${read+112} L 410 ${write} L 130 ${write}`,{flow:'write-'+id});g.sum(rail,write,'+',true);
      g.text('DeepNorm: Norm(alpha * x + F(x))',335,write+55,{size:10,width:390,changed:changes.includes('deepNorm')});
    }
    g.line(rail,1010,rail,1040,{flow:'output'});
    g.node('finalnorm','Final RMSNorm',8,1040,220,76,{detail:'norm'});
    g.line(rail,1116,rail,1150,{flow:'output'});g.node('head','LM head',8,1150,220,60,{sub:'Separate output projection'});
    g.description='Released-code boundaries: normalize the stream, feed that same state to the sublayer and the fixed-alpha residual path, then add. The following sublayer normalizes this sum. This is not a pre-norm branch with an untouched residual bypass.';
    g.note='Fig. 3: DeepNorm / postnorm with RMSNorm. The blue equation maps one normalized stream state x to the next. Released code places the next norm at the following sublayer entrance. There is no separate embedding norm: the first decoder input RMSNorm is the first operation after lookup. No extra branch-output norm is inserted.';
    return g;
  }
  function minimaxLightning(p) {
    const g=graph('MiniMax-01 · Lightning Attention',850);g.width=820;
    g.node('input','Normalized stream',270,20,280,60,{sub:'Width 6,144'});
    for(const [i,x] of [110,310,510].entries()){
      g.path(`M 410 80 L 410 100 L ${x} 100 L ${x} 130`);
      g.node(['q','k','v'][i],['Q projection','K projection','V projection'][i],x-90,130,180,70,{sub:'64 heads * 128'});
      g.line(x,200,x,230);g.node(['q-act','k-act','v-act'][i],'SiLU',x-80,230,160,50,{activation:true});
    }
    g.path('M 410 100 L 710 100 L 710 130');g.node('gate-proj','Gate projection',620,130,180,70,{projection:{widths:[6144,8192]},sub:'6,144 -> 8,192'});
    g.path('M 310 280 L 310 330 L 355 330 L 355 360');g.path('M 510 280 L 510 330 L 465 330 L 465 360');
    g.node('state','S[t] = decay * S[t-1] + K[t]^T V[t]',245,360,330,85,{changed:true,sub:'Fixed per-head exponential decay'});
    g.line(410,445,410,485);g.path('M 110 280 L 110 515 L 245 515');
    g.node('read','Q[t] * S[t]',245,485,330,60,{changed:true});
    g.line(410,545,410,575);g.node('out-norm','RMSNorm',245,575,330,70,{sub:'Across all 8,192 channels'});
    g.line(710,200,710,575);g.node('gate','Sigmoid gate',620,575,180,70,{gate:true});
    g.line(410,645,410,688);g.path('M 710 645 L 710 700 L 422 700');g.sum(410,700,'*');
    g.line(410,712,410,755);g.node('out','Output projection',245,755,330,65,{projection:{widths:[8192,6144]},sub:'8,192 -> 6,144'});
    g.description='Q, K and V each use SiLU. The recurrent form exposes the decayed matrix state; chunked training computes the same causal linear operator. After merging heads, RMSNorm precedes the input-dependent sigmoid gate and output projection.';
    g.note='MiniMax-01 Fig. 3 and released LightningAttention code. No softmax, QK normalization, RoPE or ShortConv is inserted in this branch.';
    return g;
  }
  function minimaxAttention(p,changes=[]) {
    if(p.attention==='Lightning')return minimaxLightning(p);
    const sparse=p.attention==='MSA',g=graph(sparse?'MiniMax M3 · sparse GQA':'MiniMax · full-context GQA',860);g.width=sparse?860:600;
    g.node('input','Attention input',150,20,280,55);
    for(const [i,x] of [90,280,480].entries()){
      g.path(`M 290 75 L 290 95 L ${x} 95 L ${x} 125`);
      g.node(['q','k','v'][i],['Q projection','K projection','V projection'][i],x-80,125,160,70,{sub:(i?p.kvHeads:p.heads)+' heads * 128'});
      if(i<2){
        let y=225;
        if(p.qkNorm){
          g.line(x,195,x,y);g.node(i?'k-norm':'q-norm','RMSNorm',x-80,y,160,72,{sub:p.qkNormScope==='per-layer'?'Width '+(i?1024:6144):'Per head · 128'});y=330;
          g.line(x,297,x,y);
        }else g.line(x,195,x,y);
        g.node(i?'k-rope':'q-rope','Partial RoPE',x-80,y,160,56,{sub:'64 / 128 dimensions',changed:changes.includes('position')});
        g.path(`M ${x} ${y+56} L ${x} 410 L ${i?250:130} 410 L ${i?250:130} 440`);
      }
    }
    g.node('scores','QK^T / sqrt(128)',30,440,320,55,{fixedScale:true});
    g.line(190,495,190,525);g.node('mask',sparse?'Selected blocks + causal mask':'Full causal mask',30,525,320,60,{changed:sparse});
    if(sparse){
      g.path('M 290 95 L 720 95 L 720 225');g.node('indexer','MSA index branch',610,225,230,110,{detail:'msa-indexer',changed:true,sub:'Per-group top-16 blocks · 128 tokens/block'});
      g.path('M 720 335 L 720 555 L 350 555',{dashed:true,changed:true});
    }
    g.line(190,585,190,615);g.node('softmax','Softmax',70,615,240,46,{activation:true});
    g.line(190,661,190,690);g.node('weighted','Attention weights * V',30,690,320,55);
    g.path('M 480 195 L 480 717 L 350 717');g.line(190,745,190,775);g.node('out','Output projection',30,775,320,60,{sub:(p.heads*128).toLocaleString('en-US')+' -> '+p.hiddenSize.toLocaleString('en-US')});
    g.description=(p.qkNormScope==='per-layer'?'M2 normalizes each complete Q/K projection before splitting it into heads. ':'M3 normalizes Q and K independently per head. ')+(p.qkNorm?'Normalization precedes partial RoPE in the released code. ':'MiniMax-01 global attention has no QK normalization. ')+(sparse?'The index branch supplies a selection mask, not values or an additive residual.':'All causal positions remain available.');
    if(!p.qkNorm)g.description='MiniMax-01 global attention uses 64 query and 8 key/value heads, with RoPE on half of each head and no QK normalization.';
    g.note='Wiring follows the pinned released implementation. M3 index selection is expanded separately; its first three decoder layers use full GQA.';
    return g;
  }
  function minimaxIndexer() {
    const g=graph('MiniMax M3 · group-specific block selection',1000);g.width=720;
    g.node('input','Normalized hidden state',220,20,280,55);
    for(const [i,x] of [180,540].entries()){
      g.path(`M 360 75 L 360 95 L ${x} 95 L ${x} 130`);
      g.node(i?'idx-k':'idx-q',i?'Index K projection':'Index Q projection',x-145,130,290,65,{sub:i?'1 shared head * 128':'4 heads * 128; one per GQA group'});
      g.line(x,195,x,230);g.node(i?'idx-k-norm':'idx-q-norm','RMSNorm',x-145,230,290,70);
      g.line(x,300,x,335);g.node(i?'idx-k-rope':'idx-q-rope','Partial RoPE',x-145,335,290,55,{sub:'Same rotary basis as main Q/K'});
      g.path(`M ${x} 390 L ${x} 420 L ${i?420:300} 420 L ${i?420:300} 450`);
    }
    g.node('index-scores','Index QK^T -> causal mask',160,450,400,65,{changed:true});g.line(360,515,360,550);
    g.node('pool','Max-pool over each 128-token block',160,550,400,70,{changed:true});g.line(360,620,360,655);
    g.node('local','Always retain the current block',160,655,400,60,{changed:true});g.line(360,715,360,750);
    g.node('topk','Top-16 blocks per query / group',160,750,400,65,{changed:true,sub:'Current block included in the code budget'});g.line(360,815,360,860);
    g.node('selection','Block indices -> main attention mask',160,860,400,75,{changed:true,sub:'No index V projection or residual output'});
    g.description='A separate small Q/K branch scores the full causal context. Each GQA group selects its own blocks after max pooling. The current block is forced into the released implementation’s 16 slots. Main attention still applies exact token-level causality inside retained blocks.';
    g.node('kl-training','Training only · indexer KL',140,975,440,75,{detail:'msa-training',playbackExcluded:true,sub:'Detached main target and detached indexer input'});
    g.height=1080;
    g.note='MSA Fig. 1, PDF p. 1, and pinned M3 indexer code. The KL objective detaches both the teacher and the input to the index branch. The 109B research run is separate from the production M3 budget.';
    return g;
  }
  function minimaxMoe(p) {
    const m=p.moe,g=graph('MiniMax · expert routing',m.shared?1120:945);g.width=860;
    g.node('input','MoE input x',275,20,310,55);
    g.path('M 430 75 L 430 95 L 180 95 L 180 130');g.path('M 430 95 L 615 95 L 615 235');
    g.node('router','Router projection',30,130,300,65,{sub:p.hiddenSize+' -> '+m.experts});g.line(180,195,180,225);
    g.node('score',p.decoderVariant==='minimax01'?'Softmax':'Sigmoid',30,225,300,55,{activation:p.decoderVariant==='minimax01',gate:p.decoderVariant!=='minimax01'});g.line(180,280,180,310);
    g.node('choice','Top-'+m.active+' / '+m.experts,30,310,300,70,{sub:p.decoderVariant==='minimax01'?'Select expert scores':'Selection scores = score + correction bias'});g.line(180,380,180,420);
    g.node('weights','Normalize selected routing weights',30,420,300,80,{sub:p.decoderVariant==='minimax01'?'Selected softmax scores':'Original sigmoid scores; exclude bias'});
    g.node('token','Token input x',460,235,310,70,{sub:'Each expert: '+p.hiddenSize+' -> '+p.ffnSize+' -> '+p.hiddenSize});
    routedExpertFanout(g,{active:m.active,total:m.experts,y:590,input:{x:615,y:305},selection:{x:330,y:345,viaX:405},output:{x:320,y:785}});
    g.path('M 30 460 L 8 460 L 8 817 L 165 817',{dashed:true});
    g.node('combine','Sum weighted routed outputs',165,785,310,65);
    if(m.shared){
      g.line(320,850,320,890);g.node('routed-scale','* 2',165,890,310,65,{fixedScale:true,sub:'Routed branch only'});
      g.path('M 430 95 L 845 95 L 845 922 L 810 922');g.node('shared','1 shared expert',500,890,310,65,{detail:'shared-expert',sub:'Always active · width 3,072'});
      g.line(320,955,320,1018);g.path('M 655 955 L 655 1030 L 332 1030');g.sum(320,1030);
      g.line(320,1042,320,1080);g.text('MoE output',320,1100,{size:13});
    }else {g.line(320,850,320,885);g.node('output','MoE output',165,885,310,55,{sub:'No shared expert'});}
    g.description='The token is processed by its selected experts; normalized router weights combine their outputs. '+(m.shared?'M3 scales the routed sum by two before adding the independently evaluated shared expert.':'There is no shared-expert path.');
    g.note=p.decoderVariant==='minimax01'?'The training report describes capacity-limited token dropping and global load balancing. The released inference block evaluates the selected experts without training-time capacity dropping.':'Correction bias changes expert selection but is excluded from the normalized output weights. Released inference code does not establish the optimizer or the training-time bias-update implementation.';
    return g;
  }
  function minimaxClampedMlp(p,view) {
    const g=clampedExpert(p,[]);g.title='MiniMax M3 · clamped SwiGLU-OAI';
    for(const n of g.nodes){
      if(['up','gate','down'].includes(n.id)){
        n.label=n.label.replace(' + bias','');n.sub=n.id==='down'?`${p.ffnSize} -> ${p.hiddenSize}`:`${p.hiddenSize} -> ${p.ffnSize}`;
        setProjection(n,n.id==='down'?[p.ffnSize,p.hiddenSize]:[p.hiddenSize,p.ffnSize]);
      }
      if(n.id==='input'){n.label=view==='mlp'?'Dense FFN input':'Expert input';n.sub='Width '+p.hiddenSize;}
      if(n.id==='output')n.label=view==='mlp'?'Dense FFN output':'Expert output';
      if(n.id==='activation')n.label='g * sigmoid(1.702 * g)';
      n.changed=false;
    }
    g.description='M3 uses bias-free projections. After clamping, (up + 1) multiplies gate * sigmoid(1.702 * gate). Dense leading FFNs have width 12,288; routed and shared experts each have width 3,072.';
    return g;
  }

  // Beam: report Table 1 / §§2.1.1-2.1.2 and pinned BeamDecoderLayer.
  // Trinity: Figure 2 (PDF p.3), equations 11-14 / 23-35 and official Afmoe code.
  function trinityOverview(p) {
    const g=graph('Trinity Large · depth-scaled sandwichnorm',1040);g.width=760;g.compact='overview';
    const rail=130,branch=480;
    g.node('embedding','Token embedding',20,20,220,55,{sub:'[B, T, 3,072]'});
    g.line(rail,75,rail,100);g.node('embedding-scale','* sqrt(3,072)',20,100,220,50,{fixedScale:true});
    g.line(rail,150,rail,180);g.stream(rail,180,825);g.frame(15,210,720,605);
    g.text('Residual block · attention + FFN',480,234,{size:11,width:430});
    for(const [i,y] of [260,535].entries()){
      const read=y-12,write=y+230;
      g.path(`M ${rail} ${read} L ${branch} ${read} L ${branch} ${y}`,{flow:'read'});
      g.node('prenorm'+i,'rmsnorm',300,y,360,50,{detail:'trinity-norm',sub:'Learned gain · initialized to 1'});
      g.line(branch,y+50,branch,y+75);
      g.node(i?'ffn':'attention',i?(p.moe?'Sparse MoE':'Dense SwiGLU'):'Gated GQA',300,y+75,360,60,{detail:i?(p.moe?'moe':'mlp'):'attention',changed:!i,sub:i?(p.moe?'4 / 256 routed + 1 shared':'First 6 layers'):(p.window?'SWA4096 · RoPE':'GA · NoPE')});
      g.line(branch,y+135,branch,y+160);
      g.node('postnorm'+i,'rmsnorm',300,y+160,360,50,{detail:'trinity-norm',sub:'Learned gain · initialized to 1 / sqrt(60)'});
      g.path(`M ${branch} ${y+210} L ${branch} ${write} L ${rail+12} ${write}`,{flow:'write'});g.sum(rail,write,'+',true);
    }
    g.line(rail,825,rail,860);g.node('finalnorm','Final rmsnorm',20,860,220,55,{detail:'norm'});
    g.line(rail,915,rail,950);g.node('head','Untied lmhead',20,950,220,60,{projection:{widths:[3072,200192]}});
    g.description='Each branch reads through rmsnorm, runs its sublayer, applies output rmsnorm, then adds to the unchanged skip path. Attention updates the stream before the FFN reads it.';
    g.note='Arcee adapts Pangu Ultra’s DSSN. Each output RMSNorm gain starts at 1 / sqrt(60) and learns independently. The skip keeps coefficient 1.';
    return g;
  }
  function trinityAttention(p) {
    const g=graph('Trinity Large · '+(p.window?'SWA':'GA')+' gated GQA',1060);g.width=940;
    g.node('input','Normalized input',280,25,340,55,{sub:'[B, T, 3,072]'});
    for(const [i,x] of [140,370,600,825].entries()){
      g.path(`M 450 80 L 450 105 L ${x} 105 L ${x} 140`);
      g.node(['q','k','v','gate-proj'][i],['Q projection','K projection','V projection','Gate projection'][i],x-95,140,190,60,{projection:{widths:[3072,i===0||i===3?6144:1024]},gate:i===3});
    }
    for(const [id,x] of [['q',140],['k',370]]){
      g.line(x,200,x,240);g.node(id+'-norm','rmsnorm',x-95,240,190,60,{sub:'Per head · learned [128] gain'});
      if(p.window){g.line(x,300,x,340);g.node(id+'-rope','RoPE',x-95,340,190,50,{sub:'theta 10k'});}
    }
    const end=p.window?390:300;
    g.path(`M 140 ${end} L 140 425 L 210 425 L 210 460`);
    g.path(`M 370 ${end} L 370 425 L 350 425 L 350 460`);
    g.node('scores','QK^T / sqrt(128)',90,460,390,55,{fixedScale:true,sub:p.window?'48 Q / 8 KV heads':'NoPE on Q and K'});
    g.line(285,515,285,550);g.node('mask',p.window?'Causal SWA mask':'Causal global mask',90,550,390,55,{sub:p.window?'Window 4,096':'All earlier tokens in the same document'});
    g.line(285,605,285,640);g.node('softmax','Softmax',90,640,390,50,{activation:true});
    g.line(285,690,285,725);g.node('av','Attention weights * V',90,725,390,60);
    g.path('M 600 200 L 600 755 L 480 755');
    g.line(825,200,825,725);g.node('sigmoid','Sigmoid',730,725,190,60,{activation:true,sub:'6,144 channel gates'});
    g.line(285,785,285,838);g.path('M 825 785 L 825 850 L 297 850');g.sum(285,850,'*');
    g.line(285,862,285,910);g.node('out','Output projection',90,910,390,65,{projection:{widths:[6144,3072]},sub:'Merged attention channels -> residual width'});
    g.description='Q/K gain-bearing rmsnorm precedes local-only RoPE. Three SWA layers alternate with one NoPE global layer. An input-dependent sigmoid gate multiplies each attention output channel before O projection.';
    g.note='Q and context width = 48 * 128 = 6,144, twice residual width 3,072. K/V each have 8 * 128 = 1,024 channels. Output branch rmsnorm is outside attention, immediately before residual addition in Overview.';
    return g;
  }
  function trinityMoe(p) {
    const g=graph('Trinity Large · sigmoid routing + SMEBU',1050);g.width=880;
    g.node('input','Normalized input x',285,20,310,55,{sub:'[B, T, 3,072]'});
    g.path('M 440 75 L 440 95 L 180 95 L 180 125');g.path('M 440 95 L 630 95 L 630 125');
    g.node('router','Router projection',30,125,300,55,{projection:{widths:[3072,256]}});
    g.line(180,180,180,215);g.node('sigmoid','Sigmoid',30,215,300,50,{activation:true,sub:'Original expert scores s'});
    g.line(180,265,180,300);g.node('select','Top-4(scores + bias)',30,300,300,65,{sub:'Bias affects selected IDs only'});
    g.line(180,365,180,400);g.node('weights','Renormalize original scores',30,400,300,70,{gate:true,sub:'w_i = 2.448 * s_i / sum(selected s)'});
    g.node('token','Dispatch x',475,125,310,60,{sub:'Selected experts receive the same input'});
    routedExpertFanout(g,{active:4,total:256,y:535,input:{x:630,y:185},selection:{x:180,y:365},output:{x:320,y:740}});
    g.node('combine','Sum weighted routed outputs',165,740,310,65,{sub:'Each expert output multiplied by its w_i'});
    g.path('M 30 435 L 8 435 L 8 772 L 165 772',{dashed:true});
    g.path('M 440 95 L 865 95 L 865 860 L 810 860');
    g.node('shared','1 shared SwiGLU expert',500,825,310,70,{detail:'shared-expert',sub:'Always active · no routed score multiplier'});
    g.line(320,805,320,943);g.path('M 655 895 L 655 955 L 332 955');g.sum(320,955);
    g.line(320,967,320,990);g.node('output','Combined MoE output',165,990,310,50,{sub:'Then output rmsnorm + residual addition'});
    g.description='Four selected sigmoid scores are renormalized, scaled by 2.448 and applied to the corresponding expert outputs. One shared expert runs independently; its output is added without routed weights. Each expert has gate/up/down projections of width 3,072.';
    g.note='SMEBU updates the selection bias during training; it is not a forward-pass activation or a term added to the mixture weights. A separate sequence-wise balance loss remains enabled (config coefficient 5e-5).';return g;
  }
  function trinitySmebu(inkling=false) {
    const g=graph((inkling?'Inkling 2 family':'Trinity Large')+' · SMEBU bias update',760);g.width=780;
    const steps=[['load','Per-expert routed-token counts','n_i and mean load n_bar'],['violation','v_i = (n_bar - n_i) / n_bar','Relative imbalance · independent of batch / sequence scale'],['tanh',inkling?'u_i = lambda * tanh(kappa * v_i)':'u_i = 0.0005 * tanh(2 * v_i)','Bounded update that approaches zero near balance'],['center','u_i - mean(u)','Remove common bias drift'],['momentum',inkling?'m_i <- beta * m_i + (1 - beta) * centered(u_i)':'m_i <- 0.5 * m_i + 0.5 * centered(u_i)','Smooth step-to-step load noise'],['bias','b_i <- b_i + m_i','Used in scores + bias for the next training step']];
    steps.forEach(([id,label,sub],i)=>{const y=30+i*112;if(i)g.line(390,y-40,390,y);g.node(id,label,140,y,500,72,{sub,activation:id==='tanh',gate:['center','momentum','bias'].includes(id),changed:true});});
    g.description='The older sign update has a fixed nonzero step even near balance. SMEBU soft-clamps the relative load error with tanh and smooths centered updates with momentum. Underused experts receive a positive selection bias update.';
    g.note=inkling?'Arcee SMEBU, report equations 23-28. Songlin Yang confirmed its use in response to an Inkling 2 family analysis on Dec 11, 2026. This is the published method, not disclosed Inkling training code: lambda, beta, kappa and checkpoint-specific adoption dates are unknown. Bias affects selection only.':'Training-side algorithm, report equations 23-28. lambda = 5e-4, beta = 0.5, kappa = 2. Bias never enters the original sigmoid mixture weights. The sequence-wise auxiliary balance loss is additional.';return g;
  }
  function trinityNorm() {
    const g=graph('Trinity Large · learnable depth-scaled sandwichnorm',650);g.width=720;
    g.node('input','Stream x',60,20,260,55);g.path('M 190 75 L 190 110 L 480 110 L 480 145');
    g.node('pre','rmsnorm',310,145,340,65,{sub:'Input gain W_in initialized to 1'});g.line(480,210,480,250);
    g.node('module','Attention or FFN / MoE',310,250,340,60);g.line(480,310,480,350);
    g.node('post','rmsnorm',310,350,340,75,{sub:'Output gain W_out initialized to 1 / sqrt(60)'});
    g.path('M 190 75 L 190 510 L 348 510');g.path('M 480 425 L 480 510 L 372 510');g.sum(360,510);
    g.line(360,522,360,560);g.node('output','Updated stream',210,560,300,55);
    g.description='Both gains are learned channel vectors. A small output gain initially limits the branch contribution; the residual skip has coefficient 1. The main stream is not normalized after the addition.';
    g.note='Pangu Ultra Eq. 1 uses 0.283/√L for attention and 0.432/√L for the FFN. Trinity Eqs. 33–35 use 1/√L for both. L is total depth (60), not the current layer index.';return g;
  }
  // Same unscaled stream and postnorm update as the DSRes equations (Beam, Eq. 2.5).
  const beamCarryTex=String.raw`a_n=\frac{\sqrt{n-1}}{\sqrt{n}}`;
  const beamWriteTex=String.raw`b_n=\frac{1}{\sqrt{n}}`;
  function beamOverview(p,changes=[]) {
    const g=graph('Beam · depth-scaled residual stream',1440);g.width=730;
    const rail=165,branch=515,l=p.referenceLayer||4;
    g.node('embedding','Token embedding',25,20,280,55,{sub:'Width 5,120 · untied head'});
    g.line(rail,75,rail,120,{flow:'input'});g.stream(rail,120,1120);
    g.frame(10,150,705,940);g.text('52 layers · '+p.label,365,173,{size:11,width:670});
    for(const [i,read,y,write] of [[0,220,250,620],[1,680,710,1080]]){
      const n=2*l+i;
      g.path(`M ${rail} ${read} L ${branch} ${read} L ${branch} ${y}`,{flow:'read-'+i});
      g.node('norm'+i,'RMSNorm',365,y,300,55,{detail:'norm',sub:'Input norm · gain initialized to 1'});
      g.line(branch,y+55,branch,y+85);
      g.node(i?'ffn':'attention',i?(p.moe?'Sparse MoE':'Dense SwiGLU'):(p.window?'SWA · gated GQA':'Global · gated GQA'),365,y+85,300,65,{detail:i?(p.moe?'moe':'mlp'):'attention',changed:!i&&changes.includes('attentionGate'),sub:i?(p.moe?'Top-8 / 256 · no shared expert':'Layers 1-3 · hidden 20,480'):(p.window?'512-token window · RoPE':'Full context · NoPE')});
      g.line(branch,y+150,branch,y+180);
      g.node('postnorm'+i,'RMSNorm',365,y+180,300,60,{detail:'norm',sub:'Output norm · learned gain'});
      g.line(branch,y+240,branch,y+270);
      g.node('branch-scale'+i,'Scale update by b[n]',365,y+270,300,50,{fixedScale:true,detail:'depth-residual',labelTex:beamWriteTex,sublayerOffset:i,sub:'n = '+n+' in this layer'});
      g.node('stream-scale'+i,'Scale stream by a[n]',25,y+270,280,50,{fixedScale:true,detail:'depth-residual',labelTex:beamCarryTex,sub:'Scale the previous stream'});
      g.path(`M ${branch} ${y+320} L ${branch} ${write} L ${rail+12} ${write}`,{flow:'write-'+i});g.sum(rail,write,'+',true);
    }
    g.line(rail,1120,rail,1160,{flow:'output'});g.node('finalnorm','Final RMSNorm',25,1160,280,55,{detail:'norm'});
    g.line(rail,1215,rail,1250);g.node('head','LM head',25,1250,280,55,{projection:{widths:[5120,151936]},sub:'5,120 -> 151,936'});
    g.line(rail,1305,rail,1340);g.node('softcap','30 * tanh(logits / 30)',25,1340,280,65,{activation:true});
    g.description='Sandwichnorm surrounds each attention and FFN branch. DSRes then rescales both the existing stream and the normalized branch output before adding them.';
    g.note='For 1-based layer l, attention uses n = 2*l and FFN uses n = 2*l + 1. These runtime factors are separate from output-norm gain initialization. 43 SWA / 9 global layers; the final layer is global.';
    return g;
  }
  function beamDepthResidual() {
    const g=graph('Beam · DSRes',750);g.width=800;
    g.node('skip','Previous stream r[n] = x[n−1]',30,30,330,70);g.node('branch','Sublayer output u[n]',440,30,330,70);
    g.line(605,100,605,140);g.node('postnorm','RMSNorm',440,140,330,75,{sub:'Update Δ[n] · learned gain'});
    g.line(195,100,195,270);g.line(605,215,605,270);
    g.node('skip-scale','Scale stream by a[n]',30,270,330,70,{fixedScale:true,labelTex:beamCarryTex});
    g.node('branch-scale','Scale update by b[n]',440,270,330,70,{fixedScale:true,labelTex:beamWriteTex});
    g.path('M 195 340 L 195 410 L 388 410');g.path('M 605 340 L 605 410 L 412 410');g.sum(400,410);
    g.line(400,422,400,470);g.node('output','Updated stream x[n]',210,470,380,65,{architecturalRule:true,changed:true});
    g.text('x[n] = a[n] · r[n] + b[n] · Δ[n]',400,610,{size:16,width:750,changed:true,labelTex:String.raw`x_n=a_n\,r_n+b_n\,\Delta_n`});
    g.text('n = 2ℓ for attention and 2ℓ + 1 for FFN (ℓ starts at 1)',400,690,{size:11,width:750});
    g.description='Both coefficients are deterministic functions of depth. They are not learned gates. Output RMSNorm retains a learned gain; its small initialization does not replace either runtime scale.';
    g.note='Beam report §2.1.1, PDF pp.7-8; exact two-branch recurrence from depth_scaled_residual_add in the pinned release.';return g;
  }
  function beamAttention(p) {
    const g=graph('Beam · '+(p.window?'SWA':'global')+' gated GQA',1130);g.width=940;
    g.node('input','Normalized input',220,20,280,55);
    for(const [i,x] of [135,365,595].entries()){
      g.path(`M 360 75 L 360 95 L ${x} 95 L ${x} 130`);
      g.node(['q','k','v'][i],['Q projection','K projection','V projection'][i],x-100,130,200,65,{sub:(i?'8':'48')+' heads * 128'});
    }
    for(const [i,x] of [135,365].entries()){
      g.line(x,195,x,235);g.node(i?'k-norm':'q-norm','RMSNorm',x-100,235,200,65,{sub:'Per head · 128'});
      if(p.window){g.line(x,300,x,340);g.node(i?'k-rope':'q-rope','RoPE',x-100,340,200,55,{sub:'theta 10k'});}
    }
    if(!p.window){g.line(135,300,135,340);g.node('q-scale','* position scale',35,340,200,55,{fixedScale:true,sub:'(1 + (pos + 1)/2048)^0.1'});}
    g.path('M 135 395 L 135 430 L 200 430 L 200 465');g.path(`M 365 ${p.window?395:300} L 365 430 L 300 430 L 300 465`);
    g.node('scores','QK^T / sqrt(128)',60,465,380,55,{fixedScale:true});g.line(250,520,250,555);
    g.node('mask',p.window?'Causal SWA mask':'Causal global mask',60,555,380,55);g.line(250,610,250,645);
    g.node('softmax','Softmax',100,645,300,50,{activation:true});g.line(250,695,250,735);
    g.node('av','Attention weights * V',60,735,380,60);g.path('M 595 195 L 595 765 L 440 765');
    g.path('M 500 47 L 815 47 L 815 180');g.node('gate-proj','Gate projection + bias',710,180,210,85,{gate:true,sub:'6,144 values · bias per head'});
    g.line(815,265,815,320);g.node('gate','Sigmoid gate',710,320,210,65,{gate:true});
    g.line(250,795,250,858);g.path('M 815 385 L 815 870 L 262 870');g.sum(250,870,'*');
    g.line(250,882,250,935);g.node('out','Output projection',60,935,380,65,{projection:{widths:[6144,5120]},sub:'6,144 -> 5,120'});
    g.description='Q/K receive headwise RMSNorm before local RoPE. Global layers use NoPE and a deterministic position-dependent Q scale. An elementwise sigmoid gate multiplies the attention result before the output projection.';
    g.note='The output branch subsequently receives RMSNorm and DSRes, shown in Overview. Q/K gains and the attention gate follow the pinned BeamAttention implementation.';return g;
  }
  // Inkling 2: independent code-derived paths; unlike Kimi K3, depth values are normalized too.
  function inkling2Overview(p) {
    const first=p.id==='first',empty=first||p.emptyBlock,global=!p.window,g=graph('Inkling 2 · Block Attention Residuals',1615);g.width=960;g.compact='overview';
    g.mixerDetails={SWA:'Static K/V ShortConv',GA:'Dynamic K/V ShortConv'};
    const rail=160,branch=475;
    g.node('embedding','Token embedding',20,20,280,55,{sub:'Text backbone · width 4,608'});g.line(rail,75,rail,105);
    g.node('embedding-norm','RMSNorm',20,105,280,55,{detail:'norm',sub:'Learned embedding gain'});
    g.path('M 160 160 L 160 185 L 800 185 L 800 225',{flow:'store-embedding',tone:'blue'});
    g.node('depth-bank','Stored depth sources',670,225,265,95,{detail:'attnres',changed:true,sub:'Embedding + completed 6-layer sums'});
    g.node('block-input',empty?'New block · empty sum':'Current partial sum',20,225,280,70,{sub:empty&&!first?'No P until attention writes':first?'Layer 1 reads the embedding directly':'Outputs computed so far in this 6-layer group'});
    g.frame(10,335,635,840);g.text('48 layers = 8 blocks of (5 SWA + 1 global)',325,355,{size:11,width:600});
    g.stream(rail,empty?735:295,1140,{label:false});
    for(const [i,read,y,write] of [[0,415,480,735],[1,820,885,1140]]){
      g.node('attnres'+i,first&&!i?'Read embedding':'Block AttnRes',325,read-35,300,70,{detail:i?'attnres-mlp':'attnres',changed:!first||!!i,sub:i?'One learned depth query':global?'Three depth queries: Q / K / V':first?'No depth mixing at layer 1':'One learned depth query'});
      if(!empty||i)g.line(rail,read,325,read,{flow:'read-current-'+i});
      g.path(`M 800 320 L 945 340 L 945 ${read} L 625 ${read}`,{flow:'read-depth-'+i,tone:'blue'});
      g.line(branch,read+35,branch,y);
      g.node('norm'+i,!i&&global?'Q / K / V RMSNorm':'RMSNorm',325,y,300,60,{detail:'norm',sub:!i&&global?'Three separate inputs and gains':'Prenorm for this sublayer'});
      g.line(branch,y+60,branch,y+85);
      g.node(i?'ffn':'attention',i?'Sparse MoE':global?'Global GQA':'SWA · GQA',325,y+85,300,65,{detail:i?'moe':'attention',sub:i?'Top-8 / 384 · no shared expert':global?'Dynamic K/V ShortConv':'1,024-token window · static K/V ShortConv',changed:!i&&global});
      g.line(branch,y+150,branch,y+175);g.node('output-conv'+i,'Static output ShortConv',325,y+175,300,55,{detail:'static-shortconv',sub:'Learned kernel · (x + Conv(x)) / sqrt(5)'});
      g.path(`M ${branch} ${y+230} L ${branch} ${write} L ${rail+12} ${write}`,{flow:'write-'+i});g.sum(rail,write,'+',true);
    }
    g.line(rail,1140,rail,1195,{flow:'continue-block'});g.node('boundary','At the next block boundary',20,1195,280,80,{detail:'attnres',sub:'Store completed sum; start new sum with attention output'});
    g.path('M 300 1235 L 660 1235 L 660 270 L 670 270',{dashed:true,tone:'blue',playback:'next-block'});
    g.forwardDependencies=[['embedding-norm','block-input']];
    g.text('After all 48 layers',475,1320,{size:12,width:700});
    g.node('final-attnres','Final Block AttnRes',20,1350,280,65,{detail:'attnres-final',changed:true,sub:'Embedding + all 8 block sums'});
    g.path('M 160 1275 L 160 1350');g.path('M 800 320 L 950 340 L 950 1382 L 300 1382',{tone:'blue',flow:'final-depth-read'});
    g.line(rail,1415,rail,1440);g.node('finalnorm','Final RMSNorm',20,1440,280,50,{detail:'norm'});
    g.line(rail,1490,rail,1515);g.node('head','LM head',20,1515,280,65,{detail:'lm-head',sub:'Untied · 200,058 logits'});g.line(300,1547,335,1547);g.node('softcap','30 * tanh(logits / 30)',335,1515,300,65,{activation:true,detail:'lm-head',sub:'Fixed logit softcap'});
    g.description='Orange flow is the current block sum, not the depth-attention mixture. Each branch reads across depth, then adds only its output after static ShortConv. Global layers read three independent mixtures for Q/K/V.';
    g.note='SWA: learned static K/V kernels. Global: static K/V kernels plus input-dependent learned taps. Attention-output and MoE-output convolutions stay static in all 48 layers. At each 6-layer boundary the old sum is stored, not added into the new sum.';return g;
  }
  // Inkling 2 Mini, Goodfire Figs. 1–3. Keep read provenance separate
  // from residual writes, module colors and the player's dependency graph.
  const miniDepth={inklingRead:'depth'},miniCross={inklingRead:'cross-loop',dashed:true};
  function inkling2AttnRes(p,read='attention') {
    const state=p.inklingRead;
    const triple=state?state.queries===3:read==='attention'&&!p.window,final=read==='final';
    const message=state?state.messages.length>0:!!p.messageInput&&!final;
    const g=graph('Inkling 2 · '+(final?'final':read==='mlp'?'MoE':triple?'Q / K / V':'SWA')+' depth read',message?1130:925);
    g.width=960;
    if(state?.direct){
      g.height=365;
      g.node('embedding','Normalized embedding',285,18,390,68,{sub:'Layer 1 · direct read'});
      g.line(480,86,480,138);
      g.node('read','Input rmsnorm',285,138,390,66,{sub:'No depth query at the first attention'});
      g.line(480,204,480,256);
      g.node('destination','Q / K / V projections',285,256,390,68,{detail:'attention',sub:'One input to SWA'});
      g.description='Layer 1 reads the embedding directly. The first learned depth query belongs to the MoE.';
      return g;
    }
    const sources=state?.sources,partial=!final&&(!state||sources.some(v=>v.group===state.group.index));
    const completed=sources?sources.length-1-Number(partial):null;
    const labels=[[0,'Normalized embedding']];
    if(completed!==0)labels.push([1,completed==null?'Completed block sums':completed+' completed block sum'+(completed===1?'':'s')]);
    if(partial)labels.push([2,'Current partial sum']);
    labels.forEach(([id,label],i)=>{
      const c=480+(i-(labels.length-1)/2)*320;
      g.node('source'+id,label,c-140,20,280,60);
      g.path(`M ${c} 80 L ${c} 110 L 480 110 L 480 140`);
    });
    g.node('sources','Stack depth sources S',280,140,400,55,{sub:'[B, T, '+(sources?.length||'sources')+', D]'});
    g.line(480,195,480,225);
    g.node('source-norm','RMSNorm',280,225,400,75,{normGain:'none',sub:'Same normalized states supply depth K and V'});
    const lanes=triple?['Q','K','V']:[''];
    const layer=state?(state.unit.application?.stored??state.unit.index)+1:'ℓ';
    lanes.forEach((key,i)=>{
      const x=triple?20+i*320:320,c=x+140,suffix=key?'-'+key.toLowerCase():'';
      const q='w'+(final?'out':(key||(read==='mlp'?'M':'A'))+layer);
      // The learned vector enters from the left. The normalized values bypass softmax.
      g.node('depth-query'+suffix,'Learned query'+(key?' · '+key:''),x,348,184,64,
        {depthQuery:true,sub:q+' · ['+p.hiddenSize.toLocaleString('en-US')+']'});
      g.path(`M ${x+92} 412 L ${x+92} 445`);
      g.path(`M 480 300 L 480 323 L ${x+218} 323 L ${x+218} 445`);
      g.node('scores'+suffix,'Depth score',x,445,258,54,{changed:true,sub:q+' · Kᵢ'});
      g.line(c,499,c,526);
      g.node('scale'+suffix,'/ sqrt('+p.hiddenSize.toLocaleString('en-US')+')',x,526,258,41,{fixedScale:true});
      g.line(c,567,c,592);
      g.node('weights'+suffix,'Softmax across depth',x,592,258,55,{activation:true,sub:key?'Independent '+key+' weights':'One set of source weights'});
      g.line(c,647,c,673);
      g.node('mixture'+suffix,'Weighted sum of V',x,673,258,59,{gate:true,sub:(key?'h'+key:'h')+' = Σᵢ αᵢ Vᵢ'});
      g.text('K',x+200,388,{width:22,size:14});
      if(triple){
        g.path(`M ${x+218} 323 L ${x+288} 323 L ${x+288} 702 L ${x+258} 702`,{tone:'blue'});
        g.text('V',x+274,555,{width:18,size:14});
      }else{
        g.node('values','Normalized values V',633,442,267,66,{sub:'Same vectors as depth keys'});
        g.path('M 538 323 L 766 323 L 766 442',{tone:'blue'});
        g.path('M 766 508 L 766 702 L 578 702',{tone:'blue'});
      }
      const y=message?965:765;
      if(message){
        const u=key||(read==='mlp'?'M':'Q/K/V');
        g.path(`M ${c} 732 L ${c} 746 L ${x+35} 746 L ${x+35} 865`,miniDepth);
        g.node('past'+suffix,u+' message read',x+65,765,215,70,
          {depthQuery:true,detail:'loop-message',sub:'Prior A, B · '+(u==='Q/K/V'?'3 queries':'query v'+u)});
        g.line(x+172,835,x+172,865,miniCross);
        g.node('message'+suffix,key?key+' message gate':read==='mlp'?'MoE message gate':'Q / K / V message gates',x,865,280,70,
          {gate:true,detail:'loop-message',sub:'(1 − f) ⊙ h'+key+' + g ⊙ m'+u});
      }
      g.line(c,message?935:732,c,y);
      g.node('read'+suffix,final?'Final RMSNorm':'Input RMSNorm',x,y,280,63,
        {sub:triple?'Independent '+key+' gain':message&&read==='attention'?'Each gated input uses the same gain':'Learned gain after depth mixing'});
      g.line(c,y+63,c,y+93);
      g.node('destination'+suffix,final?'lmhead':read==='mlp'?'MoE':key?key+' projection':'Q / K / V projections',x,y+93,280,55,
        {detail:final?'lm-head':read==='mlp'?'moe':'attention',sub:!triple&&read==='attention'?(message?'Shared read · three message gates':'Shared input to all three projections'):''});
    });
    g.description=triple?'Three learned pseudo-queries read the same available sources, producing three independent depth softmax distributions and inputs for Q, K and V. These are depth reads, not token-attention heads.':'One learned pseudo-query mixes available depth sources at the same token position. '+(final?'The final mixture feeds final RMSNorm and the LM head.':read==='mlp'?'The MoE has its own selector, separate from the attention selector.':'SWA shares its depth mixture across Q/K/V.');
    g.note='Queries are static learned parameters; source weights depend on each token. Both depth keys and values use gain-free RMSNorm. No future layer is needed: read existing sums, compute one sublayer, then add its output. Layer 1 attention reads the embedding directly. '+(message?'On core passes 2/3, message gates act after the depth read and before input normalization.':'');
    return g;
  }
  function inkling2QkClip(p) {
    const global=!p.window,g=graph('Inkling 2 · Q/K norm clipping',770);g.width=920;
    for(const [key,x,label] of [['q',25,'Q projection'],['k',485,'K projection + ShortConv']]){
      const c=x+190;g.node(key+'-input',label,x,20,380,60,{sub:'Per-token, per-head vector · 128 channels'});
      if(key==='q'){g.line(c,80,c,120);g.node('q-gain','* learned channel vector g_Q',x,120,380,75,{learnedScale:true,sub:'['+p.heads+', 128] · changes direction and magnitude'});}
      g.line(c,key==='q'?195:80,c,220);g.node(key+'-clip','L2 clip',x,220,380,90,{normalization:true,sub:'z * min(1, sqrt(512) / (||z||_2 + eps))'});
      g.line(c,310,c,350);g.node(key+'-bounded','Norm <= sqrt(512)',x,350,380,65,{sub:'Below the cap: unchanged (apart from eps)'});
      if(global&&key==='q'){g.line(c,415,c,455);g.node('q-tau','* tau(position)',x,455,380,60,{fixedScale:true,sub:'Global only · after clipping'});}
      g.path(`M ${c} ${global&&key==='q'?515:415} L ${c} 550 L 445 550 L 445 590`);
    }
    g.node('scores','Token scores: QK^T / sqrt(128)',220,590,450,65,{fixedScale:true});
    g.text('Clips projected activations; does not constrain the Q/K weight matrices.',460,705,{size:12,width:850});
    g.description='Q uses a learned 128-channel vector for each head, not one scalar per head. It can change direction as well as magnitude before L2 clipping. K has no learned gain. Moving a gain between Q and K before separate clipping is not generally equivalent.';
    g.note='SDPA divides by sqrt(head_dim); Inkling 1 divides by head_dim. The sqrt(512) bound applies at the clip output. Global attention subsequently multiplies Q by tau(position), so its final norm may be larger. These operations constrain activations, not projection weights.';
    return g;
  }
  function inkling2Attention(p) {
    const global=!p.window,g=graph('Inkling 2 · '+(global?'global':'sliding-window')+' attention',1530);g.width=1020;
    if(!global){
      g.node('input',p.id==='first'?'Direct embedding':'Shared depth read',270,20,280,55,{detail:'attnres'});g.line(410,75,410,105);
      g.node('input-norm','RMSNorm',270,105,280,55,{sub:'One normalized input for Q/K/V'});
    }
    for(const [i,x] of [145,410,675].entries()){
      if(global){
        g.node('input'+i,['Q depth read','K depth read','V depth read'][i],x-115,20,230,55,{detail:'attnres'});
        g.line(x,75,x,105);g.node('input-norm'+i,'RMSNorm',x-115,105,230,55,{sub:'Independent learned gain'});g.line(x,160,x,200);
      }else g.path(`M 410 160 L 410 180 L ${x} 180 L ${x} 200`);
      g.node(['q','k','v'][i],['Q projection','K projection','V projection'][i],x-115,200,230,65,{sub:(i?'8':'48')+' heads * 128'});
      if(i){g.line(x,265,x,305);g.node('kv-conv'+i,global?'Dynamic ShortConv':'Static ShortConv',x-115,305,230,85,{detail:global?'dynamic-shortconv':'static-shortconv',changed:global,sub:global?'Static + token-dependent taps · / 3':'Learned channel taps · / sqrt(5)'});
        if(global)g.path(`M ${x+115} 132 L ${x+128} 132 L ${x+128} 347 L ${x+115} 347`,{dashed:true,changed:true});
      }
    }
    g.line(145,265,145,435);g.node('q-clip','Channel scale -> L2 clip',30,435,230,75,{normalization:true,detail:'qk-clip',sub:'Learned ['+p.heads+', 128] vector · cap sqrt(512)'});
    g.line(410,390,410,435);g.node('k-clip','L2 clip',295,435,230,75,{normalization:true,detail:'qk-clip',sub:'Per head · cap sqrt(512)'});
    g.line(675,390,675,435);g.node('v-norm','RMSNorm',560,435,230,75,{normGain:'none',sub:'Per head · no gain'});
    if(global){g.line(145,510,145,545);g.node('q-scale','* tau(position)',30,545,230,55,{fixedScale:true});}
    g.path(`M 145 ${global?600:510} L 145 635 L 205 635 L 205 675`);g.path('M 410 510 L 410 635 L 315 635 L 315 675');
    g.node('scores','QK^T / sqrt(128)',55,675,410,55,{fixedScale:true});g.line(260,730,260,770);
    g.node('relative','Add relative-position bias',55,770,410,75,{sub:'Learned 16-profile mixture · 1,024 distances'});
    g.path(`M ${global?145:410} 160 L ${global?145:410} 180 L 905 180 L 905 350`);
    g.node('relative-proj','Relative projection',805,350,200,60,{sub:'48 heads * 16 coefficients'});
    g.line(905,410,905,440);g.node('relative-clip','Learned scale + L2 clip',805,440,200,75,{normalization:true,sub:'Per head · cap 8'});
    if(global){g.line(905,515,905,550);g.node('relative-scale','* tau(position)',805,550,200,55,{fixedScale:true});}
    g.line(905,global?605:515,905,650);g.node('relative-bank','Mix distance profiles',805,650,200,85,{sub:'Learned bank · 16 * 1,024'});
    g.path('M 905 735 L 905 807 L 465 807',{dashed:true});
    g.line(260,845,260,885);g.node('mask',global?'Causal global mask':'Causal SWA mask · 1,024',55,885,410,60);
    g.line(260,945,260,985);g.node('sink','Append dynamic sink logit',55,985,410,60,{gate:true,sub:'Q input -> 48 logits; sink has no V'});
    g.path(`M ${global?145:410} 160 L ${global?145:410} 180 L 1010 180 L 1010 1015 L 465 1015`,{dashed:true});
    g.line(260,1045,260,1080);g.node('softmax','Softmax',110,1080,300,50,{activation:true});
    g.line(260,1130,260,1165);g.node('av','Real-token weights * V',55,1165,410,60);g.path('M 675 510 L 675 1195 L 465 1195');
    g.path(`M ${global?145:410} 160 L ${global?145:410} 180 L 1015 180 L 1015 1240 L 1005 1240`);g.node('gate','Projection -> sigmoid',790,1205,215,70,{gate:true,sub:'Elementwise · from Q input'});
    g.line(260,1225,260,1288);g.path('M 897 1275 L 897 1300 L 272 1300');g.sum(260,1300,'*');
    g.line(260,1312,260,1355);g.node('out','Output projection',55,1355,410,65,{projection:{widths:[6144,4608]},sub:'6,144 -> 4,608; then static output ShortConv'});
    g.description=global?'Global attention receives three independently normalized depth mixtures. K/V dynamic taps are projected from their respective normalized depth inputs, before the K/V projections. Relative bias, sink and output gate use the Q input.':'SWA shares one normalized depth mixture across Q/K/V. Its K/V convolutions have learned per-channel taps shared across token positions. No text RoPE is used.';
    g.note='40 SWA + 8 global layers, repeating 5:1. SDPA uses / sqrt(head_dim), versus / head_dim in Inkling 1. '+(global?'tau = 1 + 0.1 * log(max((position + 1)/8192, 1)) scales both Q and the clipped relative-profile coefficients. ':'')+'The sink absorbs probability mass with zero V; the sigmoid output gate then controls individual channels. Output and MoE ShortConv remain static even in global layers.';return g;
  }
  function inkling2ShortConv(dynamic) {
    const g=graph('Inkling 2 · '+(dynamic?'dynamic':'learned static')+' ShortConv',dynamic?960:850);g.width=dynamic?980:780;
    if(dynamic){
      g.node('conditioning','Normalized K or V depth input z[t]',260,20,460,65,{sub:'Width 4,608 · before K/V projection'});
      g.path('M 490 85 L 490 100 L 220 100 L 220 125');g.path('M 490 100 L 740 100 L 740 125');
      g.node('kv-projection','K or V projection',70,125,300,65,{projection:{widths:[4608,1024]},sub:'4,608 -> 8 * 128'});
      g.node('tap-projection','Learned tap projection',570,125,340,65,{changed:true,projection:{widths:[4608,32]},sub:'4,608 -> 8 heads * 4 taps'});
      g.line(220,190,220,230);g.node('projected','Current projected x[t]',80,230,280,65,{sub:'[B, T, 1,024] · also feeds the skip'});
      g.line(220,295,220,345);g.node('window','Current + previous 3 tokens',80,345,280,75,{sub:'Projected history x[t-lag, c]'});
      g.path('M 740 190 L 740 210 L 795 210 L 795 235');g.node('dynamic-taps','Token-dependent taps',660,235,270,90,{changed:true,sub:'u[t, h, lag] · broadcast within each KV head'});
      g.node('static-taps','Learned static taps',370,235,270,90,{sub:'s[c, lag] · one kernel per channel'});
      g.path('M 505 325 L 505 380 L 638 380');g.path('M 795 325 L 795 380 L 662 380');g.sum(650,380);
      g.line(650,392,650,430);g.node('weights','s[c, lag] + u[t, h, lag]',490,430,320,65,{changed:true,sub:'Four combined coefficients per channel'});
      g.path('M 220 420 L 220 550 L 428 550');g.path('M 650 495 L 650 550 L 452 550');g.sum(440,550,'*');
      g.line(440,562,440,595);g.node('sum','Sum four weighted taps',290,595,300,65,{sub:'Sum over lag = 0, 1, 2, 3'});
      // The skip forks from the projection OUTPUT, not a side port on its matmul.
      g.path('M 220 315 L 35 315 L 35 720 L 428 720',{residual:true});g.line(440,660,440,708);g.sum(440,720);
      g.text('Current x[t] skip',150,700,{size:11,width:210});
      g.line(440,732,440,765);g.node('scale','/ sqrt(9) = / 3',235,765,410,65,{fixedScale:true,sub:'1 residual + 4 static + 4 dynamic terms'});
      g.line(440,830,440,875);g.node('output','ShortConv output y[t]',270,875,340,55,{sub:'Same shape as projected K or V'});
    }else{
      g.node('input','Convolution input x[t]',220,20,340,65,{sub:'Projected K/V or attention/MoE output'});
      g.path('M 390 85 L 390 115 L 570 115 L 570 165');
      g.node('window','Current + previous 3 tokens',400,165,340,85,{sub:'One independent convolution per channel'});
      g.node('weights','Learned kernel w[c, lag]',60,165,300,85,{sub:'Shared over token positions; not frozen'});
      // Dock both arrows at the multiplication boundary, so the circle cannot hide them.
      g.path('M 570 250 L 570 330 L 402 330');g.path('M 210 250 L 210 330 L 378 330');g.sum(390,330,'*');
      g.line(390,342,390,380);g.node('sum','Sum four weighted taps',220,380,340,65,{sub:'Sum over lag = 0, 1, 2, 3'});
      g.path('M 390 105 L 25 105 L 25 520 L 378 520',{residual:true});g.line(390,445,390,508);g.sum(390,520);
      g.text('Current x[t] skip',140,500,{size:11,width:200});
      g.line(390,532,390,570);g.node('scale','/ sqrt(1 + 4) = / sqrt(5)',180,570,420,65,{fixedScale:true,sub:'1 residual + 4 learned static taps'});
      g.line(390,635,390,675);g.node('output','ShortConv output y[t]',220,675,340,65,{sub:'Same channel width · no activation'});
      g.text('Output branches: y[t] is written to the block sum after this module.',390,790,{size:11,width:710});
      g.text('Also used for SWA K/V; global K/V uses Dynamic ShortConv.',390,825,{size:11,width:710});
    }
    g.description=dynamic?'The normalized K/V depth input splits into a feature projection and a tap projection. Learned static taps and token-dependent taps are added, multiplied by four projected causal tokens, and summed. Add the current projected x[t] through the separate skip, then divide by sqrt(9) = 3. K and V use separate copies of this module.':'Static describes reuse across token positions. The channelwise convolution weights are learned during training. A local module residual and deterministic scale follow the convolution.';
    g.description+=dynamic?' Taps depend on the current input but are predicted directly, without QK comparisons against each neighbor.':' Unlike attention, this weighted sum uses learned relative-position taps rather than QK-based weights.';
    g.note='Both variants are causal, kernel size 4, computed in FP32 and cast back. The module residual is separate from the orange block-sum accumulation. Dynamic taps have no sigmoid or softmax. '+(dynamic?'Only K/V in eight global layers use this variant.':'Used for K/V in forty SWA layers and for both output branches in all forty-eight layers.');return g;
  }
  function beamInklingMoe(p) {
    const beam=p.decoderVariant==='beam',g=graph((beam?'Beam':'Inkling 2')+' · expert routing',1105);g.width=860;
    g.node('input','Normalized MoE input',265,20,330,55,{sub:'Width '+p.hiddenSize});g.path('M 430 75 L 430 100 L 200 100 L 200 135');g.path('M 430 100 L 615 100 L 615 235');
    g.node('router','Router projection -> sigmoid',20,135,360,75,{gate:true,sub:p.hiddenSize+' -> '+p.moe.experts});g.line(200,210,200,250);
    g.node('selection','Scores + correction bias',20,250,360,65,{sub:'Selection only; original scores supply weights'});g.line(200,315,200,350);
    g.node('groups',beam?'Select 4 / 8 expert groups':'Top-8 / 384 experts',20,350,360,65,{sub:beam?'Group score = sum of its top-2 scores':'No shared expert'});g.line(200,415,200,455);
    g.node('select',beam?'Top-8 / 256 within selected groups':'Gather selected original scores',20,455,360,70);g.line(200,525,200,565);
    g.node('weights','Renormalize original sigmoid scores',20,565,360,70,{gate:true});
    g.node('token','Token input x',460,235,310,70,{sub:'Each expert: '+p.hiddenSize+' -> '+p.ffnSize+' -> '+p.hiddenSize});
    routedExpertFanout(g,{active:8,total:p.moe.experts,y:730,input:{x:615,y:305},selection:{x:380,y:490,viaX:420},output:{x:320,y:925}});
    g.path('M 20 600 L 8 600 L 8 957 L 165 957',{dashed:true});
    g.node('combine','Sum weighted expert outputs',165,925,310,65);g.line(320,990,320,1030);
    g.node('scale',beam?'* 2.5':'* 8',165,1030,310,55,{fixedScale:true});
    g.description='Only eight routed experts run for each token. Correction bias affects selection, not the normalized mixing weights. There is no shared expert.';
    g.note=beam?'SwiGLU experts; group-limited routing. The combined output receives RMSNorm and DSRes in Overview.':'Fixed routed scale 8; no additional learned global routing scale, unlike Inkling 1. Softcapped SwiGLU experts. The combined output receives static ShortConv before block-sum addition.';return g;
  }
  function inkling2Expert() {
    const g=graph('Inkling 2 · softcapped SwiGLU expert',850);g.width=850;
    g.node('input','Expert input',260,20,330,55,{sub:'Width 4,608'});
    g.path('M 425 75 L 425 105 L 205 105 L 205 140');g.path('M 425 105 L 645 105 L 645 140');
    g.node('up','Up projection',30,140,350,65,{projection:{widths:[4608,2304]},sub:'4,608 -> 2,304'});g.node('gate-proj','Gate projection',470,140,350,65,{projection:{widths:[4608,2304]},sub:'4,608 -> 2,304',gate:true});
    g.line(205,205,205,265);g.node('up-cap','25 * tanh(up / 25)',30,265,350,65,{activation:true});
    g.line(645,205,645,265);g.node('gate-factor','4 * tanh(g / 4) * sigmoid(g)',470,265,350,85,{activation:true,sub:'Sigmoid sees raw g, not softcapped g'});
    g.path('M 205 330 L 205 445 L 413 445');g.path('M 645 350 L 645 445 L 437 445');g.sum(425,445,'*');
    g.line(425,457,425,510);g.node('down','Down projection',240,510,370,65,{projection:{widths:[2304,4608]},sub:'2,304 -> 4,608'});
    g.line(425,575,425,625);g.node('output','Expert output',240,625,370,60);
    g.description='The two linear factors are independently softcapped. The sigmoid still receives the unbounded gate projection. There is no expert latent adapter or shared-expert branch.';return g;
  }
  function inkling2Head() {
    const g=graph('Inkling 2 · final output',720);g.width=600;
    for(const [i,label,detail,sub] of [[0,'Final Block AttnRes','attnres','Embedding + all 8 block sums'],[1,'Final RMSNorm','norm','Learned gain'],[2,'Untied LM head',null,'4,608 -> 200,058'],[3,'30 * tanh(logits / 30)',null,'Fixed logit softcap'],[4,'200,058 vocabulary logits',null,'Direct output width']]){
      g.node('head'+i,label,100,20+i*135,400,80,{detail,sub,activation:i===3});if(i<4)g.line(300,100+i*135,300,155+i*135);
    }
    g.description='A final learned depth read precedes the final RMSNorm and untied output head. The linked lmhead produces 200,058 logits directly, then applies the softcap.';
    g.note='No fixed 1/24 readout multiplier, unlike Inkling 1.';return g;
  }

  // Qwen3-Next: original unnumbered architecture figure and v4.57.1 code reviewed.
  function qwenNextOverview(p,original,layer,changes){
    const g=overview(original,layer,changes),a=g.nodes.find(n=>n.id==='attention');
    g.mixerRoutes=['DeltaNet','GA'];
    a.changed=true;
    a.label=p.attention==='GQA'?'Gated global attention':'Gated DeltaNet';
    a.sub=p.attention==='GQA'?'16 Q / 2 KV · partial RoPE · sigmoid gate':'16 QK / 32 V heads · causal ShortConv';
    g.nodes.find(n=>n.id==='ffn').sub='10 / 512 routed + 1 gated shared';
    g.note='36 DeltaNet + 12 gated attention layers, in 3:1 order; MoE in all 48 layers. Select a mixer to inspect its own path. MTP is a separate training branch.';
    return g;
  }
  function qwenNextDelta(){
    const g=graph('Qwen3-Next · Gated DeltaNet',1240);g.width=1080;
    g.node('input','Normalized input',350,20,380,60,{sub:'[B, T, 2,048]'});
    g.path('M 540 80 L 540 110');g.line(540,110,310,110);g.line(540,110,910,110);
    g.line(310,110,310,140);g.node('qkvz','Packed Q / K / V / z projection',30,140,560,70,{projection:{widths:[2048,12288]},sub:'Logical slices: 2,048 + 2,048 + 4,096 + 4,096'});
    g.line(910,110,910,140);g.node('ba','Packed b / a projection',760,140,300,70,{projection:{widths:[2048,64]},gate:true,sub:'Split 32 + 32 headwise scalars'});
    g.line(310,210,310,250);g.node('split','Split Q / K / V and z',30,250,560,60,{sub:'QKV: [B, T, 8,192]; z: [B, T, 4,096]'});
    g.line(310,310,310,350);g.node('conv','Depthwise causal ShortConv',30,350,560,65,{sub:'Q / K / V only · kernel 4 · 8,192 channels'});
    g.line(310,415,310,450);g.node('silu','SiLU',30,450,560,50,{activation:true});
    g.line(310,500,310,535);g.node('reshape','Split and reshape heads',30,535,560,75,{sub:'Q,K: [B, T, 16, 128]; V: [B, T, 32, 128]',tensorOperation:true});
    g.path('M 310 610 L 310 640 L 150 640 L 150 675');g.path('M 310 640 L 470 640 L 470 675');
    g.node('qk-norm','Q / K L2 norm + repeat',20,675,280,80,{normalization:true,sub:'16 heads -> 32 heads; two V heads share each Q/K'});
    g.node('values','V heads',340,675,250,80,{sub:'[B, T, 32, 128]'});
    g.path('M 910 210 L 910 235 L 825 235 L 825 260');g.path('M 910 235 L 985 235 L 985 260');
    g.node('write-sigmoid','Sigmoid',760,260,130,60,{activation:true,sub:'beta = sigmoid(b)'});
    g.node('decay-softplus','Softplus',920,260,140,60,{activation:true,sub:'s = softplus(a + dt_bias)'});
    g.line(990,320,990,355);g.node('decay-scale','Learned decay scale',920,355,140,85,{learnedScale:true,sub:'g = -exp(A_log) * s'});
    g.line(990,440,990,475);g.node('retention-exp','Exp',920,475,140,60,{activation:true,sub:'alpha = exp(g)'});
    g.path('M 590 280 L 665 280 L 665 925');g.node('z-gate','SiLU(z)',610,925,220,60,{activation:true,sub:'[B, T, 32, 128]'});
    g.path('M 150 755 L 150 790 L 270 790 L 270 820');g.path('M 465 755 L 465 790 L 430 790 L 430 820');
    g.path('M 825 320 L 825 845 L 590 845');g.path('M 990 535 L 990 875 L 590 875');
    g.node('delta','Gated delta-rule state update / read',30,820,560,80,{changed:true,sub:'32 states [128, 128]; Q scaled by 1 / sqrt(128)'});
    g.line(310,900,310,935);g.node('output-norm','Per-V-head RMSNorm',30,935,560,60,{normGain:'learned',sub:'Pinned code uses a direct learned gain'});
    g.line(310,995,310,1023);g.path('M 720 985 L 720 1035 L 322 1035');g.sum(310,1035,'*');
    g.line(310,1047,310,1080);g.node('merge','Merge value heads',30,1080,560,55,{sub:'[B, T, 32, 128] -> [B, T, 4,096]',tensorOperation:true});
    g.line(310,1135,310,1165);g.node('d-out','Output projection',30,1165,560,60,{projection:{widths:[4096,2048]}});
    g.description='The packed projection is split before Q/K/V convolution. z bypasses convolution; a/b control recurrence. L2-normalized Q/K heads are repeated to match V heads. The state is updated causally, then read with Q. Output normalization precedes the SiLU gate.';
    g.note='State update: S = alpha * S; delta = beta * (v - k^T S); S = S + k delta^T; y = q^T S. No softmax score matrix or RoPE. The official figure labels the output norm zero-centered, while the pinned code uses rms(x) * W_g; the diagram follows the code.';return g;
  }
  function qwenNextAttention(){
    const g=graph('Qwen3-Next · gated global attention',1210);g.width=1040;
    g.node('input','Normalized input',310,20,420,60,{sub:'[B, T, 2,048]'});g.line(520,80,520,105);g.line(520,105,130,105);g.line(520,105,910,105);
    for(const [id,label,x,w,heads] of [['q-projection','Q projection',20,4096,16],['k-projection','K projection',280,512,2],['v-projection','V projection',540,512,2],['gate-projection','Gate projection',800,4096,16]]){
      g.line(x+110,105,x+110,140);g.node(id,label,x,140,220,70,{projection:{widths:[2048,w]},gate:id==='gate-projection'});
      g.line(x+110,210,x+110,250);g.node(id+'-shape','Reshape',x,250,220,70,{sub:`[B, ${heads}, T, 256]`,tensorOperation:true});
    }
    for(const [id,x] of [['q',20],['k',280]]){
      g.line(x+110,320,x+110,355);g.node(id+'-norm','RMSNorm',x,355,220,65,{normGain:'zero-centered',sub:'Per head · before RoPE'});
      g.line(x+110,420,x+110,455);g.node(id+'-rope','Partial RoPE',x,455,220,70,{changed:true,sub:'64 / 256 dimensions · theta 10M'});
    }
    g.path('M 130 525 L 130 560 L 200 560 L 200 600');g.path('M 390 525 L 390 560 L 350 560 L 350 600');
    g.node('scores','QK^T / sqrt(256)',40,600,470,55,{fixedScale:true});g.line(275,655,275,690);
    g.node('mask','Causal global mask',40,690,470,55);g.line(275,745,275,780);g.node('softmax','Softmax',40,780,470,55,{activation:true});
    g.line(275,835,275,870);g.node('av','Attention weights * V',40,870,470,60,{sub:'K/V broadcast: 2 heads -> 16 Q heads'});g.path('M 650 320 L 650 900 L 510 900');
    g.line(910,320,910,870);g.node('sigmoid','Sigmoid',800,870,220,60,{activation:true});
    g.line(275,930,275,973);g.path('M 910 930 L 910 985 L 287 985');g.sum(275,985,'*');
    g.line(275,997,275,1030);g.node('merge','Merge heads',40,1030,470,55,{sub:'[B, 16, T, 256] -> [B, T, 4,096]',tensorOperation:true});
    g.line(275,1085,275,1120);g.node('o-projection','Output projection',40,1120,470,65,{projection:{widths:[4096,2048]}});
    g.description='Q/K normalization precedes partial RoPE in both the original figure and released code. Each KV head is shared by eight query heads. A separate input-dependent sigmoid gate multiplies each attention output channel before O projection.';
    g.note='Q and gate are mathematical slices of one packed 2,048 -> 8,192 projection, split within each Q head. Separate paths show how the two slices enter the attention computation.';return g;
  }
  function qwenNextMoe(p){
    const g=moe(p,['moe']);g.title='Qwen3-Next · sparse and shared experts';shiftGraphBelow(g,800,200);g.height=1160;
    const n=id=>g.nodes.find(n=>n.id===id);
    n('router').label='Router projection -> softmax';n('router').sub='2,048 -> 512 scores';
    n('select').sub='10 / 512; renormalize selected probabilities';n('combine').sub='Sum ten weighted SwiGLU outputs';
    // The always-evaluated shared path has its own input-dependent scalar gate.
    g.edges=g.edges.filter(e=>!/^M 615 775 /.test(e.d));
    g.node('shared-gate','Shared gate projection -> sigmoid',460,815,310,75,{gate:true,projection:{widths:[2048,1]},sub:'From the same normalized input x'});
    g.path('M 845 737 L 845 852 L 770 852');
    g.path('M 615 775 L 400 775 L 400 930 L 513 930');g.path('M 615 890 L 615 930 L 537 930');g.sum(525,930,'*');
    g.path('M 525 942 L 525 1010 L 525 1045 L 332 1045');
    g.description='Softmax routing selects ten of 512 experts, with the selected probabilities renormalized. One shared expert is always evaluated and weighted by sigmoid(W_shared x). Both expert types use width-512 SwiGLU. The two contributions are added.';
    g.note='The shared gate is scalar per token; the attention gate is elementwise. Selected expert IDs illustrate one token.';return g;
  }

  // Same operations were checked in inkling2_loop, including the separate message gates.
  function miniAttentionMessageInputs(g,p){
    // Later SWA passes share a depth read and norm parameters, not the gated inputs.
    const lanes=[145,410,675],keys=['Q','K','V'];
    if(p.window){
      g.nodes=g.nodes.filter(n=>n.id!=='input-norm');
      g.edges=g.edges.filter(e=>e.d!=='M 410 75 L 410 105'&&!/^M 410 160 L 410 180 L \d+ 180 L \d+ 200$/.test(e.d));
      for(const e of g.edges)e.d=e.d.replace(/^M 410 160 L 410 180 /,'M 145 160 L 145 180 ');
      lanes.forEach((x,i)=>{
        g.node('input-norm'+i,'RMSNorm',x-115,105,230,55,{sub:'Same gain W_g across Q/K/V'});
        g.line(x,160,x,200);
      });
    }else{
      g.edges=g.edges.filter(e=>!lanes.some(x=>e.d===`M ${x} 75 L ${x} 105`));
    }
    shiftGraphBelow(g,105,245);
    lanes.forEach((x,i)=>{
      const key=keys[i];
      g.node('past-'+key.toLowerCase(),key+' message read',x-43,123,158,70,
        {depthQuery:true,detail:'loop-message',sub:'Prior A, B · query v'+key});
      g.node('message-'+key.toLowerCase(),key+' message gate',x-115,225,230,75,
        {gate:true,detail:'loop-message',sub:'(1 − f'+key+') ⊙ h'+(p.window?'':key)+' + g'+key+' ⊙ m'+key});
      g.path(`M ${p.window?410:x} 75 L ${p.window?410:x} 96 L ${x-80} 96 L ${x-80} 225`,miniDepth);
      g.line(x+36,193,x+36,225,miniCross);
      g.line(x,300,x,350);
    });
    g.description=(p.window?'One SWA depth read fans out to three independent Q/K/V message gates. The same rmsnorm gain is applied separately to the resulting inputs.':'Global attention has separate Q/K/V depth reads, message gates and input rmsnorm gains.')+' These gates are used only in core passes 2 and 3; pass 2 reads pass 1 messages and pass 3 reads pass 2. Gate and message-query parameters are reused across passes.';
  }
  function miniGraph(p,view){
    let g;
    if(view==='overview')g=inkling2Overview(p);
    else if(view==='attention')g=inkling2Attention(p);
    else if(view.startsWith('attnres'))g=inkling2AttnRes(p,view==='attnres-final'?'final':view==='attnres-mlp'?'mlp':'attention');
    else if(view==='qk-clip')g=inkling2QkClip(p);
    else if(view==='shortconv'||view==='static-shortconv')g=inkling2ShortConv(false);
    else if(view==='dynamic-shortconv')g=inkling2ShortConv(true);
    else if(view==='moe')g=beamInklingMoe(p);
    else if(view==='mlp'||view==='expert')g=inkling2Expert();
    else if(view==='lm-head')g=inkling2Head();
    else if(view==='loop-message')return miniMessage();
    else if(view==='loop-schedule')return miniLoopSchedule();
    else if(view==='pruning')return miniPruning();
    else return null;
    const replace=t=>typeof t==='string'?t.replace(/Inkling 2(?! Mini)/g,'Inkling 2 Mini').replace(/4,608|4608/g,'2,304').replace(/6,144|6144/g,'3,072').replace(/2,304 -> 2,304/g,'2,304 -> 1,152').replace(/2,304 -> 4,608/g,'1,152 -> 2,304').replace(/Top-8 \/ 384|top-8 \/ 384/g,'Top-8 / 128').replace(/48 heads/g,'24 heads').replace(/all 8 block sums/g,'4 retained block sums').replace(/nine sources: embedding \+ eight block sums/g,'five sources: embedding + four retained block sums'):t;
    for(const n of g.nodes){n.label=replace(n.label);n.sub=replace(n.sub);if(n.projection)n.projection.widths=n.projection.widths.map(w=>({4608:2304,6144:3072,2304:1152})[w]||w);}
    g.title=replace(g.title);g.description=replace(g.description);g.note=replace(g.note);g.texts.forEach(t=>t.text=replace(t.text));
    if(view==='overview'){
      g.nodes.find(n=>n.id==='output-conv0').label='Static output ShortConv';
      g.nodes.find(n=>n.id==='output-conv0').sub='After SWA or GA · not the internal K/V conv';
      g.nodes.find(n=>n.id==='ffn').sub='Top-8 / 128 · pruned from 384';
      g.nodes.find(n=>n.id==='ffn').changed=true;
      g.blockLabel='Layer application';g.texts.find(t=>t.text.startsWith('48 layers')).text='24 stored layers; middle 12 shared across 3 passes';
      g.texts.find(t=>t.text==='After all 48 layers').text='After the final 6 layers (coda)';
      if(!p.emptyBlock)g.nodes.find(n=>n.id==='block-input').sub='Only current block outputs accumulate here';
      Object.assign(g.nodes.find(n=>n.id==='depth-bank'),{label:'Current-pass sources',sub:'Embedding and completed block sums'});
      for(const e of g.edges)if(/^read-(current|depth)-/.test(e.flow||''))e.tone='blue';
      g.nodes.find(n=>n.id==='head').sub='Untied · directly produces 200,058 logits';
      g.nodes.find(n=>n.id==='softcap').sub='No fixed 1/24 readout multiplier';
      g.node('loop-guide','Core A and B · 3 passes',670,1195,265,80,{detail:'loop-schedule',changed:true,sub:'1 AttnRes block per core · 6 layers each'});
      if(p.messageInput){
        insertAfterBand(g,[{id:'attnres0',steps:[{label:'Q / K / V message gates',sub:'Three separate previous-pass messages',gate:true,detail:'loop-message'}]}]);
        insertAfterBand(g,[{id:'attnres1',steps:[{label:'MLP message gate',sub:'Previous-pass MLP message',gate:true,detail:'loop-message'}]}]);
        // insertAfterBand carries labels/subtitles; annotate the inserted operation explicitly.
        for(const n of g.nodes)if(n.id.startsWith('attnres')&&n.id.includes('-shape-')){n.gate=true;n.detail='loop-message';}
        const gates=g.nodes.filter(n=>n.id.startsWith('attnres')&&n.id.includes('-shape-'));
        const y=gates[0].y;
        (g.forwardDependencies??=[]).push(['depth-bank','previous-messages']);
        g.node('previous-messages','Cross-loop attention',680,y,240,88,{forwardGroup:1,gate:true,detail:'loop-message',sub:'Previous pass · Core A and B sums'});
        gates.forEach((gate,i)=>{
          const cy=gate.y+gate.h/2;
          if(i===0)g.line(680,cy,gate.x+gate.w,cy,miniCross);
          else g.path(`M 800 ${y+88} L 800 ${cy} L ${gate.x+gate.w} ${cy}`,miniCross);
        });
        g.note='Core passes 2 and 3: current depth read -> message gate -> input RMSNorm. Q/K/V have separate gates even in SWA. At each core-pass boundary restore the prelude state and depth bank; receive messages from the previous pass. The orange rail is the current six-layer block sum.';
      }else g.note='Prelude and first core pass have no previous-pass messages. Core weights are reused, while KV and ShortConv caches are pass-specific. After pass 3 the coda executes once. Select the loop schedule to see the reset/message paths.';
    }
    if(view==='attention'){
      g.nodes.find(n=>n.id==='q').sub='24 heads * 128';g.nodes.find(n=>n.id==='relative-proj').sub='24 heads * 16 coefficients';
      g.nodes.find(n=>n.id==='sink').sub='Q input -> 24 logits; sink has no V';
      if(p.messageInput){
        miniAttentionMessageInputs(g,p);
        g.note+=' Pass 1 has no previous-pass messages. Passes 2/3 use separate Q/K/V gates even in SWA, with the same gate weights reused across passes.';
      }
    }
    if(view==='mlp'||view==='expert'){
      g.nodes.find(n=>n.id==='up').sub='2,304 -> 1,152';g.nodes.find(n=>n.id==='gate-proj').sub='2,304 -> 1,152';g.nodes.find(n=>n.id==='down').sub='1,152 -> 2,304';
    }
    if(view==='lm-head'){
      g.nodes.find(n=>n.id==='head2').sub='966 padding rows removed at load time';
      g.nodes.find(n=>n.id==='head4').label='200,058 vocabulary logits';
      g.nodes.find(n=>n.id==='head4').sub='Direct output width · no padding slice needed';
      g.description='Final depth read -> rmsnorm -> untied lmhead -> logit softcap. The released Mini lmhead directly produces 200,058 logits.';
      g.note='The saved unembedding has shape [201,024, 2,304]. The loader drops padding before the forward pass. The input vocabulary still has 201,024 slots.';
    }
    if(view==='moe'){
      g.nodes.find(n=>n.id==='groups').label='Top-8 / 128 experts';
      shiftGraphBelow(g,0,130);g.width=Math.max(g.width,920);
      g.node('pruning-summary','384 -> 128 experts per layer',20,20,880,85,{detail:'pruning',changed:true,sub:'Removed 256 experts and distilled for 1T tokens to produce Mini Base. Routing still selects 8.'});
    }
    g.note+=' 24 stored layers, 48 layer applications. Core parameters are shared across passes.';return g;
  }
  function miniLoopSchedule(){
    const g=graph('Inkling 2 Mini · shared-weight loop',1020);g.width=900;
    g.node('prelude','Initial 6 layers (prelude)',30,30,340,75,{sub:'Layers 1-6 · run once and save state + depth bank'});
    g.path('M 200 105 L 200 150 L 100 150',miniDepth);
    for(let i=0;i<3;i++){
      const y=200+i*230;
      g.node('pass'+i,'Shared core · pass '+(i+1)+'/3',300,y,410,95,{changed:true,sub:'Core A (L7–12) and B (L13–18) · 1 AttnRes block each'});
      g.path(`M 100 150 L 100 ${y+45} L 300 ${y+45}`,{flow:'prelude-'+i,tone:'blue'});
      if(i){
        g.node('message'+i,'Cross-loop attention',520,y-85,350,60,{detail:'loop-message',gate:true,sub:'Prior A, B → Q / K / V / MoE messages'});
        g.path(`M 710 ${y-230+45} L 880 ${y-230+45} L 880 ${y-55} L 870 ${y-55}`,miniCross);
        g.line(695,y-25,695,y,miniCross);
      }
    }
    g.line(505,755,505,805,miniDepth);g.node('coda','Final 6 layers (coda)',300,805,410,75,{sub:'Read e, prelude, A₃, B₃ and own P once nonempty'});
    g.line(505,880,505,925,miniDepth);g.node('output','Final depth read and LM output',230,925,550,65,{sub:'Depth mixture -> RMSNorm -> untied LM head'});
    g.description='6 + 12 * 3 + 6 = 48 layer applications, with 24 stored layers. Every core pass starts from the saved prelude state. Only messages cross from the previous pass; weights are shared, KV/convolution caches are separate.';
    g.note='Each 12-layer core contains two six-layer sums: Core A and Core B. Both supply the next pass\'s messages, read separately for Q/K/V/MoE at the same token. This extra depth-attention channel is an Inkling design choice, not a requirement of shared-weight looping.';return g;
  }
  function miniPruning(){
    const g=graph('Inkling 2 Mini · pruning and healing',810);g.width=1000;
    g.node('before','Before pruning',180,25,640,100,{sub:'384 routed experts per layer · top-8 per token · 1/48 active'});
    g.line(500,125,500,175);g.node('rank','Rank experts by usage',180,175,640,75,{changed:true,sub:'Rank each layer independently before healing'});
    g.path('M 500 250 L 500 285 L 250 285 L 250 325');g.path('M 500 285 L 760 285 L 760 325');
    g.node('kept','Keep 128',30,325,430,100,{changed:true,sub:'Most-used third · top-8 routing remains'});
    g.node('removed','Remove 256',540,325,430,100,{inactive:true,sub:'Two-thirds removed from the model; not merely inactive for this token'});
    g.line(245,425,245,490);g.node('heal','Heal on 1T distilled tokens',30,490,430,105,{sub:'From a larger internal Inkling model; remaining experts recover the lost capability'});
    g.line(245,595,245,655);g.node('released','Mini Base · after healing',30,655,430,105,{detail:'moe',changed:true,sub:'128 experts · top-8 · before SFT and RL'});
    g.text('Mini retains the same pruned backbone through SFT and RL.',740,560,{size:12,width:400});
    g.text('1/48 -> 1/16 is expert selection sparsity, not whole-model active parameter share.',740,675,{size:12,width:400});
    g.note='Thinking Machines released Mini Base on December 11, 2026. The checkpoint follows pruning and 1T tokens of distillation, before supervised fine-tuning and RL.';
    g.playbackReason='Training history diagram. Open MoE to play the released model’s token routing.';return g;
  }
  function miniMessage(){
    const g=graph('Inkling 2 Mini · previous-pass message gate',1150);g.width=920;
    g.node('h','Depth-wise AttnRes · h',20,20,380,65,{changed:true,detail:'attnres',sub:'Current pass · embedding, block sums and available P'});
    g.node('previous-a','Core A sum',500,20,190,65,{gate:true,sub:'Prior pass · L7–12'});
    g.node('previous-b','Core B sum',710,20,190,65,{gate:true,sub:'Prior pass · L13–18'});
    g.line(595,85,595,120,miniCross);g.line(805,85,805,120,miniCross);
    g.node('message-query','Learned message queries',240,130,235,70,{depthQuery:true,sub:'Q · K · V · MoE'});
    g.line(475,165,500,165);
    g.node('message-read','Cross-loop attention',500,120,400,90,{gate:true,sub:'K = V = rms(S) · softmax over Core A and B'});
    g.node('message','Message m · Q, K, V or MoE',500,250,400,65,{gate:true});g.line(700,210,700,250,miniCross);
    g.line(210,85,210,350,miniDepth);g.node('hnorm','RMSNorm',20,350,380,65,{normGain:'none'});g.line(700,315,700,350,miniCross);g.node('mnorm','RMSNorm',500,350,400,65,{normGain:'none'});
    g.path('M 210 415 L 210 450 L 355 450 L 355 480',miniDepth);g.path('M 700 415 L 700 450 L 565 450 L 565 480',miniCross);
    g.node('concat','Concat normalized h and message',240,480,440,65,{sub:'[B, T, 4,608]',tensorOperation:true});
    g.line(460,545,460,580);g.node('rank','Low-rank projection',240,580,440,65,{projection:{widths:[4608,64]},gate:true});
    g.path('M 460 645 L 460 680 L 210 680 L 210 710');g.path('M 460 680 L 710 680 L 710 710');
    g.node('forget','Forget projection -> tanh',20,710,380,80,{projection:{widths:[64,2304]},gate:true,sub:'f may be negative'});
    g.node('message-gain','Message projection -> tanh',500,710,400,80,{projection:{widths:[64,2304]},gate:true,sub:'Initially blocks the message'});
    g.path('M 210 790 L 210 845 L 460 845');g.path('M 700 790 L 700 845 L 460 845');
    g.node('mix',"h' = (1 - f) * h + g * message",180,880,560,90,{gate:true,sub:'Width 2,304; original unnormalized h and message'});g.path('M 460 845 L 460 880');
    g.path('M 20 52 L 8 52 L 8 925 L 180 925',miniDepth);g.path('M 900 282 L 912 282 L 912 925 L 740 925',miniCross);
    g.line(460,970,460,1010);g.node('norm','Sublayer input RMSNorm',180,1010,560,65,{sub:'After mixing; learned gain'});
    g.description='Two independent readers: current-pass Block AttnRes produces h; cross-loop attention produces a message from the previous pass\'s Core A/B sums. Both read the same token position, not other sequence positions. Separate readers and gates serve Q, K, V and MLP. Tanh gates are signed, so this is not a convex interpolation.';
    g.note='Thinking Machines reports that the gates initially block the entire message. Pass 1 has no incoming message. Pass 2 reads pass 1 and pass 3 reads pass 2. The same message-query and gate parameters are reused. SWA shares one current depth read and input rmsnorm gain but has separate Q/K/V message gates; GA has separate depth reads and norm gains too. Normalize h and message only to generate the gates; the mixture uses the original h and message. Cross-loop reading is additional to parameter sharing, not cross-token attention.';
    return g;
  }

  // GLM-5.4 specifies loop-level wiring. Within-layer prenorm/additive/MoE
  // paths are explicitly inherited from its identified GLM-5 base, not a
  // released GLM-5.4 implementation. Do not import numeric base dimensions.
  // Z.ai's GLM-5.4 architecture image fixes the cache wiring and budgets.
  // The factorized projections below follow the identified GLM-5 base.
  // Keep their dimensions symbolic. One toy query links all three views.
  function glm54Attention(p,view){
    const layer=p.currentLayer>=27&&p.currentLayer<=54?p.currentLayer:27,source=layer-(layer-27)%4;
    const local=view==='attention',index=view==='dsa-indexer',own=source===layer;
    const name=index?'Lightning Indexer · L'+source:local?'Pass 2 · two-bank MLA · L'+layer:'Pass 1 · sparse MLA · L'+layer;
    const g=graph('GLM-5.4 · '+name);
    Object.assign(g,{width:760,compact:true,preserveGeometry:true,explicitHeads:true,playbackScope:'topology',fullModelTopology:true});
    const slots=[2,5,8,11],windowIDs=[10,11,12];
    const selected={tokenStrip:slots,changed:true},recent={tokenStrip:windowIDs};
    // Tapers follow the base config. Keep symbolic channel widths in the
    // SVG, hover text and playback instead of importing the base dimensions.
    const down=(from,to)=>({widths:[from,to],symbolicDirection:'contract'});
    const up=(from,to)=>({widths:[from,to],symbolicDirection:'expand'});
    const qDown=down('C','rQ'),qUp=up('rQ','H * dK');
    const kvDown=down('C','rKV + dR'),kvUp=up('rKV','H * (dC + dV)');
    const out=down('H * dV','C');
    const scope='The GLM-5.4 figure specifies the cache and selection limits. Projection directions follow the GLM-5 base. Exact GLM-5.4 widths are undisclosed. rQ and rKV are latent ranks. Each of H heads uses dK = dC + dR key channels (content + rotary) and dV value channels.';
    const example='Example · query 12 of 12 · top 4';
    const selection={dashed:true,routingRole:'selection'};
    if(index){
      g.node('input','Pass 1 · L'+source+' · attention input',140,10,480,52,{sub:'x after prenorm · [B, T, C]'});
      g.path('M 190 62 L 190 78 L 125 78 L 125 96');
      g.node('q-down','Shared Q down',15,96,220,48,{projection:qDown});
      g.line(125,144,125,164);
      g.node('q-latent','rmsnorm',15,164,220,34,{normGain:'unspecified',normalization:true});
      g.line(125,198,125,218);
      g.node('idx-q','Indexer Q up',15,218,220,48,{projection:up('rQ','Hᵢ * dᵢ')});
      g.line(125,266,125,286);
      g.node('idx-heads','Split heads',15,286,220,46,{sub:'[B, T, Hᵢ, dᵢ]'});
      g.line(380,62,380,96);
      g.node('idx-k','Indexer K projection',270,96,220,48,{projection:down('C','dᵢ')});
      g.line(380,144,380,218);
      g.node('knorm','LayerNorm',270,218,220,48,{sub:'[B, S, dᵢ] · shared across heads',normalization:true});
      g.path('M 567 62 L 567 78 L 635 78 L 635 96');
      g.node('idx-weights','Head weights',525,96,220,48,{projection:down('C','Hᵢ'),learnedScale:true});
      g.line(635,144,635,218);
      g.node('idx-scale','Scale by 1 / sqrt(Hᵢ)',525,218,220,48,{fixedScale:true,sub:'[B, T, Hᵢ]'});
      g.line(125,332,125,352);g.line(380,266,380,352);
      g.node('rope','RoPE on positional channels',35,352,435,48,{sub:'Separate indexer queries and keys'});
      g.line(252,400,252,423);
      g.node('dots','Indexer QK^T / sqrt(dᵢ)',35,423,435,50,{sub:'[B, T, Hᵢ, S] · S candidate positions'});
      g.line(252,473,252,496);
      g.node('relu','ReLU',125,496,255,42,{activation:true});
      g.line(252,538,252,566);g.line(635,266,635,566);
      g.node('reduce','Multiply by head weights and sum over Hᵢ',105,566,550,58,{sub:'[B, T, S] · one ranking per query'});
      g.line(380,624,380,651);
      g.node('pick','Causal mask -> sparse top-k token IDs',105,651,550,84,{...selected,sub:example+' · actual limit 2,048'});
      g.line(380,735,380,763);
      g.node('group','L'+source+'–'+(source+3)+' share these IDs',105,763,550,60,{changed:true,sub:'Each layer gathers its own KV and computes its own attention weights'});
      g.height=840;
      g.description='Only L'+source+' runs this indexer in its group. The output is a list of positions. Main MLA scores the selected keys again using the full attention query.';
      g.note='Projection directions follow the GLM-5 base. The indexer reads the same normalized Q latent of width rQ as MLA. Hᵢ and dᵢ denote indexer heads and head width. Highlighted IDs are illustrative. Pass 2 skips the indexer.';
      return g;
    }
    if(!local){
      g.node('input','Pass 1 · L'+layer+' · attention input',120,10,520,54,{sub:'x after prenorm · [B, T, C]'});
      g.line(141,64,141,97);g.line(619,64,619,97);
      g.node('down-q','Q down projection',16,97,250,54,{projection:qDown});
      g.line(141,151,141,181);
      g.node('q-norm','rmsnorm',16,181,250,52,{sub:'Normalized Q latent',normGain:'unspecified',normalization:true});
      g.line(141,233,141,269);
      g.node('up-q','Q up projection',16,269,250,54,{projection:qUp});
      g.node('down-kv','KV down projection',494,97,250,54,{projection:kvDown});
      g.line(619,151,619,181);
      g.node('kv-norm','Split KV latent and K',494,181,250,52,{sub:'rmsnorm on rKV · RoPE on dR',normGain:'unspecified',normalization:true});
      g.line(619,233,619,269);
      g.node('cache','Store L'+layer+' KV',494,269,250,54,{sub:'One latent + rotary key per token',changed:true});
      if(own){
        g.line(380,64,380,167);
        g.line(266,207,292,207);
        g.node('index','Lightning Indexer',292,167,176,80,{detail:'dsa-indexer',changed:true,sub:'L'+source+' ranks causal positions'});
      }else{
        g.node('index','Reuse L'+source+' IDs',292,167,176,80,{detail:'dsa-indexer',sub:'Skip the indexer at L'+layer});
      }
      g.line(380,247,380,353,selection);
      g.node('ids','Top-k · up to 2,048',222,353,316,83,{...selected,sub:example});
      g.path('M 500 436 L 500 468 L 556 468',selection);
      g.path('M 678 323 L 678 438');
      g.node('gather','Gather L'+layer+' KV',556,438,188,60,{sub:'Read the selected rows'});
      g.line(650,498,650,526);
      g.node('expand','KV up projection',409,526,335,56,{projection:kvUp,tokenAxis:'k'});
      g.line(115,323,115,526);
      g.node('q','Split Q heads · L'+layer,16,526,335,56,{sub:'[B, H, T, dK] · content + positional channels'});
      g.line(184,582,184,614);g.line(497,582,497,614);
      g.node('split-kv','Split K and V by head',409,614,335,52,{sub:'Append rotary K to content K · V stays unrotated'});
      g.node('q-rope','RoPE on positional Q',16,614,335,52,{sub:'dK = dC + dR'});
      g.line(184,666,184,694);g.line(497,666,497,694);
      g.node('score','QK^T / scale · selected keys only',110,694,460,54,{sub:'[B, H, T, k] · indexer scores are discarded'});
      g.line(340,748,340,778);
      g.node('prob','Softmax',110,778,460,50,{activation:true,sub:'Across k selected positions per head'});
      g.line(340,828,340,858);g.path('M 677 666 L 677 886 L 570 886');
      g.text('V',697,769,{width:30,size:13});
      g.node('sum','Weighted sum of V',110,858,460,56,{sub:'[B, H, T, dV]'});
      g.line(340,914,340,940);
      g.node('merge','Merge heads',110,940,460,46,{sub:'[B, T, H * dV]'});
      g.line(340,986,340,1012);
      g.node('output','O projection',110,1012,460,52,{projection:out});
      g.height=1080;
      g.description=(own?'L'+layer+' chooses positions for L'+layer+'–'+(layer+3)+'.':'L'+layer+' reuses L'+source+'’s token IDs with its own keys and values.')+' Pass 2 reads this layer’s saved KV and the same IDs. It computes fresh attention weights.';
      g.note=scope+' The token strip illustrates a short sequence. The gather highlights the selected positions.';
      return g;
    }
    g.node('ids','Pass 1 · L'+source+' IDs',12,10,212,60,{detail:'glm-pass1',changed:true,sub:'Selected once per group of four'});
    g.node('cache','Pass 1 · L'+layer+' KV',244,10,210,60,{detail:'glm-pass1',changed:true,sub:'Layer-specific latent + rotary K'});
    g.node('input','Pass 2 · L'+layer+' input',477,10,270,60,{sub:'Fresh prenorm state · [B, T, C]'});
    g.line(105,70,105,106,selection);
    g.path('M 336 70 L 336 87 L 226 87 L 226 106');
    g.node('gather','Gather selected KV rows',12,106,270,55,{changed:true,sub:'Reuse IDs · no indexer in pass 2'});
    g.path('M 514 70 L 514 89 L 390 89 L 390 106');
    g.node('q-project','Q down',302,106,176,45,{projection:qDown});
    g.line(628,70,628,106);
    g.node('kv-project','KV down · split',498,106,249,55,{projection:kvDown});
    g.line(147,161,147,190);g.line(390,151,390,169);g.line(622,161,622,190);
    g.node('prefix-bank','Sparse prefix',12,190,270,85,{...selected,sub:'Pass 1 · up to 2,048 positions'});
    g.node('q-norm','rmsnorm',302,169,176,38,{normGain:'unspecified',normalization:true});
    g.line(390,207,390,225);
    g.node('q-up','Q up',302,225,176,50,{projection:qUp});
    g.node('local-bank','Local window',498,190,249,85,{...recent,sub:'128-token KV · norm latent + rotate K'});
    g.line(147,275,147,328);g.line(622,275,622,328);g.line(390,275,390,328);
    g.text('Example · top 4 of 12',261,305,{width:188,size:12});
    g.text('Last 3 · overlap at 11',504,305,{width:188,size:12});
    g.node('prefix-kv','Pass 1 · KV up',12,328,270,70,{changed:true,projection:kvUp,tokenAxis:'k',sub:'Split K₁ and V₁'});
    g.node('query2','Fresh Q · pass 2',302,328,176,70,{sub:'Split heads + RoPE'});
    g.node('local-kv','Pass 2 · KV up',498,328,249,70,{projection:kvUp,tokenAxis:'w',sub:'Split K₂ and V₂'});
    g.path('M 390 398 L 390 432 L 268 432 L 268 459');
    g.path('M 390 398 L 390 432 L 492 432 L 492 459');
    g.line(147,398,147,459);g.line(622,398,622,459);
    g.node('prefix-score','Q₂ K₁^T / scale',91,459,259,57,{sub:'[B, H, T, k] · k ≤ 2,048',changed:true});
    g.node('local-score','Q₂ K₂^T / scale',410,459,259,57,{sub:'[B, H, T, w] · w ≤ 128'});
    g.line(220,516,220,548);g.line(540,516,540,548);
    g.node('bank-logits','Concatenate scores along the key axis',146,548,468,54,{sub:'[B, H, T, k + w] · keep both copies of token 11',changed:true});
    g.line(380,602,380,632);
    g.node('joint-softmax','Softmax',146,632,468,58,{activation:true,sub:'Up to 2,176 entries · both banks share a total mass of 1'});
    g.path('M 260 690 L 260 718 L 220 718 L 220 744');
    g.path('M 500 690 L 500 718 L 540 718 L 540 744');
    g.path('M 48 398 L 48 774 L 91 774');
    g.path('M 712 398 L 712 774 L 669 774');
    g.text('V₁',68,620,{width:34,size:14});g.text('V₂',692,620,{width:34,size:14});
    g.node('prefix-mix','P₁ * V₁',91,744,259,60,{sub:'First k probabilities · sparse prefix',changed:true});
    g.node('local-mix','P₂ * V₂',410,744,259,60,{sub:'Last w probabilities · local window'});
    g.line(220,804,220,836);g.line(540,804,540,836);
    g.node('bank-context','Add the two weighted sums',146,836,468,54,{sub:'[B, H, T, dV] · one context vector per head'});
    g.line(380,890,380,914);
    g.node('merge','Merge heads',146,914,468,46,{sub:'[B, T, H * dV]'});
    g.line(380,960,380,984);
    g.node('layer-context','O projection',146,984,468,52,{projection:out});
    g.height=1052;
    g.description='A new query at L'+layer+' scores two memories. It reads L'+layer+'’s pass 1 KV at positions chosen by L'+source+' and its own pass 2 window. Only the window needs extra KV storage.';
    g.note='Equal token positions can carry different pass representations. Example for query 12 of 12 with top 4 and a 3-token window. Position 11 contributes twice. '+scope;
    return g;
  }


  function glm54Graph(p,view) {
    if(view==='overview') {
      const g=graph('GLM-5.4 · Looped Transformer w/ damp gates',1190);g.width=1040;g.compact='overview';g.playbackScope='topology';g.fullModelTopology=true;g.glmLoopOverview=true;
      g.node('prelude','Initial 26 layers (prelude)',40,20,360,65,{sub:'L1–2 each index · L3–26 index once per 4 layers',forwardGroup:0});
      g.line(220,85,220,130);g.node('pass-input1','Pass 1 input x0',40,130,360,50,{sub:'Retain x0 until damp gate 1',forwardGroup:0});
      g.node('loop-context','Same core weights in both passes',560,20,360,65,{detail:'loop-schedule',changed:true,playbackExcluded:true,sub:'Stored L27-54 · 56 core-layer applications'});
      g.node('pass-input2','Pass 2 input x1',560,130,360,50,{sub:'The gated result of pass 1, not a restart from x0',forwardGroup:2});
      for(const pass of [1,2]){
        const dx=(pass-1)*520,rail=70+dx,cx=305+dx;
        g.frame(20+dx,210,460,535);g.text(`Pass ${pass} / 2 · core layer 1 / 28`,250+dx,235,{size:13,width:430,changed:true});
        g.stream(rail,180,868,{labelX:35+dx,label:false});
        g.path(`M ${rail} 260 L ${cx} 260 L ${cx} 280`,{flow:'read'});
        g.node('attn-norm'+pass,'RMSNorm',170+dx,280,270,45,{normGain:'unspecified',sub:'Attention prenorm · GLM-5 base'});
        g.line(cx,325,cx,350);g.node('attention'+pass,'Attention · sparse MLA',170+dx,350,270,60,{detail:pass===1?'glm-pass1':'attention',changed:pass===1,sub:pass===1?'1 w/ indexer + 3 w/o · repeat 7 times':'All 28 w/o indexer · reuse pass 1 IDs'});
        g.path(`M ${cx} 410 L ${cx} 445 L ${rail+12} 445`,{flow:'write'});g.sum(rail,445,'+',true);
        g.path(`M ${rail} 490 L ${cx} 490 L ${cx} 515`,{flow:'read'});
        g.node('mlp-norm'+pass,'RMSNorm',170+dx,515,270,45,{normGain:'unspecified',sub:'MLP prenorm · GLM-5 base'});
        g.line(cx,560,cx,600);g.node('mlp'+pass,'MLP / MoE',170+dx,600,270,60,{detail:'moe',sub:'Routed + shared experts · GLM-5 base'});
        g.path(`M ${cx} 660 L ${cx} 700 L ${rail+12} 700`,{flow:'write'});g.sum(rail,700,'+',true);
        g.text('Repeat these sublayers across 28 distinct core layers',250+dx,735,{size:10,width:430});
        const gate={detail:'residual-gate',forwardGroup:pass*2};
        g.path(`M ${400+dx} 155 L ${495+dx} 155 L ${495+dx} 905 L ${440+dx} 905`,{dashed:true});
        g.path(`M ${400+dx} 155 L ${495+dx} 155 L ${495+dx} 803 L ${445+dx} 803`,{dashed:true});
        g.text('Saved input x'+(pass-1),380+dx,768,{size:12,width:180});
        g.node('gate-norm'+pass,'rmsnorm',340+dx,781,105,44,{...gate,normGain:'unspecified',normalization:true});
        g.line(340+dx,803,316+dx,803);
        g.node('gate-linear'+pass,'Linear '+pass,228+dx,781,88,44,{...gate,gate:true});
        g.line(228+dx,803,204+dx,803);
        g.node('gate-sigmoid'+pass,'Sigmoid',115+dx,781,89,44,{...gate,activation:true});
        g.line(160+dx,825,160+dx,868);
        g.text('β'+pass,180+dx,849,{size:13,width:36});
        g.text('h'+pass,37+dx,849,{size:13,width:36});
        g.node('gate'+pass,'Damp gate '+pass+' · after 28/28',30+dx,868,410,74,{...gate,gate:true,sub:pass===1?'x1 = x0 + β1 * (h1 - x0)':'x2 = x1 + β2 * (h2 - x1)'});
      }
      g.path('M 220 942 L 220 990 L 513 990 L 513 155 L 560 155',{changed:true});
      g.text('x1 -> same core weights, pass 2',260,1020,{size:11,width:450,changed:true});
      g.line(740,942,740,1000);g.node('coda','Final 24 layers (coda)',560,1000,360,60,{sub:'L55–78 · 1 w/ indexer + 3 w/o · repeat 6 times',forwardGroup:5});
      g.path('M 740 1060 L 740 1080 L 650 1080 L 650 1100');g.node('final-norm','Final RMSNorm',560,1100,180,50,{normGain:'unspecified',forwardGroup:5});
      g.line(740,1125,800,1125);g.node('lm-head','LM head',800,1100,180,50,{forwardGroup:5});
      g.description='Two views of the same 28 stored core layers: attention and MLP remain separate. Playback runs core layers 1/28 through 28/28 in pass 1, applies damp gate 1, repeats those weights in pass 2, then applies damp gate 2 before the coda.';
      g.note='The two core panels share weights; they do not add 28 new parameter sets. Each damp gate interpolates the whole-pass input with the output of all 28 core layers, not each sublayer output. Pass 2 refines x1 and reuses pass 1 sparse KV/indices plus its own local KV. Within-layer prenorm/additive/MoE paths are inherited from the identified GLM-5 base; GLM-5.4-specific widths and expert counts remain unspecified.';
      return g;
    }
    if(view==='moe'||view==='mlp') {
      const g=graph('GLM-5.4 · MoE inherited from the GLM-5 base',790);g.width=900;g.playbackScope='topology';
      g.node('input','MLP prenorm output',300,15,300,55,{sub:'[B, T, C]'});
      g.path('M 450 70 L 450 95 L 180 95 L 180 125');g.node('router','Router projection',40,125,280,55,{gate:true});
      g.line(180,180,180,205);g.node('sigmoid','Sigmoid',40,205,280,50,{activation:true,sub:'Expert scores'});
      g.line(180,255,180,285);g.node('select','Select routed experts',40,285,280,60,{sub:'Selection bias affects IDs, not weights'});
      g.line(180,345,180,375);g.node('weights','Normalize selected scores',40,375,280,60,{gate:true,sub:'Selected weights w_i · includes routed scale'});
      g.path('M 450 95 L 450 465 L 110 465 L 110 500');g.path('M 450 465 L 330 465 L 330 500');g.path('M 450 465 L 550 465 L 550 500');
      for(const [i,x] of [[1,20],[2,240],[3,460]])g.node('expert'+i,i===3?'... selected experts':'Selected expert '+i,x,500,180,70,{sub:'SwiGLU · gate/up -> down'});
      for(const x of [70,290,510])g.path(`M 320 315 L 350 315 L 350 480 L ${x} 480 L ${x} 500`,{dashed:true});
      g.text('Selected IDs',400,445,{size:11,width:120});
      g.path('M 450 95 L 780 95 L 780 500');g.node('shared','Shared expert branch',680,500,200,70,{sub:'SwiGLU · always evaluated'});
      g.path('M 110 570 L 110 595 L 250 595 L 250 625');g.line(330,570,330,625);g.path('M 550 570 L 550 595 L 410 595 L 410 625');
      g.node('weighted-sum','Sum_i w_i * Expert_i(x)',180,625,300,60,{sub:'Multiply each selected output by its own weight'});
      g.path('M 40 405 L 5 405 L 5 655 L 180 655',{dashed:true});
      g.path('M 330 685 L 330 710 L 405 710 L 405 725');g.path('M 780 570 L 780 710 L 545 710 L 545 725');
      g.node('output','Routed sum + shared output',300,725,350,55,{sub:'[B, T, C] -> outer residual addition'});
      g.description='The router selects expert IDs and computes their combination weights. Token data enters the selected experts and the always-on shared branch; each routed output is multiplied by its selected score before summation.';
      g.note='Structure from the identified GLM-5 base implementation, not a released GLM-5.4 config. GLM-5.4 expert counts, intermediate widths and routed scaling values are not specified, so none are imported here. Dense prefix layers, if retained, are outside this representative core-layer view.';
      return g;
    }
    if(['glm-pass1','attention','dsa-indexer'].includes(view))return glm54Attention(p,view);
    if(view==='residual-gate') {
      const g=graph('GLM-5.4 · per-token damp gate',850);g.width=860;g.playbackScope='topology';
      g.node('gate-input','Pass input x',20,25,280,60,{sub:'[B, T, C]'});
      g.line(160,85,160,160);g.node('candidate','Shared 28-layer core F(x)',20,160,280,85,{sub:'Candidate state h · whole-pass output',changed:true});
      g.path('M 300 55 L 520 55 L 520 145');g.node('gate-norm','RMSNorm',380,145,280,60,{normGain:'unspecified',sub:'Gain details not disclosed'});
      g.line(520,205,520,245);g.node('gate-linear','Linear gate projection',380,245,280,65,{gate:true,sub:'Independent parameters for each pass'});
      g.line(520,310,520,350);g.node('gate-sigmoid','Sigmoid',380,350,280,60,{activation:true,sub:'Per-token beta · between 0 and 1'});
      g.line(160,245,160,350);g.node('state-delta','h - x',20,350,280,60,{sub:'Candidate change'});
      g.path('M 20 55 L 5 55 L 5 380 L 20 380');
      g.path('M 160 410 L 160 460 L 350 460 L 350 500');g.path('M 520 410 L 520 460 L 470 460 L 470 500');
      g.node('damp-update','beta * (h - x)',260,500,300,70,{gate:true,sub:'Input-dependent update size'});
      g.line(410,570,410,650);g.node('damp-merge','x + beta * (h - x)',260,650,300,80,{gate:true,sub:'Write once, after the entire core pass'});
      g.path('M 300 55 L 790 55 L 790 690 L 560 690');
      g.line(410,730,410,775);g.node('gate-output','Refined state',260,775,300,50);
      g.description='Each token gets β = sigmoid(Linear(rmsnorm(x))) from the saved pass input. The two passes reuse the same core and have separate gate projections. A closed gate keeps x. An open gate takes the 28-layer candidate h.';
      g.note='beta1 and beta2 are learned, token-dependent gates with separate projection parameters. The original figure shows RMSNorm -> Linear + sigmoid; its gain, bias and projection dimensions are not disclosed. Internal attention/FFN residual additions are outside this view.';
      return g;
    }
    const g=graph('GLM-5.4 · shared core with per-pass damp gates',1010);g.width=820;g.playbackScope='topology';
    g.node('input','Input embedding',15,20,280,65,{sub:'Text + projected 24-layer ViT features'});
    g.line(155,85,155,115);g.node('prelude','Initial 26 layers (prelude)',15,115,280,70,{sub:'L1-26 · run once'});
    g.stream(155,185,340,{labelX:60});g.text('x0',110,219,{size:13});
    g.path('M 155 220 L 550 220 L 550 245',{flow:'read'});g.text('READ x0',345,208,{size:13,width:150});
    g.node('core-pass1','Core · pass 1 / 2',400,245,300,75,{sub:'L27–54 · 7 groups of 1 index + 3 reuse',changed:true,detail:'glm-pass1'});
    g.path('M 400 282 L 340 282 L 340 375 L 295 375',{flow:'write'});g.text('h1',365,340,{size:13});
    g.node('gate1','Damp gate 1',15,340,280,70,{gate:true,detail:'residual-gate',sub:'x1 = x0 + beta1 * (h1 - x0)'});
    g.node('core-cache','Per-layer KV + top-k cache',420,355,280,70,{changed:true,detail:'attention',sub:'Pass 1 sparse prefix · k = 2,048'});g.line(550,320,550,355);
    g.stream(155,410,590,{labelX:60});g.text('x1',110,451,{size:13});
    g.path('M 155 450 L 550 450 L 550 480',{flow:'read'});g.text('READ x1',345,438,{size:13,width:150});
    g.node('core-pass2','Core · pass 2 / 2',400,480,300,80,{sub:'Same 28 layer weights · no new indexer',changed:true,detail:'attention'});
    g.path('M 700 390 L 760 390 L 760 520 L 700 520');
    g.path('M 400 520 L 340 520 L 340 625 L 295 625',{flow:'write'});g.text('h2',365,585,{size:13});
    g.node('gate2','Damp gate 2',15,590,280,70,{gate:true,detail:'residual-gate',sub:'x2 = x1 + beta2 * (h2 - x1)'});
    g.text('Shared core parameters',550,600,{size:15,width:300});
    g.text('Pass 2 refines x1; it does not restart from x0.',550,636,{size:12,width:330});
    g.stream(155,660,710,{label:false});g.node('coda','Final 24 layers (coda)',15,710,280,70,{sub:'L55-78 · run once'});
    g.line(155,780,155,820);g.node('final-norm','Final RMSNorm',15,820,280,60,{normGain:'unspecified'});
    g.line(155,880,155,920);g.node('lm-head','LM head',15,920,280,55);
    g.text('78 stored layers',550,740,{size:17,width:330});g.text('26 + 28 * 2 + 24 = 106 layer applications',550,780,{size:13,width:350});
    g.text('Indexer reuse',550,845,{size:16,width:300});g.text('L1-2: own indexer. Elsewhere in pass 1 / prelude / coda: one indexer per 4-layer group. Pass 2 reuses pass 1 selections.',550,900,{size:12,width:350});
    g.description='Initial layers feed a shared 28-layer core executed twice. Each whole-core candidate is gated into the residual stream; the refined result feeds the next pass, then the final layers.';
    g.note='Loop-level topology from the official unnumbered architecture figure. Click a core block for the two-bank attention cache or a damp gate for its circuit. The overview expands attention and MLP/MoE using the identified GLM-5 base; GLM-5.4-specific tensor widths and expert counts remain unspecified.';
    return g;
  }

  function glm5Indexer(p) {
    const g=graph('GLM-5 · content-based token selection',940);g.width=850;
    g.node('input','Attention input h',300,20,250,55,{sub:'[B, T, 6,144]'});
    g.node('q-latent','Normalized Q latent',20,120,250,65,{sub:'Q down projection + RMSNorm · [B, T, 2,048]'});
    g.path('M 425 75 L 425 95 L 145 95 L 145 120');
    g.line(145,185,145,220);
    g.node('idx-q','Indexer Q projection',20,220,250,65,{projection:{widths:[2048,4096]},sub:'Split heads: [B, 32, T, 128]'});
    g.path('M 425 75 L 425 220');
    g.node('idx-k','Shared indexer K projection',300,220,250,65,{projection:{widths:[6144,128]},sub:'[B, T, 128] · independent of main MLA K'});
    g.path('M 425 95 L 705 95 L 705 220');
    g.node('idx-weights','Head-weight projection',580,220,250,65,{projection:{widths:[6144,32]},learnedScale:true,sub:'Input-dependent · 32 weights / sqrt(32)'});
    g.line(425,285,425,320);g.node('index-key-norm','LayerNorm',300,320,250,50,{sub:'Shared indexer K · eps 1e-6'});
    g.line(145,285,145,410);g.line(425,370,425,410);
    g.node('idx-q-rope','Partial Q RoPE',20,410,250,60,{sub:'64 positional + 64 content channels'});
    g.node('idx-k-rope','Partial K RoPE',300,410,250,60,{sub:'64 positional + 64 content; cache this K'});
    g.path('M 145 470 L 145 495 L 220 495 L 220 525');g.path('M 425 470 L 425 495 L 350 495 L 350 525');
    g.node('index-score','Q_index K_index^T / sqrt(128)',100,525,370,55,{sub:'One score map per indexer head'});
    g.line(285,580,285,605);g.node('index-relu','ReLU',100,605,370,45,{activation:true});
    g.line(285,650,285,685);g.path('M 705 285 L 705 715 L 470 715');
    g.node('index-sum','Weighted sum over 32 heads',100,685,370,60,{learnedScale:true,sub:'One ranking score per candidate token'});
    g.line(285,745,285,780);g.node('index-select','Causal mask -> top-2,048',100,780,370,60,{changed:true,sub:'At most the available prefix; mask future positions'});
    g.line(285,840,285,875);g.node('selected-keys','Selected token indices -> main MLA',100,875,500,55,{changed:true,detail:'dsa-selection',sub:'Selection only; click to follow the selected KV'});
    g.description='The indexer reads the normalized Q compression and the attention input. It ranks causal tokens using a separate shared key and 32 weighted ReLU score maps. The main MLA then computes its own softmax over the selected keys.';
    g.note='Released GLM-5: top-2,048 in every layer; no cross-layer index sharing. Indexer K is separate from the main KV latent. Shapes are from the pinned config and implementation; this is not an original paper block figure.';
    return g;
  }
  function glm5Selection(p) {
    const g=graph('GLM-5 · select tokens, then mix their values',890);g.width=900;
    const chosen=[0,3,6,9],scores=[.8,.1,.2,.9,.3,.2,.7,.15,.25,1.1,null,null],x0=24,step=71;
    g.node('selection-query','Query token t = 9',25,15,260,55,{sub:'Toy prefix · indices start at 0'});
    g.node('ranking','Lightning indexer',390,15,380,55,{detail:'dsa-indexer',changed:true,sub:'One ranking score per token; shared by 64 MLA heads'});
    g.line(285,42,390,42);g.text('Candidate token positions / example index scores',450,104,{size:14,width:850});
    scores.forEach((score,i)=>{
      const x=x0+i*step;
      g.node('candidate-'+i,'j = '+i,x,130,66,72,{changed:chosen.includes(i),inactive:score==null,sub:score==null?'—':score.toFixed(2)});
      g.path(`M 580 70 L 580 116 L ${x+33} 116 L ${x+33} 130`,{dashed:true});
    });
    g.node('top-selection','Causal top-k selection',270,240,360,65,{changed:true,sub:'Toy k = 4: {0, 3, 6, 9} · actual GLM-5 k = 2,048'});
    scores.forEach((_,i)=>g.path(`M ${x0+i*step+33} 202 L ${x0+i*step+33} 222 L 450 222 L 450 240`,{dashed:true}));
    g.text('Gather matching K/V entries; unselected entries stay in the cache',450,345,{size:14,width:850});
    chosen.forEach((j,i)=>{
      const x=30+i*220;
      g.node('gathered-'+j,'KV at position '+j,x,385,180,75,{changed:true,sub:'Same token ID for K and V'});
      g.path(`M 450 305 L 450 365 L ${x+90} 365 L ${x+90} 385`);
      g.path(`M ${x+90} 460 L ${x+90} 485 L 450 485 L 450 515`);
    });
    g.node('selected-attention','QK_selected^T / sqrt(256)',250,515,400,60,{sub:'[B, 64, 1, k] · recompute main attention scores'});
    g.path('M 25 42 L 8 42 L 8 545 L 250 545');
    g.line(450,575,450,610);g.node('selected-softmax','Softmax',250,610,400,55,{activation:true,sub:'Over selected positions only; index scores are not probabilities'});
    g.line(450,665,450,710);g.node('selected-values','Weighted sum of V_selected',250,710,400,65,{sub:'[B, 64, 1, 256] -> merge heads'});
    g.path('M 450 485 L 887 485 L 887 742 L 650 742');
    const pattern=Array.from({length:12},(_,q)=>{
      const selected=q===9?chosen:Array.from({length:q+1},(_,k)=>k).sort((a,b)=>((b*7+q*3)%13)-((a*7+q*3)%13)).slice(0,4);
      return Array.from({length:12},(_,k)=>selected.includes(k));
    });
    g.node('selection-mask','Causal sparse mask',680,540,195,225,{maskThumbnail:{size:12,pattern},sub:'Toy top-4 per query'});
    g.line(450,775,450,815);g.node('selection-out','Output projection',250,815,400,60,{projection:{widths:[16384,6144]},sub:'[B, 1, 16,384] -> [B, 1, 6,144]'});
    g.description='Each query selects individual tokens, possibly far apart. Gray positions 10 and 11 are future tokens and cannot be selected by query 9. Every main MLA head uses the same selected token IDs, but computes its own attention probabilities. The indexer selects addresses; the main attention mixes values.';
    g.note='Illustrative scores and k = 4, not measured attention. GLM-5 uses up to 2,048 causal entries. In latent-space MLA the same addresses select [c_KV; k_R], and values are reconstructed after the latent weighted sum. NSA Figure 2 inspired the token-strip presentation; its compression / block-selection / sliding-window branches are not GLM-5 modules. Sparse selection reduces the read set, not the total stored history.';
    return g;
  }
  function glm5LatentAttention(p) {
    const g=graph('GLM-5 · latent-space MLA'+(p.sparseAttention?' with DSA':''),1195);g.width=850;
    g.node('input','Current attention input h[t]',300,20,250,55,{sub:'[B, 1, 6,144]'});
    for(const x of [145,425])g.path(`M 425 75 L 425 95 L ${x} 95 L ${x} 120`);
    g.node('q-down','Q down projection',20,120,250,65,{projection:{widths:[6144,2048]}});
    g.node('kv-down','Packed KV / positional K projection',300,120,250,65,{projection:{widths:[6144,576]},sub:'512 KV + 64 positional K'});
    g.line(145,185,145,220);g.node('q-latent-norm','RMSNorm',20,220,250,55,{sub:'Current Q latent · [B, 1, 2,048]'});
    g.line(425,185,425,220);g.node('cache-entry','Split and prepare cache entry',300,220,250,80,{sub:'KV (512): RMSNorm; positional K (64): RoPE'});
    g.line(425,300,425,335);g.node('latent-cache','Append compressed KV cache',300,335,250,75,{changed:true,sub:'[B, S, 576] · shared across 64 heads'});
    g.line(145,275,145,430);g.node('q-absorb','Q in latent space',20,430,250,100,{changed:true,sub:'W^UK transposed after content Q; RoPE on positional Q; [B, 64, 1, 512 + 64]'});
    g.line(425,410,425,450);g.node('latent-read',p.sparseAttention?'Gather selected latent entries':'Read all causal latent entries',300,450,250,80,{changed:!!p.sparseAttention,detail:p.sparseAttention?'dsa-selection':null,sub:p.sparseAttention?'[B, k, 576] · k <= 2,048':'[B, S, 576]'});
    if(p.sparseAttention){
      g.node('indexer','DSA indexer + separate K cache',590,335,240,90,{changed:true,detail:'dsa-indexer',sub:'Indexer K: [B, S, 128]; return top-k addresses'});
      g.path('M 550 45 L 842 45 L 842 380 L 830 380');
      g.path('M 270 247 L 284 247 L 284 316 L 710 316 L 710 335');
      g.path('M 710 425 L 710 490 L 550 490',{dashed:true});
    }
    g.path('M 145 530 L 145 555 L 210 555 L 210 580');g.path('M 425 530 L 425 555 L 350 555 L 350 580');
    g.node('latent-scores','Q_latent K_latent^T / sqrt(256)',130,580,420,65,{sub:'512 content + 64 position; original QK scale retained'});
    g.line(340,645,340,680);g.node('latent-softmax','Softmax',130,680,420,55,{activation:true,sub:p.sparseAttention?'[B, 64, 1, k] · selected causal entries':'[B, 64, 1, S] · all causal entries'});
    g.line(340,735,340,780);g.node('latent-context','Weighted sum of KV latents',130,780,420,70,{sub:'Use 512 content channels as values -> [B, 64, 1, 512]'});
    g.path('M 550 490 L 570 490 L 570 815 L 550 815');
    g.line(340,850,340,890);g.node('value-up','W^UV per head',130,890,420,65,{projection:{widths:[512,256]},sub:'[B, 64, 1, 512] -> [B, 64, 1, 256]'});
    g.line(340,955,340,990);g.node('merge-heads','Merge heads',130,990,420,60,{sub:'[B, 64, 1, 256] -> [B, 1, 16,384]'});
    g.line(340,1050,340,1085);g.node('latent-out','Output projection',130,1085,420,65,{projection:{widths:[16384,6144]},sub:'W^UV and W^O may be composed'});
    g.description='Move content-K expansion to Q and postpone V expansion until after the weighted latent sum. All heads read the same compact token entries. DSA selects addresses in this cache; it does not permanently discard unselected history.';
    g.note='Equivalent MLA computation from DeepSeek-V3.2 Figures 2 / 7, using GLM-5 dimensions and the released compression/norm paths. The pinned Transformers implementation caches compressed KV and expands K/V in its eager forward pass. This drawing shows the equivalent computation in latent space. The DSA indexer retains an additional 128-channel key per token/layer; quantization metadata is omitted.';
    return g;
  }
  function glm5Graph(p,view,layer,changes) {
    if(view==='dsa-indexer')return glm5Indexer(p);
    if(view==='dsa-selection')return glm5Selection(p);
    if(view==='mla-inference'||view==='mla-cache')return glm5LatentAttention(p);
    if(view==='overview'){
      const g=overview(p,layer,changes),a=g.nodes.find(n=>n.id==='attention');
      a.label=p.sparseAttention?'DSA + MLA':'Full MLA';a.sub=p.sparseAttention?'Content-selected causal keys':'All causal keys';
      g.title='GLM-5 · '+(p.sparseAttention?'released DSA backbone':'full-MLA pre-training');
      g.note=p.scope+' No learned loop or attention residual is used in this backbone.';return g;
    }
    if(view==='attention'){
      const g=mla(p,changes);g.title='GLM-5 · '+(p.sparseAttention?'DSA + MLA':'full MLA');
      if(p.sparseAttention){
        // Selection precedes the expensive main QK/V operations. Expanded
        // tensors explain the algebra; kernels may gather compressed KV.
        g.nodes=g.nodes.filter(n=>!['scores','softmax','values','out'].includes(n.id));
        g.edges=g.edges.filter(e=>!['M 140 590','M 420 590','M 280 690','M 280 775','M 280 865','M 540 292'].some(s=>e.d.startsWith(s)));
        g.node('indexer','DSA indexer',590,610,240,95,{changed:true,detail:'dsa-indexer',sub:'h + normalized Q latent -> top-2,048'});
        g.path('M 540 45 L 842 45 L 842 657 L 830 657');
        g.path('M 260 227 L 280 227 L 280 600 L 710 600 L 710 610');
        g.node('gather-kv','Gather selected K and V',300,660,250,70,{changed:true,detail:'dsa-selection',sub:'Same causal indices for all 64 heads'});
        g.path('M 420 590 L 420 660');g.path('M 540 292 L 560 292 L 560 635 L 490 635 L 490 660');
        g.path('M 710 705 L 710 750 L 560 750 L 560 695 L 550 695',{dashed:true});
        g.path('M 140 590 L 140 820 L 210 820 L 210 850');g.path('M 425 730 L 425 820 L 350 820 L 350 850');
        g.node('scores','QK_selected^T / scale',140,850,280,55,{sub:'64 heads · QK width 256 · at most 2,048 keys'});
        g.line(280,905,280,940);g.node('softmax','Softmax',140,940,280,45,{activation:true,sub:'Only selected causal keys'});
        g.line(280,985,280,1020);g.node('values','Weights * V_selected',140,1020,280,55);
        g.path('M 550 695 L 570 695 L 570 1047 L 420 1047');
        g.line(280,1075,280,1110);g.node('out','Output projection',140,1110,280,55);g.height=1200;
        g.description='MLA forms per-head Q/K/V through two normalized bottlenecks. A separate indexer supplies causal token indices; softmax and value mixing use only that subset.';
      }
      g.note='Q: 2,048 -> 64 * (192 content + 64 RoPE). KV: 512 -> 64 * (192 content K + 256 V). The code packs KV latent and positional K into one down projection, shown as mathematical slices. '+(p.sparseAttention?'DSA was introduced after full-MLA pre-training and mid-training.':'This stage is used by the pre-training compute estimate.');
      return g;
    }
    if(view==='moe'){
      const g=moe(p,changes),n=id=>g.nodes.find(x=>x.id===id);
      n('router').label='Router -> sigmoid';n('router').sub='256 original scores';
      n('select').sub='Scores + correction bias; select 8';
      n('combine').sub='Renormalized original scores * 2.5';
      n('shared').sub='Always active · SwiGLU · intermediate 2,048';
      g.note='Correction bias changes selection only. Selected sigmoid scores are normalized and scaled by 2.5; the shared expert is added without these routing weights. Dense prefix FFNs use intermediate width 12,288; routed and shared experts each use 2,048.';
      return g;
    }
    return null;
  }

  // ETC models have independently reviewed wiring; neither inherits another model's residual rule.
  function marinOverview(p){
    const g=graph('Marin · residual stream',1120),rail=130,cx=430;g.width=620;g.compact='overview';
    g.node('embedding','Token embedding',10,15,240,48,{sub:'[B, T, 6,144]'});
    g.line(rail,63,rail,85,{flow:'input'});
    g.node('embed-norm','RMSNorm',10,85,240,45,{normGain:'learned',detail:'norm'});
    g.line(rail,130,rail,150,{flow:'input'});
    g.node('embed-gate','Channel gate (GatedNorm)',10,150,240,48,{gate:true,detail:'gated-norm',sub:'Input-dependent channel gate'});
    g.line(rail,198,rail,225,{flow:'input'});g.stream(rail,225,875);
    g.frame(25,235,580,620);g.text('Residual block * 48',cx,255,{size:11,width:310});
    for(const [prefix,y,end,label,detail,sub] of [
      ['attn',280,530,p.attentionWindow?'SWA GQA + XSA':'Global GQA + XSA','attention',p.attentionWindow?'Window 2,048 · half RoPE':'Full context · NoPE'],
      ['moe',580,830,'LatentMoE + shared experts','moe','8 / 384 routed + 2 shared']
    ]){
      g.path(`M ${rail} ${y-18} L ${cx} ${y-18} L ${cx} ${y}`,{flow:'read'});
      g.node(prefix+'-norm','RMSNorm',270,y,320,42,{normGain:'learned',detail:'norm'});
      g.line(cx,y+42,cx,y+56,{flow:'read'});
      g.node(prefix+'-gate','Channel gate (GatedNorm)',270,y+56,320,42,{gate:true,detail:'gated-norm',sub:'6,144 -> 128 -> 6,144'});
      g.line(cx,y+98,cx,y+112,{flow:'read'});
      g.node(prefix==='attn'?'attention':'ffn',label,270,y+112,320,58,{detail,sub,changed:true});
      g.line(cx,y+170,cx,y+184,{flow:'write'});
      g.node(prefix+'-conv','ShortConv',270,y+184,320,45,{detail:'shortconv',sub:'Static learned taps · k = 4',changed:true});
      g.path(`M ${cx} ${y+229} L ${cx} ${end} L ${rail+12} ${end}`,{flow:'write'});g.sum(rail,end,'+',true);
    }
    g.line(rail,875,rail,900,{flow:'output'});
    g.node('finalnorm','Final RMSNorm',10,900,240,48,{normGain:'learned',detail:'norm'});
    g.line(rail,948,rail,968,{flow:'output'});
    g.node('final-gate','Channel gate (GatedNorm)',10,968,240,48,{gate:true,detail:'gated-norm'});
    g.line(rail,1016,rail,1036,{flow:'output'});
    g.node('head','LM head',10,1036,240,58,{detail:'lm-head',sub:'Untied · 6,144 -> 128,256'});
    g.description='Each branch reads RMSNorm -> GatedNorm, then writes through a causal ShortConv and ordinary addition. Routed and shared expert outputs join before the MoE-output convolution.';
    g.note='Figure 2 and the run implementation: 36 SWA / 12 global layers, all with MoE. ShortConv replaces the branch value with its filtered value; it has no extra identity skip inside the convolution.';
    return g;
  }
  function marinNorm(){
    const g=graph('Marin · RMS normalization',350);g.width=560;
    g.node('input','Input x',100,20,360,50);g.line(280,70,280,110);
    g.node('norm','RMSNorm',100,110,360,75,{normGain:'learned',sub:'u = rms(x) * W_g'});g.line(280,185,280,225);
    g.node('output','Normalized input u',100,225,360,55);
    g.description='Embedding RMSNorm controls activation scale while the embedding weights, trained with plain Adam, grow freely. Removing it cost about 19% compute efficiency in the reported d768 ablation.';
    g.note='A separate channel gate follows the embedding, branch-input and final norms. The latent norm inside MoE has no gate. Learned gains mean the output RMS is not constrained to exactly 1.';return g;
  }
  function marinGatedNorm(){
    const g=graph('GatedNorm · channel gate after RMSNorm',590);g.width=620;g.compact=true;
    g.node('input','Already-normalized input u',160,20,300,55,{sub:'From the separate RMSNorm'});
    g.path('M 310 75 L 310 95 L 420 95 L 420 120');
    g.node('gate-down','Gate down projection',280,120,280,58,{gate:true,projection:{widths:[6144,128]},sub:'6,144 -> 128'});
    g.line(420,178,420,200);g.node('silu','SiLU',280,200,280,42,{activation:true});
    g.line(420,242,420,265);g.node('gate-up','Gate up projection',280,265,280,58,{gate:true,projection:{widths:[128,6144]},sub:'128 -> 6,144'});
    g.line(420,323,420,345);g.node('sigmoid','Sigmoid',280,345,280,45,{activation:true,sub:'One gate per token and channel'});
    g.path('M 310 95 L 100 95 L 100 455 L 298 455');g.path('M 420 390 L 420 455 L 322 455');g.sum(310,455,'*');
    g.line(310,467,310,500);g.node('output','Gated output',160,500,300,60,{gate:true,sub:'u * sigmoid(W_up SiLU(W_down u))'});
    g.description='Despite its name, the GatedNorm class performs no normalization: it filters an already-normalized input. It was retained for training stability based on successful prior Marin runs.';
    g.note='The gate is learned and input-dependent. MuonH was selected for its weights; the reported optimizer differences were small and did not establish a consistent scaling trend.';return g;
  }
  function etcAttention(p){
    const marin=p.decoderVariant==='marin',local=!!p.attentionWindow,d=p.hiddenSize,h=p.heads,kv=p.kvHeads,hd=p.headDim;
    const g=graph(marin?'Marin · '+(local?'SWA + half RoPE':'global + NoPE'):'Talkie · global causal MHA',marin?1210:975);g.width=850;g.explicitHeads=true;g.compact=true;
    g.node('input',marin?'Gated normalized input':'Pre-normalized input',260,15,320,48,{sub:`[B, T, ${d.toLocaleString('en-US')}]`});
    for(const [id,x,heads] of [['q',110,h],['k',320,marin?12:kv],['v',530,marin?12:kv]]){
      g.path(`M 420 63 L 420 80 L ${x} 80 L ${x} 105`);
      g.node(id+'-proj',id.toUpperCase()+' projection',x-95,105,190,60,{projection:{widths:[d,heads*hd]},sub:`${d.toLocaleString('en-US')} -> ${(heads*hd).toLocaleString('en-US')}`});
    }
    let normY;
    if(marin){
      g.line(320,165,320,185);g.node('k-conv','K ShortConv',225,185,190,50,{detail:'shortconv',sub:'k = 4 · before split',changed:true});
      for(const [id,x,heads,start] of [['q',110,h,165],['k',320,12,235],['v',530,12,165]]){
        g.line(x,start,x,255);g.node(id+'-split','Split heads',x-95,255,190,60,{tensorOperation:true,sub:`[B, ${heads}, T, 128]`});
      }
      if(!local){
        for(const [id,x] of [['k',320],['v',530]]){g.line(x,315,x,335);g.node(id+'-select','Select 6 KV heads',x-95,335,190,60,{tensorOperation:true,sub:'12 stored -> 6 distinct heads'});}
      }
      normY=420;
      for(const [id,x,start] of [['q',110,315],['k',320,local?315:395]]){g.line(x,start,x,normY);g.node(id+'-norm',id.toUpperCase()+' RMSNorm',x-95,normY,190,58,{normGain:'none',sub:'Per head · gain-free'});}
      for(const [id,x] of [['q',110],['k',320]]){g.line(x,478,x,498);g.node(id+'-position',local?'Half RoPE':'NoPE',x-95,498,190,50,{sub:local?'64 / 128 dims · theta 10k':'No rotary encoding'});}
      g.line(110,548,110,568);g.node('q-scale','Q * context-phase scale',15,568,190,50,{fixedScale:true,sub:'4K: 1.3 · 16K: 1.48 · 65K: 1.66'});
      g.path('M 110 618 L 110 638 L 195 638 L 195 660');g.path('M 320 548 L 320 638 L 315 638 L 315 660');
    }else{
      for(const [id,x] of [['q',110],['k',320],['v',530]]){g.line(x,165,x,190);g.node(id+'-split','Split heads',x-95,190,190,60,{tensorOperation:true,sub:'[B, 40, T, 128]'});}
      for(const [id,x] of [['q',110],['k',320]]){
        g.line(x,250,x,275);g.node(id+'-rope',id.toUpperCase()+' RoPE',x-95,275,190,48,{sub:'theta = 1,000,000'});
        g.line(x,323,x,345);g.node(id+'-norm',id.toUpperCase()+' RMSNorm',x-95,345,190,58,{normGain:'none',sub:'After RoPE · gain-free'});
      }
      g.line(110,403,110,425);g.node('q-gain','Learned Q gain',15,425,190,58,{learnedScale:true,sub:'40 scalars · one per head'});
      g.path('M 110 483 L 110 505 L 195 505 L 195 525');g.path('M 320 403 L 320 505 L 315 505 L 315 525');
    }
    const y=marin?660:525;
    g.node('scores','QK^T / sqrt(128)',55,y,400,48,{fixedScale:true});
    g.line(255,y+48,255,y+65);g.node('mask','Causal mask',55,y+65,400,42,{sub:local?'SWA · window 2,048':'GA · full context'});
    g.line(255,y+107,255,y+124);g.node('softmax','Softmax',55,y+124,400,42,{activation:true});
    g.line(255,y+166,255,y+183);g.node('weighted','Attention weights * V',55,y+183,400,48,{sub:`[B, ${h}, T, 128]`});
    const vStart=marin?(local?315:395):250;
    g.path(`M 530 ${vStart} L 530 ${y+207} L 455 ${y+207}`);
    if(marin){
      g.line(255,y+231,255,y+250);g.node('xsa','Exclusive Self Attention',55,y+250,400,58,{detail:'xsa',changed:true,sub:'Remove the component along own V'});
      g.path(`M 530 ${y+207} L 530 ${y+279} L 455 ${y+279}`);
      g.path('M 420 80 L 740 80 L 740 105');
      g.node('head-gate-proj','Gate projection',645,105,190,60,{gate:true,projection:{widths:[6144,48]},sub:'6,144 -> 48 · headwise'});
      g.line(740,165,740,y+250);g.node('sigmoid','Sigmoid',645,y+250,190,45,{activation:true});
      g.line(740,y+295,740,y+312);g.node('gate-scale','* 2',645,y+312,190,40,{fixedScale:true});
      g.line(255,y+308,255,y+367);g.path(`M 740 ${y+352} L 740 ${y+379} L 267 ${y+379}`);g.sum(255,y+379,'*');
      g.line(255,y+391,255,y+410);g.node('merge','Merge heads',55,y+410,400,48,{tensorOperation:true,sub:'[B, 48, T, 128] -> [B, T, 6,144]'});
      g.line(255,y+458,255,y+478);g.node('output-proj','Output projection',55,y+478,400,55,{projection:{widths:[6144,6144]},sub:'6,144 -> 6,144'});
    }else{
      g.line(255,y+231,255,y+255);g.node('merge','Merge heads',55,y+255,400,55,{tensorOperation:true,sub:'[B, 40, T, 128] -> [B, T, 5,120]'});
      g.line(255,y+310,255,y+335);g.node('output-proj','Output projection',55,y+335,400,55,{projection:{widths:[5120,5120]},sub:'5,120 -> 5,120'});
    }
    g.description=marin?'K is convolved before head splitting and Q/K normalization. XSA uses the current unmixed value vector, then a headwise 2 * sigmoid gate filters the context before O projection.':'Q/K projection -> split heads -> RoPE -> gain-free RMSNorm. A learned scalar per Q head sets its attention temperature; the branch gain is applied after O projection in Overview.';
    g.note=marin?'The pinned training code projects 12 stored K/V heads in both paths. GA selects 6 distinct heads and broadcasts them across query heads. The diagram separates stored projection width from logical GQA. V has no ShortConv.':'Official inference code; RMSNorm and all linear projections here have no bias. Scalar gain constructor defaults do not establish the full pre-training initialization recipe.';
    return g;
  }
  function marinXsa(){
    const g=graph('XSA · remove the self-value direction',545);g.width=680;
    g.node('context','Attention context y_t',30,25,280,60,{sub:'One head · 128 channels'});g.node('self-value','Own value v_t',370,25,280,60,{sub:'Current token · no ShortConv'});
    g.path('M 170 85 L 170 115 L 285 115 L 285 145');g.path('M 510 85 L 510 115 L 395 115 L 395 145');
    g.node('coefficient','Projection coefficient',190,145,300,75,{sub:'c = dot(y_t, v_t) / (dot(v_t, v_t) + 1e-6)'});
    g.line(340,220,340,255);g.node('parallel','Parallel component',190,255,300,55,{sub:'c * v_t'});g.path('M 510 115 L 610 115 L 610 282 L 490 282');
    g.line(340,310,340,365);g.path('M 170 115 L 70 115 L 70 395 L 190 395');
    g.node('output','Exclusive context z_t',190,365,300,65,{changed:true,sub:'z_t = y_t - c * v_t'});
    g.text('Then headwise gate -> merge heads -> O projection',340,485,{size:12,width:620});
    g.description='Subtract the component parallel to the current token’s own V, head by head. This also removes any contribution from other tokens that points in that same direction.';
    g.note='Retained mainly for early routing stability: XSA roughly halved token dropping in an accelerated hero-size test, while its loss gain in the hero-recipe ablation was negligible. The proposed explanation—that attention starts closer to a no-op—is the author’s hypothesis.';return g;
  }
  function marinShortConv(){
    const g=graph('ShortConv · learned static causal taps',460);g.width=760;
    for(let i=0;i<4;i++){
      const x=25+i*185;g.node('token'+i,i?'x[t - '+i+']':'x[t]',x,30,155,48,{sub:'Same channel c'});
      g.line(x+77.5,78,x+77.5,115);g.node('tap'+i,'* w['+i+', c]',x,115,155,60,{learnedScale:true,sub:i?'Init 0':'Init 1'});
      g.path(`M ${x+77.5} 175 L ${x+77.5} 225 L ${300+i*40} 225 L ${300+i*40} 265`);
    }
    g.node('sum','Weighted sum',220,265,300,65,{sub:'y[t,c] = sum_i w[i,c] * x[t-i,c]'});
    g.line(370,330,370,355);g.node('output','Filtered output',220,355,300,55);
    g.description='Mix the current token and its three causal predecessors independently for each channel. Shared learned taps are input-independent; taps crossing document boundaries are masked.';
    g.note='ShortConv improved loss in ablations; the author considered extra local mixing useful for a shallow model. V convolution gave the smallest gain and blurred the self-value direction used by XSA, so it was omitted. No extra residual skip inside ShortConv.';return g;
  }
  function marinMoe(p){
    const g=graph('Marin · LatentMoE and full-width shared experts',1000);g.width=960;g.compact=true;
    g.node('input','Gated normalized input',310,15,340,50,{sub:'[B, T, 6,144]'});
    g.path('M 480 65 L 480 85 L 160 85 L 160 110');g.path('M 480 85 L 490 85 L 490 110');g.path('M 480 85 L 810 85 L 810 110');
    g.node('router','Router projection',20,110,280,55,{gate:true,projection:{widths:[6144,384]},sub:'Full-width input -> 384 scores'});
    g.line(160,165,160,190);g.node('quantile','Quantile balancing',20,190,280,65,{changed:true,sub:'Raw logits + stop-gradient bias'});
    g.line(160,255,160,280);g.node('select','Top-8 IDs',20,280,280,50,{sub:'Out of 384 routed experts'});
    g.line(160,330,160,355,{dashed:true});g.node('sigmoid','Gather scores -> sigmoid',20,355,280,50,{activation:true,sub:'Original logits at selected IDs'});
    g.path('M 20 137 L 8 137 L 8 380 L 20 380');
    g.line(160,405,160,430);g.node('weights','Renormalize weights',20,430,280,60,{normalization:true,sub:'Selected weights sum to 2.5'});
    g.node('latent-down','Latent down projection',350,110,280,65,{projection:{widths:[6144,3072]},sub:'6,144 -> 3,072'});
    g.line(490,175,490,200);g.node('latent-norm','Latent RMSNorm',350,200,280,60,{normGain:'learned',sub:'No GatedNorm on this path'});
    for(const [i,x] of [340,455,590].entries()){
      g.path(`M 490 260 L 490 290 L ${x+50} 290 L ${x+50} 535`);
      g.node('expert'+i,'Expert i'+(i===2?8:i+1),x,535,100,85,{detail:'expert',selectedExpert:true,sub:'3,072 -> 3,072 -> 3,072'});
      g.path(`M ${x+50} 620 L ${x+50} 650 L ${420+i*60} 650 L ${420+i*60} 680`);
    }
    g.text('...',575,580,{size:16});
    for(const x of [390,505,640])g.path(`M 300 305 L 320 305 L 320 505 L ${x} 505 L ${x} 535`,{dashed:true});
    g.node('unselected','376 other experts',705,535,235,85,{inactive:true,sub:'Not selected for this token'});
    g.node('combine','Weighted sum',350,680,280,55,{sub:'Sum selected expert outputs'});g.path('M 160 490 L 160 707 L 350 707',{dashed:true});
    g.line(490,735,490,760);g.node('latent-up','Latent up projection',350,760,280,60,{projection:{widths:[3072,6144]},sub:'3,072 -> 6,144'});
    g.node('shared','2 shared SwiGLU experts',680,110,260,95,{detail:'shared-expert',sub:'Each: 6,144 -> 3,072 -> 6,144; always active'});
    g.path('M 810 205 L 810 230 L 950 230 L 950 865 L 502 865');g.line(490,820,490,853);g.sum(490,865);
    g.line(490,877,490,905);g.node('output','Combined MoE output',350,905,280,60,{sub:'[B, T, 6,144]'});
    g.description='The router and both shared experts read the full-width token. Only the routed path compresses to 3,072 channels. Eight SwiGLU experts run in latent space; their weighted sum expands back before adding shared outputs.';
    g.note='Latent RMSNorm corrected the scale mismatch from the projection initialization. Two shared experts provide a dense fallback against routing failures. Raw-logit quantile balancing reduced token dropping faster than post-sigmoid bias in the reported tests.';return g;
  }
  function talkieOverview(p){
    const g=graph('Talkie · residual stream with embedding reuse',1005),rail=330,cx=635;g.width=830;g.compact='overview';
    g.node('embedding','Token embedding',210,15,240,48,{sub:'[B, T, 5,120]'});g.line(rail,63,rail,85,{flow:'input'});
    g.node('embed-norm','RMSNorm',210,85,240,55,{normGain:'none',detail:'norm',sub:'e0 · saved for all 40 blocks'});
    g.line(rail,140,rail,185,{flow:'input'});g.stream(rail,185,825);g.frame(10,200,805,600);g.text('Residual block * 40',cx,225,{size:11,width:330});
    for(const [prefix,y,write,label,detail,sub] of [['attn',260,445,'Global MHA','attention','Full causal context'],['mlp',485,670,'Dense SwiGLU','mlp','5,120 -> 13,696 -> 5,120']]){
      g.path(`M ${rail} ${y-20} L ${cx} ${y-20} L ${cx} ${y}`,{flow:'read'});
      g.node(prefix+'-norm','RMSNorm',475,y,320,45,{normGain:'none',detail:'norm'});g.line(cx,y+45,cx,y+62,{flow:'read'});
      g.node(prefix==='attn'?'attention':'ffn',label,475,y+62,320,55,{detail,sub});g.line(cx,y+117,cx,y+134,{flow:'write'});
      g.node(prefix+'-gain','Learned branch gain',475,y+134,320,40,{learnedScale:true,detail:'residual-gate',sub:prefix==='attn'?'a_l * attention output':'b_l * MLP output'});
      g.path(`M ${cx} ${y+174} L ${cx} ${write} L ${rail+12} ${write}`,{flow:'write'});g.sum(rail,write,'+',true);
    }
    g.path('M 210 112 L 150 112 L 150 695',{flow:'input',tone:'blue'});
    g.node('embed-skip','Learned embedding-skip gain',10,695,280,65,{learnedScale:true,detail:'residual-gate',sub:'s_l * e0 · original normalized embedding'});
    g.path('M 150 760 L 150 780 L 318 780',{flow:'write',tone:'blue'});g.sum(rail,780,'+',true);
    g.line(rail,825,rail,850,{flow:'output'});g.node('finalnorm','Gain-free RMSNorm',210,850,240,55,{normGain:'none',detail:'norm'});
    g.node('head-weight','LM-head weight W',475,820,320,55,{detail:'lm-head',sub:'[65,536, 5,120]'});
    g.line(cx,875,cx,910,{flow:'output'});g.node('head-gain','Learned scalar weight gain',475,910,320,60,{learnedScale:true,detail:'lm-head',sub:'W_eff = g * W · g initialized to 1'});
    g.path('M 475 940 L 462 940 L 462 957.5 L 450 957.5',{flow:'output'});
    g.line(rail,905,rail,930,{flow:'output'});g.node('head','LM head',210,930,240,55,{detail:'lm-head',sub:'Untied'});
    g.description='Each layer adds independently scaled attention and MLP outputs, then adds a learned multiple of the original normalized token embedding. The embedding skip occurs once per complete block.';
    g.note='Official Block.forward wiring. Branch gains, embedding-skip gain and LM-head gain are learned scalars; the Q gain is one learned scalar per head. No paper architecture figure is provided by the announcement.';return g;
  }
  function talkieGains(){
    const g=graph('Talkie · learned residual gains',590);g.width=620;
    const rows=[['attn','Attention addition','x1 = x + a_l * Attention(rms(x))'],['mlp','MLP addition','x2 = x1 + b_l * MLP(rms(x1))'],['reuse','Embedding reuse','x_next = x2 + s_l * e0']];
    rows.forEach(([id,label,sub],i)=>{g.node(id,label,100,30+i*145,420,85,{architecturalRule:true,sub});if(i<2)g.line(310,115+i*145,310,175+i*145);});
    g.node('gains','Learned scalar gains',100,475,420,75,{learnedScale:true,sub:'Constructor: a_l = b_l = 1 / sqrt(80); s_l = 0'});
    g.description='Attention and MLP have independent learned scalars in every layer. A third scalar reintroduces e0 after both residual additions, so the original token identity can be reused at every depth.';
    g.note='These are unconstrained learned gains, not sigmoid gates or a fixed depth scaling rule. Constructor values are not a disclosed full training recipe.';return g;
  }
  function etcHead(p){
    if(p.decoderVariant==='talkie'){
      const g=graph('Talkie · output head',480);g.width=700;
      g.node('input','Final hidden state',25,20,300,55,{sub:'[B, T, 5,120]'});g.line(175,75,175,115);
      g.node('norm','Gain-free RMSNorm',25,115,300,65,{normGain:'none'});
      g.node('weight','Untied LM-head weight',370,20,300,55,{sub:'[65,536, 5,120]'});g.line(520,75,520,115);
      g.node('weight-gain','Learned scalar weight gain',370,115,300,65,{learnedScale:true,sub:'W_eff = g * W_out · g initialized to 1'});
      g.path('M 175 180 L 175 220 L 250 220 L 250 260');g.path('M 520 180 L 520 220 L 450 220 L 450 260');
      g.node('head','LM head',180,260,340,65,{projection:{widths:[5120,65536]},sub:'rms(x) * W_eff^T'});
      g.line(350,325,350,365);g.node('output','Output logits',180,365,340,60,{sub:'[B, T, 65,536]'});
      g.description='Gain-free RMSNorm feeds the LM head; one learned scalar multiplies its weight matrix. Equivalently, z = g * W * rms(x) = W * (g * rms(x)). The gain controls global logit scale and also scales gradients into W and rms(x).';
      g.note='At the same weights, inputs and multiplier, scaling the normalized hidden state, head weight or output logits gives exactly the same forward and gradients into W and x. Talkie additionally learns its scalar gain; the reference muP width multiplier is fixed. The LM-head notes compare all three placements and give the chain-rule derivation.';return g;
    }
    const marin=p.decoderVariant==='marin',g=graph(marin?'Marin · output head':'Talkie · output head',520);g.width=570;
    g.node('input','Final hidden state',95,20,380,50,{sub:`[B, T, ${p.hiddenSize.toLocaleString('en-US')}]`});g.line(285,70,285,100);
    g.node('norm','Final RMSNorm',95,100,380,65,{normGain:marin?'learned':'none'});g.line(285,165,285,195);
    g.node('transform',marin?'Channel gate (GatedNorm)':'Learned LM-head weight gain',95,195,380,65,{gate:marin,learnedScale:!marin,detail:marin?'gated-norm':undefined,sub:marin?'6,144 -> 128 -> 6,144':'W_out_eff = scalar g * W_out'});g.line(285,260,285,290);
    g.node('head','LM head',95,290,380,70,{projection:{widths:[p.hiddenSize,p.vocabSize]},sub:marin?'Untied · 128,256 logits':'Untied · 65,536 logits'});g.line(285,360,285,395);
    g.node('output',marin?'Pre-training loss':'Output logits',95,395,380,65,{sub:marin?'Cross-entropy + 1e-4 * logsumexp(logits)^2':'No fixed logit multiplier or softcap'});
    g.description=marin?'Final RMSNorm -> GatedNorm -> untied LM head. The z-loss is a training penalty, not a transformation of output logits.':'Final gain-free RMSNorm and an untied head with a learned scalar on the weight matrix. The released generation forward returns the last position; the diagram shows the logical head for token states.';return g;
  }
  // Original figures: DeepSeek-V4.1 Figs. 3–4; Qwen4-Max announcement architecture.
  // Keep topology views separate from per-layer playback: CED is not 40 copies of this overview.
  function dsv41Overview(){
    const g=graph('DeepSeek V4.1 · causal encoder -> decoder',1195);g.width=1000;g.compact=true;g.preserveGeometry=true;g.playbackScope='topology';g.fullModelTopology=true;
    const enc=[70,100,130,160],dec=[545,575,605,635];
    g.node('tokens','Text token IDs',30,20,185,54);
    g.line(215,47,240,47);g.node('embed','Text / vision embeddings',240,20,220,54,{sub:'[B, T, 5,120]'});
    g.line(350,74,350,97);g.node('expand','Expand to 4 residual streams',30,97,430,58,{detail:'residual-gate',changed:true,sub:'First read selects stream 0'});
    function stage(xs,id,y,label,sub,detail='ced-block'){
      const x=xs.at(-1)+35,w=265,mid=x+w/2;
      readStreams(g,xs,y-22,`L ${mid} ${y-22} L ${mid} ${y}`);
      g.node(id,label,x,y,w,75,{detail,changed:true,sub});
      writeStreams(g,xs,y+97,mid,y+75);
    }
    g.text('ENCODER · layers 1–20',327,185,{size:12,width:280});
    streamBundle(g,enc,155,1030);
    stage(enc,'swa',234,'SWA + MoE','Layer 1 · local KV only');
    for(const [i,y] of [[2,355],[15,742]]){
      for(const x of enc)g.line(x,y-14,x,y,{flow:'residual'});
      g.node(i===2?'engram':'engram-15','Engram · before layer '+i,30,y,430,58,{detail:'ngram',changed:true,sub:'Gate memory with X and add to each stream'});
      g.path(i===2?'M 30 59 L 19 59 L 19 384 L 30 384':'M 30 34 L 7 34 L 7 771 L 30 771',{dashed:true});
    }
    stage(enc,'swa-2',460,'SWA + MoE','Layer 2 · local KV only');
    stage(enc,'enc',602,'CSA2 + MoE','Layers 3–14 · 2 groups of Full + 5 Reuse');
    stage(enc,'enc-last',846,'CSA2 + MoE','Layers 15–20 · Full + 5 Reuse');
    g.node('encoder-out','Final encoder states',30,1030,430,62,{sub:'Four streams + the last read coefficients'});
    g.node('head-spec','Attention head layout',30,1105,430,80,{playbackExcluded:true,headSpec:{qHeads:64,kHeads:1,vHeads:1,qkDim:512,valueDim:512},headLines:['Q heads: 64','KV heads: 1','Head dim: 512']});
    g.path('M 460 1061 L 492 1061 L 492 126 L 515 126');
    g.node('decoder-start','Decoder input from encoder',515,97,420,58,{detail:'ced-block',sub:'Same sequence and four streams'});
    g.text('DECODER · layers 21–40',795,185,{size:12,width:280});
    streamBundle(g,dec,155,1030);
    stage(dec,'full',234,'CSA2 Full + MoE','Layer 21 · create main KV, ratio 1','csa-full');
    g.node('sharing','KV / index sharing map',670,460,265,75,{detail:'csa-sharing',changed:true,sub:'Shared main KV, local KV per layer'});
    g.path('M 935 271 L 968 271 L 968 497 L 935 497',{dashed:true});
    stage(dec,'decoder-rest',846,'CSA2 Reindex / Reuse + MoE','Layers 22–40 · refresh or reuse indices','csa-reuse');
    g.path('M 805 535 L 805 598 L 968 598 L 968 883 L 935 883',{dashed:true});
    g.node('collapse','Final read · four streams -> one',515,1030,420,62,{detail:'residual-gate',...streamEq('z = A_last X'),sub:'A comes from the final MoE'});
    g.line(615,1092,615,1114);g.node('finalnorm','RMSNorm',515,1114,200,60);
    g.line(715,1144,750,1144);g.node('head','Untied LM head',750,1114,200,60,{sub:'5,120 -> 129,280'});
    g.description='The encoder and decoder each run 20 causal layers. The four streams continue across the stage boundary. Engram adds memory before layers 2 and 15 (indices 1 and 14). Each grouped stage stands for complete attention and MoE updates.';
    g.note='Layer numbers start at 1. The dashed decoder route carries shared KV information separately from the four residual streams. Training evaluates all 40 layers. CED saves prefill work at inference. DSpark is outside the backbone diagram.';return g;
  }
  function dsv41Block(p){
    const g=graph('DeepSeek V4.1 · Single-Pass mHC block',1030);g.width=890;g.compact=true;g.preserveGeometry=true;
    const rails=[55,90,125,160];
    g.node('input','Four incoming residual streams',20,15,390,62,{sub:'[B, T, 4, 5,120]'});
    g.node('previous','Previous A',470,15,355,62,{gate:true,sub:'Stream 0 for the first read'});
    streamBundle(g,rails,77,927);
    g.line(647,77,647,143,{dashed:true});
    for(const [id,y,label,detail] of [['attn',143,p.csaMode==='swa'?'Sliding-window attention':'CSA2 · '+(p.csaMode||'Full'),'attention'],['moe',538,'DeepSeekMoE','moe']]){
      readStreams(g,rails,y+29,`L 470 ${y+29}`);
      g.node(id+'-read','Read with previous A',470,y,355,58,{gate:true,detail:'residual-gate',...shiftedRead});
      g.line(647,y+58,647,y+86);g.node(id+'-norm','RMSNorm',470,y+86,355,55,{normGain:'learned'});
      g.line(647,y+141,647,y+166);g.node(id==='attn'?'attention':'ffn',label,470,y+166,355,62,{detail,changed:true});
      readStreams(g,rails,y+132,`L 210 ${y+132}`);
      g.node(id+'-maps','Predict A, B, C from X',210,y+86,220,92,{gate:true,detail:'residual-gate',sub:'Mix B X and pass C to the write. Save A for the next read.'});
      g.line(320,y+178,320,y+260);g.line(647,y+228,647,y+260);
      g.node(id+'-write','WRITE · mix streams and add the scaled output',210,y+260,615,65,{gate:true,detail:'residual-gate',...mhcUpdate});
      writeStreams(g,rails,y+354,517.5,y+325);
      const nextY=id==='attn'?538:927;
      g.path(`M 430 ${y+154} L 450 ${y+154} L 450 ${y+243} L 635 ${y+243} Q 647 ${y+230} 659 ${y+243} L 860 ${y+243} L 860 ${nextY+29} L 825 ${nextY+29}`,{dashed:true});
    }
    g.node('output','Four updated residual streams',20,927,390,58);
    g.node('next','A from MoE',470,927,355,58,{gate:true,sub:'Next attention read or final reduction'});
    g.description='The read uses the preceding sublayer’s A. The same four input streams independently predict B and C for this write, plus A for the following read. The dashed lines carry A. The MoE reads the state updated by attention.';
    g.note='Engram runs before the block at zero-based indices 1 and 14. The final MoE supplies A to the last stream reduction before RMSNorm and the LM head.';return g;
  }
  function dsv41Residual(){
    const g=graph('Single-Pass mHC · read now, prepare the next read',725);g.width=920;g.compact=true;g.preserveGeometry=true;
    g.node('input','Four residual streams',265,16,390,58,{sub:'5,120 channels per stream'});
    g.node('previous','Previous read weights',20,115,230,62,{gate:true,sub:'Predicted one sublayer earlier'});
    g.node('predict','Predict A, B, C from the current streams',335,115,365,62,{gate:true,sub:'RMS-normalized projection'});
    g.line(518,74,518,115);
    g.path('M 293 74 L 293 229');g.line(135,177,135,229,{dashed:true});
    g.node('read','READ · previous A',20,229,310,65,{gate:true,...shiftedRead});
    g.line(175,294,175,325);g.node('norm','RMSNorm',20,325,310,55,{normGain:'learned'});
    g.line(175,380,175,411);g.node('sublayer','Attention or MoE',20,411,310,66,{...streamEq('h = F(RMSNorm(z))')});
    g.node('write','Write weights C',385,229,220,65,{gate:true,sub:'One scalar per stream'});
    g.line(495,177,495,229,{dashed:true});
    g.node('mix','CARRY · Sinkhorn mix',665,229,235,65,{architecturalRule:true,...mhcCarry});
    g.path('M 665 177 L 665 202 L 729 202 L 729 229',{dashed:true});
    g.path('M 655 45 L 816 45 L 816 229');
    g.node('broadcast','WRITE · four updates',385,411,220,66,{gate:true,...mhcWrite});
    g.line(330,444,385,444);g.line(495,294,495,411,{dashed:true});
    g.node('output','Add per stream',385,536,515,72,{architecturalRule:true,...mhcUpdate,sub:'Add Y and U for each destination'});
    g.line(495,477,495,536);g.line(782,294,782,536);
    g.node('next','Save A for the next read',20,647,310,58,{gate:true,sub:'Keep separate from the updated state'});
    g.path('M 357 177 L 357 432 Q 371 444 357 456 L 357 676 L 330 676',{dashed:true});
    g.description='The previous A reads the four current streams. In parallel, these streams predict a new A for the next read, B for the current carry and C for the current write.';
    g.note='In Equation 6 and the official Block.forward, Single-Pass shifts A by one sublayer. B and C use the current sublayer.';return g;
  }
  function dsv41Sharing(){
    const g=graph('CSA2 · which layer provides the shared state?',720);g.width=850;g.compact=true;
    const rows=[['1–2','SWA only','None','None'],['3–8','Full, then 5 Reuse','Layer 3','Layer 3'],['9–14','Full, then 5 Reuse','Layer 9','Layer 9'],['15–20','Full, then 5 Reuse','Layer 15','Layer 15'],['21–24','Full, then 3 Reuse','Layer 21','Layer 21'],['25–28 / 29–32 / 33–36 / 37–40','Reindex, then 3 Reuse','Layer 21','Layer 25 / 29 / 33 / 37']];
    for(const [i,[layers,mode,kv,ids]] of rows.entries()){
      const y=35+i*100;g.node('layers'+i,'Layers '+layers,15,y,250,75,{sub:mode});
      g.line(265,y+37,300,y+37);g.node('kv'+i,'Main KV: '+kv,300,y,230,75,{changed:i>0,sub:i>0?'Indexer K from the same source':'Local KV only'});
      g.line(530,y+37,565,y+37);g.node('ids'+i,'Top-k IDs',565,y,265,75,{changed:i>0,sub:ids});
    }
    g.text('Every layer computes its own Q and sliding-window KV.',425,675,{size:13,width:780});
    g.description='Full refreshes main KV, indexer K and selected IDs. Reindex keeps main KV/indexer K but refreshes the IDs. Reuse keeps both. Encoder main KV compresses pairs of tokens; decoder main KV has one entry per token.';
    g.note='Numbers are 1-based; official config source indices are KV [2,8,14,20] and index [2,8,14,20,24,28,32,36]. The decoder’s shared main KV is built at layer 21 from the final encoder representation.';return g;
  }
  function dsv41Attention(p,mode=p.csaMode||'Full'){
    const swa=mode==='swa',reuse=mode==='Reuse',full=mode==='Full',g=graph('CSA2 · '+(swa?'SWA-only layer':mode+' mode'),1110);g.width=960;g.compact=true;g.explicitHeads=true;
    g.node('input','Pre-normalized current-layer input',315,15,330,50,{sub:'[B, T, 5,120]'});
    for(const x of full?[165,480,795]:[165,480])g.path(`M 480 65 L 480 85 L ${x} 85 L ${x} 110`);
    g.node('q-down','Q down projection',20,110,290,55,{projection:{widths:[5120,1280]},sub:'5,120 -> 1,280'});g.line(165,165,165,185);
    g.node('q-latent-norm','Q latent RMSNorm',20,185,290,55,{normGain:'learned'});g.line(165,240,165,260);
    g.node('q-up','Q up projection',20,260,290,55,{projection:{widths:[1280,32768]},sub:'1,280 -> 32,768'});g.line(165,315,165,335);
    g.node('q-heads','Split heads',20,335,290,55,{tensorOperation:true,sub:'[B, 64, T, 512]'});g.line(165,390,165,410);
    g.node('q-rope','Partial RoPE',20,410,290,55,{sub:'64 of 512 channels per head'});
    g.node('local-kv','Own sliding-window KV projection',335,110,290,60,{projection:{widths:[5120,512]},sub:'One shared K/V latent per position'});g.line(480,170,480,190);
    g.node('kv-norm','KV RMSNorm',335,190,290,55,{normGain:'learned'});g.line(480,245,480,265);
    g.node('kv-rope','Partial RoPE',335,265,290,55,{sub:'64 / 512 channels'});g.line(480,320,480,345);
    g.node('local-window','Local causal window',335,345,290,65,{sub:'At most 128 token positions'});
    if(!swa){
      g.node('main-kv',full?'Build main KV':'Read shared main KV',650,110,290,75,{changed:true,sub:full?'5,120 -> 512; RMSNorm; ratio 2 in encoder / 1 in decoder':'From the most recent Full layer; no new KV projection'});
      g.line(795,185,795,210);
      if(!reuse)g.path('M 310 212 L 323 212 L 323 200 L 635 200 L 635 252 L 650 252');
      g.node('index',reuse?'Reuse top-k IDs':full?'Indexer Q + K -> top-k':'New indexer Q + shared K -> top-k',650,210,290,85,{detail:'csa-sharing',changed:true,sub:reuse?'From the last Full / Reindex layer':'32 index heads; select up to 512 causal entries'});
      g.line(795,295,795,335);g.node('selected','Gather selected main KV',650,335,290,65,{sub:'Selected entries, each 512 channels'});
      g.path('M 650 150 L 638 150 L 638 367 L 650 367');
      g.path('M 795 400 L 795 500 L 570 500 L 570 530');
      g.path('M 480 410 L 480 530');
      g.node('concat-kv','Join local + selected main KV',335,530,605,65,{tensorOperation:true,sub:'One attention operation over the union of positions'});
    }else{g.nodes=g.nodes.filter(n=>!['main-kv','index','selected'].includes(n.id));g.line(480,410,480,530);g.node('concat-kv','Local KV only',335,530,605,65,{sub:'First two encoder layers; no main KV/indexer'});}
    g.path('M 165 465 L 165 640 L 335 640');g.line(635,595,635,610);
    g.node('attention-core','Causal sparse attention',335,610,605,65,{changed:!swa,sub:'QK^T / sqrt(512) -> softmax with learned sink -> value sum'});
    g.line(635,675,635,700);g.node('inverse-rope','Inverse RoPE on output',335,700,605,55,{sub:'Rotary 64-channel tail'});
    g.line(635,755,635,780);g.node('group','Group / merge heads',335,780,605,55,{tensorOperation:true,sub:'64 heads -> 8 groups of 4,096 channels'});
    g.line(635,835,635,860);g.node('grouped-out','Grouped O down projection',335,860,605,65,{projection:{widths:[4096,1024]},sub:'Each of 8 groups: 4,096 -> 1,024; concatenate -> 8,192'});
    g.line(635,925,635,950);g.node('output-proj','O output projection',335,950,605,65,{projection:{widths:[8192,5120]},sub:'8,192 -> 5,120'});
    g.node('full-mode','Full',20,735,280,55,{detail:'csa-full',changed:true});g.node('reindex-mode','Reindex',20,810,280,55,{detail:'csa-reindex',changed:true});g.node('reuse-mode','Reuse',20,885,280,55,{detail:'csa-reuse',changed:true});
    g.description='Local KV is always recomputed. The main-KV path changes by mode: Full builds it, Reindex only refreshes selection, and Reuse also shares the selected IDs. Compression reduces token positions, separately from the 5,120 -> 512 channel projection.';
    g.note='Fig. 4 and official Attention/Compressor implementation. The 128-token local window and selected main entries join before a single attention operation. Post-training hierarchical candidate restriction and KV quantization are omitted here.';return g;
  }
  function dsv41Engram(){
    const g=graph('Engram · token lookup gated by the residual context',830);g.width=850;g.compact=true;g.explicitHeads=true;
    g.node('tokens','Current + preceding token IDs',20,20,340,55);g.line(190,75,190,105);
    g.node('hash','Compressed IDs -> multi-head hash',20,105,340,65,{changed:true,sub:'2-, 3-, 4-grams; 8 hashes per order'});g.line(190,170,190,195);
    g.node('lookup','Look up learned memory',20,195,340,65,{changed:true,sub:'24 vectors * 256 channels -> concatenate 6,144'});g.line(190,260,190,285);
    g.node('memory-proj','Joint K/V projection',20,285,340,65,{projection:{widths:[6144,25600]},sub:'6,144 -> 4 * 5,120 keys + one 5,120 value'});
    g.line(190,350,190,375);g.node('split','Split keys / shared value',20,375,340,65,{tensorOperation:true,sub:'K: [B,T,4,5120]; V: [B,T,5120]'});
    g.node('streams','Incoming 4 residual streams X',465,20,360,55,{sub:'Before layer 2 or 15'});g.line(645,75,645,105);
    g.node('qknorm','Normalize each stream / key',465,105,360,65,{normalization:true,sub:'Per-stream RMSNorm with learned gains'});g.path('M 360 407 L 405 407 L 405 137 L 465 137');
    g.line(645,170,645,195);g.node('match','Context–memory match',465,195,360,65,{sub:'Per-stream dot product / sqrt(5,120)'});
    g.line(645,260,645,285);g.node('signed-root','Signed square root',465,285,360,55,{fixedScale:true});
    g.line(645,340,645,365);g.node('sigmoid','Sigmoid',465,365,360,55,{activation:true,sub:'One context-dependent gate per stream'});
    g.line(645,420,645,470);g.node('gate-value','Gate shared memory value',465,470,360,65,{gate:true,sub:'g_i * V, for i = 1...4'});g.path('M 190 440 L 190 502 L 465 502');
    g.path('M 825 47 L 838 47 L 838 625 L 825 625');g.line(645,535,645,590);
    g.node('write','Add to each residual stream',465,590,360,70,{changed:true,sub:'X_i <- X_i + g_i * V'});
    g.line(645,660,645,700);g.node('block','Next: mHC read -> attention -> MoE',465,700,360,65,{detail:'ced-block'});
    g.description='Hashed N-grams retrieve learned memory without running an expert. Current residual context gates the retrieved value separately for each of the four streams. The write happens before the entire Transformer block.';
    g.note='Paper §2.4.2 and official Engram.forward. Layers are 2 and 15 in 1-based notation. No ShortConv in this Engram variant; image spans are excluded from lookup and receive zero Engram contribution.';return g;
  }
  function qwen4Overview(){
    const g=graph('Qwen 4 Max · GDN × 3 → QSA',1018);
    Object.assign(g,{width:660,compact:'overview',preserveGeometry:true,playbackScope:'topology',fullModelTopology:true});
    const xs=[42,74,106,138];
    g.node('tokens','Input tokens',216,12,228,46);
    g.path('M 330 58 L 330 82 L 145 82 L 145 108');
    g.path('M 330 82 L 478 82 L 478 108');
    g.node('embed','Vocabulary embedding',15,108,260,58);
    g.node('ngram','N-gram embedding',316,108,324,58,{detail:'ngram',changed:true,sub:'328B parameters · layer 2 only'});
    for(const x of xs)g.line(x,166,x,205);
    streamBundle(g,xs,205,744);
    g.text('GDN × 3 → QSA',398,202,{size:16,width:320});
    for(let i=0;i<4;i++){
      const y=230+i*130,sparse=i===3;
      readStreams(g,xs,y+35,'L 210 '+(y+35));
      g.node('layer'+(i+1),'Layer '+(i+1)+' · '+(sparse?'QSA':'GDN')+' + MoE',210,y,376,70,{changed:true,detail:sparse?'qwen-qsa-block':'qwen-gdn-block',sub:'Each sublayer has its own GR read and write'});
      writeStreams(g,xs,y+100,398,y+70);
    }
    g.path('M 478 166 L 478 182 L 626 182 L 626 395 L 586 395',{changed:true});
    for(const x of xs)g.line(x,744,x,770);
    g.node('repeat','Repeat the four-layer pattern',15,770,625,56,{sub:'N-gram input appears only in the first group'});
    g.line(163,826,163,863);g.line(492,826,492,863);
    g.node('read-head','Final GR Read',15,863,296,52,{gate:true,detail:'qwen-gr'});
    g.line(163,915,163,946);g.node('head','Prediction head',15,946,296,52);
    g.node('mtp','MTP modules',344,863,296,52);
    g.description='GDN -> GDN -> GDN -> QSA repeats along depth. These are successive layers, not alternative paths within one layer. All four residual branches persist; each layer contains its own token mixer and MoE, each with GR Read and GR Write.';
    g.note='Click a GDN or QSA layer to inspect both gated residual updates. N-gram Embedding enters layer 2 only; its fusion operator is unspecified. Total depth, head dimensions, normalization placement and exact gate equations are not disclosed. Final GR Read feeds the prediction head; MTP is a separate output path.';return g;
  }
  function qwen4Block(sparse=false){
    const g=graph('Qwen 4 Max · '+(sparse?'QSA':'GDN')+' layer',772);
    Object.assign(g,{width:560,compact:'overview',preserveGeometry:true});
    const xs=[36,66,96,126],left=200,cx=370;
    g.node('input','Four incoming residual streams',12,12,532,50);
    for(const x of xs)g.line(x,62,x,94);
    streamBundle(g,xs,94,676);
    // Each read and write sees the same four inputs. Return the new state
    // below GR Write, leaving a clear gap before the next read.
    for(const [prefix,y,label,detail] of [['token',106,sparse?'Qwen Sparse Attention':'Gated DeltaNet',sparse?'qsa':'attention'],['moe',388,'Sparse MoE','moe']]){
      const connect=(dy)=>readStreams(g,xs,y+dy,'L '+left+' '+(y+dy));
      connect(28);
      g.node(prefix+'-read','GR Read',left,y,340,56,{gate:true,detail:'qwen-gr',sub:'4 streams → 1 sublayer input'});
      g.line(cx,y+56,cx,y+86);
      g.node(prefix==='token'?'attention':'ffn',label,left,y+86,340,52,{changed:true,detail});
      g.line(cx,y+138,cx,y+168);
      connect(196);
      g.node(prefix+'-write','GR Write',left,y+168,340,56,{gate:true,detail:'qwen-gr',sub:'Update all 4 streams with the result'});
      writeStreams(g,xs,y+254,cx,y+224);
    }
    for(const x of xs)g.line(x,676,x,706);
    g.node('output','Four updated residual streams',12,706,532,50);
    g.description='The token mixer updates the four streams first. MoE then reads that updated state and performs a second gated write. Both GR Write operations receive the original state of their own sublayer through the bypass.';
    g.note=(sparse?'One QSA + MoE layer follows three GDN + MoE layers.':'Three consecutive GDN + MoE layers precede one QSA + MoE layer.')+' Official figure connectivity; undisclosed norms and gate equations are not filled in from other models.';return g;
  }
  function qwen4Residual(){
    const g=graph('Gated Residual · dynamic read and write',538);
    Object.assign(g,{width:610,compact:'overview',preserveGeometry:true});
    const xs=[76,208,340,472];
    for(const [i,x] of xs.entries()){
      g.node('stream'+i,'Stream '+(i+1),x-60,14,120,52);
      g.line(x,66,x,140);
    }
    // Fork the incoming state above the read and route the bypass outside
    // the sublayer. A single four-port branch keeps all inputs visible.
    readStreams(g,xs,101,'L 580 101 L 580 373 L 532 373');
    g.node('read','GR Read · input-dependent gates',16,140,516,62,{gate:true,sub:'4 streams → 1 sublayer input'});
    g.line(274,202,274,240);
    g.node('sublayer','GDN, QSA or MoE',100,240,348,58,{changed:true});
    g.line(274,298,274,342);
    g.node('write','GR Write · input-dependent gates',16,342,516,62,{gate:true,sub:'Combine the sublayer result with the incoming streams'});
    for(const x of xs)g.line(x,404,x,460);
    g.node('output','Four updated streams',16,460,516,60,{changed:true});
    g.description='Each sublayer has its own GR. The MoE reads the four streams after the token mixer has written to them.';
    g.note='Official Qwen4-Max architecture figure. This is the documented connectivity, not an assumed mHC/Sinkhorn formula. Exact normalization and gate parameterization require a released implementation.';return g;
  }
  function qwen4Attention(sparse=false){
    const g=graph('Qwen 4 Max · '+(sparse?'Qwen Sparse Attention':'Gated DeltaNet'),660);g.width=780;g.compact='overview';g.preserveGeometry=true;g.explicitHeads=true;
    g.node('input','Input from GR Read',235,15,310,55);g.line(390,70,390,105);
    if(sparse){
      g.node('qkv','Query / key / value representations',185,105,410,65,{sub:'Widths and head counts undisclosed'});
      g.path('M 390 170 L 390 195 L 200 195 L 200 225');g.path('M 390 195 L 595 195 L 595 225');
      g.node('index','Lightweight indexer',25,225,345,65,{changed:true,sub:'Rank relevant context micro-blocks'});
      g.node('kv','Context K/V',410,225,345,65,{sub:'Past and current positions'});g.line(200,290,200,325);
      g.node('select','Select causal micro-blocks',25,325,345,65,{changed:true,sub:'Illustrative selection; block size/top-k not disclosed'});
      g.path('M 200 390 L 200 416 L 300 416 L 300 445');g.path('M 595 290 L 595 416 L 480 416 L 480 445');
      g.node('attention','Attention over selected context',185,445,410,65,{changed:true,sub:'Sparse token mixing, not full-context GA'});
      g.path('M 185 137 L 10 137 L 10 477 L 185 477');g.text('Q',85,458,{size:12});
    }else{
      g.node('project','Q/K/V and state-update controls',185,105,410,65,{sub:'Conceptual Gated DeltaNet operations'});
      g.path('M 390 170 L 390 198 L 556 198 L 556 228');
      g.node('prior','Previous state',22,228,250,86,{sub:'Fixed-size memory'});
      g.line(272,271,348,271);
      g.node('state','Gated delta state update',348,228,416,86,{gate:true,sub:'Decay and correct memory with the current token'});
      g.path('M 556 314 L 556 352 L 390 352 L 390 412');
      g.path('M 185 138 L 12 138 L 12 452 L 185 452');
      g.text('Q',92,434,{size:14});
      g.node('attention','Query reads the updated state',185,412,410,80,{changed:true,sub:'Read from fixed-size memory'});
    }
    g.line(390,sparse?510:492,390,554);
    g.node('output','Token-mixer output → GR Write',185,554,410,70);
    g.node('switch',sparse?'View GDN':'View QSA',20,554,136,70,{detail:sparse?'attention':'qsa',changed:true});
    g.description=sparse?'A lightweight indexer chooses micro-blocks before the expensive attention operation. The exact selection equations are not provided by the announcement.':'Gated DeltaNet compresses token history into a fixed-size state; QSA layers supply sparse access to token-level context. The displayed state operations explain the mechanism, not an unreleased tensor layout.';
    g.note='Official announcement: GDN:QSA = 3:1. No borrowed Qwen3-Next dimensions, ShortConv placement, gate equations or MoE counts are assumed.';return g;
  }
  function qwen4Ngram(){
    const g=graph('N-gram embedding · local patterns enter layer 2',437);g.width=800;g.preserveGeometry=true;
    g.node('tokens','Local token pattern',20,20,340,60,{sub:'Current token plus preceding context'});g.line(190,80,190,115);
    g.node('lookup','Context-based learned lookup',20,115,340,75,{changed:true,sub:'328B N-gram parameters'});g.line(190,190,190,230);
    g.node('memory','Local-pattern representation',20,230,340,60,{changed:true});
    g.node('stream','Output of layer 1',430,20,340,60,{sub:'Four gated residual branches'});g.line(600,80,600,325);
    g.node('layer2','Layer 2 · GDN + MoE',430,325,340,85,{detail:'qwen-gr',changed:true,sub:'N-gram input joins at this layer'});g.path('M 190 290 L 190 367 L 430 367');
    g.description='A separate lookup path stores local token-pattern representations and injects them at layer 2, adding capacity with little additional computation.';
    g.note='Official figure does not disclose N-gram order, hashing, projection, gate or fusion formula. It is not labeled as DeepSeek Engram, and no Engram-specific ShortConv or gate is assumed.';return g;
  }
  function qwen4Moe(){
    const g=graph('Qwen 4 Max · sparse MoE',485);g.width=800;g.preserveGeometry=true;
    g.node('input','Input from GR Read',240,15,320,55);g.line(400,70,400,110);
    g.node('router','Router -> expert selection',240,110,320,65,{gate:true,sub:'Expert count / top-k not disclosed'});
    for(const [i,x] of [20,285,550].entries()){
      g.path(`M 400 175 L 400 210 L ${x+115} 210 L ${x+115} 245`);
      g.node('expert'+i,i===2?'... selected experts':'Selected expert '+(i+1),x,245,230,70,{sub:'FFN dimensions undisclosed'});
      g.path(`M ${x+115} 315 L ${x+115} 350 L 400 350 L 400 385`);
    }
    g.node('combine','Weighted sum -> GR Write',240,385,320,75);
    g.description='Only selected experts process each token. The resulting channel-mixing output returns to the four residual branches through GR Write.';
    g.note='The architecture figure specifies MoE, but not routed/shared counts or activation details. The three drawn paths illustrate sparse routing; they are not an expert-count claim.';return g;
  }
  function beam2ActivationSphere() {
    // A geometric illustration, not a reconstruction of Beam 2's undisclosed rotation.
    const cx=190,cy=166,r=112,rad=Math.PI/180;
    const states=[[-65,-35],[-30,5],[20,38],[70,15]].map(([lon,lat])=>[
      Math.cos(lat*rad)*Math.sin(lon*rad),Math.sin(lat*rad),Math.cos(lat*rad)*Math.cos(lon*rad)
    ]);
    const project=v=>[cx+r*v[0],cy-r*v[1]],fmt=v=>v.toFixed(3);
    const paths=states.slice(1).map((to,i)=>{
      const from=states[i],theta=Math.acos(Math.max(-1,Math.min(1,from.reduce((s,v,k)=>s+v*to[k],0))));
      // Resolve each illustrative arc in its own plane. The four example
      // endpoints are fixed and no consecutive pair is parallel or antipodal.
      const tangent=to.map((v,k)=>(v-Math.cos(theta)*from[k])/Math.sin(theta));
      const samples=Array.from({length:25},(_,j)=>{
        const angle=theta*j/24;
        return from.map((v,k)=>Math.cos(angle)*v+Math.sin(angle)*tangent[k]);
      });
      return {theta,tangent,samples,d:samples.map((v,j)=>(j?'L ':'M ')+project(v).map(fmt).join(' ')).join(' ')};
    });
    const text=(x,y,value,size=12,extra='')=>`<text x="${x}" y="${y}" text-anchor="middle" font-size="${size}" fill="#24425a" ${extra}>${escape(value)}</text>`;
    const offsets=[[-14,20],[-17,-12],[13,-13],[17,0]];
    const rays=states.map((v,i)=>{
      const [x,y]=project(v),[dx,dy]=offsets[i];
      return `<path d="M ${cx} ${cy} L ${fmt(x)} ${fmt(y)}" fill="none" stroke="#4f9374" stroke-width="1.4" stroke-dasharray="3 3"/><circle cx="${fmt(x)}" cy="${fmt(y)}" r="4.5" fill="#165e97" stroke="white" stroke-width="1.5"/>`+text(x+dx,y+dy,'h'+i,14,'font-weight="700"');
    }).join('');
    const steps=paths.map((p,i)=>{
      const [x,y]=project(p.samples[12]),offset=[[-10,4],[3,-9],[3,-10]][i];
      return `<path data-sphere-step="${i+1}" d="${p.d}" fill="none" stroke="#1768a7" stroke-width="3" marker-end="url(#beam2-sphere-arrow)"/><circle cx="${fmt(x+offset[0])}" cy="${fmt(y+offset[1])}" r="9" fill="white" stroke="#1768a7"/>`+text(x+offset[0],y+offset[1]+4,String(i+1),11);
    }).join('');
    const labels=['1 · Attention','2 · MoE','3 · Attention'].map((label,i)=>{
      const x=19+i*117;
      return `<rect x="${x}" y="292" width="108" height="28" rx="5" fill="#e7f0fb" stroke="#88a8cc"/>`+text(x+54,310,label,12);
    }).join('');
    const svg=`<svg xmlns="http://www.w3.org/2000/svg" width="380" height="395" viewBox="0 0 380 395" role="img" aria-label="One token, one stream: three direction updates on a unit sphere" style="width:380px;height:395px;font-family:Arial,sans-serif">
      <defs><radialGradient id="beam2-sphere-fill" cx="32%" cy="25%" r="75%"><stop offset="0" stop-color="#fff"/><stop offset=".7" stop-color="#eef6f3"/><stop offset="1" stop-color="#dcebe5"/></radialGradient><marker id="beam2-sphere-arrow" markerUnits="userSpaceOnUse" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M 0 0 L 8 4 L 0 8 Z" fill="#1768a7"/></marker></defs>
      ${text(190,18,'nGPT · activation space',14,'font-weight="700"')}
      ${text(190,38,'One token · one of four streams',11)}
      <circle cx="${cx}" cy="${cy}" r="${r}" fill="url(#beam2-sphere-fill)" stroke="#81a594" stroke-width="1.5"/>
      <ellipse cx="${cx}" cy="${cy}" rx="${r}" ry="37" fill="none" stroke="#acc6b9" stroke-dasharray="3 3"/>
      <ellipse cx="${cx}" cy="${cy}" rx="42" ry="${r}" fill="none" stroke="#acc6b9" transform="rotate(25 ${cx} ${cy})"/>
      ${rays}${steps}<circle cx="${cx}" cy="${cy}" r="3" fill="#639477"/>
      ${labels}${text(190,340,'Each step: read -> sublayer -> rotational write',12)}
      ${text(190,360,'L2(h0) = L2(h1) = L2(h2) = L2(h3) = 1',13,'font-weight="700"')}
      ${text(190,379,'3D illustration · equal radii, different directions',11)}
      ${text(190,393,'Weights stay fixed during this forward pass',11)}
    </svg>`;
    return {svg,states,paths};
  }
  function beam2WeightOptimizationGraph() {
    // Optimizer evidence only: this figure is not a building-block navigation route.
    const g=graph('Beam 2 · MuonH in weight space',350);g.width=880;g.compact=true;g.preserveGeometry=true;
    g.text('WEIGHT SPACE · optimization across training steps',440,30,{size:17,width:840});
    g.node('weight-before','Matrix W_t',35,75,165,60,{sub:'Frobenius norm = R'});
    g.line(200,105,245,105,{dashed:true});
    g.node('weight-update','Muon update',245,75,240,60,{gate:true,sub:'Normalize update; take a step'});
    g.path('M 365 135 L 365 165 L 260 165 L 260 190',{dashed:true});
    g.node('weight-project','Hyperball · reproject weights',65,190,420,65,{normalization:true,sub:'W_t+1 = R * W_trial / norm_F(W_trial)'});
    g.shapes.push('<defs><radialGradient id="beam2-weight-sphere" cx="30%" cy="25%" r="75%"><stop offset="0" stop-color="#fff"/><stop offset="1" stop-color="#dae6f2"/></radialGradient></defs><circle cx="685" cy="175" r="90" fill="url(#beam2-weight-sphere)" stroke="#648bb1" stroke-width="1.5"/><ellipse cx="685" cy="175" rx="90" ry="30" fill="none" stroke="#a1b7cf" stroke-dasharray="3 3"/><ellipse cx="685" cy="175" rx="34" ry="90" fill="none" stroke="#a1b7cf" transform="rotate(25 685 175)"/>');
    const current=[.9,-.25,Math.sqrt(1-.9**2-.25**2)],trial=[.95,1.05,.55],norm=Math.hypot(...trial),next=trial.map(v=>v/norm);
    const project=v=>[685+90*v[0],175-90*v[1]],start=project(current),temp=project(trial),end=project(next);
    g.weightSphere={current,trial,next};
    g.line(685,175,...start,{tone:'blue'});g.line(685,175,...end,{tone:'blue'});
    g.path(`M ${start.join(' ')} L ${temp.join(' ')}`,{tone:'green'});
    g.path(`M ${temp.join(' ')} L ${end.join(' ')}`,{dashed:true,tone:'green'});
    g.text('W_t',801,217,{size:12,width:80});g.text('W_trial',794,66,{size:11,width:100});
    g.text('W_t+1',709,100,{size:12,width:100});
    g.text('W [m, n] -> vec(W) [m * n]',685,292,{size:12,width:340});
    g.text('||W_t||_F = ||W_t+1||_F = R',685,316,{size:13,width:340});
    g.text('Training only; this is not a forward sublayer',275,295,{size:12,width:490});
    g.description='A 3D illustration of weight space: flattening an m-by-n matrix gives an m*n-dimensional vector, whose L2 norm equals the matrix Frobenius norm. MuonH updates these parameters across optimizer steps; Hyperball restores their fixed radius. Activation-space updates instead occur across forward sublayers.';
    g.note='Hyperball Figure 1, PDF p.2, illustrates an update followed by radial reprojection. The actual constraint is a high-dimensional hypersphere; this 3D view is conceptual, not measured weights. Beam 2 applies MuonH to hidden matrices and routers; embedding and LM-head weights use Adam with fixed row norms. The weight radius R is symbolic, not a disclosed Beam 2 target.';
    return g;
  }
  // A plane view of arc 1 on the sphere, without 3D foreshortening.
  function beam2TurnInset(theta){
    const cos=Math.cos(theta),sin=Math.sin(theta),r=98,x=r*cos,y=-r*sin;
    return `<g transform="translate(554 657)" role="img" aria-label="First illustrative write in its rotation plane. The old stream and unit tangent form perpendicular axes. The new stream has components cosine and sine.">
      <path d="M 0 -${r} A ${r} ${r} 0 0 1 ${r} 0" fill="none" stroke="#88ac9e" stroke-width="1.5"/>
      <path d="M 0 -${r} V 0 H ${r}" fill="none" stroke="#41705e" stroke-width="2"/>
      <path d="M ${x} 0 V ${y} H 0" fill="none" stroke="#608da9" stroke-dasharray="4 3" stroke-width="1.6"/>
      <path d="M 0 0 L ${x} ${y}" fill="none" stroke="#1768a7" stroke-width="3"/>
      <path d="M 25 0 A 25 25 0 0 0 ${25*cos} ${-25*sin}" fill="none" stroke="#1768a7" stroke-width="1.5"/>
      <circle cx="${x}" cy="${y}" r="4.5" fill="#1768a7"/>
      <circle cx="${r}" cy="0" r="3.5" fill="#41705e"/><circle cx="0" cy="-${r}" r="3.5" fill="#41705e"/>
      <g font-size="14" text-anchor="middle" fill="#24425a">
        <text x="0" y="-109">uᵢ</text><text x="110" y="5">rᵢ</text><text x="${x+10}" y="${y-9}">rᵢ′</text>
        <text x="36" y="-10">θᵢ</text><text x="${x/2}" y="19">cos θᵢ</text><text x="-24" y="${y/2+4}">sin θᵢ</text>
      </g>
      <g text-anchor="middle" fill="#24425a">
        <text x="210" y="-89" font-size="14" font-weight="700">Arc 1 · in its plane</text>
        <text x="210" y="-61" font-size="13">rᵢ · incoming stream</text>
        <text x="210" y="-39" font-size="13">uᵢ · unit tangent ⟂ rᵢ</text>
        <text x="210" y="-17" font-size="13">θᵢ · angle of the turn</text>
      </g>
    </g>`;
  }
  function beam2Graph(view='overview',p={}) {
    const g=graph('Beam 2 · four norm-constrained streams',930);g.width=880;g.compact=true;g.playbackScope='topology';g.fullModelTopology=true;
    const scope='Reflection confirms that Beam 2 interleaves local and global attention. The schematic largely follows Beam 1 for undisclosed block details, with the reported Beam 2 residual, SiTU-GLU and GLAD-MTP changes applied. SWA:GA = 5:1 and elementwise SDPA output gating are diagram assumptions, not confirmed Beam 2 settings. Beam 1 DSRes and sandwich RMSNorm are not inherited. Exact branch norms, head dimensions, positional encoding and rotation parameterization remain undisclosed.';
    if(view==='overview'){
      // Bus lanes need real clearance: automatic empty-row compaction would
      // squeeze the read bend and write return back against the rectangles.
      g.fullModelTopology=false;g.preserveGeometry=true;g.height=1100;g.frame(20,186,830,680);
      const rails=[80,120,160,200];
      g.node('embedding','Token embedding',30,20,260,50);g.line(160,70,160,100);
      g.node('init','Four unit-L2 streams',30,100,260,60,{changed:true,sub:'Initialization map unspecified'});
      streamBundle(g,rails,160,890);
      rails.forEach((x,i)=>g.text('r'+(i+1),x,211,{size:10,width:30}));
      g.text('Residual block * 60',555,135,{size:16,width:530});
      g.text('Assumed SWA:GA = 5:1 · 57 MoE positions unknown',555,161,{size:11,width:540});
      for(const [prefix,y,label,detail] of [['attn',260,p.id==='global'?'GA attention':'SWA attention','attention'],['moe',590,'FFN / MoE · SiTU-GLU','moe']]){
        const readBus=y-32,writeY=y+172,writeBottom=writeY+60,returnBus=writeBottom+32;
        readStreams(g,rails,readBus,`L 545 ${readBus} L 545 ${y}`);
        g.node(prefix+'-read','READ · Mix 4 streams (scalar example)',350,y,390,54,{gate:true,detail:'beam2-residual',...beamRead});
        g.line(545,y+54,545,y+80);g.node(prefix==='attn'?'attention':'ffn',label,350,y+80,390,60,{detail,changed:prefix==='moe',sub:prefix==='attn'?'Assumed: SWA * 5 -> GA · head sizes undisclosed':'57 MoE layers · top-8 / 256 · positions undisclosed'});
        g.line(545,y+140,545,writeY);g.node(prefix+'-write','WRITE · FP32 rotation of each stream',350,writeY,390,60,{normalization:true,detail:'beam2-residual',...beamWrite,sub:'Geometry · angle and tangent rule undisclosed'});
        readStreams(g,rails,writeY+30,`L 350 ${writeY+30}`);
        writeStreams(g,rails,returnBus,545,writeBottom);
      }
      g.node('final-streams','Four final streams',30,890,265,48,{sub:'One state per stream'});
      g.node('head','Final readout / LM head',30,972,300,68,{sub:'Exact readout and final norm unspecified'});
      g.node('mtp','GLAD-MTP',460,972,390,68,{detail:'beam2-mtp',changed:true,sub:'Fresh final streams at every draft step'});
      g.line(180,938,180,972);
      g.path('M 295 914 L 655 914 L 655 972');
      g.text('Each stream keeps unit L2. Select READ or WRITE to see one turn in its plane.',440,1070,{size:12,width:820});
      g.description='R stacks four unit vectors per token. The read illustrates a learned combination with one scalar per stream. The FP32 write changes direction at unit length. Its cosine and sine components lie along the incoming stream and a perpendicular unit tangent. Each write receives the incoming streams and its own sublayer result. The attention cycle assumes SWA:GA = 5:1. The 57 MoE positions remain unknown.';
      g.note=scope+' The attention cycle repeats ten times across 60 layers. FFN type remains unmapped because the 57 MoE positions are undisclosed; click FFN / MoE for the reported expert structure.';return g;
    }
    if(view==='beam2-residual'){
      g.title='Beam 2 · nGPT-inspired mHC in activation space';g.height=708;g.preserveGeometry=true;
      g.text('ACTIVATION SPACE · forward pass across layers',440,22,{size:17,width:830});
      for(let i=0;i<4;i++){
        const x=20+i*215;
        g.node('r'+i,'Stream '+(i+1),x,45,195,55,{sub:'Token representation · L2 = 1'});
        g.line(x+97.5,100,x+97.5,125);
      }
      g.node('streams','R · four incoming states per token · [B, T, 4, d]',20,125,840,45);
      g.line(285,170,285,210);
      g.node('read','READ · Mix 4 streams into one input',90,210,390,84,{gate:true,...beamRead,formulaSize:16,sub:'Scalar example · weight rule undisclosed'});
      g.line(285,294,285,335);
      g.node('sublayer','Attention or MoE',90,335,390,68,{...streamEq('y = F(z)'),formulaSize:16});
      g.line(285,403,285,454);
      g.node('write','WRITE · FP32 rotation of stream i',90,454,390,90,{normalization:true,...beamWrite,formulaSize:16,sub:'How R and y set the direction and angle is undisclosed'});
      g.path('M 45 170 L 45 499 L 90 499',{flow:'read'});
      g.line(285,544,285,595);
      g.node('output','Four updated unit-L2 streams',90,595,390,88,{changed:true,...streamEq("||r_i'||_2^2 = cos²(θ_i) + sin²(θ_i) = 1"),formulaSize:16,sub:'Fixed length · RMS = 1 / sqrt(d)'});
      const sphere=beam2ActivationSphere();g.activationSphere={states:sphere.states,paths:sphere.paths};
      g.shapes.push('<g transform="translate(518.5 184) scale(0.85)">'+sphere.svg+'</g>');
      g.shapes.push(beam2TurnInset(sphere.paths[0].theta));
      g.description='One token in one of the four streams follows h0 -> h1 -> h2 -> h3 through Attention -> MoE -> Attention. The inset shows the first turn in its own plane. Resolve the new unit vector along the old one and a perpendicular unit tangent. The squared components sum to one.';
      g.note='Reflection reports a learned read across four streams and an FP32 write. Figure 6 shows unit L2 after attention and MoE. Scalar read weights are an example. The angle and tangent describe the geometry of two unit states. The rule that produces them from the streams and the sublayer output is undisclosed. The arcs are illustrative, not measured trajectories. nGPT §2.2.2 (Eqs. 10–11, PDF p.3) interprets forward updates as optimization in activation space.';return g;
    }
    if(view==='attention'||view==='beam2-local-attention'){
      const local=p.id!=='global';g.title='Beam 2 · '+(local?'local':'global')+' attention';g.height=1115;g.explicitHeads=true;g.playbackScope='layer-module';g.assumedSchedule=true;
      g.node('choose-global','View global attention',100,10,300,44,{detail:'attention',attentionRoute:'GA',changed:!local,playbackExcluded:true});
      g.node('choose-local','View local attention',480,10,300,44,{detail:'beam2-local-attention',attentionRoute:'SWA',changed:local,playbackExcluded:true});
      g.node('input','Input from learned stream read',240,90,400,55,{sub:'[B, T, d]'});
      for(const [id,x,label,shape] of [['q',20,'Q','[B, Hq, T, dq]'],['k',300,'K','[B, Hkv, T, dq]'],['v',580,'V','[B, Hkv, T, dv]']]){
        const cx=x+120;g.path(`M 440 145 L 440 160 L ${cx} 160 L ${cx} 180`);
        g.node(id+'-proj',label+' projection',x,180,240,55,{sub:'[B, T, d] -> projected channels'});g.line(cx,235,cx,255);
        g.node(id+'-split','Split heads · '+label,x,255,240,60,{sub:shape});
      }
      g.path('M 140 315 L 140 330 L 300 330 L 300 345');g.line(420,315,420,345);
      g.node('qk','QK^T · matched Q/K heads',210,345,380,55,{sub:'[B, Hq, T, T] · head mapping unspecified'});g.line(400,400,400,420);
      g.node('scale','Score scaling · / scale',210,420,380,55,{sub:'Scaling rule and Q/K processing undisclosed'});g.line(400,475,400,495);
      g.node('mask',local?'Local causal mask':'Global causal mask',210,495,380,55,{attentionMask:false,sub:local?'max(0, i - w + 1) <= j <= i · w undisclosed':'Allow j <= i; future logits become -infinity'});g.line(400,550,400,570);
      g.node('mask-example',local?'Local example':'GA',20,495,155,170,{maskThumbnail:{size:8,window:local?4:null},attentionMask:true,sub:local?'Illustrative w = 4':'Dark = allowed'});
      g.node('softmax','Row-wise softmax',210,570,380,55,{activation:true,sub:'Attention probabilities P'});g.line(400,625,400,645);
      g.node('weighted','P * V · weighted token sum',210,645,380,55,{sub:'[B, Hq, T, dv] · K/V head mapping symbolic'});
      g.path('M 700 315 L 700 672.5 L 590 672.5');g.line(400,700,400,810);
      g.path('M 240 117.5 L 5 117.5 L 5 737.5 L 25 737.5',{flow:'read'});
      g.node('gate-proj','Gate projection',25,710,160,55,{gate:true,sub:'From sublayer input'});
      g.line(105,765,105,800);g.node('gate-sigmoid','Sigmoid',25,800,160,60,{activation:true,sub:'Assumed · per channel'});
      g.line(185,830,210,840);
      g.node('gated','SDPA output * sigmoid(g)',210,810,380,60,{gate:true,sub:'Elementwise output gate · assumed from Beam 1'});
      g.line(400,870,400,900);
      g.node('merge','Merge heads',210,900,380,55,{sub:'[B, Hq, T, dv] -> [B, T, Hq * dv]'});g.line(400,955,400,980);
      g.node('out','Output projection',210,980,380,55,{sub:'[B, T, Hq * dv] -> [B, T, d]'});g.line(400,1035,400,1060);
      g.node('return','Return to rotational write',210,1060,380,45,{normalization:true});
      for(const n of g.nodes)n.forwardGroup=1;
      g.description='Beam 2 interleaves local and global attention. This view illustrates a possible Beam 1-style attention path. Playback assumes five SWA layers followed by one GA layer, repeated ten times; this ratio is not officially disclosed. Q/K/V, split/merge, score scaling, causal masking, softmax and weighted V are separate operations. An elementwise sigmoid gate is assumed from Beam 1 and shown between SDPA output and output projection. Head counts, head mapping, Q/K normalization and positional encoding remain unconfirmed.';g.note=scope;return g;
    }
    if(view==='moe'){
      g.title='Beam 2 · MoE and SiTU-GLU';g.height=1460;
      g.node('input','Sublayer input',20,20,280,55);g.node('router','Router scores',530,20,320,55,{gate:true});g.line(300,47.5,530,47.5);
      g.line(690,75,690,105);g.node('select','Top-8 of 256',530,105,320,65,{gate:true,sub:'Exact-quantile balancing biases'});
      g.line(690,170,690,200);g.node('weights','Selected routing weights',530,200,320,65,{gate:true,sub:'Score transform / normalization unspecified'});
      g.node('dispatch','Dispatch token to selected expert IDs',20,210,400,65,{sub:'Token data + top-8 selection'});g.line(160,75,160,210);
      g.path('M 530 137.5 L 490 137.5 L 490 242.5 L 420 242.5',{dashed:true,routingRole:'selection'});
      for(const [i,x] of [20,240,460].entries()){
        g.path(`M 220 275 L 220 290 L ${x+95} 290 L ${x+95} 325`);
        g.node('expert'+i,i===2?'... expert i8':'Expert i'+(i+1),x,325,190,80,{detail:'expert',sub:'SiTU-GLU · d -> f -> d'});
        g.line(x+95,405,x+95,440);g.node('weight'+i,'* p_i'+(i===2?'8':i+1),x,440,190,50,{gate:true,expertWeight:true});
        g.path(`M 690 265 L 690 310 L ${x+200} 310 L ${x+200} 465 L ${x+190} 465`,{dashed:true,routingRole:'weight'});
        g.path(`M ${x+95} 490 L ${x+95} 540 L 380 540 L 380 575`);
      }
      g.node('inactive','248 unselected',690,325,160,80,{inactive:true,sub:'Not evaluated'});
      g.node('combine','Weighted expert sum',180,575,400,70,{sub:'Schematic combine -> rotational write'});
      g.text('Inside each expert · SiTU-GLU',440,706,{size:16,width:800});
      g.text('Expanded below; not another operation after the weighted sum',440,731,{size:11,width:820});
      const inset=beam2Graph('expert'),dy=750;
      for(const n of inset.nodes)g.nodes.push({...n,id:'inset-'+n.id,y:n.y+dy,playbackExcluded:true});
      for(const e of inset.edges)g.edges.push({...e,playbackExcluded:true,d:e.d.replace(/([MLCQ])([^MLCQ]+)/g,(_,cmd,coords)=>{const a=coords.match(/-?\d*\.?\d+/g).map(Number);for(let i=1;i<a.length;i+=2)a[i]+=dy;return cmd+' '+a.join(' ');})});
      for(const t of inset.texts)g.texts.push({...t,y:t.y+dy});
      g.description='Token data goes to the selected experts; routing weights multiply the resulting expert outputs before their sum. The ellipsis represents six further selected experts. Exact output-weight normalization and shared-expert status are not disclosed.';
      g.note='57 MoE layers are reported; no dense-prefix positions are inferred. Exact-quantile balancing changes expert selection; it is not a substitute for the expert-output weights.';return g;
    }
    if(view==='expert'||view==='mlp'){
      g.title='Beam 2 · SiTU-GLU';g.height=710;
      g.node('input','Expert / FFN input · [B, T, d]',240,20,400,55);
      for(const [id,x] of [['gate',60],['up',540]]){g.path(`M 440 75 L 440 95 L ${x+140} 95 L ${x+140} 125`);g.node(id+'-proj',id==='gate'?'g = Gate projection(x)':'u = Up projection(x)',x,125,280,65,{sub:'[B, T, d] -> [B, T, f]'});}
      g.path('M 200 190 L 200 212 L 115 212 L 115 240');g.path('M 200 190 L 200 212 L 345 212 L 345 240');
      g.node('gate-cap','a * tanh(g / a)',20,240,190,65,{activation:true,sub:'Cap the linear factor'});
      g.node('gate-sigmoid','sigmoid(g)',250,240,190,65,{activation:true,sub:'Receives raw g'});
      g.path('M 115 305 L 115 350 L 200 350');g.path('M 345 305 L 345 350 L 260 350');g.node('gate-product','*',200,330,60,40);
      g.line(680,190,680,240);g.node('up-cap','b * tanh(u / b)',540,240,280,65,{activation:true,sub:'Cap the up branch'});
      g.path('M 230 370 L 230 420 L 240 420');g.path('M 680 305 L 680 420 L 640 420');
      g.node('product','* · elementwise product',240,390,400,60,{sub:'[B, T, f] · absolute value <= a * b'});
      g.line(440,450,440,475);g.node('down','Down projection',240,475,400,70,{sub:'[B, T, f] -> [B, T, d]'});
      g.line(440,545,440,575);g.node('output','Expert output',240,575,400,55);
      g.text('Kimi K3 reference: a = 4, b = 25; Beam 2 caps undisclosed',440,673,{size:12,width:820});
      g.description='SiTU-GLU (Kimi K3, Figure 4 / Eq. 12) soft-caps the gate linear factor and the up branch separately. The sigmoid sees the uncapped gate projection. The product is bounded before the down projection; the projected output need not have that same bound.';
      g.note='SiTU-GLU is reported for every Beam 2 MLP. Widths and positive cap constants remain symbolic; Kimi K3 constants are reference values, not a Beam 2 configuration.';return g;
    }
    if(view==='beam2-mtp'){
      g.title='Beam 2 · GLAD-MTP';g.width=1040;g.height=880;g.preserveGeometry=true;
      g.node('final','Main model final four streams',80,20,880,55,{changed:true,sub:'Grounded re-entry: fresh copy at every draft step'});
      for(const [i,x] of [[1,80],[2,660]]){
        const cx=x+150;g.line(cx,75,cx,130);
        g.node('fresh'+i,'Draft step '+i+' · fresh four streams',x,130,300,55,{changed:true});
        if(i===2){g.line(cx,185,cx,205);g.node('carry','Project h1 -> write into streams',x,205,300,55,{gate:true,sub:'Latent carry · learned projection'});g.line(cx,260,cx,290);}
        else g.line(cx,185,cx,290);
        g.node('fusion'+i,'Embed token -> project -> write',x,290,300,65,{sub:i===1?'Token produced by main model':'Token produced by draft step 1'});g.line(cx,355,cx,395);
        g.node('attn'+i,'Attention',x,395,300,65,{sub:i===1?'Produce Q1, K1, V1':'Q2 attends to fixed K1, V1'});g.line(cx,460,cx,490);
        g.node('mlp'+i,'MLP · SiTU-GLU',x,490,300,55,{detail:'expert'});g.line(cx,545,cx,575);
        g.node('readout'+i,'Readout + norm',x,575,300,65,{normalization:true,sub:'Output state h'+i+' · norm type undisclosed'});g.line(cx,640,cx,680);
        g.node('head'+i,'Vocabulary head',x,680,300,65,{sub:'Shared weights · draft token '+i});
      }
      g.node('kv','Fixed K1 / V1',460,395,150,65,{changed:true,sub:'Anchored attention'});g.line(380,427.5,460,427.5);g.line(610,427.5,660,427.5);
      g.path('M 380 607.5 L 420 607.5 L 420 440 Q 436 427.5 420 415 L 420 232.5 L 660 232.5',{tone:'blue'});
      g.text('h1 carry',485,215,{size:11,width:120});
      g.path('M 380 712.5 L 630 712.5 L 630 440 Q 646 427.5 630 415 L 630 322.5 L 660 322.5',{dashed:true});g.text('Draft token 1',515,738,{size:11,width:170});
      g.node('main-token','Main-model token',10,220,170,45);g.path('M 95 265 L 95 275 L 55 275 L 55 322.5 L 80 322.5',{dashed:true});
      g.line(810,745,810,785);g.node('later','Step 3+: fresh streams + projected h2 + draft token 2 + same K1/V1',80,785,880,65,{changed:true,sub:'One draft layer reused; two depths trained · CE at step 1 + total-variation loss'});
      g.description='Grounded re-entry resets to the main model final streams. Latent carry writes the previous draft state through a learned projection from step 2. Anchored attention holds first-step K/V fixed. Solid carry and dashed token paths carry different information; both vocabulary-head boxes use the same weights.';
      g.note='Original Figure 10 visually inspected. This is a drafting head trained alongside the backbone, not a looped 60-layer model. Numeric widths, readout norm type and internal read/write implementation are undisclosed.';return g;
    }
    return beam2Graph('overview');
  }
  // Auxiliary training nodes deliberately sit outside the one-token inference plan.
  function msaTraining(){
    const g=graph('MSA · training the indexer',710);g.width=740;
    g.node('input','Normalized hidden states',180,20,380,58);
    for(const x of [185,555])g.path('M 370 78 L 370 98 L '+x+' 98 L '+x+' 125');
    g.node('main','Main attention',25,125,320,72,{sub:'One softmax per Q head'});
    g.node('detach-input','Stop gradient on x',395,125,320,72,{changed:true,sub:'Before the index projections'});
    for(const x of [185,555])g.line(x,197,x,235);
    g.node('target','Average head probabilities',25,235,320,75,{sub:'Within one GQA group'});
    g.node('index-projections','Index Q and K',395,235,320,75,{sub:'Trainable projections · no V'});
    for(const x of [185,555])g.line(x,310,x,350);
    g.node('detach-teacher','Stop gradient on target P',25,350,320,75,{changed:true,sub:'Main Q/K receive no KL gradient'});
    g.node('student','Index softmax over tokens',395,350,320,75,{sub:'Same visible positions as P'});
    g.path('M 185 425 L 185 463 L 305 463 L 305 500');
    g.path('M 555 425 L 555 463 L 435 463 L 435 500');
    g.node('kl','KL(P || P_index)',170,500,400,72,{changed:true,sub:'Gradient flows through the student only'});
    g.line(370,572,370,610,{dashed:true});
    g.node('updated','Update the index branch',170,610,400,70,{sub:'No gradient through the hard top-k decision'});
    g.description='Warmup uses all causally visible tokens. After warmup, normalize both distributions on tokens in the selected blocks. Compute KL on tokens, even though routing chooses blocks.';
    g.note='MSA equations 9–11, PDF p. 5. Detaching only the teacher would still let the auxiliary loss change the backbone through the indexer input. The main language-model loss keeps its own gradient path.';
    return g;
  }
  function mtpTraining(){
    const g=graph('DeepSeek-V3 · one MTP depth',760);g.width=740;
    for(const [i,x] of [185,555].entries()){
      g.node('source-'+i,i?'Embedding of token i + 1':'Backbone state at i',x-160,20,320,76,{sub:i?'Teacher forcing · shared table':'Also predicts token i + 1'});
      g.line(x,96,x,125);
      g.node('norm-'+i,'RMSNorm',x-160,125,320,78);
      g.path('M '+x+' 203 L '+x+' 225 L '+(i?450:290)+' 225 L '+(i?450:290)+' 255');
    }
    g.node('concat','Concatenate, then project',160,255,420,72,{sub:'2d -> d · learned projection'});
    g.line(370,327,370,360);
    g.node('block','Auxiliary Transformer block',160,360,420,72,{changed:true,sub:'Separate parameters from the backbone'});
    g.line(370,432,370,465);
    g.node('shared-head','Shared output head',160,465,420,72,{sub:'Predict token i + 2'});
    g.line(370,537,370,570);
    g.node('ce','Auxiliary cross-entropy',160,570,420,64,{sub:'Target = ground truth at i + 2'});
    g.line(370,634,370,665);
    g.node('loss','Main loss + λ × auxiliary loss',160,665,420,66,{sub:'λ = 0.3 for 10T tokens, then 0.1'});
    g.description='The extra prediction conditions on the true next token during training. Unlike parallel output heads, this extra depth has to process the shifted embedding and the preceding hidden state together.';
    g.note='Fig. 3 (PDF p. 9) illustrates two extra depths. DeepSeek-V3 trains with one. The ordinary decoding path can discard this block. It can also serve as a speculative draft.';
    return g;
  }
  function glmDeepNorm(p){
    const g=graph('GLM-130B · DeepNorm',960);g.width=560;
    g.node('embedding','Token embedding',120,20,320,55);
    g.line(280,75,280,99);
    g.node('egs','Embedding Gradient Shrink',120,99,320,68,{detail:'embedding-gradient',sub:'Forward identity · backward × 0.1',changed:true});
    g.frame(15,197,530,622);
    g.text('70 layers · N = 70',145,219,{width:230,size:12});
    g.line(280,167,280,239);
    for(const [i,y] of [239,527].entries()){
      for(const x of [140,412])g.path('M 280 '+y+' L '+x+' '+y+' L '+x+' '+(y+30));
      g.node('skip-'+i,'× sqrt(2N)',35,y+30,210,80,{fixedScale:true,sub:'Residual stream'});
      g.node(i?'ffn':'attention',i?'GeGLU FFN':'MHA · RoPE',287,y+30,250,80,{detail:i?'mlp':'attention',sub:i?'GELU gate':'Context + blank mask'});
      g.path('M 140 '+(y+110)+' L 140 '+(y+150)+' L 268 '+(y+150));
      g.path('M 412 '+(y+110)+' L 412 '+(y+150)+' L 292 '+(y+150));
      g.sum(280,y+150);g.line(280,y+162,280,y+190);
      g.node('norm'+(i+1),'LayerNorm',120,y+190,320,60,{detail:'norm',sub:'After addition'});
      g.line(280,y+250,280,i?855:527);
    }
    g.node('head','LM head',120,855,320,58);
    g.description='Each sublayer computes LayerNorm(sqrt(2N) × x + F(x)). Both the mixer and the FFN see the unscaled incoming state. Only the bypass is amplified.';
    g.note='§2.1, PDF p. 4. The reciprocal initialization factor applies to V, the attention output projection and FFN matrices. It is not a multiplier in the forward pass.';
    return g;
  }
  function embeddingGradient(){
    const g=graph('GLM-130B · gradient shrink',470);g.width=600;
    g.node('input','Embedding lookup x',140,20,320,54);
    g.path('M 300 74 L 300 100 L 150 100 L 150 132');
    g.path('M 300 100 L 450 100 L 450 132');
    g.node('live','0.1 × x',20,132,260,80,{sub:'Backward gradient × 0.1',fixedScale:true});
    g.node('stop','0.9 × stop_gradient(x)',320,132,260,80,{sub:'Zero backward gradient',changed:true});
    g.path('M 150 212 L 150 266 L 288 266');g.path('M 450 212 L 450 266 L 312 266');g.sum(300,266);
    g.line(300,278,300,325);
    g.node('result','Same forward value x',100,325,400,70,{sub:'The transformer sees the original embedding'});
    g.description='A local gradient multiplier changes the embedding contribution to the global clipping norm before the optimizer runs. All forward activations are unchanged.';
    g.note='Fig. 4, PDF p. 5 and §3, p. 6. The 40B pilot and the final 130B run are separate experiments.';return g;
  }
  // GLM-5.3-Flash, unnumbered launch diagram. The code spells out the
  // internal gate order, orientation of comb, and the final mean reduction.
  function glmFlashMHC(){
    const g=graph('GLM-5.3-Flash · four streams at one token',1015);
    Object.assign(g,{width:900,compact:true,preserveGeometry:true,playbackScope:'topology'});
    const trunk=(id,label,y,h,opts={})=>g.node(id,label,212,y,476,h,opts);
    trunk('input','Four incoming streams X',10,56,{sub:'[B, T, 4, 4,096] · follow one token below'});
    g.line(450,66,450,88);
    trunk('flatten','Flatten the four rows',88,46,{sub:'[4, 4,096] -> [16,384] · keep tokens separate'});
    g.line(450,134,450,156);
    trunk('map-norm','Gain-free rmsnorm',156,62,{normGain:'none',sub:'One RMS over 16,384 channels · ε = 1e−5'});
    g.line(450,218,450,240);
    trunk('maps','Predict 24 coefficients',240,54,{gate:true,projection:{widths:[16384,24]}});
    g.line(450,294,450,315);
    trunk('split','Split logits in checkpoint order',315,46,{sub:'Read 4   /   write 4   /   mix 16 (reshape to 4 × 4)'});
    g.line(450,361,450,382);
    trunk('affine','Learned scale and bias per group',382,68,{learnedScale:true,...streamEq('l_g = s_g * p_g + b_g'),sub:'One scalar per group · one bias per coefficient'});
    for(const [cx,port] of [[160,260],[450,450],[740,640]]){
      if(cx===port)g.line(cx,450,cx,492);
      else g.path(`M ${port} 450 L ${port} 470 L ${cx} 470 L ${cx} 492`);
    }
    g.node('resmix','Mix · 16 logits',35,492,250,76,{normalization:true,...streamEq('B = Sinkhorn(l_mix)^T'),sub:'[4, 4] · 20 iterations'});
    g.node('read','Read · 4 logits',325,492,250,76,{activation:true,...streamEq('A = sigmoid(l_read) + eps'),sub:'[1, 4] · independent gates'});
    g.node('write','Write · 4 logits',615,492,250,76,{activation:true,...streamEq('C = 2 * sigmoid(l_write)'),sub:'[4, 1] · one gain per destination'});
    g.line(160,568,160,628,{dashed:true});
    g.line(450,568,450,628,{dashed:true});
    g.line(740,568,740,816,{dashed:true});
    // Keep a raw X bypass to both operations. Only the map predictor sees flattened X.
    g.path('M 212 38 L 14 38 L 14 595 L 14 664 L 35 664');
    g.path('M 14 595 L 148 595 Q 160 581 172 595 L 300 595 L 300 664 L 325 664');
    g.text('Original X',93,370,{width:140,size:13});
    g.node('mix','Carry · 4 -> 4',35,628,250,72,{architecturalRule:true,...mhcCarry,sub:'[4, 4] * [4, 4,096] -> [4, 4,096]'});
    g.node('read-sum','Read · 4 -> 1',325,628,250,72,{gate:true,...streamEq('z = sum_i a_i X_i'),sub:'[1, 4] * [4, 4,096] -> [1, 4,096]'});
    g.line(450,700,450,724);
    g.node('norm','Sublayer rmsnorm',325,724,250,64,{normGain:'learned',sub:'Gain over 4,096 channels'});
    g.line(450,788,450,816);
    g.node('branch','Run one sublayer',325,816,250,72,{sub:'Attention or FFN · h is [1, 4,096]'});
    g.line(575,852,615,852);
    g.node('broadcast','Write · 1 -> 4',615,816,250,72,{gate:true,...streamEq('U_i = c_i h'),sub:'[4, 1] * [1, 4,096] -> [4, 4,096]'});
    g.path('M 160 700 L 160 958 L 212 958');
    g.path('M 740 888 L 740 958 L 688 958');
    trunk('output','Add the carry and write for each stream',920,76,{architecturalRule:true,...mhcUpdate,sub:'[4, 4,096] · the next sublayer predicts new gates'});
    g.description='For one token, four vectors produce 24 numbers. Four decide what the sublayer reads, four decide how much it writes back, and sixteen mix the incoming streams. The sublayer runs once. Attention and FFN have separate predictors.';
    g.note='Only the gate predictor flattens X. Read gates use ε = 1e−6 and need not sum to 1. For the carry, row softmax plus ε and column normalization start Sinkhorn. Another 19 row/column rounds bring both sums close to 1. B is comb transposed in code, with one row per destination. The final HyperHead averages all four streams.';
    return g;
  }
  function glmFlashOverview(p){
    const g=graph('GLM-5.3-Flash · text decoder',1220);g.width=740;g.compact=true;g.preserveGeometry=true;
    const rails=[490,535,580,625];
    g.node('embedding','Text / projected visual inputs',390,18,325,56,{sub:'Decoder width 4,096'});
    g.line(552,74,552,98);g.node('expand','Copy into four residual streams',390,98,325,56,{sub:'[B, T, 4,096] -> [B, T, 4, 4,096]'});
    g.frame(18,180,704,742);g.text('45 layers · KDA and sparse MLA',210,207,{size:12,width:370});
    for(const [i,y] of [260,605].entries()){
      const sparse=p.attention==='DSA';
      streamBundle(g,rails,i?y-42:154,y+84);
      readStreams(g,[...rails].reverse(),y-24,`L 210 ${y-24} L 210 ${y}`);
      g.node('read-'+i,'mHC read · 4 -> 1',40,y,340,54,{detail:'mhc',gate:true,...mhcRead,sub:'Four gates -> one 4,096-channel vector'});
      g.node('mix-'+i,'mHC residual mix',415,y+84,285,60,{detail:'mhc',architecturalRule:true,...mhcCarry,sub:'4 × 4 Sinkhorn map'});
      g.line(210,y+54,210,y+78);g.node('norm'+(i+1),'RMSNorm',40,y+78,340,58,{detail:'norm'});
      g.line(210,y+136,210,y+158);
      g.node(i?'ffn':'attention',i?(p.moe?'SwiGLU MoE':'Dense SwiGLU'):(sparse?'KPool DSA + MLA':'Kimi Delta Attention'),40,y+158,340,69,{detail:i?(p.moe?'moe':'mlp'):'attention',sub:i?(p.moe?'8 of 288 + 1 shared':'First 3 layers'):(sparse?'11 layers · sparse token retrieval':'34 layers · recurrent state')});
      g.line(210,y+227,210,y+249);
      g.node('write-'+i,'mHC write · 1 -> 4',40,y+249,340,54,{detail:'mhc',gate:true,...mhcWrite,sub:'Scale the same output for each stream'});
      streamBundle(g,rails,y+144,y+249);
      g.line(380,y+276,415,y+276,{flow:'write'});
      g.node('merge-'+i,'Add to mixed streams',415,y+249,285,54,{architecturalRule:true,...mhcAdd});
    }
    streamBundle(g,rails,908,964);
    g.node('head-read','HyperHead · average 4 streams',390,964,325,58,{...streamEq('z = mean_i X_i')});
    g.line(552,1022,552,1046);g.node('finalnorm','Final RMSNorm',390,1046,325,58,{detail:'norm'});
    g.line(552,1104,552,1136);g.node('head','LM head',390,1136,325,58,{projection:{widths:[4096,154880]}});
    g.node('mtp','MTP · auxiliary training branch',25,1030,320,95,{playbackExcluded:true,sub:'Fuse the normalized state and next-token embedding. One sparse MLA + MoE block, final norm and shared LM head.'});
    g.line(390,1075,345,1075,{flow:'read',tone:'blue',playbackExcluded:true});
    g.description='Three KDA layers and one sparse MLA layer repeat eleven times, followed by one KDA. Each sublayer reads z via A, mixes the original streams into Y via B and writes its output h into U via C. The FFN reads the updated streams.';
    g.note=p.scope+' The blue branch follows the NeMo MTP implementation. It takes the post-norm backbone state. The 45-layer playback omits this auxiliary prediction.';return g;
  }
  function glmFlashFFN(p,view){
    const dense=view==='mlp',shared=view==='shared-expert';
    const width=dense?p.denseFfnSize:shared?p.sharedFfnSize:p.ffnSize;
    const g=graph('GLM-5.3-Flash · '+(dense?'dense FFN':shared?'shared expert':'routed expert'),652);
    Object.assign(g,{width:560,preserveGeometry:true,compact:true,playbackScope:'topology'});
    g.node('input','Normalized FFN read',94,16,372,56,{sub:view==='expert'?'Assigned tokens · [Nᵢ, 4096]':'All tokens · [B, T, 4096]'});
    for(const [id,x,label,clamp] of [['up',142,'Up projection','Clamp to [−10, 10]'],['gate',418,'Gate projection','Upper clamp at 10']]){
      g.line(x,72,x,119);
      g.node(id,label,x-118,119,236,63,{projection:{widths:[4096,width]}});
      g.line(x,182,x,224);
      g.node(id+'-clamp',clamp,x-118,224,236,60,{activation:true,changed:true});
    }
    g.line(418,284,418,333);
    g.node('activation','SiLU',300,333,236,52,{activation:true});
    g.path('M 142 284 L 142 433 L 268 433');
    g.path('M 418 385 L 418 433 L 292 433');
    g.sum(280,433,'*');
    g.line(280,445,280,482);
    g.node('down','Down projection',114,482,332,62,{projection:{widths:[width,4096]}});
    g.line(280,544,280,584);
    g.node('output',dense?'Return to mHC write':shared?'Add to routed sum':'Multiply by router weight',90,584,380,52);
    g.description='The two clamps occur before multiplication. The gate can be arbitrarily negative before SiLU. The up path saturates on both sides.';
    g.note='GLM5-Next uses the same clamp for dense, shared and routed FFNs. Routed gate and up projections are stored together and split before clipping.';
    return g;
  }

  // Same token colors at each step: only index keys are pooled.
  // The toy scores select groups 1 and 3, with two unfinished tokens.
  function glmPoolExample(){
    const scores=[0.81,0.12,0.67,0.34],colors=['#256aa1','#895ca4','#087967','#ad5d1c'];
    const groups=scores.map((score,i)=>({score,color:colors[i],ids:Array.from({length:4},(_,j)=>4*i+j+1)}));
    const winners=[...groups].sort((a,b)=>b.score-a.score).slice(0,2);
    const tail=[17,18].map(label=>({label,color:'#526377'}));
    const tokens=gs=>gs.flatMap(g=>g.ids.map(label=>({label,color:g.color})));
    const cell=g=>({label:g.ids[0]+'–'+g.ids.at(-1),color:g.color});
    return {keys:tokens(groups),pooled:groups.map(cell),scores:groups.map(g=>({...cell(g),label:g.score.toFixed(2)})),
      winners:winners.map(cell),tail,selected:tokens(winners).concat(tail)};
  }
  function glmPoolStrip(n,y){
    const cells=n.poolCells,pitch=Math.min(60,(n.w-18)/cells.length),cx=n.x+n.w/2;
    return cells.map(({label,color},i)=>{
      const x=cx+pitch*(i-(cells.length-1)/2);
      return `<g data-pool-cell="${label}"><rect x="${x-pitch/2+1}" y="${y}" width="${pitch-2}" height="22" rx="3" style="fill:${color};stroke:none"/><text x="${x}" y="${y+15}" text-anchor="middle" style="font-size:11px;fill:#fff;font-weight:650">${label}</text></g>`;
    }).join('');
  }
  function glmFlashPool(){
    const g=graph('GLM-5.3-Flash · KPool indexer',1080),sample=glmPoolExample();
    Object.assign(g,{width:890,preserveGeometry:true,compact:true,playbackScope:'topology'});
    g.node('latent','Normalized Q latent',12,12,204,58,{sub:'Current query · 1,536'});
    g.node('hidden','Context hidden states',234,12,422,58,{sub:'4,096 channels per token'});
    g.node('query','Query hidden state',674,12,204,58,{sub:'4,096 channels'});
    for(const x of [114,336,554,776])g.line(x,70,x,100);
    g.node('index','Indexer Q up',12,100,204,52,{projection:{widths:[1536,4096]}});
    g.node('keys','Indexer K',234,100,204,52,{projection:{widths:[4096,128]}});
    g.node('gates','Pool gates',452,100,204,52,{projection:{widths:[4096,128]},gate:true});
    g.node('head-weights','Head weights',674,100,204,52,{projection:{widths:[4096,32]},learnedScale:true});
    for(const x of [114,336,554,776])g.line(x,152,x,182);
    g.node('index-q','Split 32 heads',12,182,204,54,{sub:'[B, T, 32, 128] · NoPE'});
    g.node('key-norm','LayerNorm',234,182,204,54,{normalization:true,sub:'One key per token · 128'});
    g.node('bias','Add position bias',452,182,204,54,{learnedScale:true,sub:'Learned table · [4, 128]'});
    g.node('weight-scale','Scale by 1 / sqrt(32)',674,182,204,54,{fixedScale:true,sub:'32 weights per query'});
    g.line(554,236,554,258);
    g.node('pool-softmax','Softmax',452,258,204,52,{activation:true,sub:'4 positions per channel'});
    g.line(336,236,336,333);g.line(554,310,554,333);
    g.node('pool','Group four index keys at a time',234,333,422,82,{gate:true,sub:'Per channel · sum four keys weighted by the gates',poolCells:sample.keys});
    g.line(445,415,445,437);
    g.node('cache','Indexer cache · one key per complete group',234,437,422,78,{changed:true,sub:'Example · 16 tokens -> 4 keys of width 128',poolCells:sample.pooled});
    g.line(114,236,114,545);g.line(445,515,445,545);
    g.node('score','QK^T / sqrt(128)',50,545,480,48,{sub:'[B, T, 32, G] · G complete causal groups'});
    g.line(290,593,290,614);g.node('relu','ReLU',190,614,200,36,{activation:true});
    g.line(290,650,290,674);g.line(776,236,776,674);
    g.node('rank','Multiply by head weights and sum over 32 heads',78,674,734,80,{sub:'One score per visible group · example scores for query 18',poolCells:sample.scores});
    g.line(290,754,290,782);
    g.node('expand','Top-k groups -> token IDs',78,782,424,84,{changed:true,sub:'Example · top 2 of 4 groups. Actual limit · 512 groups',poolCells:sample.winners});
    g.node('tail','Unfinished group',534,782,278,84,{sub:'0–3 tokens · skip scoring',poolCells:sample.tail});
    g.line(290,866,290,894);g.line(673,866,673,894);
    g.node('selected','Selected token IDs + unfinished tail',78,894,734,83,{changed:true,sub:'At most 512 * 4 + 3 = 2,051 positions',poolCells:sample.selected});
    g.line(445,977,445,1005,{dashed:true,routingRole:'selection'});
    g.node('result','Mask for token-level MLA',165,1005,560,56,{detail:'attention',sub:'Read individual K and V entries at these positions'});
    g.description='Each color tracks four tokens. The indexer pools their keys for search, ranks groups, then returns individual token positions. The last incomplete group bypasses the ranking. Scores and the smaller selection budget are illustrative.';
    g.note='The indexer query uses the same 1,536-channel latent as the main query. Its keys, pooling gates and head weights use separate projections. The indexer cache holds pooled search keys. The main KV cache keeps one latent per token.';
    return g;
  }
  function glmFlashSparse(){
    const g=graph('GLM-5.3-Flash · KPool DSA and sparse MLA',1012);
    Object.assign(g,{width:756,preserveGeometry:true,compact:true,explicitHeads:true,playbackScope:'topology'});
    g.node('input','Normalized mHC read',35,10,686,53,{sub:'[B, T, 4,096] · NoPE'});
    g.line(274,63,274,93);g.line(596,63,596,93);
    g.node('main','Q down projection',136,93,276,52,{projection:{widths:[4096,1536]}});
    g.node('kv','KV down projection',458,93,276,52,{projection:{widths:[4096,512]}});
    g.line(274,145,274,171);g.line(596,145,596,171);
    g.node('q-norm','Q latent rmsnorm',136,171,276,55,{normGain:'learned'});
    g.node('kv-norm','KV latent rmsnorm',458,171,276,55,{normGain:'learned'});
    g.path('M 74 63 L 74 274');
    g.path('M 180 226 L 180 248 L 152 248 L 152 274');
    g.line(325,226,325,274);g.line(596,226,596,274);
    g.node('selector','KPool indexer',12,274,194,68,{detail:'kpool',changed:true,sub:'32 × 128 · NoPE · 4x pooling'});
    g.node('query','Q up projection',226,274,198,68,{projection:{widths:[1536,16384]}});
    g.node('cache','Per-token KV cache',458,274,276,68,{sub:'One 512-channel latent per token'});
    g.line(109,342,109,380);g.line(325,342,325,380);g.line(596,342,596,380);
    g.node('indices','Selected token IDs',12,380,194,68,{detail:'kpool',changed:true,sub:'Expand groups + append tail'});
    g.node('heads','Split Q heads',226,380,198,68,{sub:'[B, 64, T, 256]'});
    g.node('expand-kv','KV up projection',458,380,276,68,{projection:{widths:[512,32768]}});
    g.line(596,448,596,476);
    g.node('split-kv','Split K and V by head',458,476,276,55,{sub:'Each [B, 64, S, 256] · no pooling'});
    g.line(325,448,325,561);g.line(530,531,530,561);
    g.node('read','QK^T / sqrt(256)',226,561,372,50,{sub:'64 heads · individual key scores'});
    g.line(412,611,412,639);g.line(109,448,109,639,{dashed:true,routingRole:'selection'});
    g.node('mask','Keep selected positions only',35,639,563,78,{changed:true,sub:'Illustration · 2 groups + tail. Actual limit · 2,051 tokens',poolCells:glmPoolExample().selected});
    g.line(316,717,316,741);
    g.node('softmax','Softmax',35,741,563,42,{activation:true});
    g.line(316,783,316,807);g.line(673,531,673,807);
    g.text('V',696,666,{width:30,size:13});
    g.node('value','Weighted sum of individual values',35,807,699,50,{sub:'[B, 64, T, 256]'});
    g.line(384,857,384,881);g.node('merge','Merge heads',151,881,466,46,{sub:'[B, T, 16,384]'});
    g.line(384,927,384,950);g.node('output-proj','O projection',151,950,466,50,{projection:{widths:[16384,4096]}});
    g.description='The main query and the indexer share a normalized Q latent. KPool returns positions. Attention then weights individual values at those positions. Select KPool to follow the example groups.';
    g.note='The expanded path follows Transformers. An optimized implementation may gather selected KV rows before computing scores. The colored positions follow the same toy query as the indexer.';
    return g;
  }
  function glmFlashKDA(){
    const g=graph('GLM-5.3-Flash · Kimi Delta Attention',943);
    Object.assign(g,{width:900,preserveGeometry:true,compact:true,explicitHeads:true,playbackScope:'topology'});
    g.node('input','Normalized mHC read',17,12,866,54,{sub:'[B, T, 4,096] · NoPE'});
    for(const [i,k] of ['Q','K','V'].entries()){
      const x=85+143*i;
      g.node('proj-'+k,k+' projection',x-66,105,132,58,{projection:{widths:[4096,8192]}});
      g.line(x,66,x,105);g.line(x,163,x,199);
    }
    g.node('conv','Depthwise causal ShortConv',18,199,419,54,{sub:'Width 4 · separate filters for Q, K and V'});
    g.line(227,253,227,281);g.node('silu','SiLU',18,281,419,40,{activation:true});
    g.line(227,321,227,349);g.node('split','Split heads',18,349,419,50,{sub:'Q, K and V each [B, T, 64, 128]'});
    g.line(157,399,157,430);
    g.node('qk-unit','L2 normalize Q and K',18,430,278,56,{normalization:true,sub:'Scale query by 1 / sqrt(128)'});
    g.line(157,486,157,523);g.line(368,399,368,523);
    g.text('V',392,468,{size:13,width:28});
    g.line(557,66,557,105);g.line(775,66,775,105);
    g.node('forget','Decay projections',460,105,194,112,{gate:true,projection:{widths:[4096,128,8192]}});
    g.node('beta','Write projection',676,105,198,58,{gate:true,projection:{widths:[4096,64]}});
    g.line(775,163,775,242);
    g.node('beta-act','Sigmoid',676,242,198,61,{activation:true,sub:'β · one scalar per head'});
    g.line(557,217,557,242);
    g.node('rate','Bias + learned rate',460,242,194,61,{learnedScale:true,sub:'exp(A_log) * (f + dt_bias)'});
    g.line(557,303,557,345);
    g.node('retention','Sigmoid',460,345,194,54,{activation:true,sub:'Per head and channel'});
    g.line(557,399,557,430);
    g.node('bound','Multiply by −5',460,430,194,56,{fixedScale:true,sub:'Log decay g in [−5, 0]'});
    g.line(557,486,557,523);
    g.path('M 775 303 L 775 506 L 659 506 L 659 523');
    g.node('recurrence','Decay -> correct state -> read',18,523,674,64,{detail:'kda-state',sub:'64 recurrent states · 128 × 128 each · select for the update',changed:true});
    g.line(232,587,232,626);
    g.node('gated','Per-head rmsnorm',18,626,428,65,{normGain:'learned',sub:'128 channels per head'});
    g.path('M 881 66 L 881 608 L 677 608 L 677 626');
    g.node('gate-out','Output gate projections',491,626,374,85,{gate:true,projection:{widths:[4096,128,8192]}});
    g.line(677,711,677,733);
    g.node('gate-sigmoid','Sigmoid',491,733,374,50,{activation:true,sub:'[B, T, 64, 128] · one gate per channel'});
    g.path('M 232 691 L 232 758 L 338 758');g.line(491,758,362,758);g.sum(350,758,'*');
    g.line(350,770,350,803);g.node('merge','Merge 64 heads',128,803,444,54,{sub:'[B, T, 64, 128] -> [B, T, 8,192]'});
    g.line(350,857,350,882);g.node('output-proj','Output projection',128,882,444,50,{projection:{widths:[8192,4096]}});
    g.description='Q, K and V pass through separate causal filters. A scalar per head sets the size of the correction. The decay and output gates use separate low-rank projections and vary by channel.';
    g.note='The released text configuration sets the log-decay lower bound to −5. Both 128-channel bottlenecks are linear pairs. The output gate multiplies the normalized read before the output projection.';
    return g;
  }
  function glmFlashDetail(view,p){
    if(view==='mhc')return glmFlashMHC();
    if(view==='kpool')return glmFlashPool();
    return p.attention==='DSA'?glmFlashSparse():glmFlashKDA();
  }

  // The report first normalizes the full vector (Eq. 5). Eq. 6 masks
  // non-winners in each group without specifying a second normalization.
  function mogeRoute(logits,groups=8,perGroup=1,scales=null){
    if(!logits.length||!logits.every(Number.isFinite)||!Number.isInteger(groups)||
       groups<1||logits.length%groups||!Number.isInteger(perGroup)||perGroup<1||perGroup>logits.length/groups)
      throw new RangeError('Expected finite logits and equal, non-empty expert groups');
    const max=Math.max(...logits),exp=logits.map(x=>Math.exp(x-max)),sum=exp.reduce((a,x)=>a+x,0);
    const scores=exp.map(x=>x/sum),width=scores.length/groups;
    const rank=(a,b)=>logits[b]-logits[a]||a-b;
    const ids=scores.map((_,i)=>i);
    const winners=Array.from({length:groups},(_,i)=>ids.slice(i*width,(i+1)*width).sort(rank).slice(0,perGroup)).flat();
    const global=ids.sort(rank).slice(0,winners.length);
    const weights=scores.map((s,i)=>winners.includes(i)?s:0);
    // The public code mirror also applies an expert-specific output scale.
    // It cannot affect the argmax because it is read after selection.
    if(scales&&(scales.length!==scores.length||!scales.every(Number.isFinite)))
      throw new RangeError('Expected one finite output scale per expert');
    return {scores,winners,global,weights,coefficients:weights.map((x,i)=>x*(scales?.[i]??1))};
  }

  function mogeExample(){
    // Same input for both policies. The leftover probability is spread
    // across the other 49 cells. No checkpoint activations are implied.
    const first=[8,10,12,6,7,9,5,4.5],others=[4,3.6,3.2,3,2.8,2.6,2.4];
    const rest=(100-[...first,...others].reduce((a,b)=>a+b,0))/49;
    const percentages=first.concat(others.flatMap((p,i)=>Array.from({length:8},(_,j)=>j===[5,0,6,3,1,7,4][i]?p:rest)));
    return mogeRoute(percentages.map(Math.log));
  }

  function mogeGrid(n,stretch){
    const {scores,winners,global}=n.mogeGrid,y=n.y*stretch,x=n.x,col=n.w/8,row=n.h*stretch/10;
    const label=(xx,yy,value,style='')=>`<text x="${xx}" y="${yy}" text-anchor="middle" style="font-size:13px;${style}">${value}</text>`;
    let s=`<g class="moge-grid" data-node="${n.id}" role="img" aria-label="One illustrative token. Green cells win in MoGE. The outlined cells win global top eight."><title>Illustrative global probabilities in percent. Read one column per group.</title>`;
    for(let j=0;j<8;j++){
      const cx=x+col*(j+.5);
      s+=label(cx,y+row*.76,'G'+(j+1),'font-weight:700');
      for(let i=0;i<8;i++){
        const k=j*8+i,cy=y+(1.5+i)*row,selected=winners.includes(k),top=global.includes(k);
        const percent=Number((100*scores[k]).toFixed(1));
        s+=`<g><title>G${j+1} · E${k+1} · ${percent}%${selected?' · MoGE':''}${top?' · global top-8':''}</title><rect x="${cx-col/2+3}" y="${cy-row/2+2}" width="${col-6}" height="${row-4}" rx="4" fill="${selected?'#b7e6c9':'#f2f4f6'}" stroke="${top?'#b26229':'#d9e1e3'}" stroke-width="${top?2:1}"/>`;
        s+=label(cx,cy+4,percent,selected?'font-weight:700;fill:#175139':'fill:#52626a')+'</g>';
      }
      s+=label(cx,y+row*9.7,'top-1','font-size:12px');
    }
    return s+'</g>';
  }

  function panguMoGE(){
    const g=graph('Pangu Pro MoE · one token, eight groups',858),ex=mogeExample();
    Object.assign(g,{width:738,compact:true,preserveGeometry:true,playbackScope:'topology',fullModelTopology:true});
    g.node('x','Normalized input x',160,12,410,52,{sub:'5,120 channels · same token for every FFN'});
    g.node('router','One softmax across 64 logits',18,108,552,60,{gate:true,sub:'p = softmax(W x) · compare one token below'});
    g.node('shared','Shared FFN',591,108,132,60,{sub:'4 × 1,344',detail:'shared-expert'});
    g.line(294,64,294,108);
    g.path('M 530 64 L 530 86 L 657 86 L 657 108');
    g.node('grid','Top-1 per group',18,210,552,300,{mogeGrid:ex});
    g.line(294,168,294,210,{dashed:true,routingRole:'selection'});
    for(const [y,text] of [[248,'Scores (%)'],[305,'Green fill'],[327,'MoGE'],[392,'Orange edge'],[414,'Global top-8']]){
      g.text(text,630,y,{size:9,width:119});
    }
    // A separate data bus supplies x to all eight FFNs. The grid only selects weights.
    g.path('M 193 64 L 193 82 L 8 82 L 8 535 L 52.5 535 L 52.5 560',{flow:'read'});
    ex.winners.forEach((e,i)=>{
      const x=52.5+i*69;
      g.node('winner'+i,'E'+(e+1),x-31,560,62,54,{changed:true,sub:Number((100*ex.weights[e]).toFixed(1))+'%',detail:'expert'});
      g.line(x+12,510,x+12,560,{dashed:true,routingRole:'weight'});
      if(i)g.path(`M 52.5 535 L ${x} 535 L ${x} 560`,{flow:'read'});
      g.line(x,614,x,660);
    });
    g.node('weighted','Routed sum · Σ pᵢ × scaleᵢ × Eᵢ(x)',18,660,552,66,{sub:'Before expert scales, selected mass = '+Number((100*ex.weights.reduce((a,x)=>a+x,0)).toFixed(1))+'% of the original softmax'});
    g.node('result','Add the shared output · width 5,376',135,774,460,64,{sub:'Return one update to the FFN residual add'});
    g.line(294,726,294,774);
    g.path('M 696 168 L 696 750 L 510 750 L 510 774');
    g.description='Each column is a group of eight experts. With these example scores, global top-8 spends all eight slots in G1. MoGE keeps E3 at 12% and skips E2 at 10%, so E14 in G2 still runs at 4%.';
    g.note='With DeepSeek-V2’s routing rule on this example, G1–G3 qualify and all six winners come from G1. MoGE gives each group one slot. The mirrored implementation adds router_scale after selection.';
    return g;
  }

  // Use the usual prenorm/sandwichnorm decoder. The two early papers
  // only specify the branch layout, so omit an unverified final norm.
  function panguDecoder(profile,layer,changes){
    const p=resolvedProfile(profile,layer),id=p.focusModule;
    const sigma=id==='pangusigma',pi=id==='pangupi',query=sigma&&layer==='query';
    const g=p.normPlacement==='sandwich'?sandwichOverview(p,profile,layer,changes):overview(profile,layer,changes);
    g.decoderSchedule=true;
    const node=id=>g.nodes.find(n=>n.id===id);
    if(sigma||pi){
      for(const key of ['norm1','norm2']){
        Object.assign(node(key),{detail:null,unknown:false,normalization:true,label:sigma?'Norm · schematic':'Prenorm'});
      }
      // Both diagrams show an output projection. Neither specifies tying.
      g.nodes=g.nodes.filter(n=>n.id!=='finalnorm');
      g.edges=g.edges.filter(e=>!e.d.startsWith('M 118 774 '));
      node('head').y=724;g.height=804;
      g.texts=g.texts.filter(t=>t.text!=='Relative positions in attention');
      Object.assign(node('ffn'),{unknown:false});
    }
    if(sigma){
      Object.assign(node('embedding'),{label:'Domain embedding',changed:true});
      Object.assign(node('attention'),query?
        {label:'Final query layer',sub:'Layer 40 · internal layout undisclosed',detail:null,changed:true}:
        {label:'Self-attention',sub:'Dense attention across all domains'});
      if(p.moe)Object.assign(node('ffn'),{label:'Random Routed Experts',sub:'Fixed lookup · 1 of 640',changed:true});
    }else if(pi){
      Object.assign(node('attention'),{label:'MSA + augmented shortcut',sub:'Parallel token-wise bottleneck',changed:true});
      Object.assign(node('ffn'),{label:'SIAF feed-forward network',sub:'Sum two nonlinear responses',changed:true});
    }else if(id==='pangupro'){
      g.texts=g.texts.filter(t=>t.text!=='RoPE on Q / K');
      node('attention').label='Grouped-query attention';
      Object.assign(node('ffn'),{label:'MoGE',sub:'1 per group of 8 + 4 shared',changed:true});
    }
    if(id==='pangur'){
      node('attention').label='GQA + learned KV sinks';
      if(p.moe)node('ffn').sub='8 of 80 routed + 2 shared';
    }
    g.note=p.scope;
    return g;
  }

  function panguProGQA(p){
    // Q/K/V/O include biases in the mirrored checkpoint. Its SwiGLU linears do not.
    const g=attention({...p,kind:'decoder'});
    g.title='Pangu Pro MoE · grouped queries';
    g.playbackScope='topology';
    for(const n of g.nodes){
      if(['q','k','v'].includes(n.id))n.label=n.id.toUpperCase()+' proj. + bias';
      if(n.id==='out')n.label='Output projection + bias';
    }
    g.description='Each KV head serves five queries. RoPE rotates the query and key channels. The GQA groups here are independent of the eight routing groups in MoGE.';
    g.note='Q, K, V and output biases follow the mirrored forward implementation. Fig. 1 and Table 1 establish the residual layout and head counts.';
    return g;
  }

  // R-72B-2512. The bank axis belongs to KV only. vLLM normalizes
  // the learned keys when loading them and rotates only token Q and K.
  function panguRSinkAttention(){
    const g=graph('openPangu R-72B · token and sink attention',818);
    Object.assign(g,{width:810,compact:true,preserveGeometry:true,explicitHeads:true,
      fullModelTopology:true,playbackScope:'topology'});
    const blue={changed:true},sinkEdge={tone:'blue'};
    g.node('x','Packed QKV projection',12,15,444,60,{sub:'Token input · Q 12,288 + K 768 + V 512'});
    g.node('bank','128 learned KV slots',472,15,326,60,
      {...blue,sub:'Slots · KV heads · channels per head'});
    g.node('v','Token V',12,110,132,58,{sub:'4 heads * 128'});
    g.node('k','Token K',158,110,145,58,{sub:'4 heads * 192'});
    g.node('q','Token Q',317,110,139,58,{sub:'64 heads * 192'});
    g.node('sink-keys','Sink K',472,110,151,58,{...blue,sub:'[128, 4, 192]'});
    g.node('sink-values','Sink V',639,110,159,58,{...blue,sub:'[128, 4, 128]'});
    for(const x of [78,231,386,547,718])g.line(x,75,x,110,x>456?sinkEdge:{});
    g.node('k-norm','K rmsnorm',158,198,145,58);
    g.node('sink-norm','K rmsnorm',472,198,151,58);
    g.line(231,168,231,198);g.line(547,168,547,198,sinkEdge);
    g.node('k-rot','Partial RoPE',158,286,145,58,{sub:'64 of 192'});
    g.node('q-rot','Partial RoPE',317,286,139,58,{sub:'64 of 192'});
    g.line(231,256,231,286);g.line(386,168,386,286);
    g.node('scores','Token QKᵀ / √192',145,389,240,62,{sub:'Causal · visible tokens only'});
    g.node('sink','Sink QKᵀ / √192',425,389,240,62,{...blue,sub:'All 128 slots · no RoPE on K'});
    g.line(231,344,231,389);g.line(354,344,354,389);
    g.path('M 420 344 L 420 367 L 462 367 L 462 389',sinkEdge);
    g.line(547,256,547,389,sinkEdge);
    g.node('prob','One softmax over tokens and sinks',146,485,518,60,
      {activation:true,sub:'[B, 64, T, T + 128] · split probabilities by source'});
    g.line(265,451,265,485);g.line(545,451,545,485,sinkEdge);
    g.node('token-mix','Token probabilities * V',15,585,362,58,{sub:'Weighted sum over visible tokens'});
    g.node('sink-mix','Sink probabilities * sink V',433,585,362,58,{...blue,sub:'Weighted sum over 128 slots'});
    g.node('mask-tokens','Token keys',21,384,116,150,
      {attentionMask:true,maskThumbnail:{size:8,window:null},sub:'Causal'});
    g.node('mask-slots','Sink keys',671,384,116,150,
      {attentionMask:true,maskThumbnail:{size:8,pattern:Array.from({length:8},()=>Array(8).fill(true))},sub:'All 128 visible'});
    g.path('M 78 168 L 78 198 L 17 198 L 17 557 L 78 557 L 78 585');
    g.line(265,545,265,585);
    g.path('M 718 168 L 718 198 L 793 198 L 793 557 L 718 557 L 718 585',sinkEdge);
    g.line(545,545,545,585,sinkEdge);
    g.sum(405,614);
    g.line(377,614,393,614);g.line(433,614,417,614,sinkEdge);
    g.node('result','Merge heads',213,671,384,46,{sub:'[B, 64, T, 128] -> [B, T, 8192]'});
    g.line(405,626,405,671);
    g.node('project','Output projection',213,749,384,53);
    g.line(405,717,405,749);
    g.description='Each KV head serves 16 query heads. A query at position 10 can read 10 tokens and 128 learned slots. The slots supply both attention scores and values, without creating extra queries.';
    g.note='Each layer reuses its own 128 slots across positions. Token K and sink K share the same rmsnorm gain. The token cache grows by 4 * (192 + 128) = 1,280 scalars per position. The arrows follow the vLLM inference path.';
    return g;
  }


  function ultraRoute(logits,normalize){
    if(logits.length!==256||!logits.every(Number.isFinite)||typeof normalize!=='boolean')
      throw new RangeError('Expected 256 routed logits and an explicit normalization flag');
    const scores=logits.map(x=>1/(1+Math.exp(-x)));
    const winners=scores.map((_,i)=>i).sort((i,j)=>scores[j]-scores[i]||i-j).slice(0,8);
    const sum=winners.reduce((acc,i)=>acc+scores[i],0);
    const weights=winners.map(i=>2.5*scores[i]/(normalize?sum+1e-20:1));
    return {winners,scores,sum,weights};
  }

  function panguRoute(p,model){
    const id=p.focusModule,ultra=id==='pangu718',r72=id==='pangur',sigmoid=ultra||r72,v2=id.startsWith('pangu2');
    const {shared,experts:count}=p.moe,width=p.ffnSize;
    const g=graph(model.label+' · expert selection',690);
    Object.assign(g,{width:692,compact:true,preserveGeometry:true,fullModelTopology:true,playbackScope:'topology'});
    g.node('x','Normalized FFN input x',103,14,486,56,{sub:'Each active expert receives the same token'});
    g.node('score',ultra?'Router · FP32 linear':r72?'Router projection':'Router · '+count+' scores',83,120,358,66,
      {gate:true,sub:ultra?'256 independent logits':r72?'4,608 -> 80 logits · vLLM':'Scoring activation undisclosed'});
    g.node('shared',r72?'Shared SwiGLU':shared+' shared '+(shared===1?'FFN':'FFNs'),462,120,213,66,
      {detail:'shared-expert',sub:r72?'2 * 1,280 = 2,560':'Always on · total width '+(width*shared).toLocaleString('en-US')});
    g.line(262,70,262,120);g.line(568,70,568,120);
    g.node('pick','Top-8 of '+count,83,230,358,68,{gate:true,sub:ultra?'No per-group quota':'Select eight routed expert IDs'});
    g.line(262,186,262,230);
    g.node('active','8 routed FFNs',25,370,284,77,{detail:'expert',sub:'SwiGLU · '+width.toLocaleString('en-US')+' channels each',changed:true});
    g.node('weights','Gather eight scores',341,370,280,77,{sub:ultra?'Optional renorm, then * 2.5':'wᵢ = 2.5 * sᵢ / Σ selected s',gate:true});
    g.path('M 125 70 L 125 89 L 39 89 L 39 370',{flow:'read'});
    g.line(183,298,183,370,{dashed:true,routingRole:'selection'});
    g.path('M 387 298 L 387 328 L 481 328 L 481 370',{dashed:true,routingRole:'weight'});
    g.node('routed','Weighted sum · Σ wᵢ * Eᵢ(x)',45,499,554,58,{sub:'Multiply each selected expert output by its own weight'});
    g.line(167,447,167,499);g.line(481,447,481,499,{dashed:true,routingRole:'weight'});
    g.node('out','Add the shared output',113,603,467,64,{sub:'The multiplier applies to the routed sum only'});
    g.line(322,557,322,603);g.path('M 651 186 L 651 580 L 536 580 L 536 603');
    // Original scores bypass selection. The index list only chooses entries.
    if(sigmoid){
      shiftGraphBelow(g,230,80);
      g.edges.find(e=>e.d==='M 262 186 L 262 310').d='M 262 186 L 262 217';
      g.node('sigmoid','Sigmoid',83,217,358,54,{activation:true});
      g.line(262,271,262,310);
    }
    const y=sigmoid?244:153,weights=g.nodes.find(n=>n.id==='weights');
    g.path('M 441 '+y+' L 452 '+y+' L 452 '+(weights.y-61)+' L 559 '+(weights.y-61)+' L 559 '+weights.y,{routingRole:'original-scores'});
    if(ultra){
      // Explicitly synthetic scores, common to both normalization branches.
      const logits=Array.from({length:256},(_,i)=>[.8,.7,.65,.55,.45,.35,.3,.2][i]??.01).map(s=>Math.log(s/(1-s)));
      const on=ultraRoute(logits,true),off=ultraRoute(logits,false);
      const i=on.winners[0];
      g.text('Example · selected scores sum to '+on.sum.toFixed(0),346,790,{size:12,width:615});
      g.text('Score '+on.scores[i].toFixed(1)+' → weight '+on.weights[0].toFixed(1)+' with normalization, '+off.weights[0].toFixed(1)+' without',346,820,{size:11,width:665});
      g.height=847;
    }
    g.description=ultra?'The Ascend implementation sets both group counts to one. All 256 experts compete for eight slots. During training, an auxiliary loss uses the number of tokens assigned to each expert to encourage balanced loads.':
      v2?'The general stage uses an RMS-scaled expert bias update, an auxiliary load-balancing loss and router z-loss. Huawei disables those balancing constraints after that stage.':
      'Bias changes which eight experts run. Their weights use the original sigmoid scores, normalized over the eight winners and multiplied by 2.5. The two shared experts run as a single width-2,560 SwiGLU.';
    g.note=ultra?'With norm_topk_prob, wᵢ = 2.5 sᵢ / (Σ selected s + 10⁻²⁰). Otherwise wᵢ = 2.5 sᵢ. V1.0 defaults to normalization. The V1.1 JSON omits the flag.':
      r72?'Sigmoid follows the vLLM inference implementation. Huawei confirms adaptive expert bias, but does not publish the training update rule.':
      'The checkpoint sets norm_topk_prob and routed_scaling_factor = 2.5. The exact score activation is left open.';
    return g;
  }

  // Detail views illustrate one application of the selected operation.
  function focusDetail(p,model,view){
    const id=p.focusModule;
    const g=graph(model.label,620);
    Object.assign(g,{width:660,compact:true,preserveGeometry:true,playbackScope:'topology',fullModelTopology:true});
    const node=(key,title,x,y,w,sub,opts={})=>g.node(key,title,x,y,w,64,{sub,...opts});
    const center=(key,title,y,sub,opts)=>node(key,title,130,y,400,sub,opts);
    const left=(key,title,y,sub,opts)=>node(key,title,28,y,282,sub,opts);
    const right=(key,title,y,sub,opts)=>node(key,title,350,y,282,sub,opts);
    const pos=key=>g.nodes.find(n=>n.id===key);
    // Terminate each wire on a box, with separate ports for parallel inputs.
    function link(a,b,source=0,target=0,options={}){
      const u=pos(a),v=pos(b),x=u.x+u.w/2+source,z=v.x+v.w/2+target;
      const y=u.y+u.h,t=v.y,mid=(y+t)/2;
      if(x===z)g.line(x,y,z,t,options);
      else g.path(`M ${x} ${y} L ${x} ${mid} L ${z} ${mid} L ${z} ${t}`,options);
    }
    const fork=(from,a,b)=>{link(from,a,-100);link(from,b,100);};
    const join=(a,b,to)=>{link(a,to,0,-100);link(b,to,0,100);};
    const gate={gate:true},accent={changed:true},norm={normalization:true};
    if(id==='pangusigma'&&view==='attention'){
      g.title+=' · ordinary decoder self-attention';
      center('start','Contextual input',16,'Width 5,120 · dense and sparse decoder layers');
      for(const [i,k] of ['Q','K','V'].entries()){
        node('path-'+k,k+' projection',15+i*214,130,202,i===2?'Token values':'Contextual features');
        link('start','path-'+k,(i-1)*146);
      }
      node('score','Query–key scores',15,244,416,'40 heads · attention stays dense');
      g.line(116,194,116,244);g.line(330,194,330,244);
      node('prob','Causal mask and softmax',15,358,416,'Normalize over visible positions',{activation:true});
      g.line(223,308,223,358);
      center('values','Weighted sum of values',466,'Merge head outputs');
      g.line(223,422,223,466);g.path('M 544 194 L 544 445 L 455 445 L 455 466');
      center('out','Output projection',574,'5,120 channels → residual add');
      link('values','out');g.height=664;
      g.description='The domain table chooses FFN parameters after the attention update. A fixed expert ID still receives a different state in each context.';
      g.note='Schematic causal attention for layers 1–39. Figures 1–2 and Table 2 leave the precise Q/K/V layout and positions unspecified. The final query layer is separate.';
      return g;
    }else if(id==='pangusigma'){
      g.title+=' · Random Routed Experts';
      center('domain','Domain embedding',18,'Domain d and vocabulary ID v');
      left('trunk','32 dense decoder layers',134,'Contextual state for this position');
      right('lookup','Fixed table T[d, ℓ, v]',134,'Domain group → one expert ID',gate);
      fork('domain','trunk','lookup');
      left('mixer','Attention in sparse layer ℓ',252,'Same token ID can have different context');
      right('expert-id','Select one FFN',252,'640 experts across 40 domain groups',gate);
      link('trunk','mixer');link('lookup','expert-id');
      center('expert','Run the selected FFN on the hidden state',370,'The table selects weights. It never replaces the state.',{...accent,detail:'expert'});
      join('mixer','expert-id','expert');
      center('next','FFN update',488,'Return through the residual add · repeat with a new table');
      link('expert','next');g.height=575;
      g.description='The token ID selects an expert independently of the state processed by that expert. The same token can use different experts at different depths.';
    }else if(id==='pangupi'){
      if(view==='attention'){
        g.title+=' · augmented attention shortcut';
        center('start','Attention sublayer input',18,'4,096 channels · schematic Eq. 4');
        node('identity','Identity',14,135,132,'Carry x');
        node('mix','Project Q, K, V',166,135,264,'32 heads');
        node('shortcut','Down projection',450,135,196,'Per token',accent);
        link('start','identity',-150);link('start','mix',-32);link('start','shortcut',150);
        node('scores','RoPE on Q and K',166,238,264,'Causal scores → softmax');
        node('value','Weighted sum of V',166,341,264,'Merge the 32 head outputs');
        node('project','Output projection',166,444,264,'Return to width 4,096');
        link('mix','scores');link('scores','value');link('value','project');
        g.path('M 410 199 L 410 218 L 440 218 L 440 320 L 406 320 L 406 341');
        node('expand','Up projection',450,341,196,'Restore token width',accent);
        link('shortcut','expand');
        g.node('sum','Add all three contributions',28,563,604,70,{sub:'Identity + attention + augmented shortcut'});
        g.line(80,199,80,563);g.line(298,508,298,563);g.line(548,405,548,563);
        g.height=654;
        g.description='The identity is the orange path in the overview. The learned shortcut can change a token without reading any neighbors, even when attention rows become similar.';
        g.note='Figure 3 and Eq. 4. One representative bottleneck is expanded. The three arrows include the residual addition once.';
      }else{
        g.title+=' · SIAF feed-forward network';
        center('start','Pre-normalized input',18,'FFN sublayer input · 4,096 channels');
        center('project','Two input projections',126,'Separate weights for each response');
        link('start','project');
        left('term1','Activation response 1',236,'Input 1 · X W₁₁',{activation:true});
        right('term2','Activation response 2',236,'Input 2 · X W₁₂',{activation:true});
        fork('project','term1','term2');
        center('combine','Sum the two responses',351,'No expert selection',accent);
        join('term1','term2','combine');
        center('out','Output projection',467,'Return 4,096 channels to the FFN residual add');
        link('combine','out');
        g.height=552;
        g.description='Both nonlinear responses contribute before the output projection. The identity bypasses this branch in the overview.';
        g.note='Figure 2 and Eq. 9 show the SIAF sum. The model details on p. 8 specify a SwiGLU base but leave the gate wiring unspecified.';
      }
      return g;
    }else throw Error('Unknown focused module '+id);
    g.note=p.scope;
    return g;
  }


  // CLA shares the raw K/V projections. Each layer owns its RoPE and Q/K
  // normalization path. Cache allocation is a separate inference choice.
  // Hunyuan-Large `2.2.2, Table 2 and Brandon et al. Fig. 1. Projection
  // operations live in the attention detail. The overview shows the one
  // extra tensor path across the pair, separate from both residual writes.
  function hunyuanPair(){
    const g=graph('Hunyuan-Large · 32 cross-layer attention pairs',955);
    Object.assign(g,{width:660,compact:true,preserveGeometry:true,claPair:true});
    const rail=72,branch=286,left=146,right=426;
    g.stream(rail,66,873,{label:false,width:32});
    g.node('embedding','Token embedding',8,10,190,56,{sub:'[B, T, 6400]'});
    g.text('64 layers · 32 CLA pairs',422,43,{size:16,width:420});
    for(const l of [1,2]){
      const first=l===1,y=80+(l-1)*396;
      g.frame(6,y,648,382);
      g.text(first?'Odd layer · 1, 3, …, 63':'Even layer · 2, 4, …, 64',branch,y+28,{size:15,width:310});
      g.node('norm'+l,'rmsnorm',left,y+45,280,46,{normalization:true});
      g.line(rail,y+68,left,y+68,{flow:'read'});
      g.line(branch,y+91,branch,y+115);
      g.node('attn'+l,'Attention · GQA',left,y+115,280,106,
        {sub:first?'Q, K, V projections':'Q projection only · reuse K/V',detail:'attention',changed:!first});
      g.line(left,y+168,rail+12,y+168,{flow:'write'});
      g.sum(rail,y+168,'+',true);
      g.node('expert-norm'+l,'rmsnorm',left,y+241,280,46,{normalization:true});
      g.line(rail,y+264,left,y+264,{flow:'read'});
      g.line(branch,y+287,branch,y+311);
      g.node('moe'+l,'MoE',left,y+311,280,55,{sub:'1 shared + 1 of 16 routed experts',detail:'moe'});
      g.line(left,y+338,rail+12,y+338,{flow:'write'});
      g.sum(rail,y+338,'+',true);
    }
    // Return the pair's original K/V directly from attention, never from the MoE.
    g.path(`M ${right} 248 L 490 248 L 490 644 L ${right} 644`,{flow:'read',tone:'blue'});
    g.text('Shared K, V',570,393,{size:15,width:145});
    g.text('Before RoPE',570,420,{size:12,width:145});
    g.node('finalnorm','Final rmsnorm',10,873,207,56,{normalization:true,detail:'norm'});
    g.line(217,901,316,901);
    g.node('head','lmhead',316,873,304,56,{sub:'Tied with token embedding'});
    g.description='Each pair runs attention twice. The first layer makes Q, K and V. The second makes a new Q from the residual stream after both additions and reads the same K and V.';
    g.note='Blue carries the projected K and V before RoPE. Orange carries the residual stream. Open either attention block to see the projections inside both layers.';
    return g;
  }

  function hunyuanReads(){
    const g=graph('Hunyuan-Large · two attention reads, one K/V projection pair',1770);
    Object.assign(g,{width:802,compact:true,preserveGeometry:true,explicitHeads:true,playbackScope:'topology',fullModelTopology:true});
    const rail=44,blue={flow:'read',tone:'blue'},stride=864;
    g.stream(rail,11,1752,{label:false,width:30});
    g.forwardDependencies=[['transition','k2'],['transition','v2']];
    for(const l of [1,2]){
      const y=(l-1)*stride,first=l===1,q=first?'Q₁':'Q₂';
      g.node(first?'input':'transition','Layer '+l+' · input rmsnorm',106,y+12,446,60,
        {sub:first?'6,400 channels · input to Q, K and V':'After both additions · input to Q₂ only',normalization:true});
      g.line(rail,y+42,106,y+42,{flow:'read'});
      g.node('q'+l,q+' projection',96,y+110,184,68,{sub:'80 heads * 80',projection:{widths:[6400,6400]}});
      g.line(188,y+72,188,y+110);
      for(const [id,x] of [['K',390],['V',618]]){
        g.node(id.toLowerCase()+l,first?id+'₁ projection':'Reuse '+id+'₁',x-92,y+110,184,68,
          {sub:first?'8 heads * 80':'From layer 1',changed:!first,...(first?{projection:{widths:[6400,640]}}:{})});
        if(first){
          if(id==='K')g.line(x,72,x,110);
          else g.path('M 552 42 L 618 42 L 618 110');
        }
      }
      for(const [id,x] of [['q',188],['k',390]]){
        g.node(id+'rot'+l,'RoPE · '+(id==='q'?q:'K₁'),x-92,y+244,184,48,{sub:'80 rotary channels'});
        g.line(x,y+178,x,y+244);
        g.line(x,y+292,x,y+318);
      }
      g.node('norm'+l,'Layer '+l+' Q/K rmsnorm',96,y+318,386,64,{sub:'Separate learned Q and K gains',normalization:true});
      g.line(289,y+382,289,y+407);
      g.node('score'+l,'QKᵀ / √80',96,y+407,386,53,{sub:'10 queries per key head · [B, 80, T, S]'});
      g.line(289,y+460,289,y+485);
      g.node('prob'+l,'Causal mask -> FP32 softmax',96,y+485,386,52,{activation:true,sub:'One distribution per query head'});
      g.node('mask-preview-'+l,'GA',490,y+380,110,145,{maskThumbnail:{size:8,window:null},attentionMask:true,sub:'Allowed / masked'});
      g.line(289,y+537,289,y+563);
      g.node('value'+l,'Weighted sum of V₁',96,y+563,614,52,{sub:'10 queries per value head · merge 80 * 80 channels'});
      g.line(618,y+178,618,y+563);
      g.text('V₁',662,y+335,{size:14,width:62});
      g.text('No RoPE',662,y+357,{size:11,width:82});
      g.line(403,y+615,403,y+639);
      g.node('out'+l,'Layer '+l+' output projection',96,y+639,614,54,{projection:{widths:[6400,6400]}});
      g.line(96,y+666,rail+12,y+666,{flow:'write'});
      g.sum(rail,y+666,'+',true);
      // Layer 2's query must wait for the MoE residual write as well.
      g.line(rail,y+743,106,y+743,{flow:'read'});
      g.node('expert-norm'+l,'rmsnorm',106,y+718,376,50,{normalization:true});
      g.line(294,y+768,294,y+792);
      g.node('moe'+l,'Layer '+l+' MoE',106,y+792,376,54,{detail:'moe'});
      g.line(106,y+819,rail+12,y+819,{flow:'write'});
      g.sum(rail,y+819,'+',true);
    }
    // The small hops cross the V rail without connecting to it.
    g.path('M 435 178 L 435 219 L 604 219 Q 618 196 632 219 L 742 219 L 742 954 L 604 954 Q 590 932 576 954 L 390 954 L 390 974',blue);
    g.path('M 663 178 L 663 198 L 778 198 L 778 914 L 590 914 L 590 974',blue);
    g.text('Shared K₁, V₁',609,758,{size:15,width:206});
    g.text('Before RoPE and',609,792,{size:11,width:207});
    g.text('Q/K rmsnorm',609,815,{size:11,width:207});
    g.description='The blue paths carry K₁ and V₁ from the first layer. The orange stream adds the attention output, then the MoE output. Layer 2 reads that stream to form Q₂.';
    g.note='Each layer applies RoPE to Q and K and has its own Q/K rmsnorm gains. Both attention reads contribute gradients to the first layer’s K/V projections. The probability path follows the eager implementation.';
    return g;
  }


  function hunyuanRecycle(){
    const g=graph('Hunyuan-Large · Recycle Routing for token D',640);
    Object.assign(g,{width:660,compact:true,preserveGeometry:true,playbackScope:'topology',fullModelTopology:true});
    // Tencent Fig. 2, p. 6. The first choice is a capacity check, not an FFN call.
    const choice={dashed:true,routingRole:'selection'};
    g.node('x','Token D · normalized input',144,14,372,58,{sub:'x = RMSNorm(r) after attention',normalization:true});
    g.node('router','Router · 6,400 -> 16 logits',34,118,388,64,{gate:true,sub:'Bias-free linear · FP32'});
    g.node('choose','Softmax -> top-1',34,216,388,58,{activation:true,sub:'D prefers expert 1 · keep all 16 probabilities'});
    g.line(228,182,228,216);
    g.path('M 412 274 L 439 274 L 439 542 L 395 542 L 395 558',{dashed:true,routingRole:'weight'});
    g.text('Gather p₄',490,477,{size:11,width:94});
    g.node('shared','Shared expert S',452,118,184,64,{sub:'18,304 · every token',detail:'shared-expert'});
    g.path('M 228 72 L 228 118');
    g.path('M 464 72 L 464 94 L 544 94 L 544 118');
    g.node('full','Expert 1 · full',34,332,158,68,{sub:'A and C fill both slots'});
    g.node('recycle','Expert 4 · spare slot',254,332,168,68,{sub:'D joins B',changed:true});
    g.path('M 113 274 L 113 332',choice);
    g.text('Recycle Routing · random free slot',286,308,{size:12,width:286});
    g.line(192,366,254,366,choice);
    g.node('expert','Run specialist E₄ on D',34,448,388,62,{sub:'SwiGLU · width 18,304 · keep gate p₄',detail:'expert'});
    g.line(338,400,338,448,choice);
    g.path('M 166 72 L 166 94 L 12 94 L 12 479 L 34 479',{flow:'read'});
    g.node('result','S(x) + p₄ E₄(x)',136,558,388,64,{sub:'Add this MoE update to the residual r'});
    g.line(228,510,228,558);
    g.path('M 544 182 L 544 534 L 464 534 L 464 558');
    g.description='The shared expert always runs. Expert 1 is full, so only expert 4 runs on the routed branch. The gate p₄ weights its output. The LR acts later, on the parameter update.';
    g.note='Figure 2 uses capacity two. The released inference config disables recycling.';
    return g;
  }
  // openPangu 2.0, Fig. 1. Attention and FFN each get a fresh mHC map.
  // The occasional post-layer norm applies to the trunk, outside either write.
  function panguV2Streams(p,model,layer){
    const dense=layer.startsWith('dense'),local=layer.endsWith('local');
    const active=p.blockNormActive??(layer==='dense');
    const g=graph(model.label+' · four-stream mHC');
    Object.assign(g,{width:714,compact:true,preserveGeometry:true,decoderSchedule:true,mixerRoutes:['SWA','DSA'],
      mixerContexts:{SWA:'512-token window',DSA:'Top 2,048 positions'},
      mixerDetails:{SWA:'128 learned KV sinks',DSA:'128 learned KV sinks'}});
    const rails=[63,108,153,198];
    g.node('embedding','Token embedding',16,12,229,54,{sub:'[B, T, '+p.hiddenSize+']'});
    g.line(130,66,130,90);
    g.node('streams','Four residual streams',16,90,229,56,{sub:'4 * '+p.hiddenSize.toLocaleString('en-US')+' per token',changed:true});
    g.text('Residual block * '+p.layers,476,49,{size:16,width:406});
    g.text('Layers 1–'+p.densePrefix+' dense · '+(p.densePrefix+1)+'–'+p.layers+' MoE',476,78,{size:12,width:400});
    g.text('Two mHC updates per layer',476,108,{size:12,width:400});
    g.frame(6,161,702,1020);
    for(const i of [0,1]){
      const key=s=>i?'ffn-'+s:s,y=146+460*i;
      streamBundle(g,rails,y,y+156);
      readStreams(g,rails,y+46,'L 278 '+(y+46));
      g.node(key('read'),'Read · sigmoid gates',278,y+21,396,50,{...mhcRead,detail:'mhc',gate:true});
      g.line(476,y+71,476,y+94);
      g.node(key('pre'),'Input rmsnorm',278,y+94,396,46,{normalization:true});
      g.line(476,y+140,476,y+165);
      const title=i?(dense?'Dense SwiGLU':'Mixture of Experts'):(local?'MLA · local window':'MLA · sparse global');
      const sub=i?(dense?'Width '+p.denseFfnSize.toLocaleString('en-US'):'8 of '+p.moe.experts+' + 1 shared'):(local?'512 tokens + 128 learned sinks':'DSA top-2,048 + 128 learned sinks');
      g.node(i?'ffn':'attention',title,278,y+165,396,62,{sub,detail:i?(dense?'mlp':'moe'):'attention',changed:!i});
      g.line(476,y+227,476,y+251);
      g.node(key('post'),'Output rmsnorm',278,y+251,396,46,{normalization:true});
      g.line(476,y+297,476,y+320);
      g.node(key('write'),'Write · 2 * sigmoid gates',278,y+320,396,52,{...mhcWrite,detail:'mhc',gate:true});
      g.node(key('carry'),'Mix four streams',15,y+156,232,62,{...mhcCarry,sub:'4 x 4 Sinkhorn · 20 rounds',detail:'mhc',architecturalRule:true});
      streamBundle(g,rails,y+218,y+393);
      writeStreams(g,rails,y+393,476,y+372);
      rails.forEach(x=>g.line(x,y+393,x,y+414));
      g.node(key('add'),i?'FFN add':'Attention add',12,y+414,237,46,{...mhcAdd,changed:true});
    }
    if(active){
      streamBundle(g,rails,1066,1100);
      g.node('block-norm','Stream rmsnorm',12,1100,237,54,{normalization:true});
      streamBundle(g,rails,1154,1206);
    }else streamBundle(g,rails,1066,1206);
    g.text(active?'Stream norm applied':'Stream norm bypassed',476,1112,{width:390,size:13});
    g.text('After layers '+p.blockNormLayers.join(', '),476,1140,{width:418,size:11});
    g.node('merge','Read four streams',12,1206,237,54,{sub:'After the final layer'});
    g.line(249,1233,278,1233);
    g.node('finalnorm','Final rmsnorm',278,1206,186,54,{normalization:true});
    g.line(464,1233,497,1233);
    g.node('head','LM head',497,1206,202,54,{sub:'Untied'});
    g.height=1280;
    g.note='Released layer order. During pre-training, full MLA occupied the DSA slots until 512K replay. The overview follows the main prediction path and omits the auxiliary MTP heads.';
    return g;
  }
  // Rows are sources and columns are destinations, as in _mhc_post_naive.
  function panguV2Mix(){
    const g=graph('openPangu 2.0 Pro · mHC per token and sublayer',849);
    Object.assign(g,{width:740,compact:true,preserveGeometry:true,playbackScope:'topology',fullModelTopology:true});
    g.node('streams','Four input streams',142,12,456,52,{sub:'x1, x2, x3, x4 · 5,120 channels each'});
    g.line(370,64,370,94);
    g.node('map','rmsnorm + linear projection',142,94,456,58,{sub:'4 read + 16 carry + 4 write scores',normalization:true});
    for(const x of [159,434])g.line(x,152,x,196);
    g.path('M 598 124 L 637 124 L 637 196');
    g.node('logits','Carry · 4 x 4 scores',30,196,258,54,{sub:'Rows send · columns receive',changed:true});
    g.line(159,250,159,282);
    g.node('row','Row softmax',30,282,258,54,{sub:'Each source distributes one unit',activation:true});
    g.line(159,336,159,368);
    g.node('col','Divide by column sums',30,368,258,54,{sub:'Each destination receives one unit',normalization:true});
    g.line(159,422,159,454);
    g.node('repeat','Repeat 19 more times',30,454,258,58,{sub:'Divide by row sums, then column sums',normalization:true});
    g.line(159,512,159,544);
    g.node('balanced','Sinkhorn matrix P',30,544,258,60,{sub:'20 rounds · row and column sums ≈ 1',changed:true});
    g.line(159,604,159,648);
    g.path('M 142 38 L 12 38 L 12 679 L 30 679');
    g.node('mix','Mix the original streams',30,648,258,62,{sub:'Destination j gets Σᵢ Pᵢⱼ * xᵢ',changed:true});
    g.node('read','Read · sigmoid',333,196,202,54,{sub:'4 gates',gate:true});
    g.line(434,250,434,282);
    g.node('reduce','Weighted read',333,282,202,54,{sub:'4 streams -> 1 input'});
    g.path('M 598 38 L 731 38 L 731 266 L 507 266 L 507 282');
    g.line(434,336,434,368);
    g.node('pre','Input rmsnorm',333,368,202,54,{normalization:true});
    g.line(434,422,434,454);
    g.node('branch','Attention or MLP',333,454,202,58);
    g.line(434,512,434,544);
    g.node('post','Output rmsnorm',333,544,202,60,{sub:'Branch output u',normalization:true});
    g.node('write','Write gates',552,196,170,54,{sub:'2 * sigmoid per stream',gate:true});
    g.line(434,604,434,648);g.line(637,250,637,648);
    g.node('gated','Scale u for each destination',333,648,389,62,{sub:'Write j = gate j * u',gate:true});
    g.path('M 159 710 L 159 733 L 245 733 L 245 757');
    g.path('M 527 710 L 527 733 L 495 733 L 495 757');
    g.node('next','Add per stream',127,757,486,64,{sub:'New stream j = mixed stream j + write j',changed:true});
    g.description='Each attention or MLP sublayer gets a new 4 x 4 matrix for every token. Sinkhorn balances only the bypass. The read and write gates have separate parameters.';
    g.note='Omni Infer starts with a row softmax and column division. Rounds 2–20 divide by row and column sums in turn. Tiny epsilons are omitted. Balancing approximately preserves the mean across the four old streams, without fixing individual vector lengths or the size of the new write.';
    return g;
  }
  function panguV2Attention(p,model,layer){
    const local=layer.endsWith('local'),limit=local?512:2048,total=(limit+128).toLocaleString('en-US');
    const g=graph(model.label+' · '+(local?'SWA':'DSA')+' + parametric attention sinks',1158);
    Object.assign(g,{width:790,compact:true,preserveGeometry:true,explicitHeads:true,playbackScope:'topology',fullModelTopology:true});
    g.node('input','Normalized mHC read · x',141,10,508,50,{sub:'5,120 channels · 64 MLA heads'});
    for(const [x,id] of [[161,'q'],[629,'kv']]){
      const q=id==='q';
      g.line(x,60,x,94);
      g.node('latent-'+id,q?'Q down projection':'KV down projection',x-142,94,284,54,{sub:q?'5,120 -> 1,536':'5,120 -> 512 latent + 64 RoPE key'});
      g.line(x,148,x,176);
      g.node('mod-'+id,'ModAttn -> rmsnorm',x-142,176,284,56,{sub:q?'Q latent + causal Conv1D(Q latent)':'Only the 512 latent channels',normalization:true});
    }
    if(!local){
      g.line(395,60,395,267);
      g.path('M 279 232 L 279 248 L 320 248 L 320 267');
      g.node('index','DSA · Lightning Indexer',242,267,306,60,{sub:'Q from Q latent · K and head weights from x',changed:true});
      g.line(395,327,395,353);
      g.node('global','Rank causal token positions',242,353,306,60,{sub:'32 heads * 128 -> one score per position',changed:true});
      g.line(395,413,395,440);
      g.node('pick','Top-2,048 token IDs',242,440,306,55,{sub:'Same indices for all 64 MLA heads',changed:true});
    }else{
      g.node('local','SWA · no indexer',242,440,306,55,{sub:'Last 512 IDs including this token',changed:true});
    }
    g.line(129,232,129,353);
    g.node('expand-q','Q up + RoPE',18,353,206,60,{sub:'64 * (128 content + 64 RoPE)'});
    g.line(663,232,663,353);
    g.path('M 771 121 L 782 121 L 782 383 L 769 383');
    g.node('expand-kv','K/V up + split',568,353,201,60,{sub:'Per head · K = 128 + 64 RoPE · V = 128'});
    g.line(670,413,670,530);
    g.line(511,495,511,530,{dashed:true,routingRole:'selection'});
    g.node('gather','Gather real token K/V',435,530,336,58,{sub:'n ≤ '+limit.toLocaleString('en-US')+' positions per query'});
    g.node('bank','128 learned KV slots',18,530,306,58,{sub:'Per layer · always visible · outside token budget',changed:true});
    g.line(121,413,121,456);
    g.node('query','Same query q',18,456,206,48,{sub:'Per token and head'});
    g.path('M 121 504 L 121 518 L 369 518 L 369 681 L 334 681');
    g.path('M 210 504 L 210 511 L 419 511 L 419 681 L 456 681');
    g.line(208,588,208,652);g.line(574,588,574,652);
    g.node('sink','q · sink keys',88,652,246,58,{sub:'128 logits · one per learned slot',changed:true});
    g.node('scores','q · token keys',456,652,246,58,{sub:'n logits · one per selected token'});
    g.line(211,710,211,751);g.line(579,710,579,751);
    g.node('prob','Softmax over all 128 + n logits',124,751,542,66,{sub:'Up to '+total+' weights per query and head · total probability = 1',activation:true});
    g.line(50,588,50,858);g.line(740,588,740,858);
    g.node('sink-values','128 sink V',8,858,119,58,{sub:'Learned slots',changed:true});
    g.node('value','n token V',663,858,119,58,{sub:'Selected IDs'});
    g.line(257,817,257,858);g.line(533,817,533,858);
    g.node('sink-mix','Weight sink values',153,858,212,58,{sub:'Σ p(sink) * V(sink)'});
    g.node('token-mix','Weight token values',425,858,212,58,{sub:'Σ p(token) * V(token)'});
    g.line(127,887,153,887);g.line(663,887,637,887);
    g.line(259,916,259,951);g.line(531,916,531,951);
    g.node('mix','Add the two weighted sums',174,951,442,50,{sub:'One 128-channel context vector per head'});
    g.line(395,1001,395,1030);
    g.node('mod-out','Merge heads + ModAttn',174,1030,442,50,{sub:'64 * 128 -> 8,192 · z + causal Conv1D(z)',changed:true});
    g.line(395,1080,395,1106);
    g.node('projection','Output projection',174,1106,442,46,{sub:'8,192 -> 5,120 · return to mHC write via rmsnorm'});
    g.description=(local?'SWA takes a contiguous window.':'The indexer chooses real token IDs. MLA recomputes attention logits for those tokens.')+' Every query also sees 128 learned KV slots. The slots contribute values as well as competing for probability.';
    g.note='Expanded MLA view. Each slot stores a 512-channel KV latent and a 64-channel positional key. The implementation can absorb the up projections and rescale two partial attention outputs to reproduce the joint softmax (report, Eqs. 7–8).';
    return g;
  }


  // Hy4 and Hy4 Flash. Tencent's card gives the layer order. The internal
  // operations follow the VL and Flash decoders in Transformers PR #50903.
  function hyGraph(p,title,width,height){
    return Object.assign(graph((p.decoderVariant==='hy4'?'Hy4':'Hy4 Flash')+' · '+title,height),
      {width,preserveGeometry:true,compact:true,explicitHeads:true,playbackScope:'topology'});
  }
  function hyOverview(p){
    const flash=p.decoderVariant==='hy4flash',local=p.attention==='SWA',d=p.hiddenSize,rails=[510,553,596,639];
    const g=hyGraph(p,'four residual streams',760,flash?1300:1180);
    const offset=flash?90:0,step=flash?378:328;
    g.node('embedding','Text / projected image tokens',410,15,330,51,{sub:'[B, T, '+d+']'});
    g.line(575,66,575,90);
    g.node('expand','Start four copies',410,90,330,54,{sub:'[B, T, 4, '+d+']'});
    g.frame(13,168,734,step*2+offset+36);
    g.text(p.layers+' layers · identity skips',215,194,{size:15});
    if(flash){
      streamBundle(g,rails,144,215);
      g.node('ngram','Bigram + trigram lookups',34,215,362,58,{detail:'hy-engram',inactive:!p.useEngram,sub:'Token IDs · layers 2, 12, 22 and 32',playbackExcluded:!p.useEngram});
      g.path('M 410 40 L 44 40 L 44 215',{dashed:true,playbackExcluded:!p.useEngram});
      g.line(396,244,432,244,{dashed:!p.useEngram,playbackExcluded:!p.useEngram});
      g.node('ngram-add',p.useEngram?'Add Engram to X':'Pass X through',432,215,286,58,{detail:'hy-engram',changed:p.useEngram,sub:p.useEngram?'One gate per stream':'Engram off in this layer'});
    }
    const route=local?'Sliding window':flash?'IndexPool':p.reuseIndices?'IndexCache · IDs from L'+(p.indexSource||2):'DSA · select IDs';
    if(flash){
      g.mixerRoutes=['SWA','DSA'];
      g.mixerContexts={SWA:'512-token window',DSA:'IndexPool · ≤ 2,048 tokens'};
      g.mixerDetails={SWA:'30 layers',DSA:'12 layers'};
    }
    for(let i=0;i<2;i++){
      const y=238+offset+i*step,end=y+step-124;
      streamBundle(g,rails,i?y-66:flash?273:144,end);
      readStreams(g,[...rails].reverse(),y-22,'L 215 '+(y-22)+' L 215 '+y);
      g.node('read-'+i,'iHC read · 4 -> 1',34,y,362,48,{detail:'ihc',gate:true,sub:'Weighted sum of four streams'});
      g.line(215,y+48,215,y+68);
      g.node('norm'+(i+1),'rmsnorm',34,y+68,362,40,{detail:'norm'});
      g.line(215,y+108,215,y+128);
      g.node(i?'ffn':'attention',i?(p.moe?(flash?'LatentMoE':'SwiGLU MoE'):'Dense SwiGLU'):'Gated MLA',34,y+128,362,56,
        {detail:i?(p.moe?'moe':'mlp'):'attention',sub:i?(p.moe?p.moe.active+' of '+p.moe.experts+' + 1 shared':'Layer 1'):route,changed:!i||flash&&!!p.moe});
      if(flash){
        g.line(215,y+184,215,y+200);
        g.node('post-'+i,'Output rmsnorm',34,y+200,362,38,{detail:'norm'});
      }
      g.line(215,y+(flash?238:184),215,end);
      g.node('write-'+i,'iHC write · 1 -> 4',34,end,362,58,{gate:true,detail:'ihc',sub:'Scale h separately for each stream'});
      g.line(396,end+29,432,end+29,{flow:'write'});
      g.node('merge-'+i,'Add to each stream',432,end,286,58,{detail:'ihc',sub:'Xᵢ + cᵢ * h'});
    }
    const head=238+offset+step*2-10;
    streamBundle(g,rails,head-56,head);
    g.node('head-read','Gated stream read · 4 -> 1',410,head,330,58,{detail:'ihc',gate:true,sub:'Independent final read gates'});
    g.line(575,head+58,575,83+head);
    g.node('finalnorm','Final rmsnorm',410,head+83,330,46,{detail:'norm'});
    g.line(575,head+129,575,head+153);
    g.node('head','Untied lmhead',410,head+153,330,58,{projection:{widths:[d,p.vocabSize]}});
    g.height=head+232;
    g.description='Each branch reads all four streams, then writes back to the same four identity paths. The FFN reads the updated streams.';
    g.note=flash?'L1–2 are sparse. Ten repeats of SWA, SWA, SWA and sparse MLA follow. Engram runs before the attention read at four layers.':'The indexer runs at L1, L2, L6, …, L78. Reuse layers fetch the same positions in their own KV cache.';
    return g;
  }
  function hyIdentity(p){
    const g=hyGraph(p,'identity Hyper-Connections',740,836),d=p.hiddenSize,post=p.normPlacement==='sandwich';
    g.node('x','Four streams for one token',30,14,680,56,{sub:'X = [x1, x2, x3, x4] · each vector has '+d+' channels'});
    g.line(365,70,365,100);
    g.node('flat','Flatten + gain-free rmsnorm',158,100,414,62,{normGain:'none',sub:'4 × '+d+' -> '+4*d+' channels per token'});
    g.line(365,162,365,186);
    g.node('logits','Gate projection',158,186,414,60,{projection:{widths:[4*d,8]},gate:true});
    g.line(365,246,365,270);
    g.node('split','4 read + 4 write logits',158,270,414,61,{sub:'One learned scale per group + one bias per logit',gate:true});
    for(const [x,id,label,sub] of [[198,'read','Read gates','a = sigmoid(r) + ε'],[510,'write','Write gates','c = 2 * sigmoid(w) + ε']]){
      g.line(x,331,x,361);g.node(id,label,x-132,361,264,55,{sub,activation:true});
    }
    g.path('M 34 70 L 34 477 L 66 477',{flow:'read'});
    g.line(198,416,198,447);g.node('read-sum','Read all four',66,447,264,60,{sub:'z = Σᵢ aᵢ * xᵢ'});
    g.line(198,507,198,535);
    g.node('branch','Attention or FFN',66,535,264,86,{sub:post?'h = rmsnorm(F(rmsnorm(z)))':'h = F(rmsnorm(z))'});
    g.line(510,416,510,654);g.path('M 198 621 L 198 682 L 378 682');
    g.node('scale','Write one vector per stream',378,654,264,56,{sub:'Δᵢ = cᵢ * h',gate:true});
    g.path('M 706 70 L 706 774 L 642 774',{flow:'residual'});
    g.text('X',685,487,{size:15});g.line(510,710,510,743);
    g.node('sum','Identity skip + update',378,743,264,62,{sub:'X′ᵢ = xᵢ + Δᵢ',changed:true});
    g.description='The identity skip keeps stream i on path i. The read and write gates let the branch exchange information across streams. Each sublayer computes its own gates.';
    g.note='The gate path produces eight numbers per token. There is no Sinkhorn matrix. ε = 1e-6 on each gate. The final read uses a separate four-logit projection.';
    return g;
  }
  function hyEngram(p){
    const g=hyGraph(p,'Engram before the iHC read',730,738);
    g.node('ids','Bigram and trigram IDs',18,15,435,52,{sub:'8 hash heads per order'});
    g.line(235,67,235,95);
    g.node('embed','Look up 16 vectors',18,95,435,56,{sub:'96 channels each · rmsnorm per head'});
    g.line(235,151,235,178);
    g.node('concat','Concatenate hash heads',18,178,435,52,{sub:'2 * 8 * 96 = 1,536'});
    g.node('stream','Incoming Xᵢ',492,15,222,52,{sub:'One of four streams'});
    g.line(126,230,126,258);g.line(365,230,365,258);
    g.node('v','Value projection',18,258,216,64,{projection:{widths:[1536,3072]}});
    g.node('k-i','Key projection i',257,258,216,64,{projection:{widths:[1536,3072]}});
    g.line(126,322,126,350);g.line(365,322,365,350);g.line(603,67,603,350);
    g.node('main','Shared value v',18,350,216,58,{sub:'γ * rms(value)'});
    g.node('key','rmsnorm(kᵢ)',257,350,216,58);
    g.node('query','rmsnorm(xᵢ)',492,350,222,58);
    g.line(365,408,365,438);g.line(603,408,603,438);
    g.node('score','Scaled dot product sᵢ',257,438,457,58,{sub:'Normalized key · query / sqrt(3,072)'});
    g.line(485,496,485,523);
    g.node('sigmoid','Stream gate gᵢ',257,523,457,58,{activation:true,sub:'sigmoid(sign(sᵢ) * sqrt(max(|sᵢ|, 1e-6)))'});
    g.line(126,408,126,611);g.line(485,581,485,611);
    g.path('M 693 67 L 723 67 L 723 647 L 662 647',{flow:'residual'});
    g.node('addition','Add to stream i before attention',61,611,601,72,{sub:'xᵢ + (gᵢ + bᵢ) * v · bᵢ is a learned channel vector',changed:true});
    g.description='At layers 2, 12, 22 and 32 the same n-gram features reach all four streams. Each stream uses its own key, query and gate.';
    g.note='The model card lists indices 1, 11, 21 and 31. The config and the diagram count the first layer as L1. The reference code masks out ineligible positions.';
    return g;
  }
  function hyAttention(p){
    const flash=p.decoderVariant==='hy4flash',local=p.attention==='SWA',h=p.heads,d=p.hiddenSize;
    const g=hyGraph(p,local?'local MLA':'sparse MLA',830,1080);
    const detail=local?null:'dsa-indexer';
    g.node('input','Normalized iHC read',18,14,794,56,{sub:'[B, T, '+d+'] · interleaved MRoPE · θ = '+(local?'10,000':'10,000,000')});
    for(const x of [135,390,660])g.line(x,70,x,96);
    g.node('gate-proj','Gate projection',16,96,238,55,{projection:{widths:[d,h*256]},gate:true});
    g.node('q-down','Q down projection',272,96,236,55,{projection:{widths:[d,p.qRank]}});
    g.node('kv-down','KV down projection',529,96,262,55,{projection:{widths:[d,576]}});
    for(const x of [135,390,660])g.line(x,151,x,178);
    g.node('sigmoid','Sigmoid',16,178,238,62,{sub:'[B, T, '+h+', 256]',activation:true});
    g.node('qnorm','Q latent rmsnorm',272,178,236,62,{sub:'[B, T, '+p.qRank+']'});
    g.node('kvnorm','Split 512 + 64',529,178,262,62,{sub:'rmsnorm(latent) + MRoPE key'});
    g.line(390,240,390,267);g.line(660,240,660,267);
    g.node('q-up','Q up projection',272,267,236,58,{projection:{widths:[p.qRank,h*256]}});
    g.node('cache','Per-token KV cache',529,267,262,58,{sub:'512 latent and 64 positional'});
    g.line(390,325,390,352);g.line(660,325,660,352);
    g.node('heads','Split Q heads',272,352,236,63,{sub:h+' × (192 + 64 MRoPE)'});
    g.node('kv-up','KV up projection',529,352,262,63,{projection:{widths:[512,h*448]}});
    g.line(660,415,660,443);
    g.node('split-kv','Split by head',529,443,262,66,{sub:'K = 192 + 64 MRoPE · V = 256'});
    if(!local&&!p.reuseIndices){
      g.path('M 272 209 L 262 209 L 262 279 L 172 279 L 172 329');
      g.path('M 26 70 L 6 70 L 6 378 L 73 378');
    }
    g.node('selector',local?'Sliding window':p.reuseIndices?'Reuse L'+(p.indexSource||2)+' IDs':flash?'IndexPool':'DSA indexer',73,329,178,97,
      {detail,changed:!local,sub:local?'511 previous tokens + self':p.reuseIndices?'Read own KV at these positions':flash?'4 keys per group':'Rank tokens'});
    g.line(162,426,162,536,{dashed:true,routingRole:'selection'});
    g.line(390,415,390,536);g.line(581,509,581,536);
    g.node('read','QK^T / 16',73,536,573,62,{sub:'Causal positions only · at most '+(local?'512':'2,048')+' per query'});
    g.line(360,598,360,628);
    g.node('sink','Sink per head',662,628,132,64,{sub:'Logit only'});
    g.line(663,660,646,660);
    g.node('probs','Softmax over tokens and sink',73,628,573,64,{activation:true,sub:'Discard the sink probability before multiplying by V'});
    g.line(360,692,360,721);g.path('M 736 509 L 736 572 L 810 572 L 810 751 L 646 751');
    g.node('context','Weighted sum of token values',73,721,573,60,{sub:'[B, T, '+h+', 256]'});
    g.line(360,781,360,809);g.path('M 44 240 L 44 839 L 73 839',{gate:true});
    g.node('gate','Context * sigmoid gate',73,809,573,60,{gate:true,sub:'One gate per head channel'});
    g.line(360,869,360,897);
    g.node('merge-heads','Merge heads',73,897,573,54,{sub:'[B, T, '+h*256+']'});
    g.line(360,951,360,980);
    g.node('out','Output projection',73,980,573,58,{projection:{widths:[h*256,d]}});
    g.description=local?'SWA uses the same latent projections with a larger head count. Each query sees up to 511 earlier tokens and itself.':'The indexer supplies positions. Attention scores those tokens again with its own Q and K. The gate acts on individual context channels.';
    g.note=(flash?'Apply output rmsnorm before the iHC write. ':'')+'The 64 positional channels of the key are shared across heads. The cache path shows the reference implementation before KV expansion.';
    return g;
  }
  function hyIndexer(p){
    const flash=p.decoderVariant==='hy4flash',n=p.indexHeads,d=p.hiddenSize;
    const g=hyGraph(p,flash?'IndexPool · from groups to tokens':'IndexCache · share positions',824,948);
    if(p.reuseIndices){
      const src=p.indexSource||2,layer=p.currentLayer||3;
      g.height=530;
      g.node('source','L'+src+' · DSA indexer',24,26,360,60,{sub:'Score token keys once'});
      g.node('cache','L'+layer+' · own KV cache',440,26,360,60,{sub:'512 latent + 64 positional channels'});
      g.line(204,86,204,126);
      g.node('ids','Up to 2,048 token IDs',24,126,360,65,{changed:true,sub:'Shared by L'+(src+1)+'–'+(src+3)});
      g.line(620,86,620,240);g.path('M 204 191 L 204 273 L 440 273',{dashed:true,routingRole:'selection'});
      g.node('gather','Use those positions at L'+layer,440,240,360,66,{sub:'Read layer-specific K and V'});
      g.node('query','L'+layer+' · own query',24,350,360,68,{sub:'64 heads × 256 channels'});
      g.line(384,384,440,384);g.line(620,306,620,350);
      g.node('sparse','Sparse attention',440,350,360,68,{sub:'Recompute all selected attention weights'});
      g.note='L1 and L2 each compute their own indices. Starting with L2, three layers reuse each selection until the last indexer at L78.';
      g.description='IndexCache shares only the list of positions. Each layer still computes its own latent KV, query and attention scores.';
      return g;
    }
    const cols=[112,322,532,722];
    g.node('past','Context hidden states',10,14,407,54,{sub:'Token-level KV and index keys'});
    g.node('current','Query hidden state',430,14,384,54,{sub:'Q latent and head weights'});
    for(const x of cols)g.line(x,68,x,96);
    g.node('kv','Main KV cache',14,96,196,70,{sub:'512 + 64 per token'});
    g.node('idx-k','Index K',225,96,194,70,{projection:{widths:[d,128]}});
    g.node('idx-q','Q latent',435,96,194,70,{sub:'After rmsnorm · '+p.qRank});
    g.node('idx-w','Head weights',640,96,164,70,{projection:{widths:[d,n]},gate:true});
    g.line(322,166,322,195);g.line(532,166,532,195);
    g.node('k-norm',flash?'rmsnorm':'LayerNorm',225,195,194,56,{sub:'128 channels'});
    g.node('q-exp','Index Q up',435,195,194,56,{projection:{widths:[p.qRank,n*128]}});
    g.line(322,251,322,279);g.line(532,251,532,279);
    g.node('key',flash?'4× gated pooling':'Token keys',219,279,206,88,{changed:flash,sub:flash?'Softmax over 4 positions per channel, then rmsnorm':'One key per token'});
    g.node('queries','Split heads',435,279,194,88,{sub:n+' × 128 · MRoPE on 64'});
    g.line(322,367,322,394);g.line(532,367,532,394);g.line(722,166,722,394);
    g.node('rank','ReLU(QK^T)',224,394,580,64,{activation:true,sub:flash?'Weighted head sum · MRoPE at group start':'Weighted head sum · one score per causal token'});
    g.line(514,458,514,486);
    g.node('topk',flash?'Top 511 earlier groups + current group':'Top 2,048 causal positions',224,486,580,60,{changed:true,sub:flash?'Reserve 4 slots for the current group':'L1, L2, L6, …, L78'});
    g.path('M 224 516 L 169 516 L 169 746 L 305 746 L 305 777',{dashed:true,routingRole:'selection'});
    // The little example deliberately uses a smaller budget so skipped IDs are visible.
    const colors=['#3883bd','#b8c5d1','#278b76','#b8c5d1','#af701d'];
    const ids=flash?[1,2,3,4,9,10,11,12,17,18]:[1,4,6,11,14,18];
    const tone=i=>flash?colors[Math.floor((i-1)/4)]:ids.includes(i)?'#3883bd':'#b8c5d1';
    g.frame(222,575,584,171);
    g.text(flash?'Example · keep two earlier groups and the visible tail':'Example · keep six individual tokens',514,598,{size:14});
    for(const [row,seq] of [Array.from({length:18},(_,i)=>i+1),ids].entries()){
      const y=613+row*72;
      seq.forEach((i,j)=>{
        const x=514-seq.length*15+j*30;
        g.shapes.push('<rect x="'+x+'" y="'+y+'" width="27" height="29" rx="3" style="fill:'+tone(i)+'"/>');
        g.shapes.push('<text x="'+(x+13.5)+'" y="'+(y+20)+'" text-anchor="middle" style="fill:'+(ids.includes(i)?'#fff':'#344559')+';font-size:13px">'+i+'</text>');
      });
    }
    g.text(flash?'Expand group IDs · keep 17 and 18, mask 19 and 20':'Gather by selected position',514,668,{size:13});
    
    g.path('M 112 166 L 112 810 L 224 810');
    g.node('selected','Selected token-level KV',224,777,580,66,{sub:'Up to 2,048 positions per query · original values'});
    g.line(514,843,514,870);
    g.node('sparse','Main sparse MLA',224,870,580,56,{sub:'Score each selected token independently'});
    g.description=flash?'Only the index keys are pooled. A group ID expands to four token positions. The current group is always included up to the query.':'The search heads rank individual tokens. A reuse layer keeps the positions and reads its own KV.';
    g.note=(flash?'For a group, pool projected values using a separate four-way softmax for each channel, with a learned offset per position. ':'')+'The colored example has a smaller budget for clarity. Index scores use the projected head weights divided by sqrt('+n+' * 128).';
    return g;
  }
  function hyMoE(p){
    const flash=!!p.latentMoe,d=p.hiddenSize,k=p.moe.active,width=p.latentMoe?.width||d;
    const g=hyGraph(p,flash?'LatentMoE':'MoE',749,flash?879:784);
    g.node('input','FFN read · rmsnorm',18,14,712,58,{sub:'[B, T, '+d+']'});
    g.line(140,72,140,100);
    g.node('router','Router projection',20,100,240,58);
    g.line(140,158,140,182);
    g.node('score','Sigmoid',20,182,240,52,{activation:true,sub:'Original scores s'});
    g.line(140,234,140,264);
    g.node('bias-add','Scores + expert bias',20,264,240,62,{gate:true});
    g.line(140,326,140,354);
    g.node('select','Top-'+k+' of '+p.moe.experts,20,354,240,56,{sub:'Choose expert IDs'});
    g.line(140,410,140,440);
    g.node('weights','Gather original scores',20,440,240,76,{sub:'Normalize to sum 1, then × '+p.routedScale,gate:true});
    // Original scores bypass the selection bias.
    g.path('M 260 208 L 279 208 L 279 478 L 260 478',{routingRole:'original-scores'});
    if(flash){
      g.line(403,72,403,173);
      g.node('latent-down','Latent down',299,173,208,64);
    }
    g.line(403,flash?237:72,403,350);
    g.path('M 260 382 L 299 382',{dashed:true,routingRole:'selection'});
    g.node('routed','Routed SwiGLU',299,350,208,82,{sub:k+' expert outputs, '+width+' channels each',detail:'expert'});
    g.line(403,432,403,540);
    g.path('M 140 516 L 140 575 L 299 575',{dashed:true,routingRole:'weights'});
    g.node('combine','Weighted sum',299,540,208,70,{sub:'Σᵢ wᵢ Eᵢ · '+width+' channels'});
    if(flash){
      g.line(403,610,403,639);
      g.node('latent-up','Latent up',299,639,208,62);
    }
    g.line(629,72,629,350);
    g.node('shared','Shared SwiGLU',527,350,204,82,{sub:d+' -> '+p.sharedFfnSize+' -> '+d,detail:'shared-expert'});
    const y=flash?734:655;
    g.line(403,flash?701:610,403,y);g.line(629,432,629,y);
    g.node('sum','Add shared and routed outputs',299,y,432,56,{sub:'[B, T, '+d+']'});
    if(flash){
      g.line(515,y+56,515,y+84);
      g.node('postnorm','Output rmsnorm',299,y+84,432,46,{detail:'norm'});
    }
    g.description=flash?'Only the routed experts operate at half width. Expand their combined output once and add the full-width shared path.':'The full-width input goes to the router, the selected experts and one always-on expert.';
    g.note='The selected sigmoid scores supply the weights. The expert bias changes selection only.';
    return g;
  }
  function hyFeedForward(p,view){
    const routed=view==='expert',dense=view==='mlp',width=routed&&p.latentMoe?p.latentMoe.width:p.hiddenSize;
    const ff=dense?p.denseFfnSize:p.sharedFfnSize;
    const g=hyGraph(p,dense?'dense FFN':routed?'routed expert':'shared expert',588,605);
    g.node('input',routed?'Assigned tokens':'All tokens',95,15,398,55,{sub:width+' channels'});
    for(const [x,id] of [[146,'up'],[442,'gate']]){
      g.line(x,70,x,106);
      g.node(id,id==='up'?'Up projection':'Gate projection',x-127,106,254,64,{projection:{widths:[width,ff]}});
      if(routed){
        g.line(x,170,x,201);
        g.node('clamp-'+id,id==='up'?'Clamp to [−10, 10]':'Clamp above at 10',x-127,201,254,55,{activation:true});
      }
    }
    g.line(442,routed?256:170,442,290);
    g.node('activation','SiLU',315,290,254,46,{activation:true});
    g.path('M 146 '+(routed?256:170)+' L 146 377 L 282 377');g.path('M 442 336 L 442 377 L 306 377');
    g.sum(294,377,'*');g.line(294,389,294,419);
    g.node('down','Down projection',122,419,344,60,{projection:{widths:[ff,width]}});
    g.line(294,479,294,514);
    g.node('output',dense?'FFN output':routed?'Multiply by router weight':'Add to routed output',95,514,398,55,{sub:width+' channels'});
    g.description=routed?'Routed SwiGLU clips both paths before the product. The gate has only an upper limit.':'The dense and shared modules use ordinary SwiGLU.';
    g.note=routed?'The model stores the up and gate matrices together. Each branch is shown separately.':'Each token traverses this module.';
    return g;
  }

  // Cohere's parallel layer has one normalized read and one residual write.
  // The two branches stay independently selectable even in a hybrid layer.
  function commandOverview(p,model){
    const g=graph(model.label+' · parallel layer',888);
    const hybrid=!!p.layerVariants,local=!!p.window,d=p.hiddenSize.toLocaleString('en-US');
    g.width=720;g.compact=true;g.blockLabel='Parallel layer';
    g.node('embedding','Token embedding',12,22,228,62,{sub:'[B, T, '+d+']'});
    if(p.vision){
      g.node('vision','SigLIP + SwiGLU adapter',320,22,365,62,{detail:'vision',changed:true,sub:'Image features fill the image token slots'});
      g.path('M 502.5 84 L 502.5 127 L 240 127',{flow:'input'});
      g.line(126,84,126,106,{flow:'input'});
      g.node('slots','Fill image slots',12,106,228,42);
      g.line(126,148,126,174,{flow:'input'});
    }else g.line(126,84,126,174,{flow:'input'});
    g.stream(126,174,646);
    g.frame(66,190,642,430);
    g.text('Parallel layer × '+p.layers,412,213,{size:14,width:500});
    g.path('M 126 229 L 126 258 L 280 258',{flow:'read'});
    g.node('norm1','Shared LayerNorm',280,230,264,56,{detail:'norm',sub:'z = LayerNorm(x) · no bias'});
    g.path('M 412 286 L 412 310 L 344 310 L 344 338',{flow:'read'});
    g.path('M 412 310 L 609 310 L 609 338',{flow:'read'});
    g.node('attention',p.attention+(local?' · SWA':' · GA'),166,338,356,116,{
      detail:'attention',changed:p.qkLayerNorm||model.id==='commandr7b',
      sub:p.qkLayerNorm?'Per-head Q/K LayerNorm before RoPE':local?'4,096-token window':'Full causal prefix'});
    if(hybrid)g.mixerContexts={SWA:'Window 4,096',GA:'Full causal prefix'};
    g.node('ffn',p.moe?'MoE':'MLP',536,338,146,116,{detail:p.moe?'moe':'mlp',changed:!!p.moe,
      sub:p.moe?'Top 8 / 128 + 4 shared':'Dense SwiGLU'});
    g.path('M 344 454 L 344 510 L 400 510',{flow:'write'});
    g.path('M 609 454 L 609 510 L 424 510',{flow:'write'});
    g.sum(412,510);
    g.path('M 412 522 L 412 567 L 138 567',{flow:'write'});
    g.sum(126,567,'+',true);
    g.text('x + attention(z) + '+(p.moe?'MoE':'MLP')+'(z)',412,598,{size:14,width:430});
    g.line(126,646,126,676,{flow:'output'});
    g.node('finalnorm','Final LayerNorm',16,676,220,58,{detail:'norm',sub:'Learned gain · no bias'});
    g.line(236,705,270,705,{flow:'output'});
    const head=g.node('head','Tied lmhead',270,676,205,58,{sub:'Embedding weights'});
    setProjection(head,[p.hiddenSize,p.vocabSize]);
    g.line(475,705,510,705,{flow:'output'});
    g.node('logit-scale','Logits * '+p.readoutFactor,510,676,188,58,{fixedScale:true,sub:p.logitMultiplier===1?'Identity':'Fixed multiplier'});
    g.height=761;
    g.description='Attention and '+(p.moe?'MoE':'MLP')+' read the same normalized state and write their sum once.';
    g.note=hybrid?'Three SWA layers with RoPE, then one global NoPE layer. The FFN runs alongside the active attention path.':p.scope;
    return g;
  }
  function commandAttention(p,changes){
    const g=attention(p,changes);
    g.nodes.find(n=>n.id==='input').label='Shared prenorm output z';
    g.title=(p.window?'SWA · RoPE':p.position==='none'?'Global · NoPE':'Global · RoPE')+' · '+p.attention;
    if(p.qkLayerNorm){
      g.note='LayerNorm uses the 128 channels of one head. Each head learns a different gain vector, applied before RoPE. V bypasses both operations.';
    }else if(p.layerVariants){
      g.note=p.window?'RoPE rotates Q and K. The causal window keeps up to 4,096 tokens.':'NoPE skips the Q/K rotation. Every earlier key and the current key are visible.';
      g.playbackScope='layer-module';
      g.blockLabel='Attention layer';
    }
    return g;
  }
  function commandMoE(p){
    const g=graph('Command A+ · parallel MoE branch',792);
    g.width=714;g.compact=true;
    g.node('input','Shared prenorm output z',215,18,284,54,{sub:'[B, T, 4096]'});
    g.path('M 357 72 L 357 96 L 160 96 L 160 122');
    g.node('router','Router projection',38,122,244,58,{gate:true});
    g.line(160,180,160,210);
    g.node('select','Top 8 logits',38,210,244,62,{sub:'Keep expert IDs and logits'});
    g.line(160,272,160,302);
    g.node('sigmoid','Sigmoid',38,302,244,50,{activation:true,sub:'sᵢ = σ(logitᵢ)'});
    g.line(160,352,160,382);
    g.node('weights','Normalize selected scores',38,382,244,68,{gate:true,sub:'pᵢ = sᵢ / Σⱼ sⱼ'});
    g.line(357,72,357,294);
    g.path('M 282 241 L 310 241 L 310 294',{dashed:true});
    g.node('routed','8 routed SwiGLUs',296,294,190,92,{sub:'Eᵢ(z) · one per ID',detail:'expert'});
    g.path('M 357 72 L 357 96 L 598 96 L 598 294');
    g.node('shared','Shared SwiGLU',504,294,188,92,{detail:'shared-expert',sub:'4 × 4,096 = 16,384 channels · all tokens'});
    g.line(391,386,391,470);
    g.path('M 160 450 L 160 506 L 270 506',{dashed:true});
    g.node('weighted','Weight each output',270,470,242,72,{sub:'pᵢ * Eᵢ(z)'});
    g.line(391,542,391,574);
    g.node('combine','Sum over 8 experts',270,574,242,56,{sub:'R = Σᵢ pᵢ Eᵢ(z)'});
    g.path('M 391 630 L 391 670 L 483 670');
    g.path('M 598 386 L 598 670 L 507 670');
    g.sum(495,670);
    g.line(495,682,495,710);
    g.node('average','* 1/2',347,710,296,58,{fixedScale:true,sub:'(R + shared(z)) / 2'});
    g.description='The router weights only the selected experts. The always-on shared branch is one wider SwiGLU. The two branch outputs receive equal weight.';
    g.note='Only the MoE branch is halved. The parallel attention output and the residual bypass this multiplier.';
    return g;
  }
  function commandVision(){
    const g=graph('Command A+ · image tokens',650);
    g.node('vision','SigLIP · 27 layers',50,14,320,62,{sub:'16 × 16 patches · 1,152 channels'});
    g.line(210,76,210,106);
    g.node('pack','Group 2 × 2 adjacent patches',50,106,320,64,{sub:'4 × 1,152 -> 4,608 channels'});
    g.line(210,170,210,200);
    setProjection(g.node('in','Packed linear',56,200,308,62,{fusedProjection:true,sub:'4,608 -> 12,288'}),[4608,12288]);
    g.path('M 210 262 L 210 288 L 110 288 L 110 312');
    g.path('M 210 288 L 310 288 L 310 312');
    g.node('up','Value',20,312,180,56,{sub:'6,144 channels'});
    g.node('activation','SiLU',220,312,180,56,{activation:true,sub:'Gate · 6,144 channels'});
    g.path('M 110 368 L 110 404 L 198 404');g.path('M 310 368 L 310 404 L 222 404');
    g.sum(210,404,'*');g.line(210,416,210,450);
    setProjection(g.node('adapter','Down projection',60,450,300,65),[6144,4096]);
    g.line(210,515,210,550);
    g.node('output','Image token slots',40,550,340,70,{sub:'Replace placeholders in the decoder input'});
    g.description='The adapter packs four adjacent vision features into one text-width vector. Each vector occupies one image slot in the prompt.';
    return g;
  }
  function rawGraph(profile,model,view='overview',layer='primary',changes=model?.highlights || []) {
    if(view==='relative-bias'&&['inkling1','inkling2','inkling2mini'].includes(model?.id))return inklingBias(resolvedProfile(profile,layer));
    if(!profile){const g=graph('Training / research milestone',410);g.node('research','Training / research milestone',35,80,350,100,{sub:'This does not specify a new decoder.'});g.text('See the training notes and original source.',210,245,{size:12});g.note=model.scope;return g;}
    const p=resolvedProfile(profile,layer);
    if(p.decoderVariant==='command'){
      if(view==='overview')return commandOverview(p,model);
      if(view==='attention')return commandAttention(p,changes);
      if(view==='vision'&&p.vision)return commandVision();
      if(view==='moe'&&p.moe)return commandMoE(p);
      if(view==='shared-expert'&&p.moe){
        const g=mlp({...p,ffnSize:p.sharedFfnSize},true,changes);
        g.title='Command A+ · shared SwiGLU';
        g.note='One 16,384-channel intermediate implements four shared widths for every token.';
        return g;
      }
    }
    if(p.focusModule){
      const id=p.focusModule;
      if(id==='pangu2pro'&&view==='mhc')return panguV2Mix();
      if(view==='overview'){
        if(id==='hunyuanlarge')return hunyuanPair();
        if(id.startsWith('pangu2'))return panguV2Streams(p,model,layer);
        return panguDecoder(profile,layer,changes);
      }
      if(view==='attention'){
        if(id==='hunyuanlarge')return hunyuanReads();
        if(id.startsWith('pangu2'))return panguV2Attention(p,model,layer);
        if(id==='pangupro')return panguProGQA(p);
        if(id==='pangur')return panguRSinkAttention();
        if(id==='pangu718'){
          const g=mla(p,changes);
          g.title='Ultra MoE 718B · expanded MLA';
          const sub={qcompress:'Q latent',kvcompress:'KV latent',kpos:'64 shared RoPE channels',qup:'128 heads × (128 + 64)',kvup:'128 heads × (128 K + 128 V)',out:'Merge query heads'};
          for(const n of g.nodes){if(sub[n.id])n.sub=sub[n.id];delete n.detail;}
          g.note='The KV latent and the shared rotary key come from one joint projection. The diagram separates the two slices.';
          return g;
        }
        return focusDetail(p,model,view);
      }
      if(view==='moe'){
        if(id==='hunyuanlarge')return hunyuanRecycle();
        if(id==='pangupro')return panguMoGE();
        if(id==='pangusigma')return focusDetail(p,model,view);
        return panguRoute(profile,model);
      }
      if(view==='mlp'&&id==='pangupi')return focusDetail(p,model,view);
      if(['mlp','expert','shared-expert'].includes(view)){
        const shared=view==='shared-expert',expert=view!=='mlp';
        const width=expert?profile.ffnSize*(shared?profile.moe.shared:1):profile.denseFfnSize;
        const g=mlp({...p,activation:id==='pangusigma'?'FastGELU':'SwiGLU',ffnSize:width},expert,changes);
        g.title=model.label+' · '+(shared?'shared path':expert?'one routed FFN':'dense FFN');
        if(id==='hunyuanlarge'&&expert){
          g.note=shared?'S(x) enters the residual update with coefficient 1. Every token contributes to these weights.':'The router multiplies E₄(x) by p₄ after this SwiGLU. Its internal SiLU gate is separate from the router. Only tokens assigned to expert 4 train these weights.';
        }
        if(shared&&profile.moe.shared>1)g.note=profile.moe.shared+' shared widths of '+profile.ffnSize.toLocaleString('en-US')+' are represented by one wider FFN.';
        return g;
      }
    }
    if(view==='msa-training'&&p.decoderVariant==='minimaxm3')return msaTraining();
    if(view==='mtp-training'&&model.id==='dsv3')return mtpTraining();
    if(p.decoderVariant==='glm130b'){
      if(view==='overview')return glmDeepNorm(p);
      if(view==='embedding-gradient')return embeddingGradient();
      if(view==='attention'){
        const g=attention(p,changes),mask=g.nodes.find(n=>n.id==='mask');
        mask.label='Context + blank mask';
        g.description='The visible context is bidirectional. Generated spans read the context and previously generated tokens in generation order.';
        g.note='GLM blank infilling. RoPE encodes position in the Q and K branches.';return g;
      }
    }
    if(['hy4','hy4flash'].includes(p.decoderVariant)){
      if(view==='overview')return hyOverview(p);
      if(view==='ihc')return hyIdentity(p);
      if(view==='attention')return hyAttention(p);
      if(view==='dsa-indexer')return hyIndexer(p);
      if(view==='hy-engram'&&p.engramLayers)return hyEngram(p);
      if(view==='moe')return hyMoE(p.moe?p:profile);
      if(['expert','shared-expert','mlp'].includes(view))return hyFeedForward(p,view);
    }
    if(p.decoderVariant==='glm53flash'){
      if(view==='overview')return glmFlashOverview(p);
      if(['mlp','shared-expert','expert'].includes(view))return glmFlashFFN(p,view);
      if(view==='kda-state')return deltaRuleState('GLM-5.3-Flash');
      if(['mhc','attention','kpool'].includes(view))return glmFlashDetail(view,p);
    }
    if(view==='smebu'&&['inkling2','inkling2mini'].includes(p.decoderVariant))return trinitySmebu(true);
    if(p.decoderVariant==='trinity'){
      if(view==='overview')return trinityOverview(p);
      if(view==='attention')return trinityAttention(p);
      if(view==='moe')return trinityMoe(p);
      if(view==='smebu')return trinitySmebu();
      if(view==='trinity-norm')return trinityNorm();
      if(view==='mlp')return mlp({...p,ffnSize:p.denseFfnSize},false,changes);
    }
    if(p.decoderVariant==='beam2')return beam2Graph(view,p);
    if(p.decoderVariant==='dsv4'){
      if(view==='overview')return deepseekV4Overview(p);
      if(view==='attention')return deepseekV4Attention(p);
      if(view==='mhc')return fourStreamDetail();
      if(view==='kv-compressor')return deepseekV4Compressor(p);
      if(view==='index-compressor')return deepseekV4Compressor(p,true);
      if(view==='csa-indexer')return deepseekV4Indexer();
      if(view==='moe')return deepseekV4Moe(p);
      if(['expert','shared-expert'].includes(view)){
        const g=mlp(p,true,changes);g.title='DeepSeek-V4 · clamped SwiGLU expert';g.compact=true;
        g.nodes.find(n=>n.id==='up').sub+='; clamp [-10, 10]';
        g.nodes.find(n=>n.id==='gate').sub+='; upper clamp 10';
        g.note='Official Expert.forward: clamp projected gate/up before SiLU and multiplication. Both routed and shared experts have intermediate width 3,072. No +1 offset or 1.702 sigmoid scale.';return g;
      }
    }
    if(p.decoderVariant==='dsv41'){
      if(view==='overview')return dsv41Overview();
      if(view==='ced-block')return dsv41Block(p);
      if(view==='attention')return dsv41Attention(p);
      if(view==='csa-full')return dsv41Attention(p,'Full');
      if(view==='csa-reindex')return dsv41Attention(p,'Reindex');
      if(view==='csa-reuse')return dsv41Attention(p,'Reuse');
      if(view==='csa-sharing')return dsv41Sharing();
      if(view==='residual-gate')return dsv41Residual();
      if(view==='ngram')return dsv41Engram();
      if(view==='moe'){
        const g=moe(p,changes);g.nodes.find(n=>n.id==='router').sub='sqrt(softplus(logits)); selection-only balancing bias';
        g.nodes.find(n=>n.id==='combine').sub='Unbiased selected scores; renormalize to sum to 1.5';
        g.note='Official Gate and MoE implementation: 6 / 384 routed + 1 shared; full-width SwiGLU with clamp limit 10. No latent expert compression.';return g;
      }
      if(['expert','shared-expert'].includes(view)){
        const g=mlp(p,true,changes);
        g.nodes.find(n=>n.id==='up').sub+='; clamp to [-10, 10]';
        g.nodes.find(n=>n.id==='gate').sub+='; upper clamp at 10';
        g.note='Official MLP.forward clamps the two projections before SiLU and multiplication. Routed and shared experts both use hidden width 2,304.';return g;
      }
    }
    if(p.decoderVariant==='qwen4max'){
      if(view==='overview')return qwen4Overview();
      if(view==='qwen-gr')return qwen4Residual();
      if(view==='qwen-gdn-block')return qwen4Block();
      if(view==='qwen-qsa-block')return qwen4Block(true);
      if(view==='attention')return qwen4Attention();
      if(view==='qsa')return qwen4Attention(true);
      if(view==='ngram')return qwen4Ngram();
      if(view==='moe')return qwen4Moe();
    }
    if(p.decoderVariant==='marin'){
      if(view==='overview')return marinOverview(p);
      if(view==='attention')return etcAttention(p);
      if(view==='norm')return marinNorm();
      if(view==='gated-norm')return marinGatedNorm();
      if(view==='xsa')return marinXsa();
      if(view==='shortconv')return marinShortConv();
      if(view==='moe')return marinMoe(p);
      if(view==='expert')return mlp({...p,hiddenSize:3072,ffnSize:3072},true,changes);
      if(view==='shared-expert')return mlp({...p,hiddenSize:6144,ffnSize:3072},true,changes);
      if(view==='lm-head')return etcHead(p);
    }
    if(p.decoderVariant==='talkie'){
      if(view==='overview')return talkieOverview(p);
      if(view==='attention')return etcAttention(p);
      if(view==='residual-gate')return talkieGains();
      if(view==='norm'){
        const g=graph('Talkie · gain-free normalization',350);g.width=470;
        g.node('input','Input x',75,25,320,50);g.line(235,75,235,120);
        g.node('norm','RMSNorm',75,120,320,75,{normGain:'none',sub:'No learned channel gain'});g.line(235,195,235,240);
        g.node('output','Normalized output',75,240,320,50);g.note='Embedding, branch reads, final hidden state and each Q/K head use gain-free RMSNorm. Separate Q-head, branch and LM-head gains are learned.';return g;
      }
      if(view==='lm-head')return etcHead(p);
    }
    if(p.decoderVariant==='glm5'){const g=glm5Graph(p,view,layer,changes);if(g)return g;}
    if(p.decoderVariant==='glm54')return glm54Graph(p,view);
    if(p.decoderVariant==='mistral4'&&['mla-inference','mla-absorbed'].includes(view))return mistralInference(p,view==='mla-absorbed');
    if(view==='mla-inference'&&p.mlaInferenceReviewed)return mlaInference(p);
    if(p.decoderVariant==='inkling2mini'){const g=miniGraph(p,view);if(g)return g;}
    if(p.decoderVariant==='qwen3next'){
      if(view==='overview')return qwenNextOverview(p,profile,layer,changes);
      if(view==='attention')return p.attention==='GQA'?qwenNextAttention():qwenNextDelta();
      if(view==='moe')return qwenNextMoe(p);
    }
    if(p.fusedParallel&&view==='parallel-block')return palmParallel(p);
    if(p.parallelBlock&&view==='parallel-block')return geluParallel(p);
    if(p.decoderVariant==='beam'){
      if(view==='overview')return beamOverview(p,changes);
      if(view==='attention')return beamAttention(p);
      if(view==='depth-residual')return beamDepthResidual();
      if(view==='moe')return beamInklingMoe(p);
    }
    if(p.decoderVariant==='inkling2'){
      if(view==='overview')return inkling2Overview(p);
      if(view==='attention')return inkling2Attention(p);
      if(view.startsWith('attnres'))return inkling2AttnRes(p,view==='attnres-final'?'final':view==='attnres-mlp'?'mlp':'attention');
      if(view==='qk-clip')return inkling2QkClip(p);
      if(view==='shortconv'||view==='static-shortconv')return inkling2ShortConv(false);
      if(view==='dynamic-shortconv')return inkling2ShortConv(true);
      if(view==='moe')return beamInklingMoe(p);
      if(view==='mlp'||view==='expert')return inkling2Expert();
      if(view==='lm-head')return inkling2Head();
    }
    if(p.decoderVariant==='minimaxm4'){
      if(view==='overview')return minimaxM4Overview(p,profile,layer);
      if(view==='attention')return minimaxM4Attention();
      if(view==='msa2-indexer')return minimaxM4Indexer();
      if(view==='msa2-pooling')return minimaxM4Pooling();
      if(view==='msa2-training')return minimaxM4Training();
      if(view==='msa2-lookahead')return minimaxM4Lookahead();
      if(view==='moe'||view==='msa2-visual-moe')return minimaxM4Moe(p,view==='msa2-visual-moe');
      if(['mlp','expert','shared-expert'].includes(view)){
        const g=mlp({...p,...(view==='expert'?{}:{activation:null}),...(view==='mlp'?{ffnSize:null}:{})},view!=='mlp',changes);
        g.note=view==='expert'?'SwiGLU routed expert: report §3.3.2. No M3-specific clamp or additive up-branch offset is asserted.':view==='shared-expert'?'§4.2 gives width 5,120 for each expert, including the shared expert. Its precise activation variant is not separately specified.':'The first four layers use dense FFNs; their width and activation variant are not specified.';
        return g;
      }
      if(view==='norm')return norm(p,changes);
    }
    if(p.family==='minimax'){
      if(view==='overview')return p.decoderVariant==='minimax01'?minimaxPostnorm(p,changes):overview(profile,layer,changes);
      if(view==='attention')return minimaxAttention(p,changes);
      if(view==='msa-indexer')return minimaxIndexer();
      if(view==='moe'&&p.moe)return minimaxMoe(p);
      if(['mlp','expert','shared-expert'].includes(view))return p.decoderVariant==='minimaxm3'?minimaxClampedMlp(p,view):mlp(p,view!=='mlp',changes);
    }
    if(kimiFamily(p)){
      if(view==='overview')return kimiOverview(p);
      if(view==='attention')return p.attention==='DSA'?kimiDsa(p):p.attention==='MLA'?kimiMla():kimiKda(p);
      if(view==='dsa-indexer'&&p.attention==='DSA')return kimiDsaIndexer(p);
      if(view.startsWith('attnres'))return kimiAttnRes(p,view==='attnres-final'?'final':view==='attnres-mlp'?'mlp':'attention');
      if(view==='shortconv')return kimiShortConv(p);
      if(view==='kda-state')return deltaRuleState(kimiName(p));
      if(view==='moe')return kimiMoe(p);
      if(['mlp','expert','shared-expert'].includes(view))return kimiFfn(p,view);
    }
    if(p.decoderVariant==='minicpm'){
      if(view==='overview')return scaledDecoderOverview(p,changes);
      if(view==='lm-head')return scaledDecoderHead(p);
    }
    if(p.decoderVariant==='museglimmer'){
      if(view==='overview')return glimmerOverview(p);
      if(view==='attention')return glimmerAttention(p);
      if(view==='norm')return glimmerNorm(p);
      if(view==='lm-head')return glimmerHead(p);
    }
    if(p.decoderVariant==='muse'){
      if(view==='overview')return museOverview(p);
      if(view==='attention')return museAttention(p);
      if(view==='moe'||view==='mlp')return museMoe(p);
      if(view==='expert')return museExpert(p);
      if(view==='norm')return museNorm(p);
      if(view==='residual-gate')return museResidualGate(p);
      if(view==='lm-head')return museHead(p);
    }
    if(p.decoderVariant==='mistral4'){
      if(view==='overview')return mistralOverview(profile,layer,changes);
      if(view==='attention')return mistralAttention(p);
      if(view==='dsa-indexer')return mistralIndexer(p);
      if(view==='mistral-cache')return mistralCache(p);
      if(view==='vision')return mistralVision();
    }
    if(view==='encoder-attention')return attention({...p,bidirectional:true},changes);
    if(view==='cross-attention')return attention({...p,crossAttention:true},changes);
    if(view==='lm-head'&&p.sharedScoreNormalization)return inklingHead(p);
    if(view==='attention')return attention(p,changes);
    if(view==='mla-cache' && p.attention==='MLA')return mlaCache(p);
    if(view==='shortconv' && p.shortConv)return shortConv(p,changes);
    if(view==='mamba'&&p.kind==='hybrid')return mamba(p,changes);
    if(view==='shared-expert'&&p.sharedFfnSize){
      const g=mlp({...p,hiddenSize:p.latentMoe?.hidden||p.hiddenSize,ffnSize:p.sharedFfnCombined||p.sharedFfnSize},true,changes);
      if(p.sharedFfnCombined)g.note=`${p.moe.shared} always-active shared experts are fused into one width-${p.sharedFfnCombined.toLocaleString('en-US')} FFN; each has intermediate width ${p.sharedFfnSize.toLocaleString('en-US')}.`;
      return g;
    }
    if(view==='mlp'||view==='expert')return mlp(view==='expert'&&p.latentMoe?{...p,hiddenSize:p.latentMoe.width}:p,view==='expert',changes);
    if(view==='moe')return moe(p,changes);
    if(view==='norm')return norm(p,changes);
    if(p.kind==='hybrid')return hybridOverview(p,changes,model.stack.moduleTypes,model.id);
    if(p.kind==='encoder-decoder'||p.encoderDecoder)return encoderDecoder(p,model,changes);
    if(p.kind==='unknown'||p.kind==='partial')return summaryGraph(p,model,changes);
    if(p.normPlacement==='post')return postNormDecoder(p,changes);
    if(p.shortConv)return shortConvOverview(p,profile,layer,changes);
    if(p.normPlacement==='sandwich')return sandwichOverview(p,profile,layer,changes);
    if(p.topology==='unresolved-norm')return unresolvedNorm(p,changes);
    return overview(profile,layer,changes);
  }
  function attentionMaskCells(size,window=null){
    return Array.from({length:size},(_,q)=>Array.from({length:size},(_,k)=>k<=q&&(window===null||q-k<window)));
  }
  function shiftGraphBelow(g,cut,delta,resize=null){
    const old=g.nodes.map(n=>({...n})),mapY=y=>y>=cut-1e-6?y+delta:y;
    // Resolve ports against the original rectangles before expanding a circuit.
    // Otherwise its new bottom can be mistaken for a later operation's port.
    if(resize)g.nodes.find(n=>n.id===resize.id).h=resize.height;
    const anchor=(x,y,nodes)=>nodes.find(n=>x>=n.x-.01&&x<=n.x+n.w+.01&&y>=n.y-.01&&y<=n.y+n.h+.01&&(Math.abs(y-n.y)<.01||Math.abs(y-n.y-n.h)<.01||Math.abs(x-n.x)<.01||Math.abs(x-n.x-n.w)<.01));
    for(const n of g.nodes)if(n.y>=cut-1e-6)n.y+=delta;
    for(const t of g.texts)t.y=mapY(t.y);
    for(const s of g.streams){s.start=mapY(s.start);s.end=mapY(s.end);}
    g.shapes=g.shapes.map(s=>{
      if(s.includes('class="sum"'))return s.replace(/\b(cy|y)="([\d.]+)"/g,(_,key,y)=>`${key}="${mapY(+y)}"`);
      const y=Number(s.match(/\by="([\d.]+)"/)[1]),h=Number(s.match(/height="([\d.]+)"/)[1]);
      return s.replace(/\by="[\d.]+"/,`y="${mapY(y)}"`).replace(/height="[\d.]+"/,`height="${mapY(y+h)-mapY(y)}"`);
    });
    for(const e of g.edges){
      const commands=[...e.d.matchAll(/([MLCQ])([^MLCQ]+)/g)].map(m=>({op:m[1],v:m[2].match(/-?\d*\.?\d+/g).map(Number)}));
      const start=commands[0].v.slice(0,2),last=commands.at(-1).v,end=last.slice(-2);
      const src=anchor(...start,old),dst=anchor(...end,old);
      for(const c of commands)for(let i=1;i<c.v.length;i+=2)c.v[i]=mapY(c.v[i]);
      const portY=(y,n)=>{const now=g.nodes.find(v=>v.id===n.id);return y+now.y-n.y+(Math.abs(y-n.y-n.h)<.01?now.h-n.h:0);};
      if(src)commands[0].v[1]=portY(start[1],src);
      if(dst)commands.at(-1).v[commands.at(-1).v.length-1]=portY(end[1],dst);
      e.d=commands.map(c=>c.op+' '+c.v.join(' ')).join(' ');
    }
    g.height+=delta;
  }
  function insertAfterBand(g,plans){
    plans=plans.filter(p=>g.nodes.some(n=>n.id===p.id));if(!plans.length)return;
    const originals=plans.map(p=>({...g.nodes.find(n=>n.id===p.id),steps:p.steps}));
    const cut=Math.max(...originals.map(n=>n.y+n.h)),gap=16,stepH=68;
    const delta=Math.max(...plans.map(p=>p.steps.length))*(stepH+gap);
    // Capture branches leaving a side port before inserting the head operations.
    const sideStarts=g.edges.map(e=>{
      const m=e.d.match(/^M\s+([\d.]+)\s+([\d.]+)/);if(!m)return null;
      const x=+m[1],y=+m[2],n=originals.find(n=>y>=n.y&&y<=n.y+n.h&&x>=n.x&&x<=n.x+n.w&&(Math.abs(y-n.y-n.h)<.01||Math.abs(x-n.x)<.01||Math.abs(x-n.x-n.w)<.01));
      return n?{id:n.id,x,y,bottom:Math.abs(y-n.y-n.h)<.01,ratio:(y-n.y)/n.h}:null;
    });
    shiftGraphBelow(g,cut,delta);
    originals.forEach(n=>{
      let last=n;
      n.steps.forEach((step,i)=>{
        const next=g.node(n.id+'-shape-'+i,step.label,n.x,cut+gap+i*(stepH+gap),n.w,stepH,{sub:step.sub,tensorOperation:true,tensorShape:step.output});
        g.line(last.x+last.w/2,last.y+last.h,next.x+next.w/2,next.y);last=next;
      });
      for(let i=0;i<sideStarts.length;i++){
        const s=sideStarts[i];if(s?.id!==n.id)continue;
        const newY=s.bottom?last.y+last.h:last.y+last.h*s.ratio;
        const e=g.edges[i],points=[...e.d.matchAll(/([MLCQ])([^MLCQ]+)/g)].map(m=>({op:m[1],v:m[2].match(/-?\d*\.?\d+/g).map(Number)}));
        const oldY=points[0].v[1];points[0].v[1]=newY;
        // A horizontal side branch must depart after the reshape/split too.
        if(points[1]?.op==='L'&&Math.abs(points[1].v[1]-oldY)<.01)points[1].v[1]=newY;
        e.d=points.map(c=>c.op+' '+c.v.join(' ')).join(' ');
      }
    });
  }
  function separateGateActivations(g){
    // A projection and its nonlinearity are different operations and colors.
    const pending=g.nodes.filter(n=>/^(?:(?:Shared gate|Gate|Forget|Message|Router) projection|Projection|Router) -> (sigmoid(?: scores)?|softmax|tanh)$/i.test(n.label));
    const bands=[...new Set(pending.map(n=>n.y+n.h))].sort((a,b)=>b-a);
    for(const bottom of bands){
      const nodes=pending.filter(n=>n.y+n.h===bottom);
      const plans=nodes.map(n=>{
        const [projection,activation]=n.label.split(' -> ');
        n.label=projection==='Projection'?'Gate projection':projection==='Router'?'Router projection':projection;
        n.gate=true;
        return {id:n.id,steps:[{label:/softmax/i.test(activation)?'Softmax':/tanh/i.test(activation)?'Tanh':'Sigmoid'}]};
      });
      insertAfterBand(g,plans);
      for(const plan of plans){
        const n=g.nodes.find(n=>n.id===plan.id+'-shape-0');
        n.id=plan.id+'-activation';delete n.tensorOperation;delete n.tensorShape;
        n.activation=true;
      }
    }
  }
  function insertHeadMerge(g,id,heads,dim,timeMajor=false,token='T'){
    const out=g.nodes.find(n=>n.id===id);if(!out||!heads||!dim)return;
    const x=out.x,y=out.y,w=out.w,delta=86;
    const incoming=g.edges.map(e=>{const xy=e.d.match(/(-?\d*\.?\d+)\s+(-?\d*\.?\d+)\s*$/);return xy&&+xy[1]>=x&&+xy[1]<=x+w&&Math.abs(+xy[2]-y)<.01;});
    shiftGraphBelow(g,y,delta);
    g.node(id+'-merge','Merge heads',x,y,w,68,{tensorOperation:true,sub:`${timeMajor?`[B, ${token}, ${heads}, ${dim}]`:`[B, ${heads}, ${token}, ${dim}]`} -> [B, ${token}, ${heads*dim}]`,tensorShape:`[B, ${token}, ${heads*dim}]`});
    incoming.forEach((yes,i)=>{if(yes)g.edges[i].d=g.edges[i].d.replace(/(-?\d*\.?\d+)\s*$/,String(y));});
    g.line(x+w/2,y+68,x+w/2,y+delta);
    if(/^Merge heads -> /.test(out.label))out.label=out.label.replace('Merge heads -> ','');
  }
  function addHeadOperators(g,p,view){
    if(g.explicitHeads)return;
    if(!['attention','encoder-attention','cross-attention'].includes(view)||p.projectionDimensionsUnconfirmed||p.decoderVariant==='qwen3next')return;
    const d=p.headDim,h=p.heads,kv=p.kvHeads||h,byId=id=>g.nodes.find(n=>n.id===id);
    const shape=(label,sub,output)=>({label,sub,output});
    const projected=(width,heads,dim)=>shape('Reshape',`[B, T, ${width}] -> [B, ${heads}, T, ${dim}]`,`[B, ${heads}, T, ${dim}]`);
    if(byId('qup')){
      const qd=p.qkNopeDim+p.qkRopeDim,kvd=p.qkNopeDim+p.valueDim;
      insertAfterBand(g,[
        {id:'qup',steps:[projected(h*qd,h,qd),shape('Split Q',`Content: [B, ${h}, T, ${p.qkNopeDim}]; RoPE: [B, ${h}, T, ${p.qkRopeDim}]`)]},
        {id:'kvup',steps:[projected(h*kvd,h,kvd),shape('Split K / V',`K: [B, ${h}, T, ${p.qkNopeDim}]; V: [B, ${h}, T, ${p.valueDim}]`)]},
        {id:'krope',steps:[shape('Reshape K position',`[B, T, ${p.qkRopeDim}] -> [B, 1, T, ${p.qkRopeDim}]`),shape('Broadcast heads',`[B, 1, T, ${p.qkRopeDim}] -> [B, ${h}, T, ${p.qkRopeDim}]`)]}
      ]);
      byId('qconcat').sub=`[B, ${h}, T, ${p.qkNopeDim}]; [B, ${h}, T, ${p.qkRopeDim}] -> [B, ${h}, T, ${qd}]`;
      byId('kconcat').sub=`Content ${p.qkNopeDim} + broadcast RoPE ${p.qkRopeDim} -> [B, ${h}, T, ${qd}]`;
      byId('krope').sub=`${p.qkRopeDim} positional channels; shared across heads`;
      byId('qrope').sub=`[B, ${h}, T, ${p.qkRopeDim}]`;
      insertHeadMerge(g,'out',h,p.valueDim);return;
    }
    if(kimiFamily(p)&&byId('kv-up')){
      byId('q').label='Reshape Q';byId('q').sub='[B, T, 18432] -> [B, 96, T, 192]';byId('q').tensorOperation=true;
      insertAfterBand(g,[{id:'kv-up',steps:[projected(24576,96,256),shape('Split K / V','K: [B, 96, T, 128]; V: [B, 96, T, 128]')]}]);
      byId('k').sub='[B, 96, T, 128]; broadcast [B, 1, T, 64] -> [B, 96, T, 192]';
      byId('k-shared').sub='[B, T, 64] -> [B, 1, T, 64]';
      if(p.attention==='DSA'){
        for(const id of ['kv-up-shape-0','kv-up-shape-1','k']){
          const n=byId(id);
          n.sub=n.sub.replace(/, T,/g,', k,');
          if(n.tensorShape)n.tensorShape=n.tensorShape.replace(/, T,/g,', k,');
        }
      }
      insertHeadMerge(g,'output-proj',96,128);return;
    }
    if(p.decoderVariant==='mistral4'){
      const kd=p.useRope?p.qkNopeDim:p.qkNopeDim+p.qkRopeDim;
      const qSteps=[projected(h*(p.qkNopeDim+p.qkRopeDim),h,p.qkNopeDim+p.qkRopeDim)];
      if(p.useRope)qSteps.push(shape('Split Q',`Content: [B, ${h}, T, ${kd}]; position: [B, ${h}, T, ${p.qkRopeDim}]`));
      insertAfterBand(g,[{id:'q',steps:qSteps},...(p.useRope&&!p.reuseKV?[{id:'kv-down',steps:[shape('Split latent / position',`[B, T, 576] -> latent [B, T, 512] + position [B, T, 64]`)]}]:[])]);
      insertAfterBand(g,[{id:'kv-up',steps:[projected(h*(kd+p.valueDim),h,kd+p.valueDim),shape('Split K / V',`K: [B, ${h}, T, ${kd}]; V: [B, ${h}, T, ${p.valueDim}]`)]}]);
      if(p.useRope){
        const pos=byId('k-position');if(pos)pos.sub='[B, 1, T, 64] · shared across heads';
        const qp=byId('q-position');if(qp)qp.sub='Rotate positional 64; concat content 64 -> [B, 64, T, 128]';
      }
      const k=byId('k');if(k){k.label=p.useRope?'Broadcast + concat K':'K · NoPE';k.sub=p.useRope?`Content ${kd} + broadcast position ${p.qkRopeDim} -> [B, ${h}, T, 128]`:`[B, ${h}, T, 128]`;}
      insertHeadMerge(g,'out',h,p.valueDim);return;
    }
    if(kimiFamily(p)&&byId('q-proj')){
      insertAfterBand(g,['q-silu','k-silu','v-silu'].map(id=>({id,steps:[shape('Reshape','[B, T, 12288] -> [B, T, 96, 128]','[B, T, 96, 128]')]})));
      insertHeadMerge(g,'output-proj',96,128,true);return;
    }
    if(['inkling2','inkling2mini'].includes(p.decoderVariant)&&byId('kv-conv1')){
      // Released code convolves flattened projected K/V before splitting heads.
      insertAfterBand(g,[{id:'q',steps:[projected(h*d,h,d)]},...['kv-conv1','kv-conv2'].map(id=>({id,steps:[projected(kv*d,kv,d)]}))]);
      insertHeadMerge(g,'out',h,d);return;
    }
    if(!h||!d)return;
    // Global/local alternatives keep their own KV-head counts in the labels.
    const plans=[];
    for(const [id,heads] of [['q',h],['k',p.localKvHeads||kv],['v',p.localKvHeads||kv]]){
      const n=byId(id);if(!n?.projection)continue;
      const actualHeads=n.projection.widths.at(-1)/d;
      const step=projected(n.projection.widths.at(-1),actualHeads,d);
      if(p.crossAttention){const token=id==='q'?'T_q':'T_k';step.sub=step.sub.replace(/\bT\b/g,token);step.output=step.output.replace(/\bT\b/g,token);}
      if(n.projection.alternatives)step.sub=`SWA: [B, ${heads}, T, ${d}]; GA: [B, ${kv}, T, ${d}]`;
      const steps=[step];
      if(p.decoderVariant==='command'){
        step.label='Split heads';
        if(p.qkLayerNorm&&id!=='v')steps.push(shape('LayerNorm','Per head · gain ['+heads+', '+d+']',step.output));
      }
      if(['glm45','qwen3'].includes(p.decoderVariant)){
        n.label=id.toUpperCase()+' proj.'+(p.decoderVariant==='glm45'?' + bias':'');
        if(id!=='v')steps.push(shape('RMSNorm','Per head · 128'));
      }
      plans.push({id,steps});
    }
    insertAfterBand(g,plans);
    if(['glm45','qwen3'].includes(p.decoderVariant)){
      g.note='Apply RMSNorm independently to each Q and K head before RoPE. V bypasses both operations. '+(p.decoderVariant==='glm45'?'Q/K/V have biases. RoPE rotates 64 of 128 channels.':'Q/K/V are bias-free. Each group of 16 queries shares one K/V head.');
    }
    if(plans.length&&p.decoderVariant!=='museglimmer')insertHeadMerge(g,'out',h,d,false,p.crossAttention?'T_q':'T');
  }
  function describeExpertTokens(g,p,view){
    // Use logical assignment counts. A kernel can pad or pack these rows.
    if(!['expert','shared-expert'].includes(view)||(!g.standardFFN&&p.decoderVariant!=='glm53flash'))return;
    const routed=view==='expert',nodes=Object.fromEntries(g.nodes.map(n=>[n.id,n]));
    if(g.standardFFN){
      const hunyuan=p.focusModule==='hunyuanlarge';
      nodes.input.label=routed?'Assigned tokens':'All tokens';
      nodes.output.label=hunyuan?(routed?'Expert E₄(x)':'Shared S(x)'):(routed?'Expert output':'Shared output');
    }
    if(!routed)return;
    for(const n of g.nodes){
      for(const prop of ['tensorShape','tensorIO','sub']){
        if(n[prop]?.includes('[B, T,'))n[prop]=n[prop].replaceAll('[B, T,','[Nᵢ,');
      }
    }
    g.description=g.description.replace(' Shapes use [B, T, C] for batch, sequence and channel dimensions.','');
    g.description+=' Nᵢ counts tokens assigned to this expert before any padding. Only these tokens contribute to its weight gradients.';
  }
  function annotateTensorOutputs(g,p,view){
    const byId=id=>g.nodes.find(n=>n.id===id),append=(n,shape)=>{
      if(!n)return;n.tensorShape=shape;
      if(!(n.sub||'').includes('[B'))n.sub=(n.sub?n.sub+' · ':'')+shape;
    };
    for(const n of g.nodes)if(n.projection){
      const token=n.tokenAxis??(p.crossAttention?(['k','v'].includes(n.id)?'T_k':'T_q'):'T');
      const axes=g.exampleTokenAxes?.join(', ')||`B, ${token}`;
      n.tensorShape=`[${axes}, ${n.projection.widths.at(-1)}]`;
      n.tensorIO=n.projection.widths.map(w=>`[${axes}, ${w}]`).join(' -> ');
    }
    if(['mlp','expert','shared-expert'].includes(view)){
      const up=byId('up');if(up?.projection)append(byId('activation'),`[B, T, ${up.projection.widths.at(-1)}]`);
      if(p.fusedGateUp&&up?.projection)g.note=(g.note?g.note+' ':'')+`The implementation can pack up and gate into one width-${2*up.projection.widths.at(-1)} result and split it; the diagram shows the two mathematical branches.`;
    }
    if(['attention','encoder-attention','cross-attention'].includes(view)&&!p.projectionDimensionsUnconfirmed){
      const causalLinear=/lightning|KDA|DeltaNet/i.test(p.attention||'')&&p.decoderVariant!=='mistral4';
      if(p.heads&&!causalLinear){
        const q=p.crossAttention?'T_q':'T',k=p.crossAttention?'T_k':'S';
        for(const id of ['scores','softmax'])append(byId(id),`[B, ${p.heads}, ${q}, ${k}]`);
        g.note=(g.note?g.note+' ':'')+(p.crossAttention?'B = batch; T_q = target/query tokens; T_k = source/key tokens.':'B = batch; T = query tokens; S = visible key tokens (including cache).')+' Reshape boxes include the head-axis permutation. The score shape lists the logical query and key axes for each head.';
      }
    }
    if(view==='vision'&&p.decoderVariant==='mistral4'){
      byId('merge').sub='[B, P, 2048] -> [B, P/4, 8192] -> [B, P/4, 2048]';
      byId('projector').sub='2,048 -> 6,144 -> 6,144; GELU';
      g.note+=' Widths follow the released vision config and projector code; P counts image patches.';
    }
  }
  function attachMaskPreviews(g,p,view){
    if(!/attention|indexer/.test(view)||g.nodes.some(n=>n.attentionMask))return;
    const mask=g.nodes.find(n=>/causal.*mask|mask.*causal/i.test(n.label));
    if(!mask)return;
    const text=mask.label+' '+(mask.sub||''),mixed=/local.*global|swa.*global|global.*local/i.test(text);
    const sparse=/sparse|selected blocks|top-2,048/i.test(text);
    const local=/SWA|sliding|local/i.test(text);
    const kinds=mixed?['GA','SWA']:[sparse?'Causal boundary':local?'SWA':'GA'];
    const y=Math.max(12,mask.y+mask.h/2-84),width=kinds.length*158;
    const overlaps=(x,l,t,r,b)=>x<r+12&&x+width>l-12&&y<b+12&&y+168>t-12;
    const segments=g.edges.flatMap(e=>{
      const points=[...e.d.matchAll(/([MLCQ])([^MLCQ]+)/g)].flatMap(m=>{const a=m[2].match(/-?\d*\.?\d+/g).map(Number);return Array.from({length:a.length/2},(_,i)=>[a[2*i],a[2*i+1]]);});
      return points.slice(1).map((p,i)=>[Math.min(p[0],points[i][0]),Math.min(p[1],points[i][1]),Math.max(p[0],points[i][0]),Math.max(p[1],points[i][1])]);
    });
    let x=mask.x+mask.w+28;
    while(x<g.width+12&&(g.nodes.some(n=>overlaps(x,n.x,n.y,n.x+n.w,n.y+n.h))||segments.some(s=>overlaps(x,...s))))x+=12;
    kinds.forEach((kind,i)=>g.node('mask-preview-'+i,kind,x+i*158,y,150,168,{
      maskThumbnail:{size:10,window:kind==='SWA'?4:null,sparse},
      sub:kind==='SWA'?'Illustrative w = 4':sparse?'Before sparse selection':'Allowed / masked'
    }));
    g.width=Math.max(g.width,x+width+4);g.height=Math.max(g.height,y+184);
  }
  function maskThumbnail(n,y,h){
    const {size,window,sparse,pattern}=n.maskThumbnail,cells=pattern||attentionMaskCells(size,window);
    const cell=Math.min((n.w-38)/size,(h-64)/size),side=cell*size,x=n.x+31,top=y+33;
    const text=(s,cx,cy,font=11)=>`<text x="${cx}" y="${cy}" text-anchor="middle" style="font-size:${font}px;fill:#345c7c">${escape(s)}</text>`;
    return `<title>${escape(n.label)}: rows are queries, columns are keys. Dark cells are allowed; pale cells are masked.${window?' Illustrative window of 4, not the model window.':''}${sparse?' Sparse selection is applied in addition to this causal boundary.':''}</title>`+
      text(n.label,n.x+n.w/2,y+16,13)+
      `<text transform="translate(${x-13} ${top+side/2}) rotate(-90)" text-anchor="middle" style="font-size:10px;fill:#345c7c">Query</text>`+
      cells.flatMap((row,q)=>row.map((on,k)=>`<rect data-mask-cell="${q},${k}" data-allowed="${on}" x="${x+k*cell}" y="${top+q*cell}" width="${cell+.1}" height="${cell+.1}" style="fill:${on?'#214e7d':'#edf3f7'};stroke:none"/>`)).join('')+
      text('Key ->',x+side/2,top+side+13,10)+text(n.sub,n.x+n.w/2,top+side+29,9);
  }
  function gpt3Attention(changes){
    const g=graph('GPT-3 · alternating GA / SWA',1100);g.width=920;
    g.node('input','Attention input',295,20,330,55,{sub:'After LayerNorm · learned positions at stack input'});
    for(const [i,x] of [160,450,740].entries()){
      g.path(`M 460 75 L 460 95 L ${x} 95 L ${x} 125`);
      g.node(['q','k','v'][i],['Q projection','K projection','V projection'][i],x-100,125,200,60,{sub:'96 heads · 128 dimensions'});
    }
    g.path('M 160 185 L 160 215 L 380 215 L 380 245');g.path('M 450 185 L 450 245');
    g.node('scores','QK^T / sqrt(128)',275,245,330,55,{fixedScale:true});
    g.line(440,300,440,335);g.node('mask-choice','Alternate masks across layers',260,335,400,65,{changed:changes.includes('attentionPattern'),sub:'SWA:GA = 1:1 · one mask per layer'});
    for(const [i,x] of [30,470].entries()){
      const cx=x+195;
      g.path(`M 460 400 L 460 422 L ${cx} 422 L ${cx} 445`);
      g.node(i?'mask-swa':'mask-ga',i?'SWA':'GA',x,445,390,350,{changed:!!i&&changes.includes('attentionPattern'),attentionMask:{size:10,window:i?3:null},sub:i?'Locally banded sparse attention':'Global causal attention'});
      g.path(`M ${cx} 795 L ${cx} 855 L ${i?515:405} 855 L ${i?515:405} 890`);
    }
    g.text('Colored cells: allowed · gray cells: masked',460,830,{size:10,width:700});
    g.node('softmax','Softmax',320,890,280,45,{activation:true});g.line(460,935,460,970);
    g.node('weighted','Attention weights * V',285,970,350,55);
    g.path('M 740 185 L 900 185 L 900 997 L 635 997');g.line(460,1025,460,1055);
    g.node('out','Merge heads -> output projection',255,1055,410,40);
    g.description='GPT-3 alternates global causal attention and locally banded sparse attention (SWA here) across its 96 layers. Each layer uses one of the two masks; these are alternatives, not parallel attention branches. Rows are query positions and columns are key positions. GA masks the upper triangle; SWA additionally masks distant past positions.';
    g.note='Illustrative 10-token masks; the local band uses w = 3 only to explain connectivity. GPT-3 §2.1 does not specify the actual local window width or which mask comes first. SWA:GA = 1:1, hence 48 layers of each type. Exact local bandwidth remains undisclosed.';
    return g;
  }
  function glmTokenStrip(n,y){
    const pitch=Math.min(32,(n.w-20)/12);
    return Array.from({length:12},(_,i)=>{
      const pos=i+1,x=n.x+n.w/2+(i-5.5)*pitch,active=n.tokenStrip.includes(pos);
      const fill=active?(n.changed?'#245e96':'#99460e'):'#f6f7f9';
      return `<g data-slot="${pos}" data-selected="${active}"><rect x="${x-pitch/2+1}" y="${y}" width="${pitch-2}" height="22" rx="3" style="fill:${fill};stroke:none"/><text x="${x}" y="${y+15}" text-anchor="middle" style="font-size:12px;fill:${active?'#fff':'#687782'};font-weight:${pos===11?800:500}">${pos}</text></g>`;
    }).join('');
  }
  function maskDiagram(n,y,h){
    const {size,window}=n.attentionMask,cells=attentionMaskCells(size,window),cell=21;
    const x=n.x+(n.w-size*cell)/2,top=y+86,ink=window?'#2b5f8a':'#8b5124',allowed=window?'#9dc4ea':'#efc48e';
    const text=(label,cx,cy,size=14)=>`<text x="${cx}" y="${cy}" text-anchor="middle" style="font-size:${size}px;fill:${ink}">${escape(label)}</text>`;
    return text(n.label,n.x+n.w/2,y+27,23)+text(n.sub,n.x+n.w/2,y+49,15)+text('Key position j ->',n.x+n.w/2,y+73)+
      `<text transform="translate(${x-27} ${top+size*cell/2}) rotate(-90)" text-anchor="middle" style="font-size:14px;fill:${ink}">Query position i</text>`+
      cells.flatMap((row,q)=>row.map((on,k)=>`<rect data-mask-cell="${q},${k}" data-allowed="${on}" x="${x+k*cell}" y="${top+q*cell}" width="${cell}" height="${cell}" style="fill:${on?allowed:'#e9ecee'};stroke:#fff;stroke-width:1"/>`)).join('')+
      text(window?'max(0, i - w + 1) <= j <= i':'j <= i',n.x+n.w/2,top+size*cell+25,15)+
      text(window?'w = 3 shown only as an example':'Future tokens (upper triangle) are masked',n.x+n.w/2,top+size*cell+48,13);
  }
  function setProjection(n,widths,options={}) {
    if(!n||widths.length<2||!widths.every(v=>Number.isFinite(v)&&v>0))return;
    n.projection={widths,...options};
  }
  function projectionDirection(projection){
    if(!projection?.widths)return 'unknown';
    if(projection.symbolicDirection)return projection.symbolicDirection;
    const w=projection.widths;
    if(w.every(v=>v===w[0]))return 'same';
    if(w.length>2)return 'bottleneck';
    return w[1]>w[0]?'expand':'contract';
  }
  function projectionWidths(n){
    if(n.projection.symbolicDirection==='contract')return [n.w,n.w*.72];
    if(n.projection.symbolicDirection==='expand')return [n.w*.72,n.w];
    const widths=n.projection.widths,max=Math.max(...widths);
    // Schematic widths retain room for text; exact dimensions are shown numerically.
    return widths.map(w=>n.w*(.68+.32*w/max));
  }
  function annotateProjections(g,p,view){
    const byId=id=>g.nodes.find(n=>n.id===id),mark=(id,widths,options)=>setProjection(byId(id),widths,options);
    const d=p.hiddenSize,hd=p.headDim,q=p.heads*hd;
    const attentionView=['attention','encoder-attention','cross-attention'].includes(view);
    if(attentionView&&!p.projectionDimensionsUnconfirmed){
      const linear=/lightning|KDA|DeltaNet/i.test(p.attention||'');
      const kv=(linear?p.heads:p.kvHeads||p.heads)*hd;
      for(const id of ['q','k','v'])if(/proj/i.test(byId(id)?.label||''))mark(id,[d,id==='q'?q:kv]);
      if(!byId('qcompress')&&!byId('q-down'))mark('out',[q,d]);
      if(p.attentionVariants||p.sharedScoreNormalization){
        if(p.localKvHeads)for(const id of ['k','v'])mark(id,[d,p.localKvHeads*hd],{alternatives:[[d,p.kvHeads*hd]],labels:['SWA','GA']});
      }
      if(p.qRank&&p.kvRank){
        mark('qcompress',[d,p.qRank]);mark('kvcompress',[d,p.kvRank]);
        mark('kpos',[d,p.qkRopeDim]);
        mark('qup',[p.qRank,p.heads*(p.qkNopeDim+p.qkRopeDim)]);
        mark('kvup',[p.kvRank,p.heads*(p.qkNopeDim+p.valueDim)]);
        if(byId('qcompress'))mark('out',[p.heads*p.valueDim,d]);
      }
      if(p.focusModule?.startsWith('pangu2')){
        mark('latent-q',[d,p.qRank]);mark('latent-kv',[d,p.kvRank+p.qkRopeDim]);
        mark('expand-q',[p.qRank,p.heads*(p.qkNopeDim+p.qkRopeDim)]);
        mark('expand-kv',[p.kvRank,p.heads*(p.qkNopeDim+p.valueDim)]);
        mark('projection',[p.heads*p.valueDim,d]);
      }
      if(p.focusModule==='pangur'){
        mark('x',[d,p.heads*p.headDim+p.kvHeads*(p.headDim+p.valueDim)]);
        mark('project',[p.heads*p.valueDim,d]);
      }
      if(p.decoderVariant==='minimax01')mark('gate-proj',[d,q]);
      if(['muse','museglimmer','beam'].includes(p.decoderVariant))mark('gate-proj',[d,q]);
      if(['inkling2','inkling2mini'].includes(p.decoderVariant)){
        mark('relative-proj',[d,p.heads*16]);mark('gate',[d,q]);
      }
      if(p.decoderVariant==='mistral4'){
        mark('q',[d,p.heads*(p.qkNopeDim+p.qkRopeDim)]);
        mark('kv-down',[d,p.kvRank+(p.useRope?p.qkRopeDim:0)]);
        mark('kv-up',[p.kvRank,p.heads*((p.useRope?p.qkNopeDim:p.qkNopeDim+p.qkRopeDim)+p.valueDim)]);
        mark('out',[p.heads*p.valueDim,d]);
      }
    }
    if(view==='moe'){
      mark('router',[d,p.moe?.experts+(p.sharedScoreNormalization?(p.moe.shared||0):0)]);
      if(p.latentMoe){mark('latent-down',[d,p.latentMoe.width]);mark('latent-up',[p.latentMoe.width,d]);}
    }
    if(view==='mamba'){
      mark('in',[d,2*p.mambaInnerSize+2*p.mambaGroups*p.mambaStateDim+p.mambaHeads]);
      mark('out',[p.mambaInnerSize,d]);
    }
    if(view==='msa-indexer'){
      mark('idx-q',[d,4*128]);mark('idx-k',[d,128]);
    }
    if(view==='dsa-indexer'&&!p.projectionDimensionsUnconfirmed){
      mark('q',[d,32*128]);mark('k',[d,128]);mark('head-weights',[d,32]);
    }
    for(const n of g.nodes){
      if(/^(?:Untied |Linear )?LM (?:head|output)$/.test(n.label))setProjection(n,[d,p.lmHeadSize??p.vocabSize]);
      if(n.projection){
        const dim=values=>values.map(v=>v.toLocaleString('en-US')).join(' -> ');
        n.dimensionLabel=n.projection.alternatives
          ? `${n.projection.labels[0]}: ${dim(n.projection.widths)}; ${n.projection.labels[1]}: ${dim(n.projection.alternatives[0])}`
          : dim(n.projection.widths);
        // Keep compact existing dimension subtitles; supply dimensions where absent.
        if(!n.fusedProjection&&!/\d[\d,]*\s*->/.test(n.sub||''))n.sub=(n.sub?n.sub+' · ':'')+n.dimensionLabel;
      }else if(/proj(?:ection|\.)|expansion|LM head/i.test(n.label)){
        n.projectionUnknown=p.projectionDimensionsUnconfirmed?'Initial-checkpoint dimensions are not disclosed.':'Projection dimensions are not mapped in this view.';
      }
    }
    if(p.projectionDimensionsUnconfirmed&&g.nodes.some(n=>n.projection&&!n.projection.symbolicDirection)){
      g.note=(g.note?g.note+' ':'')+'Shown FFN / output-head dimensions follow the released checkpoint; the initial checkpoint is unpublished.';
    }
  }
  function attentionHeadSpec(p, route) {
    if(!p?.heads)return null;
    if(p.projectionDimensionsUnconfirmed)return {qHeads:null,kHeads:null,vHeads:null,qkDim:null,valueDim:null,unverified:true};
    const override=p.attentionHeadSettings?.[route]||{};
    const local=route==='SWA',linear=route==='DeltaNet'||/DeltaNet|KDA|Lightning/.test(route||p.attention);
    const kind=route==='GA'&&p.layerVariants?.some(v=>v.id==='global')?p.layerVariants.find(v=>v.id==='global').attention:p.attention;
    const mla=!linear&&(/MLA|DSA/.test(kind)||p.decoderVariant==='mistral4');
    const qHeads=local?(p.localHeads??p.heads):p.heads;
    const kv=linear?p.heads:mla?p.heads:local?(p.localKvHeads??p.kvHeads??(kind==='MHA'?qHeads:null)):(p.kvHeads??p.dimensionConfig?.num_key_value_heads??(kind==='MHA'?qHeads:kind==='MQA'?1:null));
    const dim=local?(p.localHeadDim??p.headDim):p.headDim;
    return {qHeads,kHeads:kv,vHeads:kv,qkDim:mla?p.qkNopeDim+p.qkRopeDim:dim,valueDim:mla?p.valueDim:local?(p.localValueDim??dim):(p.valueDim??dim),
      ...(mla?{expandedKV:true,kvRank:p.kvRank}:{}),...(p.inferredBody||p.inferredHeadDim?{inferredDim:true}:{}),...override};
  }
  function attentionHeadLines(s) {
    if(!s)return [];
    if(s.unverified)return ['Q / KV heads: ?','Head dim: ?','Not disclosed'];
    const value=n=>Number.isFinite(n)?n:'?';
    const counts=s.kHeads===s.vHeads?[`Q heads: ${value(s.qHeads)}`,`KV heads: ${value(s.kHeads)}${s.expandedKV?' (expanded)':''}`]:
      [...(s.qHeads===s.kHeads?[`Q/K heads: ${value(s.qHeads)}`]:[`Q heads: ${value(s.qHeads)}`,`K heads: ${value(s.kHeads)}`]),`V heads: ${value(s.vHeads)}`];
    const dims=s.qkDim===s.valueDim?[`Head dim: ${value(s.qkDim)}${s.inferredDim?' (inferred)':''}`]:[`QK dim: ${value(s.qkDim)} · V dim: ${value(s.valueDim)}`];
    return [...counts,...dims,...(s.kvRank?[`KV latent: ${s.kvRank}`]:[]),...(s.repeatQK?[`Q/K repeated * ${s.repeatQK}`]:[])];
  }
  function annotateAttentionHeads(g,base,p,view) {
    // Preserve both routes from the base profile; an active local layer must not
    // overwrite the global lane's head counts (or vice versa).
    g.attentionHeadSettings=Object.fromEntries([...new Set(['SWA','GA','DeltaNet',...(g.mixerRoutes||[])])].map(route=>[route,attentionHeadSpec(base,route)]));
    if(!['overview','parallel-block'].includes(view))return;
    if(p.focusModule==='pangusigma'&&g.nodes.some(n=>n.label==='Final query layer'))return;
    const ids=new Set(['attention','attention-ffn','enc-attn','dec-attn','cross','mqa']);
    if(g.claPair){ids.add('attn1');ids.add('attn2');}
    if(p.kind==='partial')ids.add('feature1');
    for(const n of g.nodes.filter(n=>ids.has(n.id)).sort((a,b)=>b.y-a.y)){
      const route=p.attention==='Gated DeltaNet'?'DeltaNet':/Lightning|KDA/.test(p.attention)?p.attention:p.window?'SWA':
        (p.localKvHeads||p.attentionVariants||p.sharedScoreNormalization)?null:'GA';
      n.headSpec=attentionHeadSpec(p,route);
      if(!n.headSpec)continue;
      n.headLines=route===null?[...attentionHeadLines(attentionHeadSpec(base,'SWA')).map(t=>'SWA · '+t),...attentionHeadLines(attentionHeadSpec(base,'GA')).map(t=>'GA · '+t)]:attentionHeadLines(n.headSpec);
      const size=n.w<185?18:20,subSize=n.sub?.length>34?12:14;
      const textHeight=wrapLabel(n.label,size,n.w-16).length*size*1.15+(n.sub?4+wrapLabel(n.sub,subSize,n.w-16).length*subSize*1.15:0);
      const rows=n.headLines.flatMap(line=>wrapLabel(line,11,n.w-16));
      const height=Math.max(n.h,Math.ceil((textHeight+10+rows.length*14+12)/1.2));
      shiftGraphBelow(g,n.y+n.h,height-n.h,{id:n.id,height});
    }
  }
  function explicitExpertWeights(g,p){
    // Expand the weighting already present in each model's routing diagram.
    // Selection IDs dispatch x; scalar mixture weights multiply expert OUTPUTS.
    const experts=g.nodes.filter(n=>/^expert\d+$/.test(n.id));
    const combine=g.nodes.find(n=>['combine','weighted'].includes(n.id));
    const weights=g.nodes.find(n=>n.id===g.routingWeightsNode)||g.nodes.find(n=>n.id==='weights')||g.nodes.find(n=>n.id==='select');
    if(!experts.length||!combine||!weights)return; // Undisclosed routing stays schematic.
    const lastOutput=Math.max(...experts.map((n,i)=>{const o=g.nodes.find(v=>v.id==='expert-norm'+i)||n;return o.y+o.h;}));
    if(combine.y<lastOutput+100)shiftGraphBelow(g,combine.y,lastOutput+100-combine.y);
    const probability=p.routingPolicy==='deepseek-v2'||p.residualMoe;
    const symbol=probability?'p':'w';
    const point=(edge,last=false)=>{
      const xy=edge.d.match(last?/(-?\d*\.?\d+)\s+(-?\d*\.?\d+)\s*$/:/^M\s+(-?\d*\.?\d+)\s+(-?\d*\.?\d+)/);
      return xy?[+xy[1],+xy[2]]:[];
    };
    const within=(xy,n)=>xy[0]>=n.x-.1&&xy[0]<=n.x+n.w+.1&&xy[1]>=n.y-.1&&xy[1]<=n.y+n.h+.1;
    // Remove the old shortcut from scores directly to an opaque weighted sum.
    g.edges=g.edges.filter(e=>!(e.dashed&&within(point(e,true),combine)));
    const paths=[];
    for(const [i,expert] of experts.entries()){
      const output=g.nodes.find(n=>n.id==='expert-norm'+i)||expert;
      const edge=g.edges.find(e=>within(point(e),output)&&within(point(e,true),combine));
      if(!edge)continue;
      const last=point(edge,true),cx=output.x+output.w/2,y=output.y+output.h+18;
      const suffix=expert.label.match(/i(\d+)/)?.[1]||String(i+1);
      const product=g.node('expert-weight'+i,`* ${symbol}_i${suffix}`,output.x,y,output.w,48,{gate:true,expertWeight:true,sub:'Weight this output'});
      g.line(cx,output.y+output.h,cx,y,{expertFlow:'expert-result'});
      edge.d=`M ${cx} ${y+48} L ${cx} ${y+60} L ${last[0]} ${y+60} L ${last[0]} ${last[1]}`;
      paths.push(product);
    }
    if(!paths.length)return;
    // Keep the output port below any mid-height original-score input port.
    const busY=Math.min(...paths.map(n=>n.y))-9,wx=weights.x,wy=weights.y+weights.h*.8;
    for(const n of paths){
      const py=n.y+n.h/2,left=n.x-10;
      g.path(`M ${wx} ${wy} L 8 ${wy} L 8 ${busY} L ${left} ${busY} L ${left} ${py} L ${n.x} ${py}`,{dashed:true,routingRole:'weight',expertFlow:'weight'});
    }
    for(const e of g.edges)if(e.dashed&&experts.some(n=>within(point(e,true),n)))e.routingRole='selection';
    // Inkling 1 normalizes shared and routed scores jointly: shared != ungated.
    if(p.sharedScoreNormalization){
      const shared=g.nodes.find(n=>n.id==='shared'),edge=shared&&g.edges.find(e=>within(point(e),shared)&&within(point(e,true),combine));
      if(edge){
        const y=shared.y+shared.h+18,cx=shared.x+shared.w/2,last=point(edge,true);
        g.node('shared-weights','Sum w_s * E_s(x)',shared.x,y,shared.w,60,{gate:true,expertWeight:true,sub:'Separate weight for each shared expert'});
        g.line(cx,shared.y+shared.h,cx,y);
        edge.d=`M ${cx} ${y+60} L ${cx} ${last[1]} L ${last[0]} ${last[1]}`;
        g.path(`M ${wx} ${wy} L 8 ${wy} L 8 ${y+30} L ${shared.x} ${y+30}`,{dashed:true,routingRole:'weight'});
      }
    }
    combine.label=experts.length===1?'Weighted expert output':'Sum weighted outputs';
    g.routingWeightSymbol=symbol;
    g.description+=` Each green * ${symbol}_i box multiplies one expert output by its token-dependent scalar weight; only then are outputs summed. Blue dashed lines select experts; green dashed lines carry weights.`;
  }
  // Show stored routing state separately from token-dependent router scores.
  // Targets and score domains are reviewed per model; never infer a bias from MoE alone.
  function addExpertBiasTable(g,p,view){
    const spec=p.expertBias;
    if(!spec||!(view==='moe'||(p.decoderVariant==='glm54'&&view==='mlp'))||p.hashRouting)return;
    let add=g.nodes.find(n=>n.id===spec.target);if(!add)return;
    const domain=spec.domain==='logits'?'logits':'scores';
    if(!spec.additionNode){
      const old={...add},cx=old.x+old.w/2;
      if(/Top-/.test(add.label)&&/bias/.test(add.label))add.label='Top-'+(p.moe?.active||'k')+' selection';
      shiftGraphBelow(g,old.y,88);
      const incoming=g.edges.find(e=>{const xy=e.d.match(/(-?[\d.]+)\s+(-?[\d.]+)\s*$/);return xy&&Math.abs(+xy[1]-cx)<.01&&Math.abs(+xy[2]-add.y)<.01;});
      if(!incoming)throw new Error('Missing score input for expert bias: '+p.expertBias.target);
      incoming.d=incoming.d.replace(/(-?[\d.]+)\s+(-?[\d.]+)\s*$/,cx+' '+old.y);
      add=g.node('expert-bias-add',domain==='logits'?'Logits + expert bias':'Scores + expert bias',old.x,old.y,old.w,60,{gate:true,sub:domain==='logits'?'z_i + b_i · selection only':'s_i + b_i · selection only'});
      g.line(cx,old.y+60,cx,old.y+88);
    }else{
      add.label=domain==='logits'?'Logits + expert bias':'Scores + expert bias';add.gate=true;
      add.sub=domain==='logits'?'z_i + b_i · selection only':'s_i + b_i · selection only';
    }
    if(spec.routerLabel){const router=g.nodes.find(n=>n.id==='router');router.label=spec.routerLabel;}
    const dx=250;
    const movePath=d=>d.replace(/([MLCQ])([^MLCQ]+)/g,(_,cmd,coords)=>{const v=coords.match(/-?\d*\.?\d+/g).map(Number);for(let i=0;i<v.length;i+=2)v[i]+=dx;return cmd+' '+v.join(' ')+' ';});
    for(const n of g.nodes)n.x+=dx;
    for(const e of g.edges)e.d=movePath(e.d);
    for(const t of g.texts)t.x+=dx;
    for(const stream of g.streams){stream.x+=dx;if(stream.labelX!=null)stream.labelX+=dx;}
    g.shapes=g.shapes.map(shape=>shape.replace(/\b(x|cx)="(-?[\d.]+)"/g,(_,key,x)=>`${key}="${+x+dx}"`));g.width+=dx;
    const cy=add.y+add.h/2,y=Math.max(12,cy-84),table=g.node('expert-bias-table','Expert bias table',12,y,210,168,{gate:true,expertBiasTable:{experts:p.moe?.experts||'E',footer:spec.update||'One scalar per expert'},detail:spec.detail,sub:'Stored expert offsets; symbolic values'});
    g.path(`M ${table.x+table.w} ${table.y+table.h/2} L ${add.x-18} ${table.y+table.h/2} L ${add.x-18} ${cy} L ${add.x} ${cy}`,{routingRole:'bias'});
    g.expertBias={...spec,addition:add.id,table:table.id};
    g.note+=' The side table contains one stored scalar b_i per routed expert, not per-token router probabilities. Its symbolic entries feed only the selection-score addition; original scores remain the source of expert-output weights.';
  }
  function connectOriginalExpertScores(g){
    if(!g.expertBias)return;
    const add=g.nodes.find(n=>n.id===g.expertBias.addition),weights=g.nodes.find(n=>n.id==='weights');
    if(!add||!weights)return;
    const point=(edge,last)=>{const m=edge.d.match(last?/(-?[\d.]+)\s+(-?[\d.]+)\s*$/:/^M\s+(-?[\d.]+)\s+(-?[\d.]+)/);return m?[+m[1],+m[2]]:[];};
    const inside=(xy,n)=>xy[0]>=n.x-.1&&xy[0]<=n.x+n.w+.1&&xy[1]>=n.y-.1&&xy[1]<=n.y+n.h+.1;
    const edge=g.edges.find(e=>e.routingRole!=='bias'&&inside(point(e,true),add));
    const source=edge&&g.nodes.find(n=>n.id!==add.id&&inside(point(edge,false),n));
    if(!source)return;
    if(g.edges.some(e=>inside(point(e,false),source)&&inside(point(e,true),weights))){
      g.expertBias.originalScores=source.id;return;
    }
    const x=Math.min(source.x,weights.x)-20,sy=source.y+source.h/2,wy=weights.y+weights.h/2;
    g.path(`M ${source.x} ${sy} L ${x} ${sy} L ${x} ${wy} L ${weights.x} ${wy}`,{routingRole:'original-scores'});
    g.expertBias.originalScores=source.id;
  }
  function buildGraph(profile,model,view='overview',layer='primary',changes=model?.highlights || []) {
    const g=rawGraph(profile,model,view,layer,changes),p={...resolvedProfile(profile||{},layer),...(view==='cross-attention'?{crossAttention:true}:{})};
    if(view==='overview'&&['kimik3','kimik31','inkling2','inkling2mini'].includes(p.decoderVariant)){
      for(const n of g.nodes){
        if(n.id==='attnres0'&&n.label==='Block AttnRes')n.queryBadge=!kimiFamily(p)&&!p.window?'3 learned queries · Q / K / V':'Learned query · attention';
        if(n.id==='attnres1')n.queryBadge='Learned query · '+(p.id==='dense'?'FFN':'MoE');
        if(n.id==='final-attnres')n.queryBadge='Learned query · final read';
        if(n.id==='previous-messages')n.queryBadge='Learned queries · Q / K / V / M';
        if(p.decoderVariant==='inkling2mini'&&n.label==='Block AttnRes')n.label='Depth-wise AttnRes';
      }
    }
    if(view==='moe'&&p.expertBias&&!p.hashRouting&&!g.nodes.some(n=>n.id==='weights')){
      const select=g.nodes.find(n=>n.id==='select');
      if(select){
        const bottom=select.y+select.h,cx=select.x+select.w/2;
        shiftGraphBelow(g,bottom+1,100);
        const scale=p.routedScale!=null?'Bias excluded · then × '+p.routedScale:'Bias excluded · then model-specific routed scale';
        g.node('weights','Normalize original selected scores',select.x,bottom+25,select.w,65,{gate:true,sub:scale});
        g.line(cx,bottom,cx,bottom+25,{dashed:true,routingRole:'selection'});
        g.routingWeightsNode='weights';
      }
    }
    if(p.focusModule&&view==='overview'){
      for(const n of g.nodes)if(/rmsnorm/i.test(n.label))n.detail='norm';
    }
    if(p.outputGainInit&&view==='attention')g.note='§2 reports 96 query heads and 8 KV heads. Head width 128 assumes the queries span the 12,288 hidden channels. The report specifies RoPE and leaves projection biases open.';
    explicitExpertWeights(g,p);
    addExpertBiasTable(g,p,view);
    if(p.decoderVariant==='marin'){
      const why={
        overview:'Fewer, wider layers favored realized MFU and reduced depth-related training risk.',
        norm:'Embedding RMSNorm controls activation scale while Adam-trained embedding weights grow; removing it cost about 19% compute efficiency in the d768 ablation.',
        'gated-norm':'Retained for stability after successful prior runs. The code performs channel gating only; RMSNorm is the preceding, separate operation.',
        attention:'Window 2,048 improved loss with modest measured serving overhead. Stronger GQA on global layers saves cache; the fixed Q scale matched or beat learned gains in their ablations.',
        'lm-head':'Fixing the LM-head weight norm did not stop logit growth through the learned final norm gain. The z-loss was kept after a no-z-loss run diverged.'
      }[view];
      if(why)g.note=why+' '+g.note;
    }
    separateGateActivations(g);
    connectOriginalExpertScores(g);
    annotateProjections(g,p,view);
    addHeadOperators(g,p,view);
    annotateTensorOutputs(g,p,view);
    describeExpertTokens(g,p,view);
    if(view==='attention'&&((p.decoderVariant==='glm5'&&p.sparseAttention)||(p.decoderVariant==='kimik31'&&p.attention==='DSA'))){
      for(const n of g.nodes)if(['scores','softmax'].includes(n.id))n.sub=n.sub.replace(/, S\]/g,', k]');
      g.note+=' Here k is the selected causal count (at most 2,048), not the complete context length.';
    }
    attachMaskPreviews(g,p,view);
    // Only the new sparse selection path is a change relative to K3.
    if(p.decoderVariant==='kimik31'&&view!=='dsa-indexer'){
      for(const n of g.nodes)n.changed=(view==='overview'&&n.id==='attention'&&p.attention==='DSA')||
        (view==='attention'&&n.detail==='dsa-indexer');
    }
    if(p.fusedParallel&&['attention','mlp'].includes(view))g.note+=' Projections are expanded here as mathematical slices of the fused MQA + MLP block.';
    if(g.nodes.some(n=>n.selectedExpert))g.description+=' i1, i2, ..., ik denote token-dependent selected expert IDs. The ellipsis abbreviates additional selected branches; gray experts are not evaluated for this token. Solid arrows carry token data; dashed arrows carry routing decisions or weights.';
    for(const n of g.nodes){
      // Pure nonlinear operators retain their activation color inside a gate/router.
      if(/^(?:Sigmoid(?: gate| scores)?|Softmax(?: across depth)?|SiLU|GELU|ReLU(?: squared)?|Tanh)$/i.test(n.label))n.activation=true;
      const rms=/rmsnorm/i.test(n.label)||/^rmsnorm\b/i.test(n.sub||'');
      n.normalization=n.normalization??(rms||/LayerNorm|L2 norm|L2 clip|^(?:Re)?normalize\b|^No learned gain$/i.test(n.label)||(view==='norm'&&n.id==='operation'));
      if(rms){
        // A separate gain node already supplies the gain in expanded norm views.
        let gain=n.normGain??(view==='norm'?'none':p.zeroCenteredNorm?'zero-centered':'learned');
        if(p.decoderVariant==='muse'){
          if(/no learned gain|no following gain/i.test(n.sub||''))gain='none';
          if(/RMSNorm -> \* \(1 \+ W_g\)/.test(n.label))gain='zero-centered';
          if(/\* \(1 \+ W_g\) -> RMSNorm/.test(n.label))gain='input-scaled';
          if(view==='lm-head')gain='learned';
          n.label=n.label.replace('RMSNorm -> * (1 + W_g)','RMSNorm').replace('* (1 + W_g) -> RMSNorm','RMSNorm').replace('RMSNorm -> learned gain','RMSNorm');
        }
        n.normGain=gain;
        n.formula=gain==='unspecified'?null:gain==='none'?'rms(x)':gain==='zero-centered'?'rms(x) * (1 + W_g)':gain==='input-scaled'?'rms(x * (1 + W_g))':'rms(x) * W_g';
      }
      // Semantic colors override novelty highlights, without changing their data.
      n.gate=!!n.gate||/Gate projection|^Router|^Gate \*|routing weight/i.test(n.label)||/per-head skip/i.test(n.sub||'')||n.detail==='residual-gate';
      if(p.decoderVariant==='muse'&&view==='residual-gate'){
        n.gate=['parameter','sigmoid','alpha','beta','stream-scale','branch-scale'].includes(n.id);
        if(n.id==='temperature')n.fixedScale=true;
      }
      if(p.decoderVariant==='muse'&&view==='attention'&&n.id==='sigmoid')n.gate=true;
      if(kimiFamily(p)&&['gate','gate-proj','output-gate','gate-up','beta','alpha','decay-proj','decay','retention','beta-proj'].includes(n.id))n.gate=true;
      if(p.sharedScoreNormalization&&n.id==='weights')n.gate=true;
      if(view==='moe'&&['router','score','sigmoid'].includes(n.id))n.gate=true;
      if(view.startsWith('attnres')&&/^(query|scores|weights|mixture)(-|$)/.test(n.id))n.gate=true;
      if(view==='kda-state'&&['decayed','delta'].includes(n.id))n.gate=true;
      if(view==='dynamic-shortconv'&&['tap-projection','dynamic-taps','weights'].includes(n.id))n.gate=true;
      if(/^Learned (?:scale|gain|kernel|static taps)|^\* (?:w\[|kernel weight)/i.test(n.label))n.learnedScale=true;
      if(n.id==='ssmax')n.learnedScale=true;
      if(/^\* \(1 \+ W_g\)$/.test(n.label))n.learnedScale=true;
      if(/^\* [\d.]|^Q \* [\d.]|^Hidden state \/ [\d.]/.test(n.label))n.fixedScale=true;
      if(n.id==='scores'&&(/Scaled|sqrt|Divide by|\/ \d/.test(n.label+' '+n.sub)))n.fixedScale=true;
      if(n.id==='qk'&&/scal|sqrt/i.test(n.sub||''))n.fixedScale=true;
      if(p.decoderVariant==='minicpm'&&/-scale$/.test(n.id))n.fixedScale=true;
      if(view==='norm'&&n.id==='scale')n.learnedScale=true;
      if(view==='norm'&&n.id==='scale'&&p.norm){
        n.label=p.norm==='RMSNorm'?(p.zeroCenteredNorm?'* (1 + W_g)':'* W_g'):'* W_g'+(p.normBias===false?'':' + b');
        n.sub='Learned channel gain'+(p.norm!=='RMSNorm'&&p.normBias!==false?' and bias':'');
        n.learnedScale=true;
      }
    }
    if(p.focusModule||p.outputGainInit){
      for(const n of g.nodes){
        n.label=n.label.replace(/RMSNorm/g,'rmsnorm').replace(/LM head/g,'lmhead').replaceAll(' × ',' * ').replaceAll(' → ',' -> ');
        if(n.sub)n.sub=n.sub.replace(/RMSNorm/g,'rmsnorm').replace(/LM head/g,'lmhead').replaceAll(' × ',' * ').replaceAll(' → ',' -> ');
      }
    }
    if(view==='overview'&&p.predictionBranch&&!g.nodes.some(n=>n.id==='mtp')){
      const w=Math.min(g.width-36,520);
      g.node('aux-prediction',p.decoderVariant?.startsWith('inkling')?'Draft model · outside backbone':'MTP · outside backbone',(g.width-w)/2,g.height+10,w,96,
        {sub:p.predictionBranch,playbackExcluded:true,changed:true,...(model.id==='dsv3'?{detail:'mtp-training'}:{})});
      g.height+=126;
    }
    if(view==='moe'&&['glm45','glm53flash'].includes(p.decoderVariant)){
      const weights=g.nodes.find(n=>n.id==='weights');
      if(weights)weights.sub='Omit bias · normalize · multiply by 2.5';
      g.note='Add balancing bias only for top-8 selection. Combine using the original selected sigmoid scores. The shared expert always processes x separately.';
    }
    if(view==='attention'&&['inkling1','inkling2','inkling2mini'].includes(model?.id)){
      for(const n of g.nodes){
        if(['relative','relative-proj','relative-clip','relative-bank','relative-scale'].includes(n.id))n.detail='relative-bias';
        if(n.id==='relative'){
          n.label='Add input-dependent bias';
          n.sub='16 learned profiles · '+(model.id==='inkling1'&&!p.inkGlobal?'512':'1,024')+' distances';
        }
        if(model.id==='inkling1'&&n.id==='mask')n.sub=p.inkGlobal?'Global · full causal prefix':'SWA · 512 tokens';
      }
    }
    annotateAttentionHeads(g,profile||{},p,view);
    annotateAttentionPositions(g,profile||{},p,view);
    if((p.shortConv&&p.position==='relative-input')||['inkling2','inkling2mini','glm54','trinity','hy4','hy4flash','kimik31'].includes(p.decoderVariant)){
      // Display terminology follows the chronology; internal type keys keep their API spelling.
      const wording=s=>typeof s==='string'?s.replace(/\bRMSNorm\b/g,'rmsnorm').replace(/\bLM[ -]?head\b/gi,'lmhead'):s;
      for(const key of ['title','description','note'])g[key]=wording(g[key]);
      for(const n of g.nodes)for(const key of ['label','sub'])n[key]=wording(n[key]);
      if(p.decoderVariant==='trinity')for(const n of g.nodes)if(n.label==='Reshape')n.label='Split heads';
      for(const t of g.texts)t.text=wording(t.text);
    }
    return g;
  }
  function attentionPosition(profile,route,p=profile){
    if(['hy4','hy4flash'].includes(profile.decoderVariant))return 'MRoPE';
    if(profile.decoderVariant==='mistral4')return p.useRope===false?'NoPE':'LeRoPE';
    if(profile.position==='local-rope-global-nope'||profile.decoderVariant==='beam')return route==='GA'?'NoPE':'RoPE';
    if(['muse','museglimmer','marin'].includes(profile.decoderVariant))return route==='GA'?'NoPE':'RoPE';
    if(['inkling2','inkling2mini'].includes(profile.decoderVariant)||profile.position==='relative-input')return 'No RoPE · relative-position bias';
    if(profile.decoderVariant==='qwen3next')return route==='GA'?'Partial RoPE':'NoPE';
    if(['none','NoPE'].includes(p.position))return 'NoPE';
    return null;
  }
  function annotateAttentionPositions(g,profile,p,view){
    g.mixerPositions=Object.fromEntries([...new Set(['SWA','GA','DeltaNet',...(g.mixerRoutes||[])])].map(route=>[route,attentionPosition(profile,route,p)]));
    const route=p.id==='global'||p.id==='message-global'||p.id==='dense-global'||p.useRope===false||p.decoderVariant==='beam'&&!p.window?'GA':'SWA';
    let label=attentionPosition(profile,route,p);
    if(p.attentionVariants&&p.position==='local-rope-global-nope')label='SWA: RoPE · GA: NoPE';
    if(label&&view==='overview')for(const n of g.nodes.filter(n=>['attention','attn'].includes(n.id)))if(!(n.sub||'').includes(label))n.sub=(n.sub?n.sub+' · ':'')+label;
    // These diagrams distinguish rotary and unrotated branches inside the graph.
    if(label&&!['mistral4','glm53flash','hy4','hy4flash'].includes(profile.decoderVariant)&&['attention','encoder-attention'].includes(view))g.text(label==='NoPE'?'NoPE · no rotary positional embedding':label,g.width/2,9,{size:11,width:g.width-28});
  }
  function nodeTone(n){
    if(n.inactive)return 'gray';
    if(n.activation)return 'purple';
    if(n.fusedProjection)return 'red';
    if(n.architecturalRule)return 'blue';
    if(n.normalization||n.gate||n.learnedScale)return 'green';
    if(n.activation||n.fixedScale)return 'purple';
    return n.changed?'blue':'orange';
  }
  // Compact text and padding; grow vertical geometry only as much as labels require.
  function wrapLabel(text, size, width) {
    const measure=value=>Array.from(value).reduce((sum,char)=>sum+(
      /[ilIjtfr.,:;!|' ]/.test(char) ? .28 : /[mwMW@]/.test(char) ? .84 : /[A-Z]/.test(char) ? .65 : .56
    )*size,0);
    const words=[];
    for(const word of String(text).trim().split(/\s+/)){
      let part='';
      for(const char of word){
        if(part && measure(part+char)>width){words.push(part);part='';}
        part+=char;
      }
      if(part)words.push(part);
    }
    const lines=[];let line='';
    for(const word of words){
      if(line && measure(line+' '+word)>width){lines.push(line);line=word;}
      else line+=(line?' ':'')+word;
    }
    if(line)lines.push(line);
    return lines;
  }
  function withAttentionCircuit(graph,route) {
    if(!(graph.mixerRoutes||['SWA','GA','DeltaNet']).includes(route)||!graph.nodes.some(n=>n.id==='attention'))return graph;
    const g=JSON.parse(JSON.stringify(graph)),n=g.nodes.find(n=>n.id==='attention');
    const old={...n};
    // Keep one executed attention operation. The two visible lanes are alternatives
    // across layers, not parallel operations or a learned routing module.
    n.circuit={route,portX:old.x+old.w/2,label:old.label,sub:old.sub||'',choices:g.mixerRoutes||['SWA','GA'],details:g.mixerDetails,heads:g.attentionHeadSettings,topology:g.mixerTopology,positions:g.mixerPositions,mechanisms:g.mixerMechanisms,contexts:g.mixerContexts};
    if(n.cacheSource)n.circuit.details={...n.circuit.details,GA:`KV from layer ${n.cacheSource}`};
    const contentHeight=Math.max(...n.circuit.choices.map(choice=>attentionCircuitLayout(n.circuit,choice,(n.w-24)/2).height));
    const height=Math.ceil((contentHeight+88)/1.2);
    shiftGraphBelow(g,old.y+old.h,height-old.h,{id:n.id,height});
    const cache=g.nodes.find(node=>node.id==='cache-detail');
    if(cache){
      const cy=n.y+n.h/2;cache.y=cy-cache.h/2;
      for(const e of g.edges.filter(e=>e.cacheInput))e.d=`M ${cache.x} ${cy} L ${n.x+n.w} ${cy}`;
    }
    n.label=route+' attention';
    g.width=Math.max(g.width,n.x+n.w+24);
    g.shapes=g.shapes.map(shape=>{
      if(!shape.includes('class="frame"'))return shape;
      const x=+shape.match(/\bx="([\d.]+)"/)[1],y=+shape.match(/\by="([\d.]+)"/)[1],w=+shape.match(/width="([\d.]+)"/)[1],h=+shape.match(/height="([\d.]+)"/)[1];
      return old.x>=x&&old.x+old.w<=x+w&&old.y>=y&&old.y<y+h?shape.replace(/width="[\d.]+"/,`width="${Math.max(w,n.x+n.w+12-x)}"`):shape;
    });
    return g;
  }
  function attentionCircuitLayout(circuit,route,width) {
    const hybrid=circuit.choices?.includes('DeltaNet');
    const mechanism=circuit.mechanisms?.[route]||(hybrid?(route==='DeltaNet'?'Gated delta rule':'Gated GQA'):(/gated/i.test(circuit.label)?'Gated ':'')+(circuit.label.match(/MHA|GQA|MLA/)?.[0]||'Attention'));
    const lines=[{text:route,kind:'title'},{text:mechanism,kind:'sub'},
      ...attentionHeadLines(circuit.heads?.[route]).map(text=>({text,kind:'dimension'})),
      {text:circuit.contexts?.[route]||(route==='DeltaNet'?'Recurrent state':route==='SWA'?'Local window':'Full context'),kind:'sub'},
      ...(circuit.positions?.[route]?[{text:circuit.positions[route],kind:'sub'}]:[]),
      ...(circuit.details?.[route]?[{text:circuit.details[route],kind:'sub'}]:[])];
    let y=20;const rows=[];
    for(const line of lines){
      for(const text of wrapLabel(line.text,line.kind==='title'?16:11,width-12)){rows.push({...line,text,y});y+=line.kind==='title'?20:15;}
      y+=3;
    }
    return {rows,height:y+4};
  }
  function attentionCircuitBody(circuit,route,x,y,width) {
    const spec=circuit.heads?.[route];
    return `<g class="attention-head-settings"${spec?` data-q-heads="${spec.qHeads??'?'}" data-k-heads="${spec.kHeads??'?'}" data-v-heads="${spec.vHeads??'?'}" data-qk-dim="${spec.qkDim??'?'}" data-v-dim="${spec.valueDim??'?'}"`:''}>${attentionCircuitLayout(circuit,route,width).rows.map(row=>`<text class="circuit-${row.kind==='dimension'?'head':row.kind}" x="${x+width/2}" y="${y+row.y}" text-anchor="middle">${escape(row.text)}</text>`).join('')}</g>`;
  }
  function withFFNCircuit(graph,route,profile) {
    const routing=profile?.decoderVariant==='dsv4'&&['Hash','Learned'].includes(route);
    if(!routing&&!['FFN','MoE'].includes(route))return graph;
    const candidates=graph.nodes.filter(n=>['ffn','enc-ffn','dec-ffn'].includes(n.id));
    if(!candidates.length)return graph;
    const g=JSON.parse(JSON.stringify(graph));
    // Retain one operation and its original ports. The two lanes represent
    // different fixed layers, not a token router or two simultaneous FFNs.
    for(const source of candidates.sort((a,b)=>b.y-a.y)){
      const n=g.nodes.find(n=>n.id===source.id),old={...n};
      const d=profile.hiddenSize,r=profile.latentMoe?.width||d;
      const denseActivation=profile.denseActivation!==undefined?profile.denseActivation:profile.activation;
      const sharedActivation=profile.sharedActivation!==undefined?profile.sharedActivation:profile.activation;
      const component=(kind,label,widths,activation)=>({kind,label,widths,activation});
      n.circuit={kind:'ffn',route,portX:old.x+old.w/2,label:old.label,sub:old.sub||'',choices:['FFN','MoE'],
        routeLabels:{FFN:'Dense FFN',MoE:profile.latentMoe||kimiFamily(profile)||/latent/i.test(old.label)?'LatentMoE':'MoE'},
        routeDetails:{FFN:'mlp',MoE:'moe'},
        dimensions:{
          FFN:[component('dense',denseActivation||'Activation unspecified',[d,profile.denseFfnSize,d],denseActivation)],
          MoE:[
            ...(profile.latentMoe?[component('latent-down','Latent down',[d,r])]:[]),
            component('routed','Routed · each',[r,profile.ffnSize,r],profile.activation),
            ...(profile.latentMoe?[component('latent-up','Latent up',[r,d])]:[]),
            ...(profile.moe.shared?[component('shared',`Shared * ${profile.moe.shared} · each`,[d,profile.sharedFfnSize,d],sharedActivation)]:[])
          ]},
        descriptions:{FFN:['All FFN weights','No routing'],MoE:[`${profile.moe.active} / ${profile.moe.experts} routed`,profile.moe.shared?`${profile.moe.shared} shared`:'No shared experts']}};
      if(profile.focusModule==='pangusigma'){
        n.circuit.routeLabels.MoE='RRE';
        n.circuit.descriptions.MoE=['1 / 640 · fixed lookup'];
      }
      if(routing){
        const dimensions=n.circuit.dimensions.MoE;
        n.circuit={kind:'ffn',route,portX:old.x+old.w/2,label:'MoE routing',sub:'Both routes use learned mixture weights',choices:['Hash','Learned'],
          routeLabels:{Hash:'Hash-routed MoE',Learned:'Learned-router MoE'},routeDetails:{Hash:'moe',Learned:'moe'},
          dimensions:{Hash:dimensions,Learned:dimensions},
          descriptions:{Hash:['Token ID -> 6 expert IDs','Layers 1–3'],Learned:['Scores + bias -> top-6','Layers 4–61']},
          routingDescriptions:true};
      }
      const w=(n.w-24)/2,contentHeight=Math.max(...n.circuit.choices.map(choice=>ffnCircuitLayout(n.circuit,choice,w).height));
      const height=Math.max(old.h+64,Math.ceil((contentHeight+88)/1.2));
      shiftGraphBelow(g,old.y+old.h,height-old.h,{id:n.id,height});
      n.label=n.circuit.routeLabels[route];
    }
    g.note=(g.note?g.note+' ':'')+(routing?' Both lanes: 6 / 384 routed experts + 1 always-on shared expert; normalized routed weights sum to 2.5.':' FFN dimensions show C in [B, T, C]. GLU intermediate widths are per up/gate branch; routed and shared widths are per expert.');
    return g;
  }
  function ffnCircuitLayout(circuit,route,width){
    let y=20;const items=[];
    const append=(text,kind,size,step)=>{for(const line of wrapLabel(text,size,width-12)){items.push({kind,text:line,y});y+=step;}};
    append(circuit.routeLabels[route],'title',16,20);
    for(const text of circuit.descriptions[route].slice(0,circuit.routingDescriptions?2:1))append(text,'sub',11,15);
    if(circuit.routingDescriptions)append('Learned mixture weights','sub',11,15);
    items.push({kind:'axis',text:'[B, T, C]',y});
    for(const component of circuit.dimensions[route]){
      y+=20;
      const labels=wrapLabel(component.label,10.5,width-12);
      items.push({kind:'component',component,labels,y});
      y+=labels.length*13;
      const values=component.widths.map(v=>Number.isFinite(v)?String(v):'?'),full=values.join(' -> ');
      // Break between complete projection steps; never split a dimension number.
      const lines=full.length*6.6<=width-12?[full]:[values.slice(0,2).join(' -> '),...values.slice(2).map(v=>'-> '+v)];
      items.push({kind:'dimensions',component,lines,y});
      y+=(lines.length-1)*13;
    }
    if(route==='MoE'&&!circuit.dimensions.MoE.some(c=>c.kind==='shared')){y+=20;items.push({kind:'sub',text:'No shared experts',y});}
    return {items,height:y+14};
  }
  function ffnCircuitBody(circuit,route,x,y,width){
    const mid=x+width/2;
    return ffnCircuitLayout(circuit,route,width).items.map(item=>{
      const text=(value,dy,cls)=>`<text class="${cls}" x="${mid}" y="${y+item.y+dy}" text-anchor="middle">${escape(value)}</text>`;
      if(item.kind==='dimensions'){
        const c=item.component,shape=c.widths.map(v=>`[B, T, ${Number.isFinite(v)?v:'?'}]`).join(' -> ');
        const glu=/glu/i.test(c.activation||'')?` Up and gate each produce ${c.widths[1]} channels; their product has ${c.widths[1]} channels.`:'';
        return `<g data-ffn-component="${c.kind}" data-widths="${c.widths.map(v=>v??'?').join(',')}"><title>${escape(c.label+': '+shape+'.'+glu)}</title>${item.lines.map((line,i)=>text(line,i*13,'circuit-dimension')).join('')}</g>`;
      }
      if(item.kind==='component')return item.labels.map((line,i)=>text(line,i*13,'circuit-component-label')).join('');
      return text(item.text,0,item.kind==='title'?'circuit-title':item.kind==='axis'?'circuit-dimension':'circuit-sub');
    }).join('');
  }
  function compactVertical(g,extra=0) {
    // Diff may put space back between occupied rows to align two drawings.
    // Remap edges, junctions and frames together. Never stretch the blocks.
    if(g.preserveGeometry&&!extra)return g;
    const occupied=g.nodes.map(n=>[n.y,n.y+n.h]);
    for(const t of g.texts)occupied.push([Math.max(0,t.y-12),t.y+12]);
    for(const shape of g.shapes)if(shape.includes('class="sum"')){
      const y=Number(shape.match(/cy="([\d.]+)"/)[1]);occupied.push([y-12,y+12]);
    }
    occupied.sort((a,b)=>a[0]-b[0]);
    const cuts=[];let end=0;
    const first=extra?Math.min(...g.nodes.map(n=>n.y)):0;
    const last=extra?Math.max(...g.nodes.map(n=>n.y+n.h)):0;
    for(const [start,stop] of occupied){
      if(extra){
        if(end>first&&start<last&&start-end>=5)cuts.push({start:end,end:start});
      }else if(start-end>22)cuts.push({start:end,end:start,removed:start-end-22});
      end=Math.max(end,stop);
    }
    if(extra){
      for(const cut of cuts)cut.removed=-extra/cuts.length;
    }else if(g.height-end>22)cuts.push({start:end,end:g.height,removed:g.height-end-22});
    const yMap=y=>y-cuts.reduce((sum,c)=>sum+(y>=c.end?c.removed:y>c.start?c.removed*(y-c.start)/(c.end-c.start):0),0);
    const path=d=>d.replace(/([MLCQ])([^MLCQ]+)/g,(_,command,coordinates)=>{
      const values=coordinates.match(/-?\d*\.?\d+/g).map(Number);
      for(let i=1;i<values.length;i+=2)values[i]=yMap(values[i]);
      return command+' '+values.join(' ');
    });
    return {...g,height:yMap(g.height),nodes:g.nodes.map(n=>({...n,y:yMap(n.y)})),
      texts:g.texts.map(t=>({...t,y:yMap(t.y)})),edges:g.edges.map(e=>({...e,d:path(e.d)})),
      streams:g.streams.map(s=>({...s,start:yMap(s.start),end:yMap(s.end)})),
      shapes:g.shapes.map(s=>{
        if(s.includes('class="sum"'))return s.replace(/\b(cy|y)="([\d.]+)"/g,(_,key,y)=>`${key}="${yMap(Number(y))}"`);
        const y=Number(s.match(/\by="([\d.]+)"/)[1]),h=Number(s.match(/height="([\d.]+)"/)[1]);
        return s.replace(/\by="[\d.]+"/,`y="${yMap(y)}"`).replace(/height="[\d.]+"/,`height="${yMap(y+h)-yMap(y)}"`);
      })};
  }
  function svgLayout(g) {
    g=compactVertical(g);
    const layouts=g.nodes.map(n=>{
      if(n.circuit)return {n,requiredHeight:n.h*1.2};
      if(n.expertBiasTable||n.mogeGrid)return {n,requiredHeight:n.h};
      const size=g.compact==='overview'?16:g.compact?14:n.w<185||n.projection?18:20,subSize=g.compact==='overview'?12:g.compact?11:n.sub?.length>34?12:14;
      const textWidth=(n.projection?Math.min(...projectionWidths(n)):n.w)-16;
      const lines=wrapLabel(n.label,size,textWidth),subs=n.sub?wrapLabel(n.sub,subSize,textWidth):[];
      const formulaSize=n.formulaSize??(g.compact?11:14),formulas=n.formula?[n.formula]:[];
      const formulaHeight=formulas.length?4+formulas.length*formulaSize*1.15:0;
      const heads=(n.headLines||[]).flatMap(line=>wrapLabel(line,11,textWidth));
      const headHeight=heads.length?10+heads.length*14:0;
      const textHeight=lines.length*size*1.15+formulaHeight+(subs.length?4+subs.length*subSize*1.15:0)+headHeight+(n.tokenStrip||n.poolCells?28:0);
      return {n,size,subSize,lines,subs,formulaSize,formulas,formulaHeight,heads,headHeight,textHeight,requiredHeight:textHeight+12};
    });
    const stretch=Math.max(g.compact?1:1.2,...layouts.map(item=>item.requiredHeight/item.n.h));
    const height=Math.ceil(g.height*stretch);
    return {g,layouts,stretch,height};
  }
  // Compare the actual extent of the blocks, excluding external annotations.
  // Raw graph.height predates label wrapping, connector layout and compaction.
  function blockExtent({g,stretch,height}){
    const top=Math.min(...g.nodes.map(n=>n.y))*stretch;
    const end=Math.max(...g.nodes.map(n=>n.y+n.h))*stretch;
    return {width:g.width,top,span:end-top,bottom:height-end};
  }
  function comparisonFrame(graphs){
    const extents=graphs.map(graph=>blockExtent(svgLayout(graph)));
    const max=key=>Math.max(...extents.map(e=>e[key]));
    return {width:max('width'),top:max('top'),span:max('span'),bottom:max('bottom')};
  }
  function svg(source) {
    const layout=svgLayout(source);
    const {layouts,stretch}=layout;
    let {g,height}=layout;
    let origin=0;
    if(g.pairComparison&&g.pairFrame){
      const frame=g.pairFrame,bounds=blockExtent(layout);
      origin=bounds.top-frame.top;
      height=Math.ceil(frame.top+frame.span+frame.bottom);
      if(frame.span>bounds.span){
        g=compactVertical(g,(frame.span-bounds.span)/stretch);
        layouts.forEach((item,i)=>{item.n=g.nodes[i];});
      }
    }
    const junctions=g.shapes.filter(shape=>shape.includes('class="sum"')).map(shape=>({x:Number(shape.match(/cx="([\d.]+)"/)[1]),y:Number(shape.match(/cy="([\d.]+)"/)[1])}));
    const scaledShapes=g.shapes.map(shape=>shape.includes('class="sum"')
      ? shape.replace(/\bcy="([\d.]+)"/g,(_,value)=>`cy="${Number(value)*stretch}"`).replace(/\by="([\d.]+)"/g,(_,value)=>`y="${(Number(value)-5)*stretch+5}"`)
      : shape.replace(/\b(y|height)="([\d.]+)"/g,(_,key,value)=>`${key}="${Number(value)*stretch}"`)
    );
    const frames=scaledShapes.filter(shape=>!shape.includes('class="sum"')).join('');
    const sums=scaledShapes.filter(shape=>shape.includes('class="sum"')).map((shape,index)=>shape.replace('class="sum"',`class="sum" data-junction="${index}"`)).join('');
    const streams=g.streams.map((stream,index)=>{
      const {x,width}=stream,top=stream.start*stretch,bottom=stream.end*stretch,left=x-width/2;
      const ripples=[];
      for(let y=top-96;y<bottom+96;y+=96){
        ripples.push(`<path d="M ${left-4} ${y} C ${left+width*.22} ${y-6} ${left+width*.35} ${y+8} ${x} ${y+3} S ${left+width*.78} ${y-2} ${left+width+4} ${y+4}"/>`);
      }
      const currents=[-13,0,13].map((dx,i)=>`<path class="stream-current current-${i}" d="M ${x+dx} ${top} C ${x+dx-7} ${top+(bottom-top)/3} ${x+dx+7} ${top+2*(bottom-top)/3} ${x+dx} ${bottom}"/>`).join('');
      const shape=`<rect x="${left}" y="${top}" width="${width}" height="${bottom-top}"/>`;
      return `<g class="residual-stream" data-stream-index="${index}"><defs><clipPath id="stream-clip-${index}">${shape}</clipPath></defs><rect class="stream-bed" x="${left}" y="${top}" width="${width}" height="${bottom-top}" fill="#edbc98"/><g clip-path="url(#stream-clip-${index})" aria-hidden="true"><g class="stream-ripples">${ripples.join('')}</g>${currents}</g>${stream.label===false?'':`<text class="stream-label" text-anchor="middle" transform="translate(${stream.labelX??left-17} ${(top+bottom)/2}) rotate(-90)">Residual stream</text>`}</g>`;
    }).join('');
    const nodes=layouts.map(({n,size,subSize,lines,subs,formulaSize,formulas,formulaHeight,heads,headHeight,textHeight})=>{
      // In Diff, a changed operation takes precedence over its category color.
      const tone=g.pairComparison&&n.changed?'blue':nodeTone(n);
      if(n.moduleStrip){
        const {from,types,range,title}=n.moduleStrip;
        const y=(n.y+n.h/2)*stretch,x=n.x+106,step=(n.w-109)/types.length;
        const cells=types.map((type,i)=>{
          const [label,fill,ink]=type==='GA'?['GQA','#e6e4fa','#514997']:type==='MoE'?['MoE','#deedf9','#1e5986']:['M2','#e4f1dd','#38652e'];
          return `<g data-hybrid-cell="${from+i}"><rect x="${x+i*step}" y="${y-16}" width="${step-3}" height="32" rx="4" fill="${fill}"/><text x="${x+(i+.5)*step-1.5}" y="${y+4}" font-size="12" font-weight="600" text-anchor="middle" fill="${ink}">${label}</text></g>`;
        }).join('');
        return `<g class="hybrid-run" data-node="${n.id}"><title>${types.map(t=>t==='GA'?'GQA':t==='MoE'?'LatentMoE':t).join(' → ')}</title><rect x="${n.x}" y="${n.y*stretch}" width="${n.w}" height="${n.h*stretch}" rx="7" fill="#fff" stroke="#c7d6df"/><text x="${n.x+52}" y="${y+(title?-3:5)}" text-anchor="middle" font-size="14" font-weight="600" fill="#304760">${range}</text>${title?`<text x="${n.x+52}" y="${y+15}" text-anchor="middle" font-size="13" fill="#496984">${title}</text>`:''}${cells}</g>`;
      }
      if(n.foldedPair){
        const y=n.y*stretch,h=n.h*stretch;
        if(n.pairStart!=null){
          const half=(n.w-34)/2;
          const parts=['Mamba-2','LatentMoE'].map((name,j)=>{
            const x=n.x+j*(half+34);
            return `<g data-hybrid-cell="${n.pairStart+j}"><rect x="${x}" y="${y}" width="${half}" height="${h}" rx="6" fill="#faf3eb" stroke="#d3ad8f"/><text x="${x+half/2}" y="${y+h/2+5}" text-anchor="middle" font-size="16" fill="#775137">${name}</text></g>`;
          }).join('');
          return `<g class="hybrid-run folded-pair" data-node="${n.id}"><title>Two consecutive updates with independent rmsnorm and skip connections</title>${parts}<text x="${n.x+n.w/2}" y="${y+h/2+6}" font-size="19" text-anchor="middle" fill="#96613b">→</text></g>`;
        }
        return `<g class="folded-pair" data-node="${n.id}"><title>Two consecutive pre-norm updates with separate skips</title><rect x="${n.x}" y="${y}" width="${n.w}" height="${h}" rx="7" fill="#faf3eb" stroke="#d3ad8f"/><text x="${n.x+n.w/2}" y="${y+h/2+5}" text-anchor="middle" font-size="16" fill="#775137">${escape(n.label)}</text></g>`;
      }
      if(n.mogeGrid)return mogeGrid(n,stretch);
      if(n.expertBiasTable){
        const y=n.y*stretch,h=n.h*stretch,x=n.x,w=n.w,rows=[['Expert 1','b_1'],['Expert 2','b_2'],['...','...'],['Expert '+n.expertBiasTable.experts,'b_E']];
        const click=n.detail?` role="button" tabindex="0" data-detail="${escape(n.detail)}" aria-label="Explore ${escape(n.expertBiasTable.footer)}"`:'';
        const rowY=i=>y+h*(.34+i*.13);
        return `<g class="node gate expert-bias-table" data-node="${n.id}" data-tone="green"${click}><title>Per-expert stored selection offsets, not example numerical probabilities</title><rect x="${x}" y="${y}" width="${w}" height="${h}" rx="6"/><text x="${x+w/2}" y="${y+h*.15}" text-anchor="middle" style="font-size:15px;font-weight:600">Expert bias table</text><path d="M ${x+8} ${y+h*.22} H ${x+w-8} M ${x+w*.64} ${y+h*.22} V ${y+h*.8}" fill="none" stroke="#7db38e"/>${rows.map(([label,value],i)=>`<text x="${x+12}" y="${rowY(i)}" style="font-size:13px">${escape(label)}</text><text x="${x+w*.81}" y="${rowY(i)}" text-anchor="middle" style="font-size:13px">${value}</text>`).join('')}<text x="${x+w/2}" y="${y+h*.92}" text-anchor="middle" style="font-size:11px">${escape(n.expertBiasTable.footer)}</text></g>`;
      }
      if(n.circuit){
        const top=n.y*stretch,bottom=(n.y+n.h)*stretch,cx=n.circuit.portX,gap=24,w=(n.w-gap)/2,boxY=top+56,boxH=bottom-top-88;
        const lanes=(n.circuit.choices||['SWA','GA']).map((route,i)=>{
          const x=n.x+i*(w+gap),mid=x+w/2,on=route===n.circuit.route;
          const switchY=top+28,joinY=bottom-16;
          const wires=`<path class="circuit-wire" d="M ${cx} ${top+12} L ${mid} ${top+12} L ${mid} ${switchY-7}"/><path class="circuit-switch" d="M ${mid} ${switchY-7} L ${mid+(on?0:12)} ${switchY+7}"/><path class="circuit-wire" d="M ${mid} ${switchY+7} L ${mid} ${boxY}"/><path class="circuit-wire circuit-output" d="M ${mid} ${boxY+boxH} L ${mid} ${joinY} L ${cx} ${joinY}"/>`;
          const ffn=n.circuit.kind==='ffn',kind=ffn?'ffn':'attention',label=n.circuit.routeLabels?.[route]||route;
          const detail=n.circuit.routeDetails?.[route]||n.detail;
          const pulses=wires.replace(/class="[^"]+"/g,'class="circuit-pulse"');
          return `<g class="module-route ${kind}-route ${on?'route-on':'route-off'}" data-${kind}-route="${route}" data-route-state="${on?'on':'off'}"${detail?` role="button" tabindex="0" data-detail="${escape(detail)}" aria-label="Explore ${escape(label)}${ffn?'':' attention'}"`:''}><title>${label} · ${on?'ON':'OFF'} · selected by the layer schedule</title>${wires}${pulses}<circle class="circuit-contact" cx="${mid}" cy="${switchY-7}" r="2.5"/><circle class="circuit-contact" cx="${mid}" cy="${switchY+7}" r="2.5"/><text class="circuit-state" x="${mid+19}" y="${switchY+4}">${on?'ON':'OFF'}</text><rect class="circuit-box" x="${x}" y="${boxY}" width="${w}" height="${boxH}" rx="6"/>${ffn?ffnCircuitBody(n.circuit,route,x,boxY,w):attentionCircuitBody(n.circuit,route,x,boxY,w)}</g>`;
        }).join('');
        const shared=`<path class="circuit-wire circuit-common" d="M ${cx} ${top} L ${cx} ${top+12} M ${cx} ${bottom-16} L ${cx} ${bottom}"/>`;
        return `<g class="module-circuit ${n.circuit.kind==='ffn'?'ffn':'attention'}-circuit" data-node="${escape(n.id)}" data-tone="${tone}" data-selected-route="${n.circuit.route}"><title>${escape(n.circuit.label)} · ${escape(n.circuit.sub)}</title>${lanes}${shared}</g>`;
      }
      const classes=['node',n.depthQuery?'depth-query':'',tone==='red'?'fused-projection':'',n.changed?'changed':'',tone==='blue'?'change-blue':'',n.unknown?'unknown':'',n.inactive?'inactive':'',n.activation&&tone==='purple'?'activation':'',n.fixedScale&&tone==='purple'?'fixed-scale':'',n.learnedScale&&tone==='green'?'learned-scale':'',n.normalization&&tone==='green'?'normalization':'',n.gate&&tone==='green'?'gate':''].filter(Boolean).join(' ');
      const interactive=n.detail?` role="button" tabindex="0" data-detail="${escape(n.detail)}"${n.attentionRoute?` data-attention-route="${escape(n.attentionRoute)}"`:''} aria-label="Explore ${escape(n.label)}"`:'';
      const y=n.y*stretch,h=n.h*stretch,top=y+(h-textHeight)/2;
      if(n.maskThumbnail)return `<g class="mask-thumbnail" data-node="${escape(n.id)}" data-mask-preview="${escape(n.label)}">${maskThumbnail(n,y,h)}</g>`;
      const mathAttrs=n.labelTex&&lines.length===1?` data-math-equation data-label-tex="${escape(n.labelTex)}" data-math-height="${h-(subs.length?subSize*1.2+9:8)}"`:'';
      const label=lines.map((line,i)=>`<text${mathAttrs} x="${n.x+n.w/2}" y="${top+size*.95+i*size*1.15}" text-anchor="middle" data-math-width="${n.w-18}" style="font-size:${size}px">${escape(line)}</text>`).join('');
      const formula=formulas.map((line,i)=>`<text class="norm-formula" x="${n.x+n.w/2}" y="${top+lines.length*size*1.15+4+formulaSize*.95+i*formulaSize*1.15}" text-anchor="middle" data-math-width="${n.w-18}" style="font-size:${formulaSize}px">${escape(line)}</text>`).join('');
      const sub=n.queryBadge?`<g class="dq-node"><title>${escape(n.sub)}</title><rect x="${n.x+10}" y="${y+h/2+3}" width="${n.w-20}" height="${h/2-10}" rx="4"/><text x="${n.x+n.w/2}" y="${y+h*.75+3}" class="sub" text-anchor="middle" style="font-size:13px">${escape(n.queryBadge)}</text></g>`:subs.map((line,i)=>`<text class="sub"${n.sublayerOffset!=null?` data-sublayer-offset="${n.sublayerOffset}"`:''} x="${n.x+n.w/2}" y="${top+lines.length*size*1.15+formulaHeight+4+subSize*.95+i*subSize*1.15}" text-anchor="middle" data-math-width="${n.w-18}" style="font-size:${subSize}px">${escape(line)}</text>`).join('');
      const headText=heads.map((line,i)=>`<text class="sub attention-head-setting" x="${n.x+n.w/2}" y="${top+textHeight-headHeight+20+i*14}" text-anchor="middle" style="font-size:11px">${escape(line)}</text>`).join('');
      const direction=projectionDirection(n.projection);
      const shape=(dx,dy,extrusion=false)=>{
        if(!n.projection||direction==='same')return `<rect${extrusion?' class="extrusion"':''} x="${n.x+dx}" y="${y+dy}" width="${n.w}" height="${h}" rx="6"/>`;
        const widths=projectionWidths(n),cx=n.x+n.w/2+dx;
        const points=widths.map((w,i)=>[cx-w/2,y+dy+h*i/(widths.length-1)])
          .concat(widths.map((w,i)=>[cx+w/2,y+dy+h*i/(widths.length-1)]).reverse());
        return `<polygon class="projection-shape${extrusion?' extrusion':''}" points="${points.map(p=>p.join(',')).join(' ')}"/>`;
      };
      const projectionAttrs=n.projection?` data-projection="${direction}" data-widths="${n.projection.widths.join(',')}"`:n.projectionUnknown?' data-projection="unknown"':'';
      const title=n.projection?`<title>${escape(n.label)} · ${escape(n.dimensionLabel)} channels; ${escape(n.tensorIO||'')} · token count unchanged. Shape widths are schematic.</title>`:n.projectionUnknown?`<title>${escape(n.projectionUnknown)}</title>`:'';
      const strip=n.tokenStrip?glmTokenStrip(n,top+textHeight-22):n.poolCells?glmPoolStrip(n,top+textHeight-22):'';
      return `<g class="${classes}" data-node="${escape(n.id)}" data-tone="${tone}"${projectionAttrs}${interactive}>${title}${shape(4,4,true)}${shape(0,0)}${n.attentionMask?maskDiagram(n,y,h):label+formula+sub+headText+strip}</g>`;
    }).join('');
    const edges=g.edges.map((e,index)=>{
      // Move side ports from the old rectangle border onto the tapered boundary.
      const commands=[...e.d.matchAll(/([MLCQ])([^MLCQ]+)/g)];
      const dock=(x,y)=>{
        const n=g.nodes.find(n=>n.projection&&y>=n.y&&y<=n.y+n.h&&(Math.abs(x-n.x)<.01||Math.abs(x-n.x-n.w)<.01));
        if(!n)return [x,y];
        const widths=projectionWidths(n),u=(y-n.y)/n.h*(widths.length-1),i=Math.min(widths.length-2,Math.floor(u));
        const width=widths[i]+(widths[i+1]-widths[i])*(u-i);
        return [n.x+n.w/2+(x<n.x+n.w/2?-width/2:width/2),y];
      };
      let commandIndex=0;
      const d=e.d.replace(/([MLCQ])([^MLCQ]+)/g,(_,command,coordinates)=>{
        const values=coordinates.match(/-?\d*\.?\d+/g).map(Number);
        if(commandIndex===0)[values[0],values[1]]=dock(values[0],values[1]);
        if(commandIndex===commands.length-1){const i=values.length-2;[values[i],values[i+1]]=dock(values[i],values[i+1]);}
        commandIndex++;
        for(let i=1;i<values.length;i+=2){
          const junction=junctions.find(sum=>sum.x===values[i-1] && Math.abs(Math.abs(values[i]-sum.y)-12)<1e-6);
          values[i]=junction?junction.y*stretch+values[i]-junction.y:values[i]*stretch;
        }
        return `${command} ${values.join(' ')} `;
      });
      if(e.flow){
        const tone=e.tone || 'orange';
        let contacts='';
        if(e.taps){
          const writing=e.flow==='write',points=[...d.matchAll(/[ML] ([\d.]+) ([\d.]+)/g)];
          const ports=(writing?points.slice(-e.taps):points.slice(0,e.taps)).sort((a,b)=>+a[1]-b[1]);
          contacts=ports.map(([,x,y],i)=>writing
            ? `<path data-stream-port="${i}" transform="translate(${x} ${y})" d="M 0 0 L 10 -6 L 10 6 Z" fill="#a45428"/>`
            : `<circle data-stream-port="${i}" cx="${x}" cy="${y}" r="4.5" stroke="white" stroke-width="1.25" fill="${tone==='blue'?'#426e93':'#984f2a'}"/>`).join('');
        }
        const marker=e.taps&&e.flow==='write'?'':` marker-end="url(#stream-arrow-${tone})"`;
        return `<g class="stream-branch ${tone}" data-edge="${index}" data-flow="${escape(e.flow)}"><path class="stream-branch-bed" d="${d}"${marker}/><path class="stream-branch-current" d="${d}" aria-hidden="true"/>${contacts}</g>`;
      }
      const routing=e.routingRole?` routing-${e.routingRole}`:'';
      const read=e.inklingRead?` data-inkling-read="${e.inklingRead}"`:'';
      const marker=e.routingRole||read?`stream-arrow-${e.routingRole==='weight'||e.inklingRead==='cross-loop'?'green':'blue'}`:'flow-arrow';
      return `<path class="${e.residual?'residual':'connector'}${e.changed?' changed':''}${e.inactive?' inactive':''}${routing}" data-edge="${index}"${read} d="${d}"${e.dashed||e.inactive?' stroke-dasharray="4 5"':''} marker-end="url(#${marker})"/>`;
    }).join('');
    const annotations=g.texts.map(t=>{
      const size=(t.size || 10)*1.5;
      const frames=g.shapes.filter(s=>s.includes('class="frame"')).map(s=>({x:+s.match(/\bx="([\d.]+)"/)[1],y:+s.match(/\by="([\d.]+)"/)[1],w:+s.match(/width="([\d.]+)"/)[1]}));
      const block=/block|layer|ENCODER|DECODER|Representative/i.test(t.text)?frames.findIndex(f=>t.x>=f.x&&t.x<=f.x+f.w&&t.y>=f.y-10&&t.y<=f.y+35):-1;
      const neighbors=g.texts.filter(other=>other!==t && Math.abs(other.y-t.y)<20);
      const width=t.width || Math.max(80,Math.min(2*Math.min(t.x-12,g.width-t.x-12),...neighbors.map(other=>Math.abs(other.x-t.x)-24)));
      const lines=wrapLabel(t.text,size,width);
      return lines.map((line,i)=>`<text${t.labelTex&&lines.length===1?` data-math-equation data-label-tex="${escape(t.labelTex)}"`:''} class="${t.size>=13?'caption-label':'annotation'}${t.changed?' changed':''}"${block>=0?` data-forward-block="${block}" data-forward-line="${i}"`:''} x="${t.x}" y="${t.y*stretch+(i-(lines.length-1)/2)*size*1.25}" text-anchor="${t.anchor || 'middle'}" style="font-size:${size}px">${escape(line)}</text>`).join('');
    }).join('');
    const streamMarkers=Object.entries({orange:'#bd7249',blue:'#608db6',green:'#639477'}).map(([tone,color])=>`<marker id="stream-arrow-${tone}" markerUnits="userSpaceOnUse" markerWidth="10" markerHeight="12" refX="9" refY="6" orient="auto"><path d="M0 0 L10 6 L0 12 Z" fill="${color}"/></marker>`).join('');
    return `<svg xmlns="http://www.w3.org/2000/svg" width="${g.width}" height="${height}" viewBox="0 ${origin} ${g.width} ${height}" role="group" aria-labelledby="diagram-title diagram-desc"><title id="diagram-title">${escape(g.title)}</title><desc id="diagram-desc">${escape(g.description || g.note)}</desc><defs><marker id="flow-arrow" markerWidth="7" markerHeight="7" refX="6" refY="3.5" orient="auto"><path d="M0 0 L7 3.5 L0 7" fill="#83949c"/></marker>${streamMarkers}</defs>${frames}${streams}${edges}${sums}${nodes}${annotations}</svg>`;
  }
  return {mogeRoute,ultraRoute,escape,labels,differences,comparisonRows,initialState,reduce,timeline,stageProfile,resolvedProfile,layerDescription,attentionMaskCells,attentionHeadSpec,attentionHeadLines,beam2ActivationSphere,beam2WeightOptimizationGraph,buildGraph,withAttentionCircuit,withFFNCircuit,nodeTone,projectionDirection,projectionWidths,comparisonFrame,svg};
});
