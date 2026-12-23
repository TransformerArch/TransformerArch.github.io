/* Project the existing, verified schedules onto a small number of visible stages.
 * All module actions open the full graphs. No second model or inference path. */
(function(root,factory){
  if(typeof module==='object'&&module.exports)module.exports=factory();
  else root.ModelFlowOverview=factory();
})(typeof window==='undefined'?globalThis:window,function(){
  'use strict';
  const supported=new Set(['glm54','inkling2mini','inkling2','kimik3','kimik31','qwen4max']);
  const ink='#32465a',blue='#296699',warm='#a85827',green='#2c765d';
  const esc=s=>String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));

  const marker=(key,color)=>`<marker id="outline-${key}" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0L8 4L0 8Z" fill="${color}"/></marker>`;
  const tones={base:['#fffdfa','#a2aeb9',ink],read:['#eaf3fc','#80a7cb',blue],sum:['#fff0df','#d89663',warm],gate:['#e7f6ed','#7eb39c',green],activation:['#f3eaff','#b08bd5','#663594']};
  function scene(title,h,parts){
    return `<svg class="flow-outline" xmlns="http://www.w3.org/2000/svg" width="480" height="${h}" viewBox="0 0 480 ${h}" role="group" aria-label="${esc(title)}"><defs>${Object.entries(tones).map(([key,t])=>marker(key,t[2])).join('')}</defs>${parts.join('')}</svg>`;
  }
  function line(d,tone='base',dashed=false){
    return `<path d="${d}" fill="none" stroke="${tones[tone][2]}" stroke-width="1.9" ${dashed?'stroke-dasharray="5 4"':''} stroke-linejoin="round" marker-end="url(#outline-${tone})"/>`;
  }
  function txt(x,y,s,size=16,color=ink,weight=600){
    return `<text x="${x}" y="${y}" text-anchor="middle" font-size="${size}" fill="${color}" font-weight="${weight}">${esc(s)}</text>`;
  }
  function box(x,y,w,h,label,sub='',tone='base',detail='',id=''){
    const [fill,stroke,color]=tones[tone],cx=x+w/2,cy=y+h/2;
    const action=detail?` role="button" tabindex="0" data-detail="${detail}" aria-label="Explore ${esc(label+' '+sub)}"`:'';
    return `<g class="flow-box"${id?` data-node="${id}"`:''}${action}><rect x="${x}" y="${y}" width="${w}" height="${h}" rx="9" fill="${fill}" stroke="${stroke}" stroke-width="1.5"/>${txt(cx,cy+(sub?-3:6),label,17,color,650)}${sub?txt(cx,cy+17,sub,14,color,500):''}</g>`;
  }
  function band(x,y,w,h,text){
    return `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="14" stroke="#a5b9ce" stroke-dasharray="5 4" fill="#f6f9fc"/>`+txt(x+w/2,y+23,text,15,blue);
  }
  function stageBox(start,x,y,w,h,label,sub,id,tone='read'){
    return box(x,y,w,h,label,sub,tone,'',id).replace('class="flow-box"',
      `class="flow-box" role="button" tabindex="0" aria-label="Select ${esc(label+' '+sub)}" data-flow-start="${start}"`);
  }
  // Thinking Machines, Looping design, and Goodfire Figs. 1–3 (HTML).
  // Solid paths show depth sources. Dashed paths carry the two previous sums
  // to a separate attention read at each receiver, before its message gate.
  function mini(demoGroup){
    const demo=Number.isInteger(demoGroup);
    const stage=(i,x,y,w,h,name,sub,tone='read')=>{
      const svg=stageBox(i*6,x,y,w,h,name,sub,'group'+i,tone);
      return demo?svg.replace('data-flow-start="'+i*6+'"','data-depth-demo-step="'+i*12+'" aria-pressed="'+(i===demoGroup)+'"'):svg;
    };
    const depth=(d,target)=>`<g data-depth-to="${target}" opacity="${demo&&demoGroup!==target ? .48 : 1}">${line(d,'read')}</g>`;
    const items=[
      line('M8 14 H50','read'),txt(147,19,'Depth-wise AttnRes',16,blue,700),
      txt(147,39,'Current pass',14,ink,500),
      line('M248 14 H290','gate',true),txt(386,19,'Cross-loop attention',16,green,700),
      txt(386,39,'Previous pass',14,ink,500),
      '<g transform="translate(0 53)">',
      box(49,4,158,46,'Embedding','','base'),line('M207 27 H256','read'),
      stage(0,257,4,174,46,'Prelude','Layers 1–6','base'),
      line('M128 50 V64','read'),line('M344 50 V64','read'),
      box(50,65,380,32,'Shared sources · embedding and prelude','','read'),
      line('M50 81 H22 V496 H97','read'),line('M430 81 H458 V496 H383','read'),
      txt(240,119,'Same weights across all three passes',15,ink)];
    for(let pass=1;pass<=3;pass++){
      const y=132+(pass-1)*110,g=pass*2-1;
      items.push(band(37,y-6,406,66,''),txt(240,y+19,'Pass '+pass,15,ink),
        stage(g,43,y,161,54,'Core A · L7–12','1 AttnRes block'),
        depth(`M204 ${y+35} H275`,g+1),
        stage(g+1,276,y,161,54,'Core B · L13–18','1 AttnRes block'),
        depth(`M22 ${y+27} H42`,g),depth(`M458 ${y+27} H438`,g+1));
      if(pass===3)continue;
      // Four independent arrows. The paths cross without a junction.
      for(const [from,to,x1,x2] of [['A','A',96,96],['B','B',384,384],['A','B',162,318],['B','A',318,162]]){
        const d=`M${x1} ${y+54} C${x1} ${y+83} ${x2} ${y+81} ${x2} ${y+109}`;
        items.push(`<g data-message-from="${pass}${from}" data-message-to="${pass+1}${to}" opacity="${demo&&demoGroup!==g+(to==='A'?2:3) ? .48 : 1}"><title>Cross-loop attention · Pass ${pass} Core ${from} sum available to pass ${pass+1} Core ${to}</title>${line(d,'gate',true)}</g>`);
      }
    }
    items.push(txt(240,431,'Pass 3 sums',14,blue),
      depth('M129 406 V461',7),depth('M351 406 V461',7),
      stage(7,98,462,284,67,'Coda · layers 19–24','Read embedding, prelude, A₃ and B₃','base'),
      line('M240 529 V546','read'),
      box(51,547,378,49,'Final depth read','Embedding · prelude · A₃ · B₃ · coda','read'),'</g>');
    const svg=scene('Inkling 2 Mini. Core A and Core B are each one six-layer AttnRes block. Solid blue shows depth-wise AttnRes within a pass. Dashed green shows cross-loop attention to both previous block sums. The coda reads both pass 3 sums and the original sources.',653,items);
    return demo?svg.replaceAll('outline-','appendix-outline-'):svg;
  }

  // The skips here span whole passes. The dashed link denotes KV / index reuse.
  function glm(){
    const items=['<rect x="16" y="77" width="448" height="544" rx="14" fill="#f6f9fc"/>',
      box(94,7,250,48,'Prelude  ·  26 layers','','base','loop-schedule','prelude'),
      line('M96 153 H85 Q75 141 65 153 H42 V419 H65 Q75 407 85 419 H95','read',true),
      `<g transform="translate(28 285) rotate(-90)">${txt(0,0,'Sparse KV + indices',14,blue)}</g>`];
    for(let pass=1;pass<=2;pass++){
      const y=126+(pass-1)*266,entry=pass===1?55:y-72;
      items.push(
        line(`M219 ${entry} V${y-59} H75 V${y+169} H100`,'gate'),
        line(`M219 ${y-59} H194 V${y-1}`),
        line(`M219 ${y-59} H390 V${y-1}`,'gate'),
        txt(58,y-33,pass===1?'x₀':'x₁',17,green),
        `<rect x="344" y="${y-39}" width="92" height="21" fill="#f6f9fc"/>`,
        txt(390,y-24,'Gate input',14,green),
        // Only the attention/MoE pair repeats. Gate inputs bypass the whole stack.
        `<g data-core-pass="${pass}" role="group" aria-label="Pass ${pass}, 28 layers of sparse MLA and MoE">`,
        `<rect x="85" y="${y-13}" width="217" height="139" rx="12" fill="none" stroke="${blue}" stroke-width="1.6" stroke-dasharray="5 4"/>`,
        `<rect x="99" y="${y-25}" width="64" height="22" fill="#f6f9fc"/>`,
        txt(131,y-8,`Pass ${pass}`,15,blue,700),
        `<rect x="231" y="${y-26}" width="56" height="24" rx="6" fill="${blue}"/>`,
        txt(259,y-8,'×28',17,'#fff',700),
        box(96,y,195,54,'Sparse MLA',pass===1?'1 index + 3 reuse':'Two banks · reuse IDs',pass===1?'read':'sum',pass===1?'glm-pass1':'attention','attention'+pass),
        line(`M194 ${y+54} V${y+75}`),box(96,y+76,195,40,'MoE','','base','moe','mlp'+pass),
        '</g>',
        line(`M194 ${y+116} V${y+141}`),txt(217,y+139,pass===1?'h₁':'h₂',14),
        box(332,y,116,34,'rmsnorm','','gate','residual-gate','gate-norm'+pass),
        line(`M390 ${y+34} V${y+51}`,'gate'),
        box(332,y+52,116,34,'Linear '+pass,'','gate','residual-gate','gate-linear'+pass),
        line(`M390 ${y+86} V${y+103}`,'gate'),
        box(332,y+104,116,34,'Sigmoid','','activation','residual-gate','gate-sigmoid'+pass),
        line(`M390 ${y+138} V${y+169} H338`,'gate'),txt(365,y+159,pass===1?'β₁':'β₂',15,green),
        box(101,y+142,236,52,'Damp gate '+pass,pass===1?'x₀ + β₁ * (h₁ − x₀)':'x₁ + β₂ * (h₂ − x₁)','gate','residual-gate','gate'+pass));
    }
    items.push(line('M219 586 V637'),txt(239,610,'x₂',16,green),box(94,638,250,46,'Coda  ·  24 layers','','base','loop-schedule','coda'));
    return scene('GLM-5.4. Each sigmoid gate reads the pass input. The candidate comes from all 28 layers. Pass 2 reuses pass 1 sparse KV and token IDs.',694,items);
  }
  function qwen(){
    const rails=(y,end)=>[-27,-9,9,27].map(dx=>line(`M${306+dx} ${y} V${end}`,'sum')).join('');
    const items=[band(144,181,324,339,''),txt(210,166,'4 streams',15,warm),
      txt(68,398,'Repeat',15,blue),txt(68,421,'3 + 1',16,blue),
      box(148,5,184,43,'Input tokens','','base','','tokens'),
      line('M240 48 V70 H306 V91'),line('M240 70 H68 V279','sum'),
      box(174,92,264,43,'Token embedding','','base','','embed'),rails(135,202),
      box(5,280,126,59,'N-gram','Layer 2 only','sum','ngram','ngram'),line('M131 310 H164','sum')];
    for(let l=1;l<=4;l++){
      const y=203+(l-1)*82;
      items.push(stageBox(l+1,165,y,282,49,'Layer '+l+' · '+(l===4?'QSA':'GDN')+' + MoE','','layer'+l,l===4?'read':'base'));
      if(l<4)items.push(rails(y+49,y+81));
    }
    items.push(rails(498,563),box(165,564,282,46,'Final GR read','','gate','qwen-gr','read-head'),
      line('M306 610 V644'),box(165,645,282,43,'Prediction head','','base','','head'),
      line('M333 538 H68 V640','sum'),box(8,641,120,47,'MTP','','base','','mtp'));
    return scene('Qwen 4 Max. Three Gated DeltaNet layers and one sparse attention layer. N-grams enter only at layer 2 of the first group.',698,items);
  }

  // Spatial order follows the actual inventory. Every cell opens that layer.
  function stack(id,inventory,top){
    const kimi=id==='kimik3'||id==='kimik31';
    const rows=top.groups.map(g=>{
      const cells=inventory.attention.slice(g.start,g.end).map((name,k)=>{
        const index=g.start+k,wide=name==='GA'||name==='MLA'||name==='DSA';
        const description=`Layer ${index+1} · ${name} + ${inventory.ffn[index]}`;
        return `<button type="button" class="flow-cell${wide?' global':''}" title="${esc(description)}" aria-label="${esc(description)}" data-flow-start="${index}">${index+1}</button>`;
      }).join('');
      return `<div class="flow-block" data-node="group${g.index}"><strong>B${g.index+1}</strong><div style="--count:${top.blockSize}">${cells}</div><span>Σ${g.index+1}</span></div>`;
    }).join('');
    return `<div class="flow-stack"><div class="flow-stack-key"><span>${kimi?'KDA':'SWA'}</span><span>${id==='kimik31'?'Gated DSA':kimi?'Gated MLA':'Global GQA'}</span></div>
      <div class="flow-store">Embedding</div>${rows}
      <button type="button" class="flow-store" data-detail="attnres-final">Final read · input + ${top.groups.length} block sums ↗</button></div>`;
  }
  function choices(inventory,group){
    const label=inventory.applications?'Application':'Layer';
    return inventory.attention.slice(group.start,group.end).map((a,k)=>{
      const n=group.start+k,ffn=inventory.ffn[n];
      return `<button type="button" data-flow-start="${n}" aria-label="${label} ${n+1}, ${a} + ${ffn}">${n+1}<small>${a}</small></button>`;
    }).join('');
  }
  function positions(id,top){
    if(id==='glm54')return [['Prelude',0],['Pass 1',1],['Pass 2',2],['Coda',3]];
    if(id==='qwen4max')return [['GDN 1',2],['GDN 2',3],['GDN 3',4],['QSA',5]];
    return [];
  }
  function controls(id,top){
    const groups=positions(id,top);
    const buttons=groups.map(([label,start])=>`<button type="button" data-flow-start="${start}">${label}</button>`).join('');
    return `<div class="flow-strip" role="group" aria-label="Jump to stage">${buttons}</div>`;
  }
  function snapshot(id,inventory,top,event,frame){
    const layer=event?.layer??0,app=inventory.applications?.[layer];
    if(id==='glm54'){
      const phase=event.phase,pass=event.pass;
      const focus=phase==='input'?'prelude':phase==='output'?'coda':phase==='gate'?event.items?.find(i=>i.node)?.node||'gate'+pass:'attention'+pass+' mlp'+pass;
      return {focus,stage:phase==='input'?0:phase==='output'?3:pass,
        counter:phase==='input'?'Prelude · 26 layers':phase==='output'?'Coda · 24 layers':phase==='gate'?`Core pass ${pass}/2 · 28/28 complete · damp gate ${pass}`:`Core pass ${pass}/2 · layer ${layer+1}/28`,
        info:phase==='input'?'L1 and L2 each index. Groups of four start at L3.':phase==='output'?'Gate 2 feeds six groups of four layers.':phase==='gate'?'Mix the saved pass input with the output of L54.':pass===2?'Reuse sparse KV and IDs from pass 1 L'+(27+layer)+' alongside 128 local positions.':layer%4?'L'+(27+layer)+' reuses top-k IDs from L'+(27+layer-layer%4)+' with its own KV.':'L'+(27+layer)+' selects top-k IDs for this group of four.'};
    }
    if(id==='qwen4max'){
      const index=Math.min(8,frame.index);
      return {stage:index,focus:['tokens','embed ngram','layer1','layer2 ngram','layer3','layer4','layer1 layer2 layer3 layer4','read-head mtp','head'][index],
        counter:'GDN × 3 → QSA',info:['One repeating pattern · total depth undisclosed','Only layer 2 adds an N-gram lookup.','Update recurrent state.','Read the extra N-gram embedding.','Update recurrent state.','Retrieve selected context.','Repeat the four-layer pattern.','Read the four streams.','Predict the next token.'][index]};
    }
    if(app){
      const phase=app.pass?'Pass '+app.pass:app.stored<6?'Prelude':'Coda';
      return {focus:'group'+Math.floor(layer/top.blockSize),stage:layer,
        counter:`${phase} · application ${layer+1}/${inventory.n}`,info:`Stored layer ${app.stored+1} · ${inventory.attention[layer]==='GA'?'global':'local'} attention + MoE`};
    }
    const group=top.groups.find(g=>g.start<=layer&&layer<g.end);
    return {focus:'group'+group.index,stage:layer,counter:`Layer ${layer+1}/${inventory.n} · ${inventory.attention[layer]}`,
      info:event.phase==='output'?`Final read · input + ${top.groups.length} block sums`:`Block ${group.index+1} · layers ${group.start+1}–${group.end}`};
  }
  function create(id,inventory,top,sequence,{el,depth,block}){
    const map=el('flow-map'),bars=el('forward-layer-bars'),plane=el('diagram-plane'),picker=el('flow-layers');
    const diagrams={glm54:glm,inkling2mini:mini,qwen4max:qwen};
    const events=sequence?.events||[],miniModel=id==='inkling2mini',qwenModel=id==='qwen4max';
    const qwenBlocks=qwenModel?[block('qwen-gdn-block'),block('qwen-qsa-block')]:null;
    map.innerHTML=diagrams[id]?.()||stack(id,inventory,top);
    el('flow-title').textContent=miniModel?'Shared layers and messages':id==='glm54'?'Looped Transformer w/ damp gates':qwenModel?'Four-layer pattern':'Block attention residuals';
    el('flow-read').hidden=!top?.attnres;
    el('flow-depth').innerHTML='';
    el('flow-read-title').textContent='';
    picker.hidden=!miniModel;picker.innerHTML='';
    const setText=(element,text)=>{if(element.textContent!==text)element.textContent=text;};
    const steps=events.filter((e,i)=>{
      const prev=events[i-1];
      return (top?.attnres&&e.items.some(i=>i.node==='attnres1'))||!prev||prev.phase!==e.phase||prev.layer!==e.layer||prev.pass!==e.pass;
    });
    const progress=e=>(e.start+.001)/sequence.duration;
    const stops=steps.map(progress);
    let oldGroup=-1,oldFocus='',oldStage=-1,oldRead='',oldBlock=-1;
    return {
      controls:top?.attnres?'':controls(id,top),stops,
      jump(key,count){
        if(!sequence)return (key+.001)/count;
        const target=id==='glm54'?steps.find(e=>key===0?e.phase==='input':key===3?e.phase==='output':e.phase==='body'&&e.pass===key):
          steps.find(e=>e.phase==='body'&&e.layer===key);
        return target?progress(target):0;
      },
      paint(event,frame){
        const state=snapshot(id,inventory,top,event,frame);
        const label=el('flow-layer-label');
        if(top?.attnres){
          const layer=event.layer;
          // Avoid rebuilding the depth drawing between successive animation frames.
          const readKey=event.start;
          if(oldRead!==readKey){
            const read=depth.snapshot(top,event,sequence);
            const summary=depth.readoutHTML(top,event,sequence,read);
            if(el('flow-depth').innerHTML!==summary)el('flow-depth').innerHTML=summary;
            setText(el('flow-read-title'),(miniModel?read.group.label:'Block '+(read.group.index+1))+' · '+read.readName);
            if(miniModel&&oldGroup!==read.group.index)picker.innerHTML=choices(inventory,read.group);
            oldGroup=read.group.index;oldRead=readKey;
          }
          const attention=inventory.attention[layer],app=inventory.applications?.[layer];
          const where=app?'Application '+(layer+1)+' · stored layer '+(app.stored+1):'Layer '+(layer+1);
          setText(label,where+' · '+attention+' + '+(inventory.ffn[layer]==='FFN'?'dense FFN':'MoE'));
        }else if(qwenModel){
          const index=state.stage>=5?1:0;
          if(oldBlock!==index){plane.innerHTML=qwenBlocks[index];oldBlock=index;}
          setText(label,index?'QSA + MoE · fourth layer':'Gated DeltaNet + MoE · first three layers');
        }else setText(label,event.phase==='body'?'L'+(27+event.layer)+' · DSA '+(event.pass===1&&event.layer%4===0?'w/ indexer':'w/o indexer')+' + MoE':state.counter);
        if(oldFocus!==state.focus){
          const focus=state.focus.split(' ');
          for(const node of map.querySelectorAll('[data-node]')){
            const active=focus.includes(node.dataset.node);
            node.classList.toggle('is-flow-current',active);
            if(node.dataset.flowStart!=null)node.setAttribute('aria-pressed',String(active));
          }
          if(miniModel){
            for(const path of map.querySelectorAll('[data-depth-to]')){
              path.setAttribute('opacity',focus.includes('group'+path.dataset.depthTo)?'1':'0.48');
            }
            for(const path of map.querySelectorAll('[data-message-to]')){
              const [pass,core]=path.dataset.messageTo;
              const target=2*Number(pass)-(core==='A'?1:0);
              path.setAttribute('opacity',focus.includes('group'+target)?'1':'0.48');
            }
          }
          oldFocus=state.focus;
        }
        if(oldStage!==state.stage){
          const controls=top?.attnres?(miniModel?picker:map):bars;
          for(const button of controls.querySelectorAll('[data-flow-start]'))button.setAttribute('aria-pressed',String(+button.dataset.flowStart===state.stage));
          oldStage=state.stage;
        }
        return state;
      }
    };
  }
  return {supports:id=>supported.has(id),create,mini,glm,qwen,stack,snapshot,positions};
});
