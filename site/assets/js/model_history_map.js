/* The overview and zoomed views use the same dates, lab order and edges as the full-size tree. */
(function(root,factory){
  const api=factory();
  if(typeof module==='object'&&module.exports)module.exports=api;
  else root.ModelHistoryMap=api;
})(typeof window==='undefined'?globalThis:window,function(){
  'use strict';
  const esc=s=>String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
  const clamp=(x,a,b)=>Math.max(a,Math.min(b,x));
  const compactName=label=>/^Nemotron-[34] · /.test(label)?label.replace(' · ',' '):label.split(' · ')[0];
  const labNames={google:'Google',thinking:'Thinking M.',alibaba:'Qwen',zai:'Z.ai',eleutherai:'Eleuther',etc:'Other'};
  // Keep names distinct when the lab is already shown in the column heading.
  const shortName={
    pangu718:'Ultra MoE 718B',pangur:'R-72B',
    pangu2pro:'2.0 Pro',pangupro:'Pro MoE',
    hunyuanlarge:'HY Large',hy3:'HY 3.0',hy4preview:'HY 4.0 Preview',hy4:'Hy4',hy4flash:'Hy4 Flash',
    trinitylarge:'Trinity',gpt6:'GPT-6',switch:'Switch',megatron:'Megatron',scaling:'Scaling laws',
    claude4:'Opus 4',claude5:'Fable 5',maipreview1:'MAI-1 prev.',muse:'Muse Spark',museglimmer:'Glimmer',
    beam:'Beam',beam2:'Beam 2',gemini4:'Gemini 4',inkling2:'Inkling 2 S',inkling2mini:'Inkling 2 M'};
  const shortRegion={us:'US/Canada',etc:'Other'};
  const landmarks=new Set(['pangusigma','pangupro','hunyuanlarge','pangu2pro','panguultra','transformer','gpt1','gpt2','gpt3','palm','chinchilla','chatgpt','llama1','gpt4','claude1','dsv1','qwen1','mistral7b','gemini1','llama3','gpt4o','dsv3','r1','kimik2','gpt5','dsv4','glm54','beam2']);
  const textWidth=(s,size)=>Array.from(s).reduce((w,c)=>w+(/[ilI. ,·]/.test(c)?.32:/[MW@]/.test(c)?.94:/[A-Z]/.test(c)?.72:.59)*size,0);
  function fit(s,width,size){
    if(textWidth(s,size)<=width)return s;
    while(s.length&&textWidth(s+'…',size)>width)s=s.slice(0,-1);
    return s.trimEnd()+'…';
  }

  // A paper, a shared technique and a person establish different relationships.
  // Only walk editor-reviewed paths. Never infer a new edge by transitivity.
  const kinds={foundation:'Transformer origin',family:'Family',design:'Design',transfer:'Checkpoint / teacher',
    people:'Researchers',sibling:'Sibling designs',research:'Research',parallel:'Shared method',context:'Family context',chronology:'Lab order'};
  const endpoints=e=>e.fromId+'>'+e.toId;
  const pair=(a,b)=>a+'>'+b;
  function trace(data,selected){
    const direct=[],earlier=[],neighbors=new Set(),prior=new Set(),included=new Set();
    for(const path of data.historyTraces||[]){
      const end=path.indexOf(selected);
      for(let i=1;i<end;i++)included.add(pair(path[i-1],path[i]));
    }
    for(const e of data.edges){
      if(e.fromId===selected||e.toId===selected){
        direct.push(e);
        neighbors.add(e.fromId===selected?e.toId:e.fromId);
      }else if(included.has(endpoints(e))){
        earlier.push(e);prior.add(e.fromId);prior.add(e.toId);
      }
    }
    const related=new Set([...neighbors,...prior]);
    const ids=data.models.filter(m=>related.has(m.id)).sort((a,b)=>a.date.localeCompare(b.date)).map(m=>m.id);
    const papers=(data.modulePapers||[]).filter(p=>p.models.includes(selected));
    return {ids,neighbors,direct,earlier,papers,highlight:new Set([...direct,...earlier])};
  }
  const relationText=(edge,positions)=>{
    const name=id=>positions.get(id).model.label;
    return name(edge.fromId)+' · '+name(edge.toId)+' — '+kinds[edge.kind]+'. '+edge.note;
  };

  // Chronology can cross families. Only fill a gap if there is no reviewed
  // edge for this pair. Joint releases participate in both labs' sequences.
  function labPairs(models){
    const lanes=new Map(),pairs=new Map();
    for(const m of models){
      if(m.lab==='etc'||m.historyMilestone)continue;
      for(const lab of m.jointLabs||[m.lab]){
        if(!lanes.has(lab))lanes.set(lab,[]);
        lanes.get(lab).push(m);
      }
    }
    for(const lane of lanes.values()){
      const dates=new Map();
      for(const m of lane){
        if(!dates.has(m.date))dates.set(m.date,[]);
        dates.get(m.date).push(m);
      }
      let previous=[];
      for(const date of [...dates.keys()].sort()){
        const current=dates.get(date);
        for(const a of previous)for(const b of current)pairs.set(pair(a.id,b.id),[a,b]);
        previous=current;
      }
    }
    return pairs;
  }
  function catalog(source){
    const models=source.models.filter(m=>!m.historyHidden),visible=new Set(models.map(m=>m.id));
    const pairs=labPairs(models);
    const edges=source.edges.filter(e=>visible.has(e.fromId)&&visible.has(e.toId)).map(e=>{
      if(!pairs.delete(endpoints(e)))return e;
      return {...e,labOrder:true};
    });
    const release=m=>m.publicationLinks?.find(p=>p.date===m.date)?.url;
    for(const [a,b] of pairs.values()){
      if(!release(a)||!release(b))continue;
      edges.push({fromId:a.id,toId:b.id,kind:'chronology',onFocus:true,labOrder:true,
        source:release(a),also:[release(b)],
        note:`${a.label} (${a.dateLabel}) and ${b.label} (${b.dateLabel}) are consecutive releases in this lab’s timeline. This link records dates only.`});
    }
    return {...source,models,edges};
  }
  // The header and both maps use the same source records. An architecture
  // comparison, a teacher or adjacent dates alone cannot establish descent.
  function lineage(data){
    const index=new Map(data.models.map(m=>[m.id,{previous:[],next:[],labPrevious:[],labNext:[],bases:[],siblings:[],moePrior:[],moeLater:[]}]));
    const byId=new Map(data.models.map(m=>[m.id,m]));
    for(const e of data.edges){
      const a=index.get(e.fromId),b=index.get(e.toId);
      if(!a||!b)continue;
      const kind=e.lineage||(e.kind==='family'?'series':null);
      const distill=e.transferType==='distillation',init=e.transferType==='initialization';
      const prev={model:byId.get(e.fromId),kind,note:e.note,badge:distill?'Teacher':init?'Initial weights':''};
      const next={model:byId.get(e.toId),kind,note:e.note,badge:distill?'Student':init?'Initialized from this model':''};
      // A sibling edge is stored once in date order and displayed symmetrically.
      if(e.kind==='sibling'){
        a.siblings.push(next);
        b.siblings.push(prev);
        continue;
      }
      if(e.moeTopic){
        b.moePrior.push({...prev,badge:e.moeTopic});
        // Keep the lab's research thread visible across product families.
        // Cross-lab follow-ups remain available on the full history map.
        if(prev.model.lab===next.model.lab)a.moeLater.push(next);
      }
      if(e.labOrder){
        a.labNext.push({...next,kind:'lab'});
        b.labPrevious.push({...prev,kind:'lab'});
      }
      if(kind==='base')b.bases.push(prev);
      else if(kind && kind!=='design'){
        a.next.push(next);
        b.previous.push(prev);
      }
    }
    const order={series:0,flagship:1,branch:2,base:3};
    for(const {previous,next,bases,moePrior,moeLater,siblings} of index.values()){
      const byDate=(a,b)=>a.model.date.localeCompare(b.model.date);
      moePrior.sort(byDate);
      moeLater.sort(byDate);
      siblings.sort(byDate);
      if(!previous.length)previous.push(...bases);
      previous.sort((a,b)=>order[a.kind]-order[b.kind]||b.model.date.localeCompare(a.model.date));
      next.sort((a,b)=>order[a.kind]-order[b.kind]||a.model.date.localeCompare(b.model.date));
    }
    for(const e of data.edges){
      if(e.lineage!=='design')continue;
      const a=index.get(e.fromId),b=index.get(e.toId);
      if(!a||!b)continue;
      if(b.previous.every(t=>t.kind==='design'))b.previous.push({model:byId.get(e.fromId),kind:'design',note:e.note});
      if(a.next.every(t=>t.kind==='design'))a.next.push({model:byId.get(e.toId),kind:'design',note:e.note});
    }
    for(const {previous,next} of index.values()){
      if(previous[0]?.kind==='design')previous.sort((a,b)=>b.model.date.localeCompare(a.model.date));
      if(next[0]?.kind==='design')next.sort((a,b)=>a.model.date.localeCompare(b.model.date));
    }
    return index;
  }
  function lineageLinks(entry){
    if(!entry)return '';
    const side=(label,links)=>{
      const html=links.map(({model,kind,note,badge:hint})=>{
        const tags={flagship:'Meta flagship',design:'Architecture',branch:'Branch',lab:model.dateLabel};
        if(label!=='Base checkpoint')tags.base='Base model';
        const badge=hint||tags[kind];
        const reason=note||'Release order within the series.';
        return `<a href="#/models/${esc(model.id)}/" data-lineage-model="${esc(model.id)}" title="${esc(reason)}">${esc(model.label)}${badge?' <small>'+esc(badge)+'</small>':''}</a>`;
      }).join('');
      return `<span><strong>${label}</strong> ${html||'<small title="No direct link recorded in this timeline">—</small>'}</span>`;
    };
    const extra=(label,links,main)=>{
      const additional=links.filter(l=>!main.some(m=>m.model.id===l.model.id));
      return additional.length?side(label,additional):'';
    };
    const siblings=extra(kinds.sibling,entry.siblings,[]);
    const prior=extra('Earlier MoE work',entry.moePrior,entry.previous);
    const later=extra('Later MoE work',entry.moeLater,entry.next);
    const predecessor=entry.previous.length||!(siblings||prior)?side('Predecessor',entry.previous):'';
    const successor=entry.next.length||!later?side('Successor',entry.next):'';
    return predecessor+siblings+successor+prior+later
      +extra('Base checkpoint',entry.bases,entry.previous)
      +extra('Previous in lab',entry.labPrevious,[...entry.previous,...entry.bases])
      +extra('Next in lab',entry.labNext,entry.next);
  }
  function hasCoverage(m,profiles){
    if(m.historyHidden||m.selectable===false||m.detailMode==='notes')return false;
    const hasTechnicalNotes=[...m.architectureNotes||[],...m.trainingNotes||[]]
      .some(n=>n.category&&['arch','optim'].includes(n.text)&&n.children?.length);
    // A generic profile can describe anything from a passing mention to a
    // substantive account. Only explicitly reviewed exceptions qualify.
    const profile=profiles[m.profile];
    return hasTechnicalNotes&&!!((profile&&profile.kind!=='unknown')||m.historyDetailBasis);
  }
  function coverage(data){
    const region=new Map(data.labs.map(l=>[l.id,l.region]));
    const counts=Object.fromEntries(data.regions.map(r=>[r.id,0]));
    // A joint model occupies one dot even when two labs contributed.
    for(const m of data.models)if(hasCoverage(m,data.profiles))counts[region.get(m.lab)]++;
    return counts;
  }

  // Preserve the full release name, including sizes that distinguish siblings.
  // Use two balanced lines only when the longer side of the lane is too short.
  function matchName(text,room,size){
    const measure=s=>textWidth(s,1);
    let lines,units=measure(text);
    if(units*size>room){
      for(let i=1;i<text.length-1;i++){
        if(text[i]!==' ')continue;
        const pair=[text.slice(0,i),text.slice(i+1)];
        const width=Math.max(...pair.map(measure));
        if(width<units){lines=pair;units=width;}
      }
    }
    size=Math.min(size,room/units);
    return {text,lines,size,w:units*size+6};
  }

  // Reserve each lab's first name and every keyword hit before optional labels.
  // Stretch only crowded rows. Changing selection must not shuffle the matches.
  function reserveName(p,first,rows,left,width,narrow,matched){
    const size=narrow?10.5:11.5,gap=narrow?14:16;
    const room=Math.max(p.x-left,width-p.x)-16;
    const text=first?fit(compactName(p.model.label),room,size):'';
    const label=matched?matchName(p.model.label,room,size):first?{text,size,w:textWidth(text,size)+6}:null;
    const extra=label?.lines?7:0,w=label?.w;
    const sides=label?[p.x+8,p.x-8-w]:[null];
    let best;
    for(const x of sides){
      if(label&&(x<left+1||x+w>width-1))continue;
      let y=p.y;
      for(const q of rows){
        const prior=q.label?.lines?7:0;
        if(q.y+19+prior+extra<=y)continue;
        // Adjacent lab columns can be narrower than a 10px mobile hit box.
        if(narrow&&Math.abs(p.x-q.x)<10)y=Math.max(y,q.y+10.5);
        if(label&&q.x>x-8&&q.x<x+w+8)y=Math.max(y,q.y+gap+extra);
        if(!q.label)continue;
        const l=q.label.x-3,r=l+q.label.w;
        if(p.x>l-8&&p.x<r+8)y=Math.max(y,q.y+gap+prior);
        if(label&&l<x+w+3&&x<r+3)y=Math.max(y,q.y+19+prior+extra);
      }
      if(!best||y<best.y)best={x,y};
    }
    p.y=best.y;
    if(label)p.label={...label,x:best.x+3,y:p.y};
    rows.push(p);
  }

  // Zoom changes column width, never which models and connections exist.
  function project(data,layout,available,zoomed=false,selected='',matches=null){
    const narrow=available<650,small=available<460,overview=!zoomed;
    const left=small?44:54,groups=layout.regions;
    const laneCount=layout.columns.length,space=Math.max(270,Math.floor(available))-left;
    const visible=overview?laneCount:[7,5,3,2,1].find(n=>space/n>=124);
    const width=overview?left+space:Math.round(left+space/visible*laneCount);
    const header=overview?(narrow?40:117):52;
    // Reserve a usable region target even for a single lab on a phone.
    const minBand=overview?(small?51:narrow?69:88):0;
    const unit=(width-left-groups.length*minBand)/laneCount;
    // Reserve a single lab's region header, then share the remaining phone
    // width by lab count so dense regions don't need extra rows for taps.
    const singles=groups.filter(r=>r.labs.length===1).length;
    const phoneUnit=(width-left-singles*minBand)/Math.max(1,laneCount-singles);
    const byLab=small&&overview&&singles<laneCount&&groups.every(r=>r.labs.length===1||r.labs.length*phoneUnit>=minBand);
    let cursor=left;
    const regions=groups.map(r=>{
      const w=byLab?(r.labs.length===1?minBand:r.labs.length*phoneUnit):minBand+unit*r.labs.length;
      const group={...r,x:cursor,width:w};
      cursor+=w;
      return group;
    });
    const labs=regions.flatMap(r=>r.labs.map((lab,i)=>{
      const lane=r.width/r.labs.length,x=r.x+lane*i;
      const dotX=overview?x+lane/2:x+12;
      return {...lab,x,width:lane,dotX};
    }));
    const columns=new Map(labs.map(l=>[l.id,l]));
    const models=data.models.filter(m=>columns.has(m.lab)).sort((a,b)=>layout.positions[a.id].dotY-layout.positions[b.id].dotY);
    const points=[],years=[],seen=new Set();
    let offset=0;
    const gap=overview?(small?11:15):narrow?36:32;
    // Preserve chronological order across labs. Stretch dense years just enough
    // to separate adjacent releases in each column, including joint work.
    for(const yr of layout.years){
      const entries=models.filter(m=>Number(m.date.slice(0,4))===yr.year);
      const last=new Map(),rows=[];
      const pad=overview?(entries.some(m=>matches?.has(m.id))?17:10):19;
      let y=pad;
      for(const m of entries){
        const owners=m.jointLabs||[m.lab],lab=columns.get(m.lab);
        const x=owners.reduce((a,id)=>a+columns.get(id).dotX,0)/owners.length;
        const ideal=pad+(layout.positions[m.id].dotY-yr.y-72)*(overview?(small?.052:.08):.095);
        y=Math.max(y,ideal,...owners.map(id=>(last.get(id)??-gap)+gap));
        const p={id:m.id,model:m,lab,x,y:y+offset,region:lab.region};
        if(overview){
          const newest=small&&m===models.at(-1);
          reserveName(p,newest||owners.some(id=>!seen.has(id)),rows,left,width,narrow,matches?.has(m.id));
          owners.forEach(id=>seen.add(id));
          y=p.y-offset;
        }
        owners.forEach(id=>last.set(id,y));
        points.push(p);
      }
      const h=Math.max(overview?30:40,y+pad);
      years.push({year:yr.year,y:offset,height:h});offset+=h;
    }
    const scale=Math.max(1,(overview?(small?408:535):525)/Math.max(1,offset));
    for(const yr of years){yr.y=header+yr.y*scale;yr.height*=scale;}
    for(const p of points)p.y=header+p.y*scale;
    const height=Math.ceil(header+offset*scale+2);
    const positions=new Map(points.map(p=>[p.id,p]));
    const edges=data.edges.filter(e=>positions.has(e.fromId)&&positions.has(e.toId));
    const counts=coverage(data);
    for(const r of regions)r.count=counts[r.id];
    const g={matches,count:regions.reduce((sum,r)=>sum+r.count,0),trace:trace(data,selected),overview,visible,narrow,small,width,height,left,header,regions,labs,years,points,positions,edges};
    placeLabels(g,selected);
    return g;
  }

  function placeLabels(g,selected){
    const taken=[];
    for(const p of g.points)if(p.label){
      p.label.y=p.y;
      taken.push({x:p.label.x-3,y:p.y,w:p.label.w});
    }
    const rank=p=>{
      if(g.matches&&!g.matches.has(p.id))return 3;
      if(p.id===selected)return 0;
      if(g.matches||g.trace.neighbors.has(p.id))return 1;
      return landmarks.has(p.id)?2:3;
    };
    const ordered=g.points.slice().sort((a,b)=>rank(a)-rank(b));
    for(const p of ordered){
      if(p.label)continue;
      const name=compactName(p.model.label);
      if(!g.overview){
        const max=p.lab.width-(p.model.selectable===false?25:29),full=p.model.label.replace(' · ',' ');
        if(g.matches?.has(p.id)){
          p.label={...matchName(p.model.label,max,12),x:p.x+11,y:p.y};
          continue;
        }
        const nemotron=name.startsWith('Nemotron');
        const variants=[full,shortName[p.id]||name,name];
        let label=variants.find(s=>textWidth(s,11)<=max)||variants[1];
        let lines;
        if(nemotron){
          // Preserve the family and variant even on the narrowest lane.
          label=name;
          if(textWidth(label,11.5)>max){
            const split=label.includes('(2023)')?label.indexOf(' '):label.lastIndexOf(' ');
            if(split>0)lines=[label.slice(0,split),label.slice(split+1)];
          }
        }
        const size=clamp(max/textWidth(label,1),lines?12:11,13);
        p.label={text:nemotron?label:fit(label,max+.01,size),lines,x:p.x+11,y:p.y,size};
        continue;
      }
      if(rank(p)===3||(g.small&&!g.matches&&rank(p)!==0&&p.id!=='transformer'))continue;
      const size=g.narrow?10:11.5;
      const text=fit(name,Math.min(140,g.width*.31),size),w=textWidth(text,size)+6;
      for(const side of [1,-1]){
        const x=side===1?p.x+8:p.x-8-w,y=p.y;
        if(x<g.left+1||x+w>g.width-1)continue;
        if(g.points.some(q=>q!==p&&q.x>x-6&&q.x<x+w+6&&Math.abs(q.y-y)<14))continue;
        if(taken.some(b=>Math.abs(b.y-y)<17&&b.x<x+w+3&&x<b.x+b.w+3))continue;
        p.label={text,x:x+3,y,size};taken.push({x,y,w});break;
      }
    }
  }

  // Route a skipped release around the intervening dots. A straight line
  // would make a branch look like a chain, e.g. V3 → R1 → V4.
  const path=(a,b,offset=0)=>{
    // Same-day peers meet on a symmetric arc, with neither end leading.
    if(a.y===b.y)return `M${a.x} ${a.y} C${a.x} ${a.y+12} ${b.x} ${b.y+12} ${b.x} ${b.y}`;
    const bend=a.x===b.x?(b.y-a.y)*.44:Math.max(9,(b.y-a.y)*.44);
    return `M${a.x} ${a.y} C${a.x-offset} ${a.y+bend} ${b.x-offset} ${b.y-bend} ${b.x} ${b.y}`;
  };
  // The light follows the same curves as the original edges, including
  // detours around intermediate releases and normally hidden base links.
  function branchOffset(g,a,b,kind){
    const skip=a.x===b.x&&g.points.some(p=>p.x===a.x&&p.y>a.y&&p.y<b.y);
    return skip?Math.min(a.lab.width*.60,kind==='transfer'?22:15):0;
  }
  function detailPath(layout,edge,dots=Object.values(layout.positions)){
    const a=layout.positions[edge.fromId],b=layout.positions[edge.toId];
    if(a.dotY===b.dotY)return path({x:a.dotX,y:a.dotY+10},{x:b.dotX,y:b.dotY+10});
    const ax=a.dotX,ay=a.dotY+10,bx=b.dotX,by=b.dotY-10;
    const bend=Math.max(20,(by-ay)*.4);
    const skip=ax===bx&&dots.some(p=>p.dotX===ax&&p.dotY>ay&&p.dotY<by);
    const offset=skip?(edge.kind==='transfer'?25:18):0;
    return `M ${ax} ${ay} C ${ax-offset} ${ay+bend}, ${bx-offset} ${by-bend}, ${bx} ${by}`;
  }
  function zoomHeading(region,width){
    const {id,label,count}=region;
    const options=[label+' · Effective model count '+count,label+' · '+count,(shortRegion[id]||label)+' · '+count];
    return options.find(s=>textWidth(s,11)<=width-14)||'';
  }
  function svg(g,selected,previous=null,dx=0){
    const {width,height,header,left,overview}=g;
    const active=g.positions.has(selected);
    const old=id=>{const p=previous?.positions.get(id);return p&&{x:p.x+dx,y:p.y};};
    const timing='dur="360ms" calcMode="spline" keyTimes="0;1" keySplines=".2 .75 .25 1"';
    const {highlight,direct,ids}=g.trace;
    const visibleEdges=g.edges.filter(e=>!e.onFocus||highlight.has(e));
    // Draw selected paths last so a crossing cannot cover their evidence style.
    const priority=e=>direct.includes(e)?2:highlight.has(e)?1:0;
    const edges=visibleEdges.sort((a,b)=>priority(a)-priority(b)).map(e=>{
      const a=g.positions.get(e.fromId),b=g.positions.get(e.toId);
      const offset=branchOffset(g,a,b,e.kind);
      const d=path(a,b,offset);
      const x=old(a.id),y=old(b.id),cls=direct.includes(e)?' is-related':highlight.has(e)?' is-traced':'';
      return `<path class="tree-link ${esc(e.kind)}${cls}" data-connection="${esc(e.fromId)} ${esc(e.toId)}" d="${d}"><title>${esc(relationText(e,g.positions))}</title>${x&&y?`<animate attributeName="d" from="${path(x,y,offset)}" to="${d}" ${timing}/>`:''}</path>`;
    }).join('');
    const bands=g.regions.map(r=>{
      const title=r.width<143?(shortRegion[r.id]||r.label):r.label;
      const long=title+' · Effective model count '+r.count;
      const room=r.width-(r.width>=80?34:6);
      const captionText=textWidth(long,13)<=room?long:title+' · '+r.count;
      const size=Math.min(13,Math.max(9,Math.floor(room/textWidth(captionText,1))));
      const stacked=textWidth(captionText,size)>room;
      const caption=overview?`<g data-tree-region="${esc(r.id)}" role="button" tabindex="0" aria-label="Zoom near ${esc(r.label)}, effective model count ${r.count}" class="tree-region">
        <rect x="${r.x+1}" width="${r.width-2}" height="${height}" fill="var(--region-${r.id},${r.tint})"/>
        <rect class="tree-region-bar" x="${r.x+1}" width="${r.width-2}" height="38" fill="var(--region-${r.id},${r.tint})"/>
        <text x="${r.x+r.width/2-(r.width>=80?7:0)}" y="${stacked?15:24}" text-anchor="middle" font-size="${size}" font-weight="700">${stacked?esc(title)+'<tspan x="'+(r.x+r.width/2)+'" dy="14">'+r.count+'</tspan>':esc(captionText)}</text>
        ${r.width>=80?`<path d="M${r.x+r.width-21} 19h10m-5 -5v10" stroke="currentColor" stroke-width="1.6"/>`:''}</g>`:
        `<rect x="${r.x}" width="${r.width}" height="${height}" fill="var(--region-${r.id},${r.tint})"/>
        <text class="tree-region-title" text-anchor="middle" x="${r.x+r.width/2}" y="16" font-size="11" font-weight="650" fill="#586975">${esc(zoomHeading(r,r.width))}</text>`;
      return caption;
    }).join('');
    const lanes=g.labs.map(l=>{
      const max=l.width-27;
      const text=overview?(labNames[l.id]||l.label):fit(textWidth(l.label,13)>max?labNames[l.id]||l.label:l.label,max,13);
      // The dot in the heading, the vertical rule and every model share one x.
      const y=overview?header-3:34;
      const cap=`<circle class="tree-lab-cap" cx="${l.dotX}" cy="${y}" r="${overview?2.35:4}" fill="${l.color}"/>`;
      const label=overview
        ?g.narrow?'':cap+`<text class="tree-lab-label" transform="translate(${l.dotX} ${y-6}) rotate(-60)" dominant-baseline="middle" font-size="11.5">${esc(text)}</text>`
        :`<g class="tree-lab-button" tabindex="0" role="button" aria-label="Open ${esc(l.label)} in detailed view" data-tree-lab="${esc(l.id)}">
          <rect x="${l.x+1}" width="${l.width-2}" height="${header}" fill="transparent"/>${cap}
          <text x="${l.dotX+11}" y="38" font-size="13" font-weight="650">${esc(text)}</text></g>`;
      return `<path d="M${l.dotX} ${overview&&g.narrow?header:y} V${height}" stroke="${l.color}" class="tree-lane"/>${label}`;
    }).join('');
    const years=g.years.map(y=>`<path d="M${left} ${y.y} H${width}"/>`).join('');
    const axis=g.years.map(y=>`<path d="M0 ${y.y} H${left}"/><text data-through="${(y.y+y.height+2).toFixed(2)}" x="${left-8}" y="${y.y+Math.min(20,y.height/2+4)}" text-anchor="end" font-size="${g.small?10:12}">${y.year}</text>`).join('');
    const points=g.points.map((p,i)=>{
      const m=p.model,hit=overview?(g.small?5:7):12,chosen=m.id===selected;
      const previousPoint=old(m.id);
      const label=p.label;
      const labelWidth=label?Math.max(...(label.lines||[label.text]).map(line=>textWidth(line,label.size))):0;
      const hitWidth=overview?2*hit:Math.min(p.lab.width-2,hit+11+labelWidth+6);
      // Unlabelled points still need a compact outline for available notes.
      let box='';
      if(m.selectable!==false){
        const dotSize=Math.min(2*hit-1,p.lab.width-1);
        const pad=overview?3:4;
        const x=label?label.x-p.x-pad:-dotSize/2;
        const w=label?labelWidth+2*pad:dotSize;
        const h=label?(label.lines?29:overview?16:21):dotSize;
        box=`<rect class="tree-model-box" x="${x}" y="${-h/2}" width="${w}" height="${h}" rx="${label?4:2.5}"/>`;
      }
      const leftLabel=label&&label.x<p.x;
      const text=label?`<text class="tree-name" x="${leftLabel?-11:label.x-p.x}" text-anchor="${leftLabel?'end':'start'}" y="${label.lines?-2:4}" font-size="${label.size}">${label.lines?label.lines.map((l,i)=>`<tspan x="${leftLabel?-11:11}" dy="${i*13}">${esc(l)}</tspan>`).join(''):esc(label.text)}</text>`:'';
      const joint=(m.jointLabs||[]).map(lab=>`<path class="tree-joint" d="M0 0 H${g.labs.find(l=>l.id===lab).dotX-p.x}"/>`).join('');
      const radius=overview?(g.small?2.9:4):5;
      const marker=m.kind==='event'?`<rect class="tree-dot" x="-${radius}" y="-${radius}" width="${2*radius}" height="${2*radius}" rx="1" transform="rotate(45)" fill="${p.lab.color}"/>`:`<circle class="tree-dot" r="${radius}" fill="${p.lab.color}"/>`;
      const tab=chosen||(!active&&i===0)?0:-1;
      return `<g class="tree-point ${esc(m.kind)}${m.selectable===false?' timeline-only':''}${ids.includes(p.id)?' is-neighbor':''}${g.matches?.has(p.id)?' is-keyword-match':''}" role="button" tabindex="${tab}" aria-pressed="${chosen}" data-tree-model="${esc(m.id)}" aria-label="${esc(m.label+', '+p.lab.label+', '+m.dateLabel+(m.selectable===false?', timeline only':''))}" data-reveal-at="${p.y.toFixed(2)}" transform="translate(${p.x} ${p.y})">
        ${previousPoint?`<animateTransform attributeName="transform" type="translate" from="${previousPoint.x} ${previousPoint.y}" to="${p.x} ${p.y}" ${timing}/>`:''}
        ${joint}<rect class="tree-hit" x="-${hit}" y="-${hit}" width="${hitWidth}" height="${2*hit}" fill="transparent"/>
        ${box}<circle class="tree-ring" r="${radius+2.7}"/>${marker}${text}
        </g>`;
    }).join('');
    return `<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}" viewBox="0 0 ${width} ${height}" class="tree-svg${previous?' tree-zoom':''}" role="group" aria-label="Model history, ${esc(overview?'all regions':'zoomed across all regions')}, effective model count ${g.count}">
      ${bands}<g class="tree-year">${years}</g>${lanes}<g class="tree-links">${edges}</g>${points}
      <g class="tree-axis"><rect width="${left}" height="${height}" fill="#fffdfa"/><g class="tree-year">${axis}</g></g></svg>`;
  }
  function mount({win,el,data,layout,motion,select,resize,lineageIndex=lineage(data)}){
    const viewport=el('tree-window'),map=el('tree-map'),tip=el('tree-tip'),detail=el('history-scroll');
    const home=el('tree-home'),regionButton=el('tree-region'),detailButton=el('tree-detail');
    const prev=el('tree-prev-lab'),next=el('tree-next-lab');
    let selected='',zoomed=false,fullSize=false,graph,measured,matches=null,regionHeadings=[];
    const hideTip=()=>{tip.hidden=true;};
    const reduce=()=>motion.matches;
    let stopLight=null;
    const cancelLight=()=>{stopLight?.();stopLight=null;};
    if(win.LineageSpotlight)motion.addEventListener?.('change',cancelLight);
    function spotlight(id,after){
      cancelLight();
      const svg=fullSize?el('history-edges'):map.querySelector('.tree-svg');
      if(id!==selected||reduce()||!win.LineageSpotlight||!svg?.isConnected||!win.requestAnimationFrame||!win.cancelAnimationFrame)return false;
      const point=key=>{
        if(!fullSize)return graph.positions.get(key);
        const p=layout.positions[key];
        return {x:p.dotX,y:p.dotY};
      };
      const curve=pair=>{
        const edge=data.edges.find(e=>e.fromId===pair.fromId&&e.toId===pair.toId);
        if(fullSize)return detailPath(layout,edge);
        const a=point(edge.fromId),b=point(edge.toId);
        return path(a,b,branchOffset(graph,a,b,edge.kind));
      };
      stopLight=win.LineageSpotlight.play({svg,index:lineageIndex,selected:id,point,curve,win,
        complete(){stopLight=null;if(selected===id)after?.();}});
      return !!stopLight;
    }
    function toolbar(){
      home.setAttribute('aria-pressed',String(!zoomed&&!fullSize));
      map.classList.toggle('is-zoomed',zoomed&&!fullSize);
      regionButton.hidden=!zoomed;
      regionButton.textContent='Zoomed view';
      regionButton.setAttribute('aria-pressed',String(!fullSize&&zoomed));
      prev.hidden=next.hidden=fullSize||!zoomed;
      detailButton.setAttribute('aria-pressed',String(fullSize));
      viewport.hidden=fullSize;
      detail.hidden=!fullSize;
      el('tree-guide').textContent=fullSize?'Scroll across labs and down through time. Click the background to return to the full tree.':
        !zoomed?'Select a region to zoom in, or a dot to explore a model.':
        'Scroll or use the arrows to move across labs. Select a lab for details. Click the background to zoom out.';
      pinYears();
    }
    function pinYears(){
      const left=viewport.scrollLeft||0;
      map.querySelector('.tree-axis')?.setAttribute('transform','translate('+left+' 0)');
      // A region can span several screens. Center its single heading over
      // the visible columns without covering the year axis or the next region.
      regionHeadings.forEach((node,i)=>{
        const region=graph.regions[i];
        const start=Math.max(region.x,left+graph.left);
        const end=Math.min(region.x+region.width,left+measured);
        const title=zoomHeading(region,end-start);
        if(node.textContent!==title)node.textContent=title;
        if(title)node.setAttribute('x',(start+end)/2);
      });
      prev.disabled=left<1;next.disabled=left>=graph.width-measured-1;
      const first=clamp(Math.round(left/graph.labs[0].width),0,graph.labs.length-graph.visible);
      const range=zoomed&&!fullSize?' · Labs '+(first+1)+'–'+(first+graph.visible)+' of '+graph.labs.length:'';
      const label='Effective model count · '+graph.count+range;
      if(el('tree-summary').textContent!==label)el('tree-summary').textContent=label;
    }
    function pan(delta){
      const lane=graph.labs[0].width;
      const x=clamp((Math.round(viewport.scrollLeft/lane)+delta)*lane,0,graph.width-measured);
      viewport.scrollTo({left:x,behavior:reduce()?'auto':'smooth'});
    }
    prev.addEventListener('click',()=>pan(-1));
    next.addEventListener('click',()=>pan(1));
    function draw(expand,animate=false,anchor=''){
      cancelLight();
      hideTip();
      const previous=animate&&!reduce()&&!fullSize&&zoomed!==expand?graph:null;
      const oldLeft=viewport.scrollLeft||0,oldLane=graph?.labs[0].width;
      const wasZoomed=zoomed;
      fullSize=false;viewport.hidden=false;detail.hidden=true;
      zoomed=expand;
      measured=viewport.clientWidth||el('history-section').clientWidth;
      graph=project(data,layout,measured,zoomed,selected,matches);
      const lane=graph.labs[0].width;
      const target=graph.positions.get(anchor)?.lab||graph.labs.find(l=>l.id===anchor);
      const center=target?target.x+(graph.visible%2 ? .5 : 0)*lane:graph.left+oldLeft/(oldLane||lane)*lane+(measured-graph.left)/2;
      const scroll=zoomed?clamp(center-(measured+graph.left)/2,0,graph.width-measured):0;
      map.innerHTML=svg(graph,selected,previous,scroll-oldLeft);
      regionHeadings=map.querySelectorAll('.tree-region-title');
      // Font metrics vary by platform. Batch reads before writes so one layout
      // suffices, keeping the same collision budget used by placeLabels().
      const measuredBoxes=[];
      for(const name of map.querySelectorAll('.tree-point:not(.timeline-only) .tree-name')){
        const box=name.parentNode.querySelector('.tree-model-box');
        const bounds=name.getBBox();
        const pad=graph.overview?3:4;
        if(box&&bounds.width>0)measuredBoxes.push([box,Math.min(bounds.width+2*pad,+box.getAttribute('width')),name.getAttribute('text-anchor')==='end']);
      }
      for(const [box,w,left] of measuredBoxes){
        box.setAttribute('width',w);
        if(left)box.setAttribute('x',-8-w);
      }
      if(wasZoomed&&expand&&target&&!reduce()&&Math.abs(scroll-oldLeft)>1){
        viewport.scrollTo({left:scroll,behavior:'smooth'});
      }else viewport.scrollLeft=scroll;
      toolbar();resize();
    }
    function openDetail(){
      cancelLight();
      if(fullSize)return;
      hideTip();fullSize=true;toolbar();resize();
    }
    function focusDetail(id){
      openDetail();
      const p=layout.positions[id];
      detail.scrollTo({top:Math.max(0,p.y-layout.header-32),left:Math.max(0,p.x-(detail.clientWidth-p.width)/2),behavior:'auto'});
    }
    function onSelection(id){
      if(id===selected)return;
      cancelLight();
      selected=id;
      if(fullSize)return;
      draw(zoomed,false,id);
    }
    function choose(node,keyboard,clientX){
      const {treeModel,treeRegion,treeLab}=node.dataset;
      if(treeModel){
        if(!graph.positions.has(treeModel))return;
        selected=treeModel;
        select(treeModel);
        // Play on the all-lab map before zooming. Otherwise even the first
        // fork can already be off the left edge of a two-column phone view.
        const overview=!zoomed&&!reduce()&&win.LineageSpotlight;
        if(overview)draw(false);
        const zoom=()=>{
          const refocus=keyboard&&map.contains(map.ownerDocument?.activeElement);
          draw(true,true,treeModel);
          if(refocus)map.querySelector('[aria-pressed="true"]')?.focus({preventScroll:true});
        };
        if(!overview||!spotlight(treeModel,zoom)){
          draw(true,true,treeModel);
          spotlight(treeModel);
        }
      }else if(treeRegion){
        const labs=graph.labs.filter(l=>l.region===treeRegion);
        const x=keyboard?NaN:clientX-viewport.getBoundingClientRect().left;
        const lab=labs.find(l=>l.x<=x&&x<l.x+l.width)||labs[Math.floor(labs.length/2)];
        if(lab)draw(true,true,lab.id);
      }else if(treeLab){
        const candidates=graph.points.filter(p=>p.lab.id===treeLab);
        const id=(candidates.find(p=>p.id===selected)||candidates.at(-1))?.id;
        if(id)focusDetail(id);
      }
      if(keyboard){
        const target=fullSize?detail:treeModel?map.querySelector('[aria-pressed="true"]'):regionButton;
        target?.focus({preventScroll:true});
      }
    }
    const action=event=>event.target.closest('[data-tree-model],[data-tree-region],[data-tree-lab]');
    map.addEventListener('click',event=>{
      const node=action(event);
      if(node)choose(node,event.detail===0,event.clientX);
      else if(zoomed&&!fullSize)draw(false,true);
      else cancelLight();
    });
    map.addEventListener('keydown',event=>{
      const node=action(event);if(!node)return;
      if(event.key==='Enter'||event.key===' '){event.preventDefault();choose(node,true);return;}
      if(!node.dataset.treeModel||!['ArrowLeft','ArrowRight','ArrowUp','ArrowDown'].includes(event.key))return;
      event.preventDefault();
      const index=graph.points.findIndex(p=>p.id===node.dataset.treeModel);
      const step=event.key==='ArrowUp'||event.key==='ArrowLeft'?-1:1;
      const target=graph.points[index+step];if(!target)return;
      const next=map.querySelector('[data-tree-model="'+target.id+'"]');
      node.setAttribute('tabindex','-1');next.setAttribute('tabindex','0');next.focus();
    });
    function showTip(event){
      const node=event.target.closest('[data-tree-model]');
      const p=node&&graph.positions.get(node.dataset.treeModel);
      if(!p){hideTip();return;}
      const label=(p.model.jointLabs||[p.lab.id]).map(id=>graph.labs.find(l=>l.id===id).label).join(' / ');
      const summary=p.model.selectable===false&&p.model.summary;
      tip.innerHTML=`<strong>${esc(p.model.label)}</strong><span>${esc(label)} · ${esc(p.model.dateLabel)}${p.model.selectable===false?' · Timeline only':''}</span>${summary?'<span>'+esc(summary)+'</span>':''}`;
      tip.hidden=false;
      const left=viewport.scrollLeft;
      tip.style.left=clamp(p.x-tip.offsetWidth/2,left+4,left+viewport.clientWidth-tip.offsetWidth-4)+'px';
      tip.style.top=(p.y>tip.offsetHeight+16?p.y-tip.offsetHeight-12:p.y+12)+'px';
    }
    map.addEventListener('pointerover',showTip);
    map.addEventListener('pointerleave',hideTip);
    map.addEventListener('focusin',showTip);
    map.addEventListener('focusout',hideTip);
    viewport.addEventListener('scroll',()=>{hideTip();pinYears();},{passive:true});
    home.addEventListener('click',()=>draw(false,true));
    // Keep model selections and scrollbar drags separate from a background click.
    el('history-canvas').addEventListener('click',event=>{
      if(!fullSize||event.target.closest('[data-model], button, a, input, select'))return;
      draw(false,true);
    });
    regionButton.addEventListener('click',()=>draw(true,false,fullSize?'':selected));
    detailButton.addEventListener('click',()=>{
      const p=graph.positions.get(selected)||graph.points.at(-1);
      if(p)focusDetail(p.id);
    });
    el('history-section').addEventListener('keydown',event=>{
      if(event.key==='Escape')cancelLight();
      if(event.key!=='Escape'||event.target.id==='model-search'||(!zoomed&&!fullSize))return;
      event.preventDefault();
      draw(fullSize&&zoomed,true);
      (zoomed?regionButton:home).focus({preventScroll:true});
    });
    if(win.ResizeObserver)new win.ResizeObserver(()=>{
      if(!fullSize&&viewport.clientWidth&&measured!==viewport.clientWidth)draw(zoomed);
    }).observe(viewport);
    function follow(id){
      if(fullSize){select(id);focusDetail(id);spotlight(id);}
      else choose({dataset:{treeModel:id}},false);
    }
    function highlight(ids){
      matches=ids;
      el('history-section').classList.toggle('has-keyword-filter',!!ids);
      for(const node of el('history-nodes').querySelectorAll('[data-model]')){
        node.classList.toggle('is-keyword-match',!!ids?.has(node.dataset.model));
      }
      if(!fullSize)draw(zoomed);
    }
    return {onSelection,openDetail,follow,highlight,spotlight};
  }
  return {project,svg,mount,trace,lineage,lineageLinks,kinds,compactName,catalog,coverage,hasCoverage,detailPath};
});
