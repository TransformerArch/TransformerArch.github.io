/* Adapted from the author's shared EDM2 explanation; calculations are schematic, not measurements. */
(function(root,factory){const api=factory(typeof module==='object'&&module.exports?require('./residual_depth_flow.js'):root.ResidualDepthFlow);if(typeof module==='object'&&module.exports)module.exports=api;else root.EDM2Explorer=api;})(typeof globalThis!=='undefined'?globalThis:this,function(depth){
  'use strict';
  const source='https://chatgpt.com/share/6b0b208b-3adc-83ee-89eb-1da7f679373d';
  const code='https://github.com/NVlabs/edm2/blob/4bf8162f601bcc09472ce8a32dd0cbe8889dc8fc/training/networks_edm2.py';
  const tabs=[['geometry','Weight geometry'],['weights','Two normalizations'],['activation','SiLU / MP-SiLU'],['residual','MP-Sum']];
  const defaults=Object.freeze({tab:'geometry',radius:2,update:.5,balance:.3});
  const clamp=(x,a,b,f)=>Number.isFinite(Number(x))?Math.max(a,Math.min(b,Number(x))):f;
  const clean=(s={})=>({tab:tabs.some(t=>t[0]===s.tab)?s.tab:defaults.tab,radius:clamp(s.radius,1,3,2),update:clamp(s.update,.1,1,.5),balance:clamp(s.balance,0,1,.3)});
  const esc=s=>String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
  const math=t=>`<div class="edm2-math"><span class="atlas-math" data-latex="${esc(t)}" aria-label="${esc(t)}">${esc(t)}</span></div>`;
  const fmt=(n,d=3)=>Number(n).toFixed(d);
  const text=(x,y,t,cls='',anchor='middle')=>`<text x="${x}" y="${y}" class="${cls}" text-anchor="${anchor}">${esc(t)}</text>`;
  const box=(x,y,w,h,label,tone='orange')=>`<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="6" class="edm2-box ${tone}"/>${text(x+w/2,y+h/2+4,label,tone)}`;
  const wire=(d,tone='orange',arrow=true)=>`<path d="${d}" class="edm2-wire ${tone}"${arrow?` marker-end="url(#edm2-arrow-${tone})"`:''}/>`;
  function svg(title,body,w,h){return `<svg class="edm2-plot" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${w} ${h}" role="img" aria-label="${esc(title)}"><title>${esc(title)}</title><defs>${['orange','blue','green','gray','purple'].map(c=>`<marker id="edm2-arrow-${c}" markerWidth="6" markerHeight="6" refX="5" refY="3" orient="auto"><path class="${c}" d="M0 0 L6 3 L0 6Z"/></marker>`).join('')}</defs>${body}</svg>`;}
  function geometryData(radius=2,update=.5){return [1,radius].map(r=>({radius:r,update,rawNorm:Math.hypot(r,update),angle:Math.atan2(update,r)*180/Math.PI,relative:update/r,projected:[r*r/Math.hypot(r,update),r*update/Math.hypot(r,update)]}));}
  function geometryPlot(state){
    let out='';
    geometryData(state.radius,state.update).forEach((p,i)=>{
      const ox=i?405:105,oy=157,scale=40,x=ox+p.radius*scale,y=oy-p.update*scale,px=ox+p.projected[0]*scale,py=oy-p.projected[1]*scale;
      out+=text(ox,23,i?'Larger stored weight':'Reference weight','edm2-title');
      out+=`<circle cx="${ox}" cy="${oy}" r="${p.radius*scale}" class="edm2-circle"/><circle cx="${ox}" cy="${oy}" r="${p.rawNorm*scale}" class="edm2-circle grown"/>`;
      out+=wire(`M${ox} ${oy} H${x}`)+wire(`M${x} ${oy} V${y}`,'blue')+wire(`M${ox} ${oy} L${x} ${y}`,'gray');
      out+=wire(`M${x} ${y} L${px} ${py}`,'green')+`<circle cx="${px}" cy="${py}" r="3.5" class="green"/>`;
      out+=`<path d="M${x-7} ${oy} v-7 h7" class="edm2-right-angle"/>`;
      const angle=p.angle*Math.PI/180;out+=`<path d="M${ox+22} ${oy} A22 22 0 0 0 ${ox+22*Math.cos(angle)} ${oy-22*Math.sin(angle)}" class="edm2-wire green"/>`;
      out+=text(ox-10,oy+19,'0','edm2-small')+text(ox+(x-ox)/2,oy+22,'w','orange')+text(x+12,(oy+y)/2,'Δw','blue','start');
      out+=text(ox,314,`${fmt(p.angle,1)}° · relative update ${fmt(p.relative,2)}`,'edm2-title');
    });
    return svg('Same tangent update, different weight lengths: norm growth and smaller angular motion at larger radius',out,620,336);
  }
  function weightRows(){
    const norms=[.8,1.7,2.3,.6,1.2,3.1],d=8;
    return norms.map((n,i)=>{const v=Array.from({length:d},(_,j)=>Math.sin((i+1)*(j+2)*1.17)),len=Math.hypot(...v),raw=v.map(x=>x*n/len);return {raw,stored:raw.map(x=>x/n*Math.sqrt(d)),forward:raw.map(x=>x/n)};});
  }
  function weightPlot(){
    const rows=weightRows(),max=Math.max(...rows.flatMap(r=>Object.values(r).flat().map(Math.abs)));let out='';
    ['raw','stored','forward'].forEach((key,k)=>{
      const left=18+k*202;
      out+=text(left+78,22,['Raw parameter','Stored parameter','Forward weight'][k],'edm2-title');
      out+=text(left+78,42,['Before projection','Forced row RMS = 1','Effective row L2 = 1'][k],'edm2-small');
      out+=text(left+164,66,'L2','edm2-small');
      rows.forEach((r,i)=>{
        r[key].forEach((v,j)=>{out+=`<rect x="${left+j*18}" y="${77+i*24}" width="16" height="19" rx="2" class="${k?'green':'orange'}" opacity="${.08+.92*Math.abs(v)/max}"><title>${key} row ${i+1}, column ${j+1}: ${fmt(v)}</title></rect>`;});
        out+=text(left+164,91+i*24,fmt(Math.hypot(...r[key]),2),k?'green':'orange');
      });
      out+=text(left+80,248,['One output row = 8 inputs','Projection: no gradient','Normalization: differentiable'][k],'edm2-small');
    });
    out+=text(310,277,'Toy values · opacity = |weight| on one shared scale','edm2-small');
    return svg('Six output rows: raw weights, stored unit RMS weights and effective unit L2 weights',out,620,292);
  }
  const silu=x=>x/(1+Math.exp(-x));
  function gaussianSiluRms(){let sum=0;const n=4000,a=-10,h=20/n;for(let i=0;i<=n;i++){const x=a+i*h,y=silu(x)**2*Math.exp(-x*x/2)/Math.sqrt(2*Math.PI);sum+=(i===0||i===n?1:i%2?4:2)*y;}return Math.sqrt(sum*h/3);}
  const siluRms=gaussianSiluRms();
  function activationPlot(){
    const X=x=>48+(x+3)/6*500,Y=y=>220-(y+1)/10*190;let out='';
    for(const v of [-3,-2,-1,0,1,2,3])out+=`<path d="M${X(v)} 30 V220" class="edm2-grid"/>`+text(X(v),240,v,'edm2-small');
    for(const v of [-1,0,3,6,9])out+=`<path d="M48 ${Y(v)} H548" class="edm2-grid"/>`+text(37,Y(v)+4,v,'edm2-small','end');
    out+=wire(`M48 30 V220 H548`,'gray',false)+text(298,262,'Input x','edm2-small')+text(48,17,'Output','edm2-small','start');
    for(const [label,f,cls] of [['SiLU',silu,'regular'],['MP-SiLU',x=>silu(x)/.596,'corrected']])out+=`<path data-edm2-curve="${label}" class="edm2-activation ${cls}" d="${Array.from({length:241},(_,i)=>{const x=-3+i/40;return (i?'L':'M')+fmt(X(x))+','+fmt(Y(f(x)));}).join(' ')}"/>`;
    return svg('SiLU and SiLU divided by 0.596 on shared axes: x -3 to 3, y -1 to 9',out,580,276);
  }
  function residualData(balance=.3,rho=0){const c=depth.magnitudePreservingCoefficients(balance);return {...c,skipEnergy:c.carry**2,branchEnergy:c.write**2,outputRms:Math.sqrt(Math.max(0,c.carry**2+c.write**2+2*c.carry*c.write*rho))};}
  function residualPlot(state){
    const d=residualData(state.balance);let out=box(16,142,74,38,'x');
    out+=wire('M90 161 H119 V40 H276','blue')+box(276,22,128,36,'F(x)','blue')+wire('M340 58 V90','blue');
    out+=box(281,90,118,34,'* '+fmt(d.write),'purple')+wire('M340 124 V149','purple');
    out+=wire('M119 161 H157')+box(157,144,118,34,'* '+fmt(d.carry),'purple')+wire('M275 161 H328','purple');
    out+=`<circle cx="340" cy="161" r="12" class="edm2-box orange"/>`+text(340,166,'+')+wire('M352 161 H416')+box(416,142,104,38,'y');
    out+=text(119,128,'READ','edm2-small')+text(384,136,'WRITE','edm2-small')+text(275,211,'Both inputs: RMS 1 · main diagram uses the same t','edm2-small');
    return svg('Magnitude-preserving weighted residual sum with configurable fixed blend',out,540,230);
  }
  function metrics(values){return `<div class="edm2-metrics">${values.map(([label,value])=>`<div><span>${esc(label)}</span><strong>${esc(value)}</strong></div>`).join('')}</div>`;}
  function visual(state){const s=clean(state);
    if(s.tab==='geometry'){
      const [a,b]=geometryData(s.radius,s.update);
      return `${geometryPlot(s)}<p class="edm2-legend"><span class="orange">Weight</span><span class="blue">Same tangent update</span><span class="gray">Before projection</span><span class="green">Projected back to the original radius</span></p>${metrics([['Raw norm · reference',fmt(a.rawNorm)],['Raw norm · larger weight',fmt(b.rawNorm)]])}`;
    }
    if(s.tab==='weights')return weightPlot();
    if(s.tab==='activation')return `${activationPlot()}<p class="edm2-legend"><span class="regular">SiLU</span><span class="purple">MP-SiLU</span></p>${metrics([['SiLU · Gaussian RMS','≈ '+fmt(siluRms)],['MP-SiLU · Gaussian RMS','≈ '+fmt(siluRms/.596)]])}`;
    const d=residualData(s.balance);
    return `${residualPlot(s)}<div class="edm2-energy" role="img" aria-label="Uncorrelated unit RMS terms: skip ${fmt(d.skipEnergy*100,1)} percent, branch ${fmt(d.branchEnergy*100,1)} percent"><span style="width:${d.skipEnergy*100}%"></span><span style="width:${d.branchEnergy*100}%"></span></div>${metrics([['Skip squared coefficient',fmt(d.skipEnergy*100,1)+'%'],['Branch squared coefficient',fmt(d.branchEnergy*100,1)+'%'],['RMS · zero cross term','1.000'],['RMS · aligned inputs',fmt(residualData(s.balance,1).outputRms)]])}`;
  }
  function equations(tab){
    if(tab==='geometry')return math(String.raw`\langle w,g\rangle=0,\quad \Delta w=-\eta g,\quad \|w+\Delta w\|_2^2=\|w\|_2^2+\|\Delta w\|_2^2`)+math(String.raw`\theta=\arctan\!\left(\frac{\|\Delta w\|_2}{\|w\|_2}\right)`)+`<p>Same tangent update, same coordinate scale. A larger weight turns less. The green projection restores its original radius while retaining the new direction.</p><p>Exact orthogonality assumes scale invariance and a raw-gradient SGD step. Adam or Muon updates need not remain tangent. This is prescribed geometry, not measured optimizer behavior.</p>`;
    if(tab==='weights')return math(String.raw`w_i\leftarrow\sqrt{d}\,\frac{w_i}{\|w_i\|_2}\quad\text{(stored: RMS 1)}`)+math(String.raw`\widehat w_i=\frac{w_i}{\|w_i\|_2}\quad\text{(used: L2 1)}`)+math(String.raw`\operatorname{RMS}(\widehat w_i)=\frac{1}{\sqrt d},\qquad \mathbb E[y_i^2]=\|\widehat w_i\|_2^2=1`)+`<p>Each output row / convolution filter is normalized separately. Default gain 1; epsilon omitted. The activation result assumes zero-mean, uncorrelated, unit-variance inputs.</p><p>Forced projection controls stored weight size. Differentiable forward normalization controls the effective weight and loss-gradient geometry; both are used in the official training forward.</p>`;
    if(tab==='activation')return math(String.raw`\operatorname{MP\!\text{-}\!SiLU}(x)=\frac{\operatorname{SiLU}(x)}{0.596}`)+math(String.raw`X\sim\mathcal N(0,1):\quad \sqrt{\mathbb E[\operatorname{SiLU}(X)^2]}\approx0.596`)+`<p>A fixed multiplier calibrated for standard Gaussian inputs. Real activation distributions can differ; this is not normalization by the observed tensor RMS. The selected FFN activation remains unchanged.</p>`;
    return math(String.raw`y=a\,x+b\,h,\qquad a=\frac{1-t}{\sqrt{(1-t)^2+t^2}},\quad b=\frac{t}{\sqrt{(1-t)^2+t^2}}`)+math(String.raw`a^2+b^2=1,\qquad \operatorname{RMS}(y)^2=1+2ab\rho`)+`<p>Both inputs have RMS 1; rho is their normalized cross moment. The bar shows squared coefficients under zero cross term, not a general attribution of information. Correlation can change the output RMS.</p><p>The slider changes the coefficients in the main stream and depth example too. This remains a fixed hyperparameter across layers, not a learned gate. Official residual / attention default: t = 0.3.</p>`;
  }
  const control=(key,label,value,min,max,step)=>`<label class="edm2-control"><span>${esc(label)} <output data-edm2-output="${key}">${fmt(value,2)}</output></span><input data-edm2-control="${key}" type="range" min="${min}" max="${max}" step="${step}" value="${value}" aria-label="${esc(label)}"></label>`;
  function controls(s){return s.tab==='geometry'?control('radius','Right weight length / reference',s.radius,1,3,.1)+control('update','Tangent update length',s.update,.1,1,.05):s.tab==='residual'?control('balance','Residual balance t',s.balance,0,1,.05)+'<button type="button" data-edm2-default>Restore t = 0.3</button>':'';}
  function render(state=defaults){const s=clean(state);return `<section class="edm2-explorer" aria-label="EDM2 visual examples"><div class="edm2-heading"><strong>EDM2 · magnitude in pictures</strong><small>Mathematical examples · not checkpoint measurements</small></div><div class="edm2-tabs" role="group" aria-label="Choose an EDM2 example">${tabs.map(([id,label])=>`<button type="button" data-edm2-tab="${id}" aria-pressed="${s.tab===id}">${label}</button>`).join('')}</div><div class="edm2-controls">${controls(s)}</div><div data-edm2-visual>${visual(s)}</div><div class="edm2-equations">${equations(s.tab)}</div><details class="edm2-sources"><summary>Sources &amp; scope</summary><p>Adapted from the author's <a href="${source}" target="_blank" rel="noopener">shared EDM2 examples</a>. Plots are recalculated from the displayed formulas; they are not experimental results. Weight geometry uses consistent units on both axes. <a href="https://arxiv.org/pdf/2312.02696v2#page=25" target="_blank" rel="noopener">Paper · Fig. 22, Eqs. 47, 59, 66, 81, 88</a>; <a href="${code}" target="_blank" rel="noopener">official code · MPConv / mp_silu / mp_sum</a>.</p></details></section>`;}
  function update(root,state){const s=clean(state);root.querySelector('[data-edm2-visual]').innerHTML=visual(s);for(const o of root.querySelectorAll('[data-edm2-output]'))o.textContent=fmt(s[o.dataset.edm2Output],2);for(const c of root.querySelectorAll('[data-edm2-control]'))c.value=s[c.dataset.edm2Control];}
  return {source,defaults,tabs,clean,geometryData,geometryPlot,weightRows,weightPlot,activationPlot,siluRms,residualData,residualPlot,equations,visual,render,update};
});
