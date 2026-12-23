// Visualize the same two stored profiles under different query-dependent coefficients.
(()=>{
 const demo=document.createElement('section');
 demo.id='bias-demo';
 demo.hidden=true;
 demo.dataset.mathSkip='';
 demo.setAttribute('aria-labelledby','bias-demo-title');
 document.getElementById('study-footer').after(demo);
 const fmt=n=>n.toLocaleString('en-US');
 const A=[0,0,0.25,0.5,1],B=[0,1,0.25,0,0];
 const fixed=x=>(Math.abs(x)<.005?0:x).toFixed(2).replace('-','−');
 const cells=(title,values,tone)=>'<div class="bias-row"><span>'+title+'</span>'+values.map(x=>'<span'+(tone?' style="--tone:var(--'+tone+');--fill:'+Math.min(100,Math.abs(x)*100)+'%"':'')+'>'+(tone?fixed(x):x)+'</span>').join('')+'</div>';
 function show(){
  const ctx=window.mathContext,b=ctx?.g.biasSpec;
  demo.hidden=!b||ctx.view!=='relative-bias';
  if(demo.hidden){demo.replaceChildren();return}
  const {legacy,global,H,L,D,count}=b;
  const mini=ctx.m.id==='inkling2mini';
  demo.innerHTML=`<div class="bias-kicker">ONE HEAD · ONE QUERY</div>
   <h3 id="bias-demo-title">Same distances, different preferences</h3>
   <p>Move the two signed coefficients to change which keys receive attention. The profiles stay fixed. The real model predicts all 16 coefficients from the query-side input.</p>
   <div class="bias-split"><div class="bias-controls">
    <label>Coefficient A <output for="bias-a"></output><input id="bias-a" type="range" min="-3" max="3" value="2" step=".25"></label>
    <label>Coefficient B <output for="bias-b"></output><input id="bias-b" type="range" min="-3" max="3" value="0" step=".25"></label>
    <div class="bias-presets"><button type="button">Favor recent keys</button><button type="button">Favor distance 3</button><button type="button">Zero bias</button></div>
   </div><div class="bias-grid">
    ${cells('Distance δ',[4,3,2,1,0])}
    ${cells('Profile A',A,'ocean')}
    ${cells('Profile B',B,'berry')}
    <div class="bias-result"></div>
    <div class="bias-bars" role="img"></div>
    ${cells('Key j',[0,1,2,3,4])}
   </div></div>
   <p class="bias-fine">Illustration with i = 4, equal content scores, τ = 1 and only two nonzero coefficients. Percentages are normalized over five visible keys${legacy?'':' with the sink omitted'}.</p>
   <p class="bias-count"><strong>${fmt(count)} learned parameters per layer</strong> · ${fmt(D)} × ${H} × 16 projection${legacy?'':' + '+H+' × 16 gain'} + 16 × ${fmt(L)} profiles. ${mini?'The core reuses the same parameters across passes. ':''}${global?'Beyond the last distance, the bias is zero and the key is still visible.':'The causal window limits which keys are visible.'}</p>`;
  const inputs=Array.from(demo.querySelectorAll('input'));
  const bars=demo.querySelector('.bias-bars');
  function render(){
   const [a,b]=inputs.map(el=>{el.previousElementSibling.value=fixed(+el.value);return +el.value});
   const bias=A.map((x,i)=>x*a+B[i]*b);
   demo.querySelector('.bias-result').innerHTML=cells('Bias',bias.map(fixed));
   const weights=bias.map(x=>Math.exp(x)),sum=weights.reduce((s,x)=>s+x,0);
   const prob=weights.map(x=>100*x/sum);
   bars.setAttribute('aria-label','Attention by key, in sequence order. '+prob.map(p=>p.toFixed(1)+'%').join(', '));
   bars.innerHTML='<span>Attention</span>'+prob.map(p=>' <span><b>'+p.toFixed(1)+'%</b><i style="height:'+p*.68+'px"></i></span>').join('');
  }
  inputs.forEach(e=>e.oninput=render);
  demo.querySelectorAll('button').forEach((button,i)=>button.onclick=()=>{inputs[0].value=i===0?2:0;inputs[1].value=i===1?2:0;render()});
  render();
 }
 window.addEventListener('study-route',show);
})();
