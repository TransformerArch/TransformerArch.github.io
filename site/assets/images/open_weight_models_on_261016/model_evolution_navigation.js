/* Fragment routes work in the article iframe, a standalone file and GitHub Pages. */
(function(root,factory){
  const api=factory();
  if(typeof module==='object'&&module.exports)module.exports=api;
  else root.ModelEvolutionNavigation=api;
})(typeof globalThis!=='undefined'?globalThis:this,function(){
  'use strict';
  const key='transformerArchRoute',slug=/^[a-z0-9][a-z0-9-]*$/;
  function parse(hash){
    if(typeof hash!=='string'||hash.length>512)return null;
    if(/^#[a-z0-9][a-z0-9-]*$/.test(hash))return {selected:hash.slice(1),view:'overview'};
    if(!hash.startsWith('#/models/'))return null;
    const [path,query='']=hash.slice(2).split('?'),parts=path.replace(/\/$/,'').split('/');
    if(parts.length<2||parts.length>3||parts.some(p=>!slug.test(p)))return null;
    const params=new URLSearchParams(query),layer=params.get('layer');
    return {selected:parts[1],view:parts[2]||'overview',stage:params.get('stage')||'final',
      layer:params.get('variant')||undefined,index:layer&&/^[1-9]\d{0,3}$/.test(layer)?Number(layer)-1:undefined};
  }
  function format(route){
    const query=new URLSearchParams();
    if(route.stage&&route.stage!=='final')query.set('stage',route.stage);
    if(route.layer&&route.layer!=='primary'&&route.index!==0)query.set('variant',route.layer);
    if(Number.isInteger(route.index)&&(route.index>0||route.explicitFirst))query.set('layer',String(route.index+1));
    return '#/models/'+route.selected+'/'+(route.view&&route.view!=='overview'?route.view+'/':'')+(query.size?'?'+query:'');
  }
  const owned=hash=>typeof hash==='string'&&hash.startsWith('#/models/')&&!!parse(hash);
  const stored=win=>win.history.state?.[key]||win.location.hash;
  function save(win,method,hash,url=hash){
    const state=win.history.state;
    const next={...((state&&typeof state==='object')?state:{}),[key]:hash};
    if(url===null)win.history[method](next,'');else win.history[method](next,'',url);
  }
  function push(win,hash,previous,preserveArticle){
    if(hash===previous)return;
    // Snapshot the layer at the user's click, not on every animation frame.
    // Keep an unrelated article anchor when the user first enters the explorer.
    const previousURL=preserveArticle&&!owned(win.location.hash)?null:previous;
    save(win,'replaceState',previous,previousURL);
    save(win,'pushState',hash);
  }
  function mount({window:win,read,onNavigate}){
    const embedded=win.parent!==win;let applied=null;
    function restore(hash){
      const route=read(hash);if(!route)return;
      const canonical=format(route);if(canonical===applied)return;
      applied=canonical;onNavigate(route);
    }
    win.addEventListener('popstate',()=>{if(!embedded)restore(stored(win));});
    win.addEventListener('hashchange',()=>restore(win.location.hash));
    if(embedded){
      win.addEventListener('message',event=>{
        if(event.source!==win.parent||event.data?.type!=='model-evolution-route-restore')return;
        restore(event.data.hash);
      });
      win.parent.postMessage({type:'model-evolution-route-ready'},'*');
    }
    return {navigate(route,previous){
      const hash=format(route),before=format(previous);applied=hash;
      if(hash===before)return;
      if(embedded)win.parent.postMessage({type:'model-evolution-route-push',hash,previous:before},'*');
      else push(win,hash,before,false);
    }};
  }
  function mountEmbed({window:win,frame}){
    const restore=()=>frame.contentWindow?.postMessage({type:'model-evolution-route-restore',hash:stored(win)},'*');
    win.addEventListener('message',event=>{
      if(event.source!==frame.contentWindow)return;
      if(event.data?.type==='model-evolution-route-ready'){restore();return;}
      if(event.data?.type!=='model-evolution-route-push')return;
      const {hash,previous}=event.data;
      if(!owned(hash)||!owned(previous))return;
      push(win,hash,previous,true);
    });
    win.addEventListener('popstate',restore);
    win.addEventListener('hashchange',restore);
    // Covers both lazy frames and a child that finished loading before this bridge.
    frame.addEventListener?.('load',restore);
    restore();
  }
  return {parse,format,mount,mountEmbed};
});
