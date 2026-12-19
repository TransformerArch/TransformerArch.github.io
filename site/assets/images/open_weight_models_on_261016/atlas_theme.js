/* Resolve the palette before the first paint. Only the three-way choice is saved. */
(() => {
  'use strict';
  const key = 'transformerarch.theme';
  const root = document.documentElement;
  const browserColor = document.querySelector('meta[name="theme-color"]');
  const system = window.matchMedia('(prefers-color-scheme: dark)');
  const embedded = window.parent !== window;
  const valid = mode => ['system','light','dark'].includes(mode);
  let preference = 'system';

  function apply(mode) {
    preference = valid(mode) ? mode : 'system';
    root.dataset.theme = preference === 'system' ? (system.matches ? 'dark' : 'light') : preference;
    root.style.colorScheme = root.dataset.theme;
    if (browserColor) browserColor.content = root.dataset.theme === 'dark' ? '#13191f' : '#fffdfa';
    const radio = document.querySelector('.atlas-theme input[value="' + preference + '"]');
    if (radio) radio.checked = true;
  }
  function followSystem() {
    if (preference === 'system') apply(preference);
  }
  if (system.addEventListener) system.addEventListener('change', followSystem);
  else system.addListener(followSystem);

  // The blog frame has an opaque origin. Its parent stores only this preference.
  if (embedded) {
    apply('system');
    window.addEventListener('message', event => {
      if (event.source === window.parent && event.data?.type === 'model-evolution-theme' &&
          valid(event.data.mode)) apply(event.data.mode);
    });
    window.parent.postMessage({type:'model-evolution-theme-request'}, '*');
  } else {
    let saved;
    try { saved = window.localStorage.getItem(key); } catch { /* Storage may be disabled. */ }
    apply(saved);
    window.addEventListener('storage', event => {
      if (event.key === key || event.key === null) apply(event.newValue);
    });
  }

  document.addEventListener('change', event => {
    const {name,value} = event.target;
    if (name !== 'atlas-theme' || !valid(value)) return;
    apply(value);
    if (embedded) {
      window.parent.postMessage({type:'model-evolution-theme',mode:value}, '*');
    } else {
      try { window.localStorage.setItem(key,value); } catch { /* Keep the in-page choice. */ }
    }
  });
  document.addEventListener('DOMContentLoaded', () => apply(preference), {once:true});
})();
