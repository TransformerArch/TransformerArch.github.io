/* Mobile viewing controls do not change the graph, playback, or model state. */
(function () {
  'use strict';
  function mount() {
    const mobile = window.matchMedia('(max-width: 760px), (max-width: 950px) and (pointer: coarse)');
    document.querySelectorAll('[data-diagram-viewport]').forEach((viewport, index) => {
      const canvas = viewport.querySelector('[data-diagram-canvas]') || viewport;
      const toolbar = document.createElement('div');
      toolbar.className = 'diagram-viewport-tools';
      toolbar.setAttribute('role', 'group');
      toolbar.setAttribute('aria-label', viewport.dataset.diagramViewport + ' display size');
      viewport.id ||= 'diagram-viewport-' + index;
      const scales = [['fit', 'Fit'], ['1', '100%'], ['1.5', '150%']];
      if (viewport.dataset.diagramViewport === 'Compute plot') scales.splice(1, 0, ['0.5', '50%']);
      toolbar.innerHTML = '<span>View</span>' + scales.map(([scale, label]) =>
        `<button type="button" data-diagram-scale="${scale}" aria-pressed="${scale === 'fit'}" aria-controls="${viewport.id}">${label}</button>`
      ).join('') + '<small>Fit shows the full diagram. Scroll inside to explore at larger sizes.</small>';
      viewport.before(toolbar);
      viewport.dataset.viewScale = 'fit';
      let userScale = false;
      function measure() {
        const svg = canvas.querySelector('svg');
        const width = svg?.viewBox?.baseVal.width;
        if (!(width > 0)) return;
        // All diagrams start fitted on phones, including wide maps and plots.
        // An explicit choice persists through model, layer, and metric changes.
        if (!userScale) {
          const desktopModuleMap = !mobile.matches && viewport.dataset.diagramViewport === 'Module map';
          viewport.dataset.viewScale = !mobile.matches && !desktopModuleMap && width > 720 ? '1' : 'fit';
          toolbar.querySelectorAll('button').forEach(item => item.setAttribute('aria-pressed', String(item.dataset.diagramScale === viewport.dataset.viewScale)));
        }
        viewport.style.setProperty('--diagram-readable-width', width * (Number(viewport.dataset.viewScale) || 1) + 'px');
      }
      toolbar.addEventListener('click', event => {
        const button = event.target.closest('[data-diagram-scale]');
        if (!button) return;
        userScale = true;
        viewport.dataset.viewScale = button.dataset.diagramScale;
        toolbar.querySelectorAll('button').forEach(item => item.setAttribute('aria-pressed', String(item === button)));
        measure();
        viewport.scrollLeft = 0;
        viewport.scrollTop = 0;
      });
      // Observe the canvas itself: forward playback changes many SVG descendants.
      // Re-measure only when the whole graph is replaced, not on every animation frame.
      new MutationObserver(measure).observe(canvas, {childList: true});
      mobile.addEventListener('change', measure);
      measure();
    });
    const controls = document.querySelector('.rsm-controls');
    if (controls && mobile.matches) controls.open = false;
    mobile.addEventListener('change', event => { if (controls && !event.matches) controls.open = true; });

    const sections = {history: 'history-section', keywords: 'history-keywords', compute: 'compute-section', selected: 'selected-model-section', statistics: 'statistics-section', modules: 'modules-section', criteria: 'selection-criteria', code: 'compute-code-section'};
    document.addEventListener('click', event => {
      if(event.metaKey||event.ctrlKey||event.shiftKey||event.altKey||event.button>0)return;
      const button = event.target.closest('[data-atlas-jump]');
      if (!button) return;
      // A contents jump may target a section or a heading within Appendix B.
      // Leave the current model and module in the URL in either case.
      const section = button.dataset.atlasJump;
      const controlled = button.getAttribute('aria-controls');
      let target = document.getElementById(controlled || sections[section]);
      if (section === 'selected' && target?.hidden) target = document.getElementById('unknown-model');
      if (!target) return;
      if (section === 'keywords') {
        const toggle = target.querySelector('.keyword-toggle');
        if (!mobile.matches && toggle?.getAttribute('aria-expanded') === 'false') toggle.click();
        toggle?.focus({preventScroll: true});
      } else if (controlled) {
        target.tabIndex = -1;
        target.focus({preventScroll: true});
      }
      const offset = Math.max(0, target.getBoundingClientRect().top + window.scrollY - 12);
      if (window.parent !== window) window.parent.postMessage({type: 'model-evolution-jump', section, offset}, '*');
      else window.scrollTo({top: offset, behavior: window.matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth'});
    });
  }
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', mount);
  else mount();
})();
