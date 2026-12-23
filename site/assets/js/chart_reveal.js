/* First view only. Keep the plots, hit targets and page geometry in place. */
(() => {
  'use strict';
  if (!window.IntersectionObserver || !window.MutationObserver || !window.matchMedia ||
      !window.requestAnimationFrame) return;
  const reduced = window.matchMedia('(prefers-reduced-motion: reduce)');
  if (reduced.matches || !reduced.addEventListener) return;
  const mobile = window.matchMedia('(max-width: 760px), (pointer: coarse)').matches;

  // The implicit root also accounts for clipping outside a tall embedded frame.
  function watch(graphic, targets, enter, cleanup, options = {}) {
    const host = graphic.parentElement;
    const {threshold=0, pause, replace} = options;
    const controls = options.controls || graphic.closest('#history-section, #compute-section') || host;
    let done = false;
    const observer = new IntersectionObserver(entries => {
      for (const entry of entries) {
        if (done) return;
        if (!entry.isIntersecting || (pause && entry.intersectionRatio < .1)) {
          pause?.();
          continue;
        }
        // A short landscape viewport may never fit the requested fraction.
        const available = entry.rootBounds?.height || window.innerHeight;
        if (entry.intersectionRatio >= threshold ||
            (pause && available && entry.boundingClientRect.height * threshold > available)) {
          if (!pause) observer.unobserve(entry.target);
          enter(entry);
        }
      }
    }, {threshold:pause ? [.1,threshold] : threshold});
    const replacement = new MutationObserver(() => {
      if (!done && !graphic.isConnected) {
        finish();
        replace?.();
      }
    });
    // The table of contents focuses the section itself before scrolling to it.
    function onFocus(event) {
      if (event.target !== controls || (controls === host && !options.controls)) finish();
    }
    function finish() {
      if (done) return;
      done = true;
      observer.disconnect();
      replacement.disconnect();
      controls.removeEventListener('click', finish, true);
      controls.removeEventListener('focusin', onFocus, true);
      reduced.removeEventListener('change', finish);
      window.removeEventListener('beforeprint', finish);
      graphic.classList.remove('chart-drawing');
      cleanup();
    }
    for (const target of targets) observer.observe(target);
    replacement.observe(host, {childList:true});
    controls.addEventListener('click', finish, true);
    controls.addEventListener('focusin', onFocus, true);
    reduced.addEventListener('change', finish);
    window.addEventListener('beforeprint', finish);
    return finish;
  }

  // A tree path is a single cubic. A lab path is a polyline with a stop at
  // each release. Joint releases share one arrival time across all their labs.
  function schedule(svg, tree) {
    const points = Array.from(svg.querySelectorAll('[data-reveal-at]'), node => ({
      node, id:node.dataset.treeModel || node.dataset.computeId,
      at:Number(node.dataset.revealAt), y:Number(node.dataset.revealY), parents:[]
    })).sort((a,b) => a.at - b.at);
    if (!points.length) return;
    const byId = new Map(points.map(p => [p.id,p]));
    const lines = [];
    for (const path of svg.querySelectorAll(tree ? '[data-connection]' : '[data-series]')) {
      const stops = (path.dataset.connection || path.dataset.series).split(' ').map(id => byId.get(id));
      if (stops.length < 2 || stops.some(p => !p)) return;
      let length = 0;
      const distances = [0];
      for (let i=1; i<stops.length; i++) {
        const a = stops[i-1], b = stops[i];
        b.parents.push(a);
        length += tree ? 1 : Math.hypot(b.at-a.at, b.y-a.y);
        distances.push(length);
      }
      lines.push({path, stops, distances, length, tree, index:1});
    }
    const origin = points[0].at, span = points[points.length-1].at - origin || 1;
    for (const p of points) {
      const fraction = (p.at-origin)/span;
      // Give the first fork time to form and leave room for the busy recent years.
      p.time = tree ? 2250*fraction : 2350*(.55*fraction + .45*fraction**2);
      for (const parent of p.parents) {
        const gap = tree ? (parent.id === 'transformer' ? 320 : 115) : 90;
        p.time = Math.max(p.time, parent.time + gap);
      }
      if (!Number.isFinite(p.time)) return;
    }
    return {points,lines};
  }

  function restore(path) {
    path.removeAttribute('pathLength');
    path.style.removeProperty('stroke-dasharray');
    path.style.removeProperty('--lab-ink');
    path.classList.remove('chart-tracing');
  }

  function trace(line, time) {
    const {path,stops,distances,length} = line;
    if (time < stops[0].time) return;
    while (line.index < stops.length && time >= stops[line.index].time) line.index++;
    if (line.index === stops.length || !length) {
      restore(path);
      path.classList.add('chart-arrived');
      return true;
    }
    const i = line.index, a = stops[i-1], b = stops[i];
    const pause = Math.min(55, (b.time-a.time)*.25);
    const t = Math.max(0, (time-a.time-pause)/(b.time-a.time-pause));
    const distance = distances[i-1] + t*(distances[i]-distances[i-1]);
    // The plot's segment lengths are already in SVG units. Only the tree's
    // cubic curves need the browser to normalize their length.
    if (!line.started) {
      line.started = true;
      if (line.tree) path.setAttribute('pathLength', '1');
      path.classList.add('chart-tracing');
    }
    path.style.setProperty('stroke-dasharray', distance + ' ' + (length+1));
  }

  function plot(svg, tree) {
    if (!svg) return;
    const years = Array.from(svg.querySelectorAll('[data-through]'));
    if (tree && !mobile && !years.length) return;
    const plan = schedule(svg,tree);
    if (!plan) return;
    const {points,lines} = plan;
    const mobilePlot = !tree && mobile;
    const pending = new Set(lines);
    const end = Math.max(...points.map(p => p.time));
    const order = points.slice().sort((a,b) => a.time-b.time);
    let time = 0, goal = -1, last, index = 0, frame = 0, timer, deadline;
    function draw(now) {
      // Inertial scrolling can delay frames. Don't skip the entire trace
      // when the phone resumes animation after a long pause.
      const elapsed = Math.max(0,now-last);
      last = now;
      time = Math.min(goal,time+(mobilePlot ? Math.min(80,elapsed) : elapsed));
      for (const line of pending) if (trace(line,time)) pending.delete(line);
      while (index < order.length && order[index].time <= time) {
        order[index++].node.classList.add('chart-arrived');
      }
      frame = time < goal ? requestAnimationFrame(draw) : 0;
      if (!frame && goal === end) timer = setTimeout(finish, 360);
    }
    function advance(entry) {
      let next = end;
      const rect = entry.boundingClientRect;
      // The first FLOPs point is near the lower left. Do not spend the
      // animation on empty grid lines while that point is still off screen.
      if (!tree && entry.target === svg &&
          (entry.intersectionRect.bottom-rect.top) / rect.height < points[0].y/svg.viewBox.baseVal.height) return;
      if (tree && !mobile) {
        // Unfold through the last year in view. Also handle jumping into the
        // middle of the timeline when a browser restores the scroll position.
        const through = entry.target === svg
          ? svg.viewBox.baseVal.height * (entry.intersectionRect.bottom-rect.top)/rect.height
          : Number(entry.target.dataset.through);
        next = Math.max(-1,...points.filter(p => p.at <= through).map(p => p.time));
      }
      if (next <= goal) return;
      goal = next;
      // Start from a usable static chart. A missing visibility notification
      // must never leave the entire map or compute plot invisible.
      svg.classList.add('chart-drawing');
      if (mobile && !deadline) deadline = setTimeout(finish, end + 1200);
      if (!frame) {
        last = performance.now();
        frame = requestAnimationFrame(draw);
      }
    }
    // On phones observe the HTML box once for the whole tree. WebKit can
    // miss intersections with individual SVG year labels during a swipe.
    const host = svg.parentElement;
    const targets = mobile ? [host] : tree ? [svg,...years] : [svg,points[0].node];
    const finish = watch(svg, targets, advance, () => {
      cancelAnimationFrame(frame);
      clearTimeout(timer);
      clearTimeout(deadline);
      for (const {path} of lines) {
        restore(path);
        path.classList.remove('chart-arrived');
      }
      for (const {node} of points) node.classList.remove('chart-arrived');
    }, mobilePlot ? {
      controls:host,
      threshold:.66,
      pause(){
        if (!frame) return;
        cancelAnimationFrame(frame);
        clearTimeout(deadline);
        deadline = 0;
        frame = 0;
        goal = -1;
      },
      replace(){
        // Metric controls sit above the graph and may be used before it enters.
        if (!time && host.isConnected && !reduced.matches) plot(host.querySelector('.compute-svg'),false);
      }
    } : {});
    if (!tree) {
      const colors = new Map((window.ModelEvolutionData?.labs || []).map(l => [l.id,l.color]));
      for (const {path} of lines) {
        const color = colors.get(path.dataset.computeLab);
        if (color) path.style.setProperty('--lab-ink',color);
      }
    }
  }

  plot(document.querySelector('#tree-map .tree-svg'), true);
  plot(document.querySelector('.compute-scroll .compute-svg'), false);
  for (const chart of document.querySelectorAll('[data-stats-chart] .stats-chart')) {
    const rows = Array.from(chart.querySelectorAll('.stats-year-track'));
    if (!rows.length) continue;
    let timer;
    const finish = watch(chart, [chart], () => {
      rows.forEach((row,i) => row.style.setProperty('--row-delay', i*42+'ms'));
      chart.classList.add('chart-drawing');
      chart.classList.add('chart-arrived');
      timer = setTimeout(finish, 540+rows.length*42);
    }, () => {
      clearTimeout(timer);
      chart.classList.remove('chart-arrived');
      for (const row of rows) row.style.removeProperty('--row-delay');
    }, {threshold:.22});
  }
})();
