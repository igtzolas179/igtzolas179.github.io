/* Interactive Labs & Paged Router for Neural Networks as a Journalist */
(() => {
  'use strict';

  /* ==================== 1. PAGED ROUTER & THEME SYNC ==================== */
  const tocLinks = Array.from(document.querySelectorAll('.toc a[href^="#"]'));
  const sections = tocLinks
    .map(a => document.querySelector(a.getAttribute('href')))
    .filter(Boolean);
  const headerEl = document.querySelector('main > header');
  const crumbEl = document.getElementById('crumb');
  const pagerEl = document.getElementById('pager');
  const pageIds = sections.map(s => s.id);
  let currentIdx = 0;

  // Sync theme button with shared SiteTheme
  const themeBtn = document.getElementById('theme-toggle');
  function currentTheme() {
    const explicit = document.documentElement.getAttribute('data-theme');
    if (explicit) return explicit;
    return window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light';
  }
  function syncThemeBtn() {
    if (themeBtn) themeBtn.textContent = currentTheme() === 'dark' ? '☀ Light' : '☾ Dark';
  }
  if (themeBtn) {
    themeBtn.addEventListener('click', () => {
      const next = currentTheme() === 'dark' ? 'light' : 'dark';
      if (window.SiteTheme) window.SiteTheme.set(next);
      else document.documentElement.setAttribute('data-theme', next);
      syncThemeBtn();
    });
    syncThemeBtn();
  }

  function showPage(id, pushHash = true) {
    let idx = pageIds.indexOf(id);
    if (idx < 0) idx = 0;
    currentIdx = idx;

    document.body.classList.add('paged');
    sections.forEach((sec, i) => sec.classList.toggle('is-current', i === idx));
    if (headerEl) headerEl.classList.toggle('is-current', idx === 0);

    tocLinks.forEach((a, i) => a.classList.toggle('active', i === idx));

    const label = tocLinks[idx] ? tocLinks[idx].textContent.trim() : '';
    if (crumbEl) {
      crumbEl.innerHTML = `<span>Page <b>${idx + 1}</b> of ${pageIds.length}</span><span>${label}</span>`;
    }

    if (pagerEl) {
      const prev = idx > 0
        ? `<a class="prev" href="#${pageIds[idx - 1]}"><span class="dir">← Previous</span><span class="ttl">${tocLinks[idx - 1].textContent.trim()}</span></a>`
        : '<span></span>';
      const next = idx < pageIds.length - 1
        ? `<a class="next" href="#${pageIds[idx + 1]}"><span class="dir">Next →</span><span class="ttl">${tocLinks[idx + 1].textContent.trim()}</span></a>`
        : '<span></span>';
      pagerEl.innerHTML = prev + next;
    }

    if (pushHash && location.hash !== '#' + pageIds[idx]) {
      history.replaceState(null, '', '#' + pageIds[idx]);
    }
    window.scrollTo({ top: 0, behavior: 'instant' });

    // Redraw canvases for the newly visible section
    requestAnimationFrame(() => {
      if (pageIds[idx] === 'single-neuron') drawNeuron();
      if (pageIds[idx] === 'deep-relu') drawMLP();
      if (pageIds[idx] === 'karate-club') drawExplorer();
      if (pageIds[idx] === 'live-gcn') drawGCN();
    });
  }

  function handleRoute() {
    const hash = location.hash.replace(/^#/, '');
    if (hash && pageIds.includes(hash)) {
      showPage(hash, false);
    } else {
      showPage(pageIds[0], false);
    }
  }

  window.addEventListener('hashchange', handleRoute);
  document.addEventListener('keydown', (e) => {
    if (e.target && /^(INPUT|TEXTAREA|SELECT|BUTTON)$/.test(e.target.tagName)) return;
    if (e.metaKey || e.ctrlKey || e.altKey) return;
    if (e.key === 'ArrowRight' && currentIdx < pageIds.length - 1) showPage(pageIds[currentIdx + 1]);
    if (e.key === 'ArrowLeft' && currentIdx > 0) showPage(pageIds[currentIdx - 1]);
  });

  // Render KaTeX once loaded
  window.addEventListener('load', () => {
    if (typeof window.renderMathInElement === 'function') {
      window.renderMathInElement(document.body, {
        delimiters: [
          { left: '\\[', right: '\\]', display: true },
          { left: '\\(', right: '\\)', display: false }
        ],
        throwOnError: false
      });
    }
  });

  /* ==================== 2. EXACT ZACHARY KARATE CLUB DATA ==================== */
  const N = 34;
  const KARATE_EDGES = [
    [0,1],[0,2],[0,3],[0,4],[0,5],[0,6],[0,7],[0,8],[0,10],[0,11],[0,12],[0,13],[0,17],[0,19],[0,21],[0,31],
    [1,2],[1,3],[1,7],[1,13],[1,17],[1,19],[1,21],[1,30],
    [2,3],[2,7],[2,8],[2,9],[2,13],[2,27],[2,28],[2,32],
    [3,7],[3,12],[3,13],
    [4,6],[4,10],
    [5,6],[5,10],[5,16],
    [6,16],
    [8,30],[8,32],[8,33],
    [9,33],
    [13,33],
    [14,32],[14,33],
    [15,32],[15,33],
    [18,32],[18,33],
    [19,33],
    [20,32],[20,33],
    [22,32],[22,33],
    [23,25],[23,27],[23,29],[23,32],[23,33],
    [24,25],[24,27],[24,31],
    [25,31],
    [26,29],[26,33],
    [27,33],
    [28,31],[28,33],
    [29,32],[29,33],
    [30,32],[30,33],
    [31,32],[31,33],
    [32,33]
  ];

  // Ground-truth faction after split (0 = Mr. Hi, 1 = Officer John A.)
  const FACTIONS = [
    0,0,0,0,0,0,0,0,1,1,0,0,0,0,1,1,0,
    0,1,0,1,0,1,1,1,1,1,1,1,1,1,1,1,1
  ];

  // Optimized non-overlapping layout (Mr. Hi on left, Officer John A. on right)
  const KARATE_POS = [
    [0.393,0.428],[0.468,0.342],[0.568,0.565],[0.448,0.533],[0.261,0.450],
    [0.171,0.314],[0.174,0.469],[0.476,0.662],[0.625,0.377],[0.627,0.745],
    [0.256,0.276],[0.262,0.746],[0.358,0.656],[0.523,0.449],[0.815,0.098],
    [0.936,0.333],[0.070,0.383],[0.363,0.268],[0.918,0.524],[0.534,0.230],
    [0.734,0.153],[0.413,0.136],[0.852,0.434],[0.820,0.579],[0.782,0.900],
    [0.848,0.797],[0.908,0.131],[0.745,0.742],[0.654,0.541],[0.859,0.268],
    [0.655,0.247],[0.731,0.608],[0.786,0.342],[0.717,0.427]
  ];

  const ADJ = Array.from({ length: N }, () => []);
  const A_MAT = Array.from({ length: N }, () => new Float64Array(N));
  for (const [u, v] of KARATE_EDGES) {
    ADJ[u].push(v);
    ADJ[v].push(u);
    A_MAT[u][v] = 1;
    A_MAT[v][u] = 1;
  }
  const DEG = ADJ.map(ns => ns.length);

  function buildPropMatrix(mode) {
    // mode: 'sym_tilde' | 'sym_2021' | 'raw_tilde' | 'raw_no_self'
    const M = Array.from({ length: N }, () => new Float64Array(N));
    const selfLoop = mode !== 'raw_no_self';
    for (let i = 0; i < N; i++) {
      const di = mode === 'sym_2021' ? DEG[i] : (DEG[i] + (selfLoop ? 1 : 0));
      for (let j = 0; j < N; j++) {
        const aij = A_MAT[i][j] + (selfLoop && i === j ? 1 : 0);
        if (!aij) continue;
        if (mode === 'raw_tilde' || mode === 'raw_no_self') {
          M[i][j] = aij;
        } else {
          const dj = mode === 'sym_2021' ? DEG[j] : (DEG[j] + 1);
          M[i][j] = aij / Math.sqrt(di * dj);
        }
      }
    }
    return M;
  }

  /* ==================== 3. LAB 1: MOVIE EMBEDDINGS & QUESTIONNAIRE ==================== */
  const MOVIES = {
    forrest: { name: 'Forrest Gump', v: [0.20, 0.40, 0.60, 0.90] },
    notebook: { name: 'The Notebook', v: [0.05, 0.95, 0.85, 0.10] },
    superbad: { name: 'Superbad', v: [0.95, 0.20, 0.10, 0.00] },
    spirited: { name: 'Spirited Away', v: [0.25, 0.30, 0.55, 0.98] }
  };
  const Q_PRESETS = {
    romdrama: { label: 'Romantic drama?', q: [0.0, 0.9, 0.8, 0.0] },
    comedy: { label: 'Pure comedy?', q: [1.0, 0.0, -0.4, 0.0] },
    magical: { label: 'Magical drama?', q: [0.0, 0.1, 0.6, 1.0] },
    anti: { label: 'Anti-magic comedy?', q: [0.9, -0.2, -0.5, -0.9] }
  };
  const QUESTIONNAIRE_W = [
    { name: 'Q1 · Romantic drama?', w: [0.0, 0.85, 0.75, 0.1] },
    { name: 'Q2 · Light comedy?', w: [0.95, 0.15, -0.45, -0.1] },
    { name: 'Q3 · Magical realism?', w: [0.05, 0.1, 0.35, 0.95] }
  ];

  let mv = [...MOVIES.forrest.v];
  let qv = [...Q_PRESETS.romdrama.q];
  let useReluQ = true;

  function renderLab1() {
    const mvSliders = [0, 1, 2, 3].map(i => document.getElementById(`mv-${i}`));
    const qSliders = [0, 1, 2, 3].map(i => document.getElementById(`q-${i}`));
    if (!mvSliders[0]) return;

    for (let i = 0; i < 4; i++) {
      mvSliders[i].value = mv[i].toFixed(2);
      document.getElementById(`mv-val-${i}`).textContent = mv[i].toFixed(2);
      qSliders[i].value = qv[i].toFixed(2);
      document.getElementById(`q-val-${i}`).textContent = (qv[i] >= 0 ? '+' : '') + qv[i].toFixed(2);
    }

    const terms = mv.map((x, i) => x * qv[i]);
    const dot = terms.reduce((a, b) => a + b, 0);
    const out = useReluQ ? Math.max(0, dot) : dot;

    document.getElementById('q-dot-val').textContent = dot.toFixed(2);
    document.getElementById('q-out-val').textContent = out.toFixed(2);
    document.getElementById('q-relu-status').textContent =
      useReluQ ? (dot < 0 ? 'Clamped to 0' : 'Passed through') : 'Raw (no ReLU)';

    const eqEl = document.getElementById('q-eq-box');
    const expr = mv.map((x, i) => `(${qv[i].toFixed(2)} × ${x.toFixed(2)})`).join(' + ');
    eqEl.innerHTML =
      `q · x = ${expr} = <b>${dot.toFixed(3)}</b>` +
      (useReluQ ? `  →  ReLU(${dot.toFixed(3)}) = <b>${out.toFixed(3)}</b>` : '');

    // Render 3-row Questionnaire W · x
    const rowsEl = document.getElementById('questionnaire-rows');
    rowsEl.innerHTML = QUESTIONNAIRE_W.map(row => {
      const raw = row.w.reduce((s, wi, i) => s + wi * mv[i], 0);
      const val = useReluQ ? Math.max(0, raw) : raw;
      const pct = Math.max(0, Math.min(100, (val / 1.8) * 100));
      const clamped = useReluQ && raw < 0;
      return `<div style="display:flex;flex-direction:column;gap:4px;">
        <div style="display:flex;justify-content:space-between;font-family:var(--font-mono);font-size:12px;">
          <span>${row.name}</span>
          <span>raw ${raw >= 0 ? '+' : ''}${raw.toFixed(2)} ${useReluQ ? `→ <b>${val.toFixed(2)}</b>${clamped ? ' (ReLU→0)' : ''}` : ''}</span>
        </div>
        <div class="bar-meter"><div class="bar-fill ${clamped ? 'warn' : 'teal'}" style="width:${pct.toFixed(1)}%"></div></div>
      </div>`;
    }).join('');
  }

  function initLab1() {
    for (let i = 0; i < 4; i++) {
      const ms = document.getElementById(`mv-${i}`);
      const qs = document.getElementById(`q-${i}`);
      if (ms) ms.addEventListener('input', () => { mv[i] = parseFloat(ms.value); renderLab1(); });
      if (qs) qs.addEventListener('input', () => { qv[i] = parseFloat(qs.value); renderLab1(); });
    }
    document.querySelectorAll('[data-movie]').forEach(btn => {
      btn.addEventListener('click', () => {
        document.querySelectorAll('[data-movie]').forEach(b => b.classList.remove('on'));
        btn.classList.add('on');
        mv = [...MOVIES[btn.dataset.movie].v];
        renderLab1();
      });
    });
    document.querySelectorAll('[data-qpreset]').forEach(btn => {
      btn.addEventListener('click', () => {
        document.querySelectorAll('[data-qpreset]').forEach(b => b.classList.remove('on'));
        btn.classList.add('on');
        qv = [...Q_PRESETS[btn.dataset.qpreset].q];
        renderLab1();
      });
    });
    const reluBtn = document.getElementById('q-relu-toggle');
    if (reluBtn) {
      reluBtn.addEventListener('click', () => {
        useReluQ = !useReluQ;
        reluBtn.classList.toggle('on', useReluQ);
        reluBtn.textContent = useReluQ ? 'ReLU: ON' : 'ReLU: OFF';
        renderLab1();
      });
    }
    renderLab1();
  }

  /* ==================== 4. LAB 2: SINGLE NEURON (ROTATING QUESTION VECTOR) ==================== */
  let neuronMode = 'rays'; // 'rays' | 'rings'
  let neuronPts = [];
  let nW = [0.65, -0.45]; // intentionally wrong initial angle so user watches it rotate!
  let nM = [0, 0], nV = [0, 0];
  let nEpoch = 0;
  let nTimer = null;

  function seededRng(seed) {
    let s = seed >>> 0;
    return () => {
      s = (s * 1664525 + 1013904223) >>> 0;
      return s / 4294967296;
    };
  }
  function gaussian(rng) {
    const u1 = Math.max(1e-7, rng());
    const u2 = rng();
    return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
  }

  function resetNeuron() {
    if (nTimer) { clearInterval(nTimer); nTimer = null; }
    const playBtn = document.getElementById('n-play');
    if (playBtn) playBtn.textContent = '▶ Play';

    const rng = seededRng(42);
    neuronPts = [];
    if (neuronMode === 'rays') {
      // Exact introduction_neural_nets.ipynb dataset scaled cleanly for visualization (x in [1..30])
      for (let x = 1; x <= 30; x++) {
        const y0 = (1 / 3) * x + gaussian(rng) * 1.1;
        const y1 = 1.5 * x + gaussian(rng) * 1.1;
        neuronPts.push({ x, y: y0, c: 0 });
        neuronPts.push({ x, y: y1, c: 1 });
      }
      nW = [0.42, -0.25]; // points into class 0 initially so rotation into class 1 is dramatic
    } else {
      // Concentric rings centered at (15, 22)
      for (let i = 0; i < 30; i++) {
        const ang = (i / 30) * Math.PI * 2 + rng() * 0.2;
        const r0 = 3.5 + rng() * 2.2;
        const r1 = 10.5 + rng() * 2.5;
        neuronPts.push({ x: 15 + Math.cos(ang) * r0, y: 22 + Math.sin(ang) * r0, c: 0 });
        neuronPts.push({ x: 15 + Math.cos(ang) * r1, y: 22 + Math.sin(ang) * r1, c: 1 });
      }
      nW = [0.15, -0.10];
    }
    nM = [0, 0]; nV = [0, 0]; nEpoch = 0;
    drawNeuron();
  }

  function stepNeuron(steps = 1) {
    const lr = 0.03;
    for (let s = 0; s < steps; s++) {
      nEpoch++;
      let g0 = 0, g1 = 0;
      const scale = 1 / 15; // normalize coordinates for clean gradient magnitude
      for (const p of neuronPts) {
        const px = p.x * scale, py = p.y * scale;
        const z = nW[0] * px + nW[1] * py;
        const sig = 1 / (1 + Math.exp(-Math.max(-30, Math.min(30, z))));
        const diff = (sig - p.c) / neuronPts.length;
        g0 += diff * px;
        g1 += diff * py;
      }
      const b1c = 1 - Math.pow(0.9, nEpoch);
      const b2c = 1 - Math.pow(0.999, nEpoch);
      const g = [g0, g1];
      for (let k = 0; k < 2; k++) {
        nM[k] = 0.9 * nM[k] + 0.1 * g[k];
        nV[k] = 0.999 * nV[k] + 0.001 * g[k] * g[k];
        nW[k] -= lr * (nM[k] / b1c) / (Math.sqrt(nV[k] / b2c) + 1e-8);
      }
    }
    drawNeuron();
  }

  function drawNeuron() {
    const canvas = document.getElementById('neuron-canvas');
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    const W = canvas.width, H = canvas.height;
    const pad = 34;

    // Coordinate mapping: x in [0, 32], y in [-4, 48]
    const toX = x => pad + (x / 32) * (W - pad * 1.4);
    const toY = y => H - pad - ((y + 4) / 52) * (H - pad * 1.6);

    ctx.fillStyle = '#0b1019';
    ctx.fillRect(0, 0, W, H);

    // Subtle probability shading on coarse grid
    const scale = 1 / 15;
    const gx = 32, gy = 20;
    const cw = (W - pad * 1.4) / gx, ch = (H - pad * 1.6) / gy;
    for (let ix = 0; ix < gx; ix++) {
      for (let iy = 0; iy < gy; iy++) {
        const x = ((ix + 0.5) / gx) * 32;
        const y = -4 + ((iy + 0.5) / gy) * 52;
        const z = nW[0] * x * scale + nW[1] * y * scale;
        const p = 1 / (1 + Math.exp(-Math.max(-20, Math.min(20, z))));
        ctx.fillStyle = p >= 0.5
          ? `rgba(245, 158, 11, ${0.04 + (p - 0.5) * 0.24})`
          : `rgba(96, 165, 250, ${0.04 + (0.5 - p) * 0.24})`;
        ctx.fillRect(pad + ix * cw, H - pad - (iy + 1) * ch, cw + 1, ch + 1);
      }
    }

    // Axes
    ctx.strokeStyle = 'rgba(148,163,184,0.22)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(toX(0), toY(-4)); ctx.lineTo(toX(0), toY(48));
    ctx.moveTo(toX(0), toY(0)); ctx.lineTo(toX(32), toY(0));
    ctx.stroke();

    // Perpendicular decision boundary: w0*x + w1*y = 0 => y = -(w0/w1)*x
    if (Math.abs(nW[1]) > 1e-4) {
      const slope = -nW[0] / nW[1];
      ctx.strokeStyle = '#e2e8f0';
      ctx.lineWidth = 2;
      ctx.setLineDash([6, 5]);
      ctx.beginPath();
      ctx.moveTo(toX(0), toY(0));
      ctx.lineTo(toX(32), toY(slope * 32));
      ctx.stroke();
      ctx.setLineDash([]);
    }

    // Question vector w drawn as a bright arrow from origin (scaled for visibility)
    const wNorm = Math.hypot(nW[0], nW[1]) || 1;
    const ux = (nW[0] / wNorm) * 11;
    const uy = (nW[1] / wNorm) * 16;
    const ax0 = toX(0), ay0 = toY(0);
    const ax1 = toX(ux), ay1 = toY(uy);
    ctx.strokeStyle = '#5eead4';
    ctx.lineWidth = 3;
    ctx.beginPath();
    ctx.moveTo(ax0, ay0);
    ctx.lineTo(ax1, ay1);
    ctx.stroke();
    // Arrowhead
    const ang = Math.atan2(ay1 - ay0, ax1 - ax0);
    ctx.fillStyle = '#5eead4';
    ctx.beginPath();
    ctx.moveTo(ax1, ay1);
    ctx.lineTo(ax1 - 10 * Math.cos(ang - 0.42), ay1 - 10 * Math.sin(ang - 0.42));
    ctx.lineTo(ax1 - 10 * Math.cos(ang + 0.42), ay1 - 10 * Math.sin(ang + 0.42));
    ctx.closePath();
    ctx.fill();

    // Label arrow
    ctx.font = '600 11px "JetBrains Mono", monospace';
    ctx.fillStyle = '#5eead4';
    ctx.fillText('question w', Math.min(W - 86, Math.max(pad + 6, ax1 + 6)), Math.max(18, Math.min(H - 18, ay1 - 6)));

    // Data points + metrics
    let loss = 0, correct = 0;
    for (const p of neuronPts) {
      const z = nW[0] * p.x * scale + nW[1] * p.y * scale;
      const prob = 1 / (1 + Math.exp(-Math.max(-30, Math.min(30, z))));
      loss += -(p.c * Math.log(Math.max(1e-9, prob)) + (1 - p.c) * Math.log(Math.max(1e-9, 1 - prob))) / neuronPts.length;
      if ((prob >= 0.5 ? 1 : 0) === p.c) correct++;

      ctx.beginPath();
      ctx.arc(toX(p.x), toY(p.y), 4.5, 0, Math.PI * 2);
      ctx.fillStyle = p.c === 0 ? '#60a5fa' : '#f59e0b';
      ctx.fill();
      ctx.strokeStyle = '#0b1019';
      ctx.lineWidth = 1.2;
      ctx.stroke();
    }

    document.getElementById('n-epoch').textContent = String(nEpoch);
    document.getElementById('n-loss').textContent = loss.toFixed(3);
    document.getElementById('n-acc').textContent = `${Math.round((correct / neuronPts.length) * 100)}%`;
    document.getElementById('n-w').textContent = `[${nW[0].toFixed(2)}, ${nW[1].toFixed(2)}]`;
  }

  function initLab2() {
    document.querySelectorAll('[data-nmode]').forEach(btn => {
      btn.addEventListener('click', () => {
        document.querySelectorAll('[data-nmode]').forEach(b => b.classList.remove('on'));
        btn.classList.add('on');
        neuronMode = btn.dataset.nmode;
        resetNeuron();
      });
    });
    const s1 = document.getElementById('n-step1');
    const s50 = document.getElementById('n-step50');
    const play = document.getElementById('n-play');
    const rst = document.getElementById('n-reset');
    if (s1) s1.addEventListener('click', () => stepNeuron(1));
    if (s50) s50.addEventListener('click', () => stepNeuron(50));
    if (rst) rst.addEventListener('click', resetNeuron);
    if (play) {
      play.addEventListener('click', () => {
        if (nTimer) { clearInterval(nTimer); nTimer = null; play.textContent = '▶ Play'; return; }
        play.textContent = '⏸ Pause';
        nTimer = setInterval(() => {
          stepNeuron(4);
          if (nEpoch >= 400) { clearInterval(nTimer); nTimer = null; play.textContent = '▶ Play'; }
        }, 35);
      });
    }
    resetNeuron();
  }

  /* ==================== 5. LAB 3: DEEP MLP + ReLU SPACE FOLDING ==================== */
  let mlpDataMode = 'xor'; // 'xor' | 'rings'
  let mlpUseRelu = true;
  let mlpPts = [];
  let mlp = null;
  let mlpEpoch = 0;
  let mlpTimer = null;

  function resetMLP() {
    if (mlpTimer) { clearInterval(mlpTimer); mlpTimer = null; }
    const pb = document.getElementById('mlp-play');
    if (pb) pb.textContent = '▶ Play';

    const rng = seededRng(101);
    mlpPts = [];
    if (mlpDataMode === 'xor') {
      const centers = [[-0.65,-0.65,0],[0.65,0.65,0],[-0.65,0.65,1],[0.65,-0.65,1]];
      for (const [cx, cy, c] of centers) {
        for (let i = 0; i < 16; i++) {
          mlpPts.push({ x: cx + gaussian(rng) * 0.22, y: cy + gaussian(rng) * 0.22, c });
        }
      }
    } else {
      for (let i = 0; i < 32; i++) {
        const a = (i / 32) * Math.PI * 2 + rng() * 0.15;
        const r0 = 0.22 + rng() * 0.18;
        const r1 = 0.78 + rng() * 0.18;
        mlpPts.push({ x: Math.cos(a) * r0, y: Math.sin(a) * r0, c: 0 });
        mlpPts.push({ x: Math.cos(a) * r1, y: Math.sin(a) * r1, c: 1 });
      }
    }

    const H = 6;
    mlp = {
      H,
      W1: Array.from({ length: H }, () => [gaussian(rng) * 0.9, gaussian(rng) * 0.9]),
      b1: Array.from({ length: H }, () => gaussian(rng) * 0.2),
      W2: Array.from({ length: H }, () => gaussian(rng) * 0.7),
      b2: 0,
      mW1: Array.from({ length: H }, () => [0, 0]), vW1: Array.from({ length: H }, () => [0, 0]),
      mb1: new Float64Array(H), vb1: new Float64Array(H),
      mW2: new Float64Array(H), vW2: new Float64Array(H),
      mb2: 0, vb2: 0
    };
    mlpEpoch = 0;
    drawMLP();
  }

  function mlpForward(x, y) {
    const pre = new Float64Array(mlp.H);
    const h = new Float64Array(mlp.H);
    let z = mlp.b2;
    for (let j = 0; j < mlp.H; j++) {
      pre[j] = mlp.W1[j][0] * x + mlp.W1[j][1] * y + mlp.b1[j];
      h[j] = mlpUseRelu ? Math.max(0, pre[j]) : pre[j];
      z += mlp.W2[j] * h[j];
    }
    const prob = 1 / (1 + Math.exp(-Math.max(-25, Math.min(25, z))));
    return { pre, h, z, prob };
  }

  function stepMLP(steps = 25) {
    const lr = 0.04;
    const H = mlp.H;
    for (let s = 0; s < steps; s++) {
      mlpEpoch++;
      const gW1 = Array.from({ length: H }, () => [0, 0]);
      const gb1 = new Float64Array(H);
      const gW2 = new Float64Array(H);
      let gb2 = 0;

      for (const p of mlpPts) {
        const { pre, h, prob } = mlpForward(p.x, p.y);
        const dz = (prob - p.c) / mlpPts.length;
        gb2 += dz;
        for (let j = 0; j < H; j++) {
          gW2[j] += dz * h[j];
          const dh = dz * mlp.W2[j];
          const dpre = mlpUseRelu ? (pre[j] > 0 ? dh : 0) : dh;
          gW1[j][0] += dpre * p.x;
          gW1[j][1] += dpre * p.y;
          gb1[j] += dpre;
        }
      }

      const b1c = 1 - Math.pow(0.9, mlpEpoch);
      const b2c = 1 - Math.pow(0.999, mlpEpoch);
      for (let j = 0; j < H; j++) {
        for (let k = 0; k < 2; k++) {
          mlp.mW1[j][k] = 0.9 * mlp.mW1[j][k] + 0.1 * gW1[j][k];
          mlp.vW1[j][k] = 0.999 * mlp.vW1[j][k] + 0.001 * gW1[j][k] * gW1[j][k];
          mlp.W1[j][k] -= lr * (mlp.mW1[j][k] / b1c) / (Math.sqrt(mlp.vW1[j][k] / b2c) + 1e-8);
        }
        mlp.mb1[j] = 0.9 * mlp.mb1[j] + 0.1 * gb1[j];
        mlp.vb1[j] = 0.999 * mlp.vb1[j] + 0.001 * gb1[j] * gb1[j];
        mlp.b1[j] -= lr * (mlp.mb1[j] / b1c) / (Math.sqrt(mlp.vb1[j] / b2c) + 1e-8);

        mlp.mW2[j] = 0.9 * mlp.mW2[j] + 0.1 * gW2[j];
        mlp.vW2[j] = 0.999 * mlp.vW2[j] + 0.001 * gW2[j] * gW2[j];
        mlp.W2[j] -= lr * (mlp.mW2[j] / b1c) / (Math.sqrt(mlp.vW2[j] / b2c) + 1e-8);
      }
      mlp.mb2 = 0.9 * mlp.mb2 + 0.1 * gb2;
      mlp.vb2 = 0.999 * mlp.vb2 + 0.001 * gb2 * gb2;
      mlp.b2 -= lr * (mlp.mb2 / b1c) / (Math.sqrt(mlp.vb2 / b2c) + 1e-8);
    }
    drawMLP();
  }

  function drawMLP() {
    const cIn = document.getElementById('mlp-input-canvas');
    const cHid = document.getElementById('mlp-hidden-canvas');
    if (!cIn || !cHid) return;

    // 1) Input space decision boundary
    const ctx = cIn.getContext('2d');
    const W = cIn.width, H = cIn.height;
    ctx.fillStyle = '#0b1019';
    ctx.fillRect(0, 0, W, H);

    const grid = 28;
    const cw = W / grid, ch = H / grid;
    for (let ix = 0; ix < grid; ix++) {
      for (let iy = 0; iy < grid; iy++) {
        const x = -1.25 + ((ix + 0.5) / grid) * 2.5;
        const y = 1.25 - ((iy + 0.5) / grid) * 2.5;
        const { prob } = mlpForward(x, y);
        ctx.fillStyle = prob >= 0.5
          ? `rgba(245, 158, 11, ${0.08 + (prob - 0.5) * 0.45})`
          : `rgba(96, 165, 250, ${0.08 + (0.5 - prob) * 0.45})`;
        ctx.fillRect(ix * cw, iy * ch, cw + 1, ch + 1);
      }
    }

    let loss = 0, correct = 0;
    const hiddenProj = [];
    // Pick the 2 hidden units with largest |W2| so we show the 2 most informative hidden answers!
    const order = Array.from({ length: mlp.H }, (_, i) => i)
      .sort((a, b) => Math.abs(mlp.W2[b]) - Math.abs(mlp.W2[a]));
    const uA = order[0], uB = order[1];

    for (const p of mlpPts) {
      const { h, prob } = mlpForward(p.x, p.y);
      loss += -(p.c * Math.log(Math.max(1e-9, prob)) + (1 - p.c) * Math.log(Math.max(1e-9, 1 - prob))) / mlpPts.length;
      if ((prob >= 0.5 ? 1 : 0) === p.c) correct++;
      hiddenProj.push({ hx: h[uA], hy: h[uB], c: p.c });

      const px = ((p.x + 1.25) / 2.5) * W;
      const py = ((1.25 - p.y) / 2.5) * H;
      ctx.beginPath();
      ctx.arc(px, py, 4.5, 0, Math.PI * 2);
      ctx.fillStyle = p.c === 0 ? '#60a5fa' : '#f59e0b';
      ctx.fill();
      ctx.strokeStyle = '#0b1019';
      ctx.lineWidth = 1.2;
      ctx.stroke();
    }

    // 2) Hidden questionnaire space (top 2 hidden answers)
    const hctx = cHid.getContext('2d');
    const HW = cHid.width, HH = cHid.height;
    hctx.fillStyle = '#0b1019';
    hctx.fillRect(0, 0, HW, HH);

    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
    for (const q of hiddenProj) {
      if (q.hx < minX) minX = q.hx; if (q.hx > maxX) maxX = q.hx;
      if (q.hy < minY) minY = q.hy; if (q.hy > maxY) maxY = q.hy;
    }
    const spanX = Math.max(0.5, maxX - minX);
    const spanY = Math.max(0.5, maxY - minY);
    const pad = 28;

    hctx.strokeStyle = 'rgba(148,163,184,0.2)';
    hctx.lineWidth = 1;
    hctx.strokeRect(pad, pad, HW - pad * 2, HH - pad * 2);

    for (const q of hiddenProj) {
      const px = pad + ((q.hx - minX) / spanX) * (HW - pad * 2);
      const py = HH - pad - ((q.hy - minY) / spanY) * (HH - pad * 2);
      hctx.beginPath();
      hctx.arc(px, py, 4.5, 0, Math.PI * 2);
      hctx.fillStyle = q.c === 0 ? '#60a5fa' : '#f59e0b';
      hctx.fill();
      hctx.strokeStyle = '#0b1019';
      hctx.lineWidth = 1.2;
      hctx.stroke();
    }
    hctx.font = '500 10.5px "JetBrains Mono", monospace';
    hctx.fillStyle = '#94a3b8';
    hctx.fillText(`top hidden Q${uA + 1} vs Q${uB + 1}`, pad, 18);

    document.getElementById('mlp-epoch').textContent = String(mlpEpoch);
    document.getElementById('mlp-loss').textContent = loss.toFixed(3);
    document.getElementById('mlp-acc').textContent = `${Math.round((correct / mlpPts.length) * 100)}%`;
  }

  function initLab3() {
    document.querySelectorAll('[data-mlpdata]').forEach(btn => {
      btn.addEventListener('click', () => {
        document.querySelectorAll('[data-mlpdata]').forEach(b => b.classList.remove('on'));
        btn.classList.add('on');
        mlpDataMode = btn.dataset.mlpdata;
        resetMLP();
      });
    });
    document.querySelectorAll('[data-mlpact]').forEach(btn => {
      btn.addEventListener('click', () => {
        document.querySelectorAll('[data-mlpact]').forEach(b => b.classList.remove('on'));
        btn.classList.add('on');
        mlpUseRelu = btn.dataset.mlpact === 'relu';
        resetMLP();
      });
    });
    const tBtn = document.getElementById('mlp-step');
    const pBtn = document.getElementById('mlp-play');
    const rBtn = document.getElementById('mlp-reset');
    if (tBtn) tBtn.addEventListener('click', () => stepMLP(40));
    if (rBtn) rBtn.addEventListener('click', resetMLP);
    if (pBtn) {
      pBtn.addEventListener('click', () => {
        if (mlpTimer) { clearInterval(mlpTimer); mlpTimer = null; pBtn.textContent = '▶ Play'; return; }
        pBtn.textContent = '⏸ Pause';
        mlpTimer = setInterval(() => {
          stepMLP(8);
          if (mlpEpoch >= 320) { clearInterval(mlpTimer); mlpTimer = null; pBtn.textContent = '▶ Play'; }
        }, 35);
      });
    }
    resetMLP();
  }

  /* ==================== 6. LAB 4: KARATE CLUB EXPLORER & NORMALIZATION ==================== */
  let selNode = 8; // Famous boundary member!
  let normMode = 'sym_tilde';

  function getHops(node) {
    const hop1 = new Set(ADJ[node]);
    const hop2 = new Set();
    for (const nb of hop1) {
      for (const nb2 of ADJ[nb]) {
        if (nb2 !== node && !hop1.has(nb2)) hop2.add(nb2);
      }
    }
    return { hop1, hop2 };
  }

  function drawExplorer() {
    const canvas = document.getElementById('karate-explorer-canvas');
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    const W = canvas.width, H = canvas.height;
    ctx.fillStyle = '#0b1019';
    ctx.fillRect(0, 0, W, H);

    const { hop1, hop2 } = getHops(selNode);
    const M = buildPropMatrix(normMode);

    // Draw edges
    for (const [u, v] of KARATE_EDGES) {
      const isDirect = u === selNode || v === selNode;
      const isSecond = !isDirect && ((hop1.has(u) && hop2.has(v)) || (hop1.has(v) && hop2.has(u)));
      ctx.beginPath();
      ctx.moveTo(KARATE_POS[u][0] * W, KARATE_POS[u][1] * H);
      ctx.lineTo(KARATE_POS[v][0] * W, KARATE_POS[v][1] * H);
      ctx.strokeStyle = isDirect
        ? 'rgba(251, 191, 36, 0.85)'
        : isSecond
          ? 'rgba(45, 212, 191, 0.38)'
          : 'rgba(148, 163, 184, 0.14)';
      ctx.lineWidth = isDirect ? 2.4 : isSecond ? 1.4 : 1;
      ctx.stroke();
    }

    // Draw nodes
    for (let i = 0; i < N; i++) {
      const x = KARATE_POS[i][0] * W;
      const y = KARATE_POS[i][1] * H;
      const isSel = i === selNode;
      const is1 = hop1.has(i);
      const is2 = hop2.has(i);
      const r = isSel ? 14 : (i === 0 || i === 33) ? 12.5 : 10.5;

      ctx.beginPath();
      ctx.arc(x, y, r, 0, Math.PI * 2);
      ctx.fillStyle = isSel
        ? '#f59e0b'
        : is1
          ? '#d97706'
          : is2
            ? '#0d9488'
            : (FACTIONS[i] === 0 ? '#1e3a5f' : '#16353a');
      ctx.fill();

      ctx.lineWidth = isSel ? 3 : (i === 0 || i === 33) ? 2.2 : 1.2;
      ctx.strokeStyle = isSel ? '#fef3c7' : (i === 0 ? '#60a5fa' : i === 33 ? '#5eead4' : '#334155');
      ctx.stroke();

      ctx.font = `${isSel ? '700' : '600'} 10px "JetBrains Mono", monospace`;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillStyle = isSel || is1 || is2 ? '#0b1019' : '#cbd5e1';
      ctx.fillText(String(i), x, y + 0.5);
    }

    // Update metrics panel
    const sumWeights = M[selNode].reduce((a, b) => a + b, 0);
    const hubSum = M[33].reduce((a, b) => a + b, 0);
    const leafSum = M[11].reduce((a, b) => a + b, 0);
    const selfW = M[selNode][selNode];

    document.getElementById('exp-node').textContent = `#${selNode}${selNode === 0 ? ' (Mr. Hi)' : selNode === 33 ? ' (Officer)' : ''}`;
    document.getElementById('exp-deg').textContent = `${DEG[selNode]} friends`;
    document.getElementById('exp-hop2').textContent = `${1 + hop1.size + hop2.size} / 34`;
    document.getElementById('exp-ratio').textContent = `${(hubSum / Math.max(1e-6, leafSum)).toFixed(2)}×`;

    const detail = document.getElementById('exp-detail');
    const nbList = ADJ[selNode].map(j => `#${j} (${M[selNode][j].toFixed(2)})`).join(', ');
    detail.innerHTML =
      `<b>Node ${selNode}</b> aggregation weights: self = <b>${selfW.toFixed(2)}</b> · neighbors = ${nbList}<br>` +
      `Row sum of weights = <b>${sumWeights.toFixed(2)}</b> · Hub #33 (deg 17) sum = <b>${hubSum.toFixed(2)}</b> vs. Leaf #11 (deg 1) sum = <b>${leafSum.toFixed(2)}</b>` +
      (normMode === 'raw_tilde' || normMode === 'raw_no_self'
        ? ` — <span style="color:var(--warn)">unnormalized hubs grow ${(hubSum / leafSum).toFixed(1)}× louder!</span>`
        : ` — <span style="color:var(--teal)">degree normalization keeps scale balanced across the graph.</span>`);
  }

  function initLab4() {
    const canvas = document.getElementById('karate-explorer-canvas');
    if (canvas) {
      canvas.addEventListener('click', (e) => {
        const rect = canvas.getBoundingClientRect();
        const mx = (e.clientX - rect.left) / rect.width;
        const my = (e.clientY - rect.top) / rect.height;
        let best = selNode, bestD = 0.06;
        for (let i = 0; i < N; i++) {
          const d = Math.hypot(KARATE_POS[i][0] - mx, KARATE_POS[i][1] - my);
          if (d < bestD) { bestD = d; best = i; }
        }
        selNode = best;
        drawExplorer();
      });
    }
    document.querySelectorAll('[data-norm]').forEach(btn => {
      btn.addEventListener('click', () => {
        document.querySelectorAll('[data-norm]').forEach(b => b.classList.remove('on'));
        btn.classList.add('on');
        normMode = btn.dataset.norm;
        drawExplorer();
      });
    });
    document.querySelectorAll('[data-picknode]').forEach(btn => {
      btn.addEventListener('click', () => {
        selNode = parseInt(btn.dataset.picknode, 10);
        drawExplorer();
      });
    });
    drawExplorer();
  }

  /* ==================== 7. LAB 5: LIVE IN-BROWSER JOURNALISTNETWORK GCN ==================== */
  let gcnNormMode = 'sym_tilde';  // 'sym_tilde' | 'sym_2021' | 'raw_tilde'
  let gcnFinalRelu = false;       // false = clean linear logits, true = 2021 notebook ReLU on logits
  let gcnLabelMode = 'two';       // 'two' (0 & 33) | 'four' (0, 5, 32, 33)
  let gcn = null;
  let gcnEpoch = 0;
  let gcnTimer = null;

  function matmul(A, B) {
    const R = A.length, K = A[0].length, C = B[0].length;
    const out = Array.from({ length: R }, () => new Float64Array(C));
    for (let i = 0; i < R; i++) {
      const Ai = A[i], Oi = out[i];
      for (let t = 0; t < K; t++) {
        const a = Ai[t];
        if (a === 0) continue;
        const Bt = B[t];
        for (let j = 0; j < C; j++) Oi[j] += a * Bt[j];
      }
    }
    return out;
  }

  function resetGCN() {
    if (gcnTimer) { clearInterval(gcnTimer); gcnTimer = null; }
    const pb = document.getElementById('gcn-play');
    if (pb) pb.textContent = '▶ Play Training';

    const rng = seededRng(42);
    const H = 10;
    const scale1 = Math.sqrt(2 / N);
    const scale2 = Math.sqrt(2 / H);
    gcn = {
      H,
      Ahat: buildPropMatrix(gcnNormMode),
      W1: Array.from({ length: N }, () => Float64Array.from({ length: H }, () =>
        gcnFinalRelu ? rng() * 0.45 : gaussian(rng) * scale1)),
      b1: new Float64Array(H),
      W2: Array.from({ length: H }, () => Float64Array.from({ length: 2 }, () =>
        gcnFinalRelu ? rng() * 0.45 : gaussian(rng) * scale2)),
      b2: new Float64Array(2),
      mW1: Array.from({ length: N }, () => new Float64Array(H)),
      vW1: Array.from({ length: N }, () => new Float64Array(H)),
      mb1: new Float64Array(H), vb1: new Float64Array(H),
      mW2: Array.from({ length: H }, () => new Float64Array(2)),
      vW2: Array.from({ length: H }, () => new Float64Array(2)),
      mb2: new Float64Array(2), vb2: new Float64Array(2),
      lastOut: null,
      lastLoss: 0.693
    };
    gcnEpoch = 0;
    gcnForwardOnly();
    drawGCN();
  }

  function getLabeledNodes() {
    return gcnLabelMode === 'four'
      ? [[0, 0], [5, 0], [32, 1], [33, 1]]
      : [[0, 0], [33, 1]];
  }

  function gcnForwardOnly() {
    const H = gcn.H;
    const Z1 = Array.from({ length: N }, (_, i) => {
      const r = new Float64Array(H);
      for (let h = 0; h < H; h++) r[h] = gcn.W1[i][h] + gcn.b1[h];
      return r;
    });
    const P1 = matmul(gcn.Ahat, Z1);
    const H1 = P1.map(r => r.map(v => (v > 0 ? v : 0)));
    const Z2 = Array.from({ length: N }, (_, i) => {
      const r = new Float64Array(2);
      for (let c = 0; c < 2; c++) {
        let s = gcn.b2[c];
        for (let h = 0; h < H; h++) s += H1[i][h] * gcn.W2[h][c];
        r[c] = s;
      }
      return r;
    });
    const P2 = matmul(gcn.Ahat, Z2);
    const Out = gcnFinalRelu ? P2.map(r => r.map(v => (v > 0 ? v : 0))) : P2;
    gcn.lastOut = Out;

    const labeled = getLabeledNodes();
    let loss = 0;
    for (const [node, lbl] of labeled) {
      const mx = Math.max(Out[node][0], Out[node][1]);
      const e0 = Math.exp(Out[node][0] - mx), e1 = Math.exp(Out[node][1] - mx);
      const p = lbl === 0 ? e0 / (e0 + e1) : e1 / (e0 + e1);
      loss += -Math.log(Math.max(1e-12, p)) / labeled.length;
    }
    gcn.lastLoss = loss;
    return { P1, H1, P2, Out };
  }

  function stepGCN(steps = 1) {
    const lr = gcnNormMode === 'raw_tilde' ? 0.004 : 0.025;
    const H = gcn.H;
    const labeled = getLabeledNodes();

    for (let s = 0; s < steps; s++) {
      gcnEpoch++;
      const { P1, H1, P2, Out } = gcnForwardOnly();

      const dOut = Array.from({ length: N }, () => new Float64Array(2));
      for (const [node, lbl] of labeled) {
        const mx = Math.max(Out[node][0], Out[node][1]);
        const e0 = Math.exp(Out[node][0] - mx), e1 = Math.exp(Out[node][1] - mx);
        const p0 = e0 / (e0 + e1), p1 = e1 / (e0 + e1);
        dOut[node][0] = (p0 - (lbl === 0 ? 1 : 0)) / labeled.length;
        dOut[node][1] = (p1 - (lbl === 1 ? 1 : 0)) / labeled.length;
      }

      const dP2 = gcnFinalRelu
        ? dOut.map((r, i) => Float64Array.from([P2[i][0] > 0 ? r[0] : 0, P2[i][1] > 0 ? r[1] : 0]))
        : dOut;

      // Ahat is symmetric (or transpose needed if asymmetric; all 3 modes here are symmetric!)
      const dZ2 = matmul(gcn.Ahat, dP2);
      const gW2 = Array.from({ length: H }, () => new Float64Array(2));
      const gb2 = new Float64Array(2);
      for (let i = 0; i < N; i++) {
        gb2[0] += dZ2[i][0]; gb2[1] += dZ2[i][1];
        for (let h = 0; h < H; h++) {
          gW2[h][0] += H1[i][h] * dZ2[i][0];
          gW2[h][1] += H1[i][h] * dZ2[i][1];
        }
      }

      const dP1 = Array.from({ length: N }, (_, i) => {
        const r = new Float64Array(H);
        for (let h = 0; h < H; h++) {
          if (P1[i][h] > 0) r[h] = dZ2[i][0] * gcn.W2[h][0] + dZ2[i][1] * gcn.W2[h][1];
        }
        return r;
      });
      const dZ1 = matmul(gcn.Ahat, dP1);
      const gb1 = new Float64Array(H);
      for (let i = 0; i < N; i++) for (let h = 0; h < H; h++) gb1[h] += dZ1[i][h];

      const b1c = 1 - Math.pow(0.9, gcnEpoch);
      const b2c = 1 - Math.pow(0.999, gcnEpoch);
      for (let i = 0; i < N; i++) {
        for (let h = 0; h < H; h++) {
          const g = dZ1[i][h];
          gcn.mW1[i][h] = 0.9 * gcn.mW1[i][h] + 0.1 * g;
          gcn.vW1[i][h] = 0.999 * gcn.vW1[i][h] + 0.001 * g * g;
          gcn.W1[i][h] -= lr * (gcn.mW1[i][h] / b1c) / (Math.sqrt(gcn.vW1[i][h] / b2c) + 1e-8);
        }
      }
      for (let h = 0; h < H; h++) {
        gcn.mb1[h] = 0.9 * gcn.mb1[h] + 0.1 * gb1[h];
        gcn.vb1[h] = 0.999 * gcn.vb1[h] + 0.001 * gb1[h] * gb1[h];
        gcn.b1[h] -= lr * (gcn.mb1[h] / b1c) / (Math.sqrt(gcn.vb1[h] / b2c) + 1e-8);
        for (let c = 0; c < 2; c++) {
          const g = gW2[h][c];
          gcn.mW2[h][c] = 0.9 * gcn.mW2[h][c] + 0.1 * g;
          gcn.vW2[h][c] = 0.999 * gcn.vW2[h][c] + 0.001 * g * g;
          gcn.W2[h][c] -= lr * (gcn.mW2[h][c] / b1c) / (Math.sqrt(gcn.vW2[h][c] / b2c) + 1e-8);
        }
      }
      for (let c = 0; c < 2; c++) {
        gcn.mb2[c] = 0.9 * gcn.mb2[c] + 0.1 * gb2[c];
        gcn.vb2[c] = 0.999 * gcn.vb2[c] + 0.001 * gb2[c] * gb2[c];
        gcn.b2[c] -= lr * (gcn.mb2[c] / b1c) / (Math.sqrt(gcn.vb2[c] / b2c) + 1e-8);
      }
    }
    gcnForwardOnly();
    drawGCN();
  }

  function drawGCN() {
    const cGraph = document.getElementById('gcn-graph-canvas');
    const cEmbed = document.getElementById('gcn-embed-canvas');
    if (!cGraph || !cEmbed || !gcn || !gcn.lastOut) return;

    const Out = gcn.lastOut;
    const labeledSet = new Set(getLabeledNodes().map(x => x[0]));
    const preds = Out.map(r => (r[0] >= r[1] ? 0 : 1));
    let correct = 0;
    for (let i = 0; i < N; i++) if (preds[i] === FACTIONS[i]) correct++;

    // 1) Graph canvas colored by predicted faction
    const ctx = cGraph.getContext('2d');
    const W = cGraph.width, H = cGraph.height;
    ctx.fillStyle = '#0b1019';
    ctx.fillRect(0, 0, W, H);

    ctx.strokeStyle = 'rgba(148,163,184,0.18)';
    ctx.lineWidth = 1;
    for (const [u, v] of KARATE_EDGES) {
      ctx.beginPath();
      ctx.moveTo(KARATE_POS[u][0] * W, KARATE_POS[u][1] * H);
      ctx.lineTo(KARATE_POS[v][0] * W, KARATE_POS[v][1] * H);
      ctx.stroke();
    }

    for (let i = 0; i < N; i++) {
      const x = KARATE_POS[i][0] * W, y = KARATE_POS[i][1] * H;
      const isLbl = labeledSet.has(i);
      const isOk = preds[i] === FACTIONS[i];
      const r = isLbl ? 12.5 : 9.5;
      ctx.beginPath();
      ctx.arc(x, y, r, 0, Math.PI * 2);
      ctx.fillStyle = preds[i] === 0 ? '#60a5fa' : '#2dd4bf';
      ctx.fill();
      ctx.lineWidth = isLbl ? 2.8 : isOk ? 1.2 : 2.4;
      ctx.strokeStyle = isLbl ? '#fbbf24' : isOk ? '#0b1019' : '#fb7185';
      ctx.stroke();

      ctx.font = `${isLbl ? '700' : '600'} 9.5px "JetBrains Mono", monospace`;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillStyle = '#0b1019';
      ctx.fillText(String(i), x, y + 0.5);
    }

    // 2) 2D Learned Embedding Scatter Plot (replaces visdom!)
    const ectx = cEmbed.getContext('2d');
    const EW = cEmbed.width, EH = cEmbed.height;
    ectx.fillStyle = '#0b1019';
    ectx.fillRect(0, 0, EW, EH);

    let maxAbs = 0.6;
    for (let i = 0; i < N; i++) {
      maxAbs = Math.max(maxAbs, Math.abs(Out[i][0]), Math.abs(Out[i][1]));
    }
    maxAbs *= 1.18;
    const pad = 32;
    const mapX = v => pad + ((v + maxAbs) / (2 * maxAbs)) * (EW - pad * 2);
    const mapY = v => EH - pad - ((v + maxAbs) / (2 * maxAbs)) * (EH - pad * 2);

    // Axes (0,0)
    ectx.strokeStyle = 'rgba(148,163,184,0.22)';
    ectx.lineWidth = 1;
    ectx.beginPath();
    ectx.moveTo(mapX(-maxAbs), mapY(0)); ectx.lineTo(mapX(maxAbs), mapY(0));
    ectx.moveTo(mapX(0), mapY(-maxAbs)); ectx.lineTo(mapX(0), mapY(maxAbs));
    ectx.stroke();

    // Diagonal decision boundary: logit_0 = logit_1
    ectx.strokeStyle = 'rgba(248,250,252,0.55)';
    ectx.lineWidth = 1.6;
    ectx.setLineDash([5, 5]);
    ectx.beginPath();
    ectx.moveTo(mapX(-maxAbs), mapY(-maxAbs));
    ectx.lineTo(mapX(maxAbs), mapY(maxAbs));
    ectx.stroke();
    ectx.setLineDash([]);

    // Plot all 34 nodes colored by TRUE faction so user sees separation!
    for (let i = 0; i < N; i++) {
      const px = mapX(Out[i][0]);
      const py = mapY(Out[i][1]);
      const isLbl = labeledSet.has(i);
      ectx.beginPath();
      ectx.arc(px, py, isLbl ? 9.5 : 7, 0, Math.PI * 2);
      ectx.fillStyle = FACTIONS[i] === 0 ? '#60a5fa' : '#2dd4bf';
      ectx.fill();
      ectx.lineWidth = isLbl ? 2.5 : 1;
      ectx.strokeStyle = isLbl ? '#fbbf24' : '#0b1019';
      ectx.stroke();

      ectx.font = '600 8.5px "JetBrains Mono", monospace';
      ectx.textAlign = 'center';
      ectx.textBaseline = 'middle';
      ectx.fillStyle = '#0b1019';
      ectx.fillText(String(i), px, py + 0.5);
    }

    ectx.font = '500 10px "JetBrains Mono", monospace';
    ectx.textAlign = 'left';
    ectx.fillStyle = '#94a3b8';
    ectx.fillText('logit[0] (Mr. Hi) →', EW - 134, EH - 10);
    ectx.fillText('↑ logit[1] (Officer)', 12, 16);

    document.getElementById('gcn-epoch').textContent = String(gcnEpoch);
    document.getElementById('gcn-loss').textContent = gcn.lastLoss.toFixed(4);
    document.getElementById('gcn-acc').textContent = `${correct}/34 (${Math.round((correct / N) * 100)}%)`;
    document.getElementById('gcn-lbls').textContent = `${labeledSet.size} / 34`;
  }

  function initLab5() {
    document.querySelectorAll('[data-gcnnorm]').forEach(btn => {
      btn.addEventListener('click', () => {
        document.querySelectorAll('[data-gcnnorm]').forEach(b => b.classList.remove('on'));
        btn.classList.add('on');
        gcnNormMode = btn.dataset.gcnnorm;
        resetGCN();
      });
    });
    document.querySelectorAll('[data-gcnrelu]').forEach(btn => {
      btn.addEventListener('click', () => {
        document.querySelectorAll('[data-gcnrelu]').forEach(b => b.classList.remove('on'));
        btn.classList.add('on');
        gcnFinalRelu = btn.dataset.gcnrelu === 'yes';
        resetGCN();
      });
    });
    document.querySelectorAll('[data-gcnlbl]').forEach(btn => {
      btn.addEventListener('click', () => {
        document.querySelectorAll('[data-gcnlbl]').forEach(b => b.classList.remove('on'));
        btn.classList.add('on');
        gcnLabelMode = btn.dataset.gcnlbl;
        resetGCN();
      });
    });
    const s1 = document.getElementById('gcn-step1');
    const s25 = document.getElementById('gcn-step25');
    const play = document.getElementById('gcn-play');
    const rst = document.getElementById('gcn-reset');
    if (s1) s1.addEventListener('click', () => stepGCN(1));
    if (s25) s25.addEventListener('click', () => stepGCN(25));
    if (rst) rst.addEventListener('click', resetGCN);
    if (play) {
      play.addEventListener('click', () => {
        if (gcnTimer) { clearInterval(gcnTimer); gcnTimer = null; play.textContent = '▶ Play Training'; return; }
        play.textContent = '⏸ Pause';
        gcnTimer = setInterval(() => {
          stepGCN(2);
          if (gcnEpoch >= 160) { clearInterval(gcnTimer); gcnTimer = null; play.textContent = '▶ Play Training'; }
        }, 40);
      });
    }
    resetGCN();
  }

  /* ==================== 8. LAB 6: GCN vs GAT ATTENTION ON NODE 8 ==================== */
  // Node 8 is the famous boundary member connected to 0, 2 (Mr. Hi) and 30, 32, 33 (Officer)
  const NODE8_NEIGHBORS = [
    { id: 0, role: 'Mr. Hi (Faction 0)', faction: 0, deg: DEG[0] },
    { id: 2, role: 'Mr. Hi ally (Faction 0)', faction: 0, deg: DEG[2] },
    { id: 30, role: 'Officer ally (Faction 1)', faction: 1, deg: DEG[30] },
    { id: 32, role: 'Officer ally (Faction 1)', faction: 1, deg: DEG[32] },
    { id: 33, role: 'Officer John A. (Faction 1)', faction: 1, deg: DEG[33] }
  ];

  function renderGAT() {
    const sOff = document.getElementById('gat-officer');
    const sTemp = document.getElementById('gat-sharp');
    const rows = document.getElementById('gat-rows');
    if (!sOff || !sTemp || !rows) return;

    const affinityOfficer = parseFloat(sOff.value); // -2 .. +2
    const sharp = parseFloat(sTemp.value); // 0.5 .. 3.0
    document.getElementById('gat-officer-val').textContent = (affinityOfficer >= 0 ? '+' : '') + affinityOfficer.toFixed(2);
    document.getElementById('gat-sharp-val').textContent = sharp.toFixed(1) + '×';

    // Fixed GCN weights normalized to sum to 1 across the 5 neighbors for clear comparison
    const gcnRaw = NODE8_NEIGHBORS.map(n => 1 / Math.sqrt((DEG[8] + 1) * (n.deg + 1)));
    const gcnSum = gcnRaw.reduce((a, b) => a + b, 0);
    const gcnW = gcnRaw.map(v => v / gcnSum);

    // Learned GAT softmax attention weights
    const scores = NODE8_NEIGHBORS.map(n => {
      const base = n.faction === 1 ? affinityOfficer : -affinityOfficer;
      return base * sharp;
    });
    const mx = Math.max(...scores);
    const exps = scores.map(s => Math.exp(s - mx));
    const expSum = exps.reduce((a, b) => a + b, 0);
    const gatW = exps.map(e => e / expSum);

    rows.innerHTML = NODE8_NEIGHBORS.map((n, i) => `
      <div style="display:grid;grid-template-columns:155px 1fr 1fr;gap:12px;align-items:center;padding:8px 0;border-bottom:1px solid var(--line);font-size:13px;">
        <div>
          <span class="chip ${n.faction === 0 ? 'accent' : 'teal'}">Node ${n.id}</span>
          <div style="font-size:11px;color:var(--muted);margin-top:2px;">deg ${n.deg} · ${n.faction === 0 ? 'Mr. Hi' : 'Officer'}</div>
        </div>
        <div>
          <div style="display:flex;justify-content:space-between;font-family:var(--font-mono);font-size:11.5px;margin-bottom:3px;">
            <span>GCN (fixed)</span><b>${(gcnW[i] * 100).toFixed(1)}%</b>
          </div>
          <div class="bar-meter"><div class="bar-fill" style="width:${(gcnW[i] * 100).toFixed(1)}%"></div></div>
        </div>
        <div>
          <div style="display:flex;justify-content:space-between;font-family:var(--font-mono);font-size:11.5px;margin-bottom:3px;">
            <span>GAT (α<sub>8,${n.id}</sub>)</span><b>${(gatW[i] * 100).toFixed(1)}%</b>
          </div>
          <div class="bar-meter"><div class="bar-fill teal" style="width:${(gatW[i] * 100).toFixed(1)}%"></div></div>
        </div>
      </div>
    `).join('');

    const gcnOffShare = NODE8_NEIGHBORS.reduce((s, n, i) => s + (n.faction === 1 ? gcnW[i] : 0), 0);
    const gatOffShare = NODE8_NEIGHBORS.reduce((s, n, i) => s + (n.faction === 1 ? gatW[i] : 0), 0);
    document.getElementById('gat-summary').innerHTML =
      `Total weight given to Officer's side: <b>GCN = ${(gcnOffShare * 100).toFixed(0)}%</b> (fixed purely by node degrees) vs. <b>GAT = ${(gatOffShare * 100).toFixed(0)}%</b> (learned from neighbor feature compatibility).`;
  }

  function initLab6() {
    const sOff = document.getElementById('gat-officer');
    const sTemp = document.getElementById('gat-sharp');
    if (sOff) sOff.addEventListener('input', renderGAT);
    if (sTemp) sTemp.addEventListener('input', renderGAT);
    renderGAT();
  }

  /* ==================== 9. INTERACTIVE 6-BAND CODE LINKING ==================== */
  function initCodeBands() {
    document.querySelectorAll('[data-band-group]').forEach(group => {
      const codeBody = group.querySelector('.src-body');
      const mapList = group.querySelector('.map');
      if (!codeBody || !mapList) return;

      const setFocus = (band) => {
        if (band === null) {
          codeBody.classList.remove('has-focus');
          mapList.classList.remove('has-focus');
          group.querySelectorAll('.is-focused').forEach(el => el.classList.remove('is-focused'));
          return;
        }
        codeBody.classList.add('has-focus');
        mapList.classList.add('has-focus');
        group.querySelectorAll('[data-band]').forEach(el => {
          el.classList.toggle('is-focused', el.dataset.band === band);
        });
      };

      group.querySelectorAll('[data-band]').forEach(el => {
        el.addEventListener('mouseenter', () => setFocus(el.dataset.band));
        el.addEventListener('mouseleave', () => setFocus(null));
      });
    });
  }

  /* ==================== BOOT ==================== */
  initLab1();
  initLab2();
  initLab3();
  initLab4();
  initLab5();
  initLab6();
  initCodeBands();
  handleRoute();
})();
