'use strict';

const $ = id => document.getElementById(id);

const STATE = {
  route: 'home',
  method: 'score',     // ddpm | score | flow
  dataset: 'cities',   // cities | sphere
  useClient: false,
  clientEngine: null,
  metadata: null,
  packet: null,
  frame: 0,
  cursor: 0,
  playing: false,
  lastTime: 0,
  busy: false,
  reqId: 0,
  fieldData: null,
  fieldKey: '',
  fieldTimer: null,
  bgCache: null,
  view: { yaw: -0.55, pitch: -0.22, zoom: 1, panX: 0, panY: 0 },
};

function renderMath(el) {
  if (!el || typeof window.renderMathInElement !== 'function') return;
  try {
    window.renderMathInElement(el, {
      delimiters: [
        { left: '$$', right: '$$', display: true },
        { left: '\\(', right: '\\)', display: false },
      ],
      throwOnError: false,
    });
  } catch (_) {}
}

const LAB_BRIEFS = {
  ddpm: {
    kicker: '01 · Stochastic Denoising (DDPM)',
    title: 'DDPM: noisy steps between a cloud and the coasts',
    html: `<h2>How DDPM moves the cloud</h2>
      <p>During training, we corrupt a real place with Gaussian noise at a random level \\(t\\) and train a neural network to predict the noise (or velocity \\(v\\)). At generation time, we start from fresh Gaussian noise, step toward the learned reverse mean, and inject scheduled randomness at every intermediate step.</p>
      <div class="math-block">$$x_t = \\sqrt{\\bar{\\alpha}_t}\\,x_0 + \\sqrt{1 - \\bar{\\alpha}_t}\\,\\varepsilon, \\qquad x_{t-1} = \\mu_\\theta(x_t, t) + \\sigma_t\\,z$$</div>
      <p>Try <strong>Earth · Core ↔ Coasts</strong> to watch coastal cities dive inward toward Earth’s coordinate core (radius ≈ 1.7) and surface back onto the radius-8 shell, or check the live <strong>path/chord</strong> straightness metric to see how per-step noise creates zig-zags compared to Flow Matching.</p>`
  },
  score: {
    kicker: '02 · Score Diffusion & DDIM',
    title: 'Score Diffusion: read the density slope, reshape the cloud',
    html: `<h2>From noise predictor to density gradient</h2>
      <p>A denoiser implicitly learns the score field of the blurred data: \\(s_t(x) = \\nabla_x \\log p_t(x) = -\\mathbb{E}[\\varepsilon \\mid x_t = x] / \\sqrt{1 - \\bar{\\alpha}_t}\\). Enable <strong>Show learned score field</strong> above and scrub the noise slider—or pick a country and switch to <strong>Implicit classifier</strong> to see \\(\\nabla_x \\log p(\\text{country} \\mid x_t) = s_{\\text{cond}} - s_{\\text{free}}\\).</p>
      <div class="math-block">$$\\hat{x}_0 = \\sqrt{\\bar{\\alpha}_t}\\,x_t - \\sqrt{1 - \\bar{\\alpha}_t}\\,v_\\theta, \\qquad x_{t-1} = \\sqrt{\\bar{\\alpha}_{t-1}}\\,\\hat{x}_0 + \\sqrt{1 - \\bar{\\alpha}_{t-1}}\\,\\hat{\\varepsilon}$$</div>
      <p>Switch <strong>Display coordinate</strong> between <em>Null Island (0, 0)</em> (\\(z_t = \\sqrt{\\bar{\\alpha}_t}\\,x_t\\)), the <em>Gaussian cloud</em> (\\(x_t\\)), and <em>Tweedie’s clean estimate</em> (\\(\\mathbb{E}[x_0 \\mid x_t]\\)) on the exact same trajectory.</p>`
  },
  flow: {
    kicker: '03 · Time-Dependent Transport (Flow Matching)',
    title: 'Flow Matching: straight training bridges, curved ODE routes',
    html: `<h2>Averaging crossing itineraries into one velocity field</h2>
      <p>Draw a Gaussian point \\(z\\) and a city \\(c\\) independently, and connect them with a straight line \\(x_t = (1 - t)z + tc\\) of constant velocity \\(c - z\\). Because many bridges cross through the same region, least-squares regression learns their conditional average velocity \\(u^*(x, t) = \\mathbb{E}[c - z \\mid x_t = x]\\).</p>
      <div class="math-block">$$u_\\theta(x, t) \\approx \\mathbb{E}[c - z \\mid x_t = x] = \\frac{\\mathbb{E}[c \\mid x_t = x] - x}{1 - t}, \\qquad \\frac{dx}{dt} = u_\\theta(x, t)$$</div>
      <p>Try the <strong>4-step Flow · Earth beam</strong> preset to see our trained 3D <code>SphereFlowNet</code> shoot almost dead straight through Earth’s mantle and land on the radius-8 coastal shell in just 4 midpoint steps.</p>`
  },
};

const canvas = $('canvas');
const ctx = canvas.getContext('2d');
const flatCanvas = $('flat-canvas');
const flatCtx = flatCanvas.getContext('2d');
const dockFlatCanvas = $('sphere-flat-canvas');
const dockFlatCtx = dockFlatCanvas.getContext('2d');
let flatBgCache = null;

/* ==================== THEME ==================== */
function applyTheme(theme) {
  if (window.SiteTheme) {
    window.SiteTheme.set(theme);
  } else {
    document.documentElement.dataset.theme = theme;
    try { localStorage.setItem('site-theme', theme); localStorage.setItem('t2p-theme', theme); } catch (_) {}
  }
  const btn = $('theme-toggle');
  if (btn) btn.textContent = theme === 'dark' ? '☀ Light' : '☾ Dark';
}
if ($('theme-toggle')) {
  $('theme-toggle').addEventListener('click', () => {
    applyTheme(document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark');
  });
}
if (!window.SiteTheme) {
  try {
    const saved = localStorage.getItem('site-theme') || localStorage.getItem('t2p-theme');
    if (saved === 'light' || saved === 'dark') applyTheme(saved);
  } catch (_) {}
}

/* ==================== ROUTING ==================== */
function showRoute(rawHash) {
  const hash = (rawHash || 'home').replace(/^#/, '');
  let targetRoute = ['home', 'lab', 'theory', 'unify'].includes(hash) ? hash : null;
  let anchorEl = null;

  if (!targetRoute && hash) {
    anchorEl = document.getElementById(hash);
    if (anchorEl) {
      const parent = anchorEl.closest('section.view');
      if (parent) targetRoute = parent.id.replace('view-', '');
    }
  }
  if (!targetRoute) targetRoute = 'home';

  STATE.route = targetRoute;
  if (targetRoute !== 'lab') stopPlayback();

  for (const name of ['home', 'lab', 'theory', 'unify']) {
    $('view-' + name).hidden = name !== targetRoute;
  }
  document.querySelectorAll('.site-nav a').forEach(a => {
    if (a.dataset.route === targetRoute) a.setAttribute('aria-current', 'page');
    else a.removeAttribute('aria-current');
  });

  if (targetRoute === 'lab') {
    syncLabControls();
    draw();
  }
  if (anchorEl) {
    requestAnimationFrame(() => anchorEl.scrollIntoView({ block: 'start' }));
  } else {
    window.scrollTo(0, 0);
  }
}

/* ==================== LAB CONTROLS & PRESETS ==================== */
function syncLabControls() {
  const m = STATE.method;
  const isSphere = STATE.dataset === 'sphere';
  const brief = LAB_BRIEFS[m];
  $('lab-kicker').textContent = brief.kicker;
  $('lab-title').textContent = brief.title;
  $('lab-brief').innerHTML = brief.html;
  renderMath($('lab-brief'));

  document.querySelectorAll('[data-method]').forEach(b => b.setAttribute('aria-selected', String(b.dataset.method === m)));
  document.querySelectorAll('[data-dataset]').forEach(b => b.setAttribute('aria-selected', String(b.dataset.dataset === STATE.dataset)));

  $('stage').classList.toggle('is-map', !isSphere);
  $('group-view-mode').hidden = isSphere || m === 'flow';
  $('group-sphere-view').hidden = !isSphere || m === 'flow';
  $('group-flow-mode').hidden = m !== 'flow';
  $('group-country').hidden = isSphere;
  $('wrap-guidance').hidden = isSphere || !$('ctrl-country').value;
  $('group-eta').hidden = m !== 'score';
  $('group-solver').hidden = m !== 'flow';
  $('group-field').hidden = m === 'ddpm';
  $('wrap-score-field-kind').hidden = m !== 'score' || isSphere || !$('ctrl-arrows').checked || !$('ctrl-country').value;
  $('wrap-field-kind').hidden = m !== 'flow' || !$('ctrl-arrows').checked;
  $('btn-flat-map').hidden = !isSphere;
  $('sphere-map-card').hidden = !isSphere;

  $('arrows-text').textContent = m === 'flow'
    ? 'Show velocity field u(x, t)'
    : 'Show learned score field ∇ log p_t(x)';

  const showProbe = m !== 'ddpm' && $('ctrl-arrows').checked && !STATE.packet && !isSphere;
  $('wrap-probe-level').hidden = !showProbe;
  const probe = $('ctrl-probe-level');
  if (m === 'flow') {
    probe.min = '0'; probe.max = '99'; probe.step = '1';
    if (Number(probe.value) > 99) probe.value = '40';
    $('val-probe-level').textContent = `t = ${(Number(probe.value) / 100).toFixed(2)}`;
  } else {
    probe.min = '10'; probe.max = '990'; probe.step = '10';
    if (Number(probe.value) < 10) probe.value = '400';
    $('val-probe-level').textContent = `noise level ${probe.value}`;
  }

  if (isSphere) {
    $('btn-generate').textContent = m === 'flow' && $('ctrl-flow-mode').value === 'bridges'
      ? 'Show bridges · core → coasts'
      : 'Surface · core → coasts';
    $('btn-corrupt').textContent = 'Dive · coasts → core';
    $('stage-help').textContent = 'Drag to rotate globe · scroll or +/− to zoom · arrow keys to spin';
  } else {
    $('btn-generate').textContent = m === 'flow' && $('ctrl-flow-mode').value === 'bridges'
      ? 'Show bridges · noise → cities'
      : 'Generate · noise → cities';
    $('btn-corrupt').textContent = m === 'flow'
      ? 'Reverse · cities → noise'
      : 'Corrupt · cities → noise';
    $('stage-help').textContent = 'Drag to pan · scroll or +/− to zoom · arrow keys to nudge';
  }
  updateStageTag();
}

function updateStageTag() {
  const isSphere = STATE.dataset === 'sphere';
  const base = isSphere ? '3D Earth · core ↔ coasts' : '2D Map';
  if (!STATE.packet) {
    $('stage-tag').textContent = isSphere
      ? '3D Earth · 1,293 coastal locations (radius 8)'
      : '2D Map · 12,948 cities · Null Island (0°, 0°)';
    return;
  }
  const p = STATE.packet;
  let sub = p.action === 'corrupt'
    ? (isSphere ? 'diving to core' : 'corrupting to noise')
    : (p.mode === 'bridges' ? 'straight training bridges' : 'generating places');
  if (!isSphere && p.method !== 'flow') {
    const vm = $('ctrl-view').value;
    sub += vm === 'origin' ? ' · Null Island (0,0)' : vm === 'tweedie' ? ' · Tweedie E[x₀|x_t]' : ' · Gaussian cloud x_t';
  } else if (isSphere && p.method !== 'flow' && $('ctrl-sphere-view').value === 'tweedie') {
    sub += ' · Tweedie E[x₀|x_t]';
  }
  $('stage-tag').textContent = `${base} · ${sub}`;
}

function clearPacket(msg = 'Settings updated. Press Generate or Corrupt to run.') {
  stopPlayback();
  STATE.reqId++;
  STATE.packet = null;
  STATE.frame = 0;
  STATE.cursor = 0;
  STATE.fieldData = null;
  STATE.fieldKey = '';
  $('btn-play').disabled = true;
  $('btn-restart').disabled = true;
  $('ctrl-frame').disabled = true;
  $('ctrl-frame').value = 0;
  $('frame-label').textContent = '—';
  $('metrics-line').textContent = '';
  $('landings-box').hidden = true;
  $('run-note').textContent = '';
  $('status-line').textContent = msg;
  $('stage-empty').hidden = $('ctrl-arrows').checked && !STATE.dataset.includes('sphere');
  syncLabControls();
  if ($('ctrl-arrows').checked && STATE.method !== 'ddpm' && STATE.dataset === 'cities') scheduleField();
  draw();
}

function resetView() {
  STATE.view = { yaw: -0.55, pitch: -0.22, zoom: 1, panX: 0, panY: 0 };
  STATE.bgCache = null;
}

async function runSample(action) {
  if (STATE.busy) return;
  const n = Number($('ctrl-n').value);
  const seed = Number($('ctrl-seed').value);
  if (!Number.isInteger(n) || n < 1 || n > 250 || !Number.isInteger(seed) || seed < 0 || seed > 4294967295) {
    $('status-line').textContent = 'Use 1–250 samples and a valid nonnegative seed.';
    return;
  }

  const req = ++STATE.reqId;
  STATE.busy = true;
  stopPlayback();
  $('btn-generate').disabled = true;
  $('btn-corrupt').disabled = true;
  $('status-line').textContent = 'Computing trajectories…';

  const body = {
    method: STATE.method,
    dataset: STATE.dataset,
    action,
    mode: STATE.method === 'flow' ? $('ctrl-flow-mode').value : 'field',
    corrupt_mode: STATE.method === 'flow' ? $('ctrl-corrupt-mode').value : 'ode_reverse',
    solver: $('ctrl-solver').value,
    steps: Number($('ctrl-steps').value),
    eta: STATE.method === 'score' ? Number($('ctrl-eta').value) : 1.0,
    country: STATE.dataset === 'cities' ? $('ctrl-country').value : '',
    guidance: STATE.dataset === 'cities' && $('ctrl-country').value ? Number($('ctrl-guidance').value) : 1.0,
    n,
    seed,
  };

  try {
    let data;
    if (STATE.useClient && STATE.clientEngine) {
      data = await STATE.clientEngine.sample(body, frac => {
        if (req === STATE.reqId) $('status-line').textContent = `Computing in browser… ${Math.round(frac * 100)}%`;
      });
    } else {
      const res = await fetch('api/sample', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
      });
      data = await res.json();
      if (!res.ok) throw new Error(data.error || 'Sampling failed');
    }
    if (req !== STATE.reqId) return;

    STATE.packet = data;
    STATE.frame = 0;
    STATE.cursor = 0;
    STATE.fieldData = null;
    STATE.fieldKey = '';
    $('ctrl-frame').max = data.path.length - 1;
    $('ctrl-frame').value = 0;
    $('ctrl-frame').disabled = false;
    $('btn-play').disabled = false;
    $('btn-restart').disabled = false;
    $('stage-empty').hidden = true;
    $('status-line').textContent = `${data.n} trajectories ready · seed ${data.seed}`;
    $('run-note').textContent = data.description;
    renderMetrics(data);
    syncLabControls();
    draw();
    if (!matchMedia('(prefers-reduced-motion: reduce)').matches) startPlayback();
  } catch (err) {
    if (req === STATE.reqId) $('status-line').textContent = err.message;
  } finally {
    STATE.busy = false;
    $('btn-generate').disabled = false;
    $('btn-corrupt').disabled = false;
  }
}

function renderMetrics(p) {
  const box = $('landings-box');
  box.innerHTML = '';
  box.hidden = true;
  const s = p.stats || {};
  const straight = s.straightness !== undefined ? ` · path/chord ${s.straightness.toFixed(2)}×` : '';

  if (p.action === 'corrupt') {
    $('metrics-line').textContent = (p.dataset === 'sphere'
      ? 'Forward dive into Earth’s core cloud (typical r ≈ 1.7)'
      : 'Forward corruption into the Null Island Gaussian cloud') + straight;
    if (p.dive_origins && p.dive_origins.length) {
      box.hidden = false;
      box.innerHTML = '<div><strong>Diving from coastal cities:</strong></div>' +
        p.dive_origins.slice(0, 6).map(o => `<div>• ${o.city}, ${o.country} → core</div>`).join('');
    }
    return;
  }

  const dist = s.median_km === null || s.median_km === undefined
    ? 'no valid endpoints'
    : `median ${s.median_km.toFixed(1)} km · p95 ${s.p95_km.toFixed(1)} km`;
  if (p.dataset === 'cities') {
    const pct = ((s.inside / p.n) * 100).toFixed(1);
    $('metrics-line').textContent = `${s.inside}/${p.n} inside (${pct}%) · ${dist}${straight}`;
  } else {
    $('metrics-line').textContent = `median r ${s.median_radius.toFixed(3)} / 8 (|Δr| ${s.radius_error.toFixed(3)}) · ${dist}${straight}`;
    if (p.landings && p.landings.length) {
      box.hidden = false;
      box.innerHTML = '<div><strong>Sample landings (nearest coastal city):</strong></div>' +
        p.landings.slice(0, 6).map(l => `<div>• ~${l.km} km from ${l.city} · r=${l.radius}</div>`).join('');
    }
  }
}

async function applyPreset(name) {
  location.hash = 'lab';
  showRoute('lab');
  resetView();
  $('ctrl-arrows').checked = false;
  $('ctrl-country').value = '';
  $('ctrl-score-field-kind').value = 'learned';
  $('ctrl-eta').value = '0';
  $('val-eta').textContent = '0.00';
  $('ctrl-guidance').value = '2.0';
  $('val-guidance').textContent = '2.0';
  $('ctrl-flow-mode').value = 'field';
  $('ctrl-steps').value = '128';
  $('ctrl-solver').value = 'midpoint';
  $('ctrl-view').value = 'origin';
  $('ctrl-sphere-view').value = 'latent';

  if (name === 'earth-dive') {
    STATE.method = 'ddpm'; STATE.dataset = 'sphere'; $('ctrl-n').value = 72; $('ctrl-seed').value = 7;
    syncLabControls(); await runSample('corrupt');
  } else if (name === 'earth-surface') {
    STATE.method = 'ddpm'; STATE.dataset = 'sphere'; $('ctrl-n').value = 80; $('ctrl-seed').value = 42;
    syncLabControls(); await runSample('generate');
  } else if (name === 'earth-flow-4') {
    STATE.method = 'flow'; STATE.dataset = 'sphere'; $('ctrl-steps').value = '4'; $('ctrl-solver').value = 'midpoint';
    $('ctrl-n').value = 80; $('ctrl-seed').value = 42;
    syncLabControls(); await runSample('generate');
  } else if (name === 'null-island') {
    STATE.method = 'score'; STATE.dataset = 'cities'; $('ctrl-view').value = 'origin'; $('ctrl-n').value = 100; $('ctrl-seed').value = 12;
    syncLabControls(); await runSample('generate');
  } else if (name === 'japan-cfg') {
    STATE.method = 'score'; STATE.dataset = 'cities'; $('ctrl-country').value = 'JP';
    $('ctrl-guidance').value = '2.0'; $('val-guidance').textContent = '2.0';
    $('ctrl-view').value = 'origin'; $('ctrl-arrows').checked = true; $('ctrl-n').value = 90; $('ctrl-seed').value = 42;
    syncLabControls(); await runSample('generate');
  } else if (name === 'classifier-greece') {
    STATE.method = 'score'; STATE.dataset = 'cities'; $('ctrl-country').value = 'GR';
    $('ctrl-arrows').checked = true; $('ctrl-score-field-kind').value = 'classifier';
    $('ctrl-probe-level').value = '500';
    clearPacket('Implicit classifier gradient ∇ log p(Greece | x_t) = s_cond − s_free. Try switching countries or scrubbing the noise slider.');
  } else if (name === 'score-sinks') {
    STATE.method = 'score'; STATE.dataset = 'cities'; $('ctrl-arrows').checked = true;
    $('ctrl-probe-level').value = '700';
    clearPacket('Drag the noise slider below "Show learned score field" from 800 down to 60 to watch one global sink split into nine countries.');
  } else if (name === 'flow-bridges') {
    STATE.method = 'flow'; STATE.dataset = 'cities'; $('ctrl-flow-mode').value = 'bridges';
    $('ctrl-arrows').checked = true; $('ctrl-n').value = 60; $('ctrl-seed').value = 42;
    syncLabControls(); await runSample('generate');
  }
}

/* ==================== VECTOR FIELD QUERY ==================== */
function currentFieldLevel() {
  if (STATE.packet) {
    const val = STATE.packet.levels[STATE.frame];
    return STATE.method === 'flow' ? Math.min(0.99, Math.max(0.0, val)) : Math.max(10, Math.min(990, Math.round(val)));
  }
  const v = Number($('ctrl-probe-level').value);
  return STATE.method === 'flow' ? v / 100 : v;
}

function activeFieldKind() {
  if (STATE.method === 'flow') return $('ctrl-field-kind').value;
  if (STATE.method === 'score' && STATE.dataset === 'cities' && $('ctrl-country').value) {
    return $('ctrl-score-field-kind').value;
  }
  return 'learned';
}

function makeFieldKey() {
  const lvl = currentFieldLevel();
  const qLvl = STATE.method === 'flow' ? lvl.toFixed(2) : Math.round(lvl / 10) * 10;
  return [
    STATE.method, STATE.dataset, activeFieldKind(),
    $('ctrl-country').value, $('ctrl-guidance').value,
    qLvl, STATE.packet ? STATE.frame : 'probe'
  ].join(':');
}

function scheduleField() {
  if (STATE.method === 'ddpm' || !$('ctrl-arrows').checked) return;
  const key = makeFieldKey();
  if (key === STATE.fieldKey || STATE.fieldTimer) return;
  if (STATE.dataset === 'sphere' && !STATE.packet) return;

  STATE.fieldTimer = setTimeout(async () => {
    STATE.fieldTimer = null;
    if (!$('ctrl-arrows').checked || STATE.method === 'ddpm') return;
    const reqKey = makeFieldKey();
    STATE.fieldKey = reqKey;

    const payload = {
      method: STATE.method,
      dataset: STATE.dataset,
      field_kind: activeFieldKind(),
      country: STATE.dataset === 'cities' ? $('ctrl-country').value : '',
      guidance: STATE.dataset === 'cities' && $('ctrl-country').value ? Number($('ctrl-guidance').value) : 1.0,
      level: currentFieldLevel(),
      grid: STATE.dataset === 'cities',
    };
    if (STATE.dataset === 'sphere') {
      payload.positions = STATE.packet.path[STATE.frame].slice(0, 40);
    }

    try {
      let data;
      if (STATE.useClient && STATE.clientEngine) {
        data = await STATE.clientEngine.field(payload);
      } else {
        const res = await fetch('api/field', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(payload),
        });
        data = await res.json();
        if (!res.ok) { STATE.fieldKey = ''; return; }
      }
      if (reqKey === makeFieldKey()) {
        STATE.fieldData = { key: reqKey, ...data };
        draw();
      }
    } catch (_) {
      STATE.fieldKey = '';
    }
  }, 90);
}

/* ==================== PLAYBACK ==================== */
function stopPlayback() {
  STATE.playing = false;
  $('btn-play').textContent = 'Play';
  STATE.lastTime = 0;
}

function startPlayback() {
  if (!STATE.packet) return;
  if (STATE.frame >= STATE.packet.path.length - 1) {
    STATE.frame = 0;
    STATE.cursor = 0;
  }
  STATE.playing = true;
  $('btn-play').textContent = 'Pause';
  STATE.lastTime = 0;
}

function tick(now) {
  if (STATE.playing && STATE.packet) {
    if (STATE.lastTime) {
      const dt = Math.min(now - STATE.lastTime, 100) / 1000;
      const speed = Number($('ctrl-speed').value);
      STATE.cursor += dt * (STATE.packet.path.length - 1) / 7.5 * speed;
    }
    STATE.lastTime = now;
    STATE.frame = Math.min(Math.floor(STATE.cursor), STATE.packet.path.length - 1);
    $('ctrl-frame').value = STATE.frame;
    draw();
    if (STATE.frame === STATE.packet.path.length - 1) stopPlayback();
  }
  requestAnimationFrame(tick);
}

/* ==================== CANVAS RENDERING ==================== */
function sizeCanvas(el, context) {
  const r = el.getBoundingClientRect();
  if (!r.width || !r.height) return null;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = Math.round(r.width * dpr);
  const h = Math.round(r.height * dpr);
  if (el.width !== w || el.height !== h) { el.width = w; el.height = h; }
  context.setTransform(dpr, 0, 0, dpr, 0, 0);
  return [r.width, r.height];
}

function mapProject(p, w, h, zoom = 1, px = 0, py = 0) {
  const scale = Math.min((w - 32) / 360, (h - 56) / 180) * zoom;
  return [w / 2 + p[0] * scale + px, h / 2 - p[1] * scale + py];
}

function sphereProject(p, w, h) {
  const x = p[0], y = p[2], z = p[1];
  const cy = Math.cos(STATE.view.yaw), sy = Math.sin(STATE.view.yaw);
  const cp = Math.cos(STATE.view.pitch), sp = Math.sin(STATE.view.pitch);
  const xx = cy * x + sy * z;
  const zz = -sy * x + cy * z;
  const yy = cp * y - sp * zz;
  const depth = sp * y + cp * zz;
  const scale = Math.min(w, h) * 0.42 / 8 * STATE.view.zoom;
  return [w / 2 + xx * scale, h / 2 - yy * scale, depth];
}

function latLonToXYZ(p, r = 8) {
  const lat = p[1] * Math.PI / 180;
  const lon = p[0] * Math.PI / 180;
  return [r * Math.cos(lat) * Math.cos(lon), r * Math.cos(lat) * Math.sin(lon), r * Math.sin(lat)];
}

function xyzToLonLat(p) {
  const r = Math.hypot(p[0], p[1], p[2]) || 1e-12;
  return [Math.atan2(p[1], p[0]) * 180 / Math.PI, Math.asin(Math.max(-1, Math.min(1, p[2] / r))) * 180 / Math.PI];
}

function strokePolyline(c, pts, project, color, width = 1) {
  c.strokeStyle = color; c.lineWidth = width; c.beginPath();
  let active = false, last = null;
  for (const p of pts) {
    const q = project(p);
    if (q[2] !== undefined && q[2] < 0) { active = false; last = null; continue; }
    if (!active || (last && Math.abs(q[0] - last[0]) > 260)) { c.moveTo(q[0], q[1]); active = true; }
    else c.lineTo(q[0], q[1]);
    last = q;
  }
  c.stroke();
}

function drawMapBackground(c, w, h, zoom = 1, px = 0, py = 0, highlightCode = '') {
  c.fillStyle = '#081523';
  c.fillRect(0, 0, w, h);
  const project = p => mapProject(p, w, h, zoom, px, py);

  for (let lon = -180; lon <= 180; lon += 30) strokePolyline(c, [[lon, -90], [lon, 90]], project, '#15293c', 0.9);
  for (let lat = -90; lat <= 90; lat += 30) strokePolyline(c, [[-180, lat], [180, lat]], project, '#15293c', 0.9);

  if (STATE.metadata) {
    for (const poly of STATE.metadata.rings) {
      c.beginPath();
      for (const ring of poly.rings) {
        for (let i = 0; i < ring.length; i++) {
          const q = project(ring[i]);
          if (i === 0) c.moveTo(q[0], q[1]);
          else c.lineTo(q[0], q[1]);
        }
        c.closePath();
      }
      const isWanted = highlightCode && poly.code === highlightCode;
      c.fillStyle = isWanted ? '#1c4041' : poly.home ? '#1e3032' : '#15222c';
      c.fill('evenodd');
      c.strokeStyle = isWanted ? '#5eead4' : poly.home ? '#45686b' : '#2d3f4d';
      c.lineWidth = isWanted ? 1.25 : 0.6;
      c.stroke();
    }
  }

  // Null Island (0, 0) marker
  const o = project([0, 0]);
  c.strokeStyle = '#9db4c8';
  c.lineWidth = 1.1;
  c.beginPath();
  c.moveTo(o[0] - 7, o[1]); c.lineTo(o[0] + 7, o[1]);
  c.moveTo(o[0], o[1] - 7); c.lineTo(o[0], o[1] + 7);
  c.stroke();
  c.fillStyle = '#8aa4bc';
  c.font = '10px ui-monospace, monospace';
  c.fillText('(0,0)', o[0] + 8, o[1] + 3);
}

function drawDot(c, q, color, r = 2, alpha = 1) {
  c.globalAlpha = alpha;
  c.fillStyle = color;
  c.beginPath();
  c.arc(q[0], q[1], r, 0, Math.PI * 2);
  c.fill();
  c.globalAlpha = 1;
}

function activeTrack() {
  const p = STATE.packet;
  if (!p) return null;
  if (p.dataset === 'cities' && p.method !== 'flow') {
    const mode = $('ctrl-view').value;
    if (mode === 'origin' && p.origin_path) return p.origin_path;
    if (mode === 'tweedie' && p.tweedie_path) return p.tweedie_path;
  }
  if (p.dataset === 'sphere' && p.method !== 'flow' && $('ctrl-sphere-view').value === 'tweedie' && p.tweedie_path) {
    return p.tweedie_path;
  }
  return p.path;
}

function draw() {
  if (STATE.route !== 'lab') return;
  const size = sizeCanvas(canvas, ctx);
  if (!size) return;
  const [w, h] = size;
  const isSphere = STATE.dataset === 'sphere';
  const project = isSphere
    ? p => sphereProject(p, w, h)
    : p => mapProject(p, w, h, STATE.view.zoom, STATE.view.panX, STATE.view.panY);

  if (isSphere) {
    ctx.fillStyle = '#07101c';
    ctx.fillRect(0, 0, w, h);

    const center = project([0, 0, 0]);
    const shellPx = Math.min(w, h) * 0.42 * STATE.view.zoom;

    // Translucent 3D ocean globe body so continents & internal core are both readable
    const globeGrad = ctx.createRadialGradient(
      center[0] - shellPx * 0.25, center[1] - shellPx * 0.25, shellPx * 0.08,
      center[0], center[1], shellPx
    );
    globeGrad.addColorStop(0, 'rgba(20, 52, 82, 0.36)');
    globeGrad.addColorStop(0.75, 'rgba(10, 28, 48, 0.48)');
    globeGrad.addColorStop(1, 'rgba(6, 16, 30, 0.72)');
    ctx.fillStyle = globeGrad;
    ctx.beginPath();
    ctx.arc(center[0], center[1], shellPx, 0, Math.PI * 2);
    ctx.fill();

    // Glowing inner Gaussian core halo (typical radius ~1.7 inside radius-8 Earth)
    const corePx = shellPx / 8 * 1.9;
    const grad = ctx.createRadialGradient(center[0], center[1], 1, center[0], center[1], corePx);
    grad.addColorStop(0, 'rgba(94, 234, 212, 0.36)');
    grad.addColorStop(0.65, 'rgba(94, 234, 212, 0.09)');
    grad.addColorStop(1, 'rgba(94, 234, 212, 0)');
    ctx.fillStyle = grad;
    ctx.beginPath();
    ctx.arc(center[0], center[1], corePx, 0, Math.PI * 2);
    ctx.fill();

    // Back-hemisphere faint coastlines for glass-Earth 3D depth
    if (STATE.metadata) {
      ctx.strokeStyle = 'rgba(72, 114, 138, 0.16)';
      ctx.lineWidth = 0.65;
      for (const poly of STATE.metadata.rings) {
        ctx.beginPath();
        let active = false;
        const ring = poly.rings[0];
        for (let i = 0; i < ring.length; i += 2) {
          const q = project(latLonToXYZ(ring[i]));
          if (q[2] >= 0) { active = false; continue; }
          if (!active) { ctx.moveTo(q[0], q[1]); active = true; }
          else ctx.lineTo(q[0], q[1]);
        }
        ctx.stroke();
      }
    }

    // Graticule (front hemisphere)
    for (let lon = -180; lon < 180; lon += 20) {
      const pts = Array.from({ length: 61 }, (_, i) => latLonToXYZ([lon, -90 + i * 3]));
      strokePolyline(ctx, pts, project, 'rgba(42, 82, 118, 0.42)', 0.75);
    }
    for (let lat = -60; lat <= 60; lat += 20) {
      const pts = Array.from({ length: 121 }, (_, i) => latLonToXYZ([-180 + i * 3, lat]));
      strokePolyline(ctx, pts, project, 'rgba(42, 82, 118, 0.42)', 0.75);
    }

    // Front-hemisphere shaded landmasses + crisp world coastlines
    if (STATE.metadata) {
      ctx.save();
      ctx.beginPath();
      ctx.arc(center[0], center[1], shellPx, 0, Math.PI * 2);
      ctx.clip();
      for (const poly of STATE.metadata.rings) {
        const ring = poly.rings[0];
        const pts3d = ring.map(pt => latLonToXYZ(pt));
        const proj = pts3d.map(p => project(p));
        const frontCount = proj.reduce((acc, q) => acc + (q[2] >= 0 ? 1 : 0), 0);
        if (frontCount >= 3) {
          // Fill continuous front-facing land polygons cleanly (clamp horizon crossings to rim)
          ctx.beginPath();
          for (let i = 0; i < proj.length; i++) {
            let [px, py, pz] = proj[i];
            if (pz < 0) {
              const dx = px - center[0], dy = py - center[1];
              const d = Math.hypot(dx, dy) || 1;
              px = center[0] + (dx / d) * shellPx;
              py = center[1] + (dy / d) * shellPx;
            }
            if (i === 0) ctx.moveTo(px, py);
            else ctx.lineTo(px, py);
          }
          ctx.closePath();
          ctx.fillStyle = 'rgba(38, 76, 82, 0.44)';
          ctx.fill();
        }
        strokePolyline(ctx, pts3d, project, 'rgba(130, 194, 212, 0.82)', 1.0);
      }
      ctx.restore();
    }

    // Outer Earth atmosphere rim
    ctx.strokeStyle = 'rgba(110, 178, 224, 0.45)';
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    ctx.arc(center[0], center[1], shellPx, 0, Math.PI * 2);
    ctx.stroke();

    drawDot(ctx, center, '#ffc67b', 3.8, 0.95);
  } else {
    const wanted = $('ctrl-country').value;
    const key = [w, h, STATE.view.zoom, STATE.view.panX, STATE.view.panY, wanted].join(':');
    if (!STATE.bgCache || STATE.bgCache.key !== key) {
      const bg = document.createElement('canvas');
      bg.width = canvas.width;
      bg.height = canvas.height;
      const bc = bg.getContext('2d');
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      bc.setTransform(dpr, 0, 0, dpr, 0, 0);
      drawMapBackground(bc, w, h, STATE.view.zoom, STATE.view.panX, STATE.view.panY, wanted);
      STATE.bgCache = { key, canvas: bg };
    }
    ctx.drawImage(STATE.bgCache.canvas, 0, 0, w, h);
  }

  // Training places (gold)
  if (STATE.metadata) {
    const refs = isSphere ? STATE.metadata.sphere : STATE.metadata.cities;
    for (const pt of refs) {
      const q = project(pt);
      drawDot(ctx, q, '#ffc67b', isSphere ? 1.35 : 0.72, isSphere && q[2] < 0 ? 0.14 : 0.48);
    }
  }

  // Vector field overlay (Score or Flow!)
  if (STATE.method !== 'ddpm' && $('ctrl-arrows').checked) {
    scheduleField();
    if (STATE.fieldData && STATE.fieldData.positions) {
      const { positions, vectors } = STATE.fieldData;
      const mags = vectors.map(v => Math.hypot(...v));
      const p90 = mags.slice().sort((a, b) => a - b)[Math.floor(mags.length * 0.9)] || 1;
      ctx.strokeStyle = '#c2a6ff';
      ctx.lineWidth = 1.45;
      for (let i = 0; i < positions.length; i++) {
        const p = positions[i];
        const v = vectors[i];
        const mag = mags[i];
        if (mag < 1e-6) continue;
        const start = project(p);
        if (isSphere && start[2] < -4) continue;
        const step = isSphere ? 0.08 : 0.05;
        const tip = project(p.map((c, j) => c + step * (v[j] / mag)));
        const dx = tip[0] - start[0], dy = tip[1] - start[1];
        const dlen = Math.hypot(dx, dy);
        if (dlen < 1e-5) continue;
        const ux = dx / dlen, uy = dy / dlen;
        const len = Math.max(8, Math.min(22, 9 + 13 * Math.min(1, Math.log1p(mag) / Math.log1p(p90))));
        const ex = start[0] + ux * len, ey = start[1] + uy * len;
        ctx.globalAlpha = isSphere && start[2] < 0 ? 0.3 : 0.85;
        ctx.beginPath();
        ctx.moveTo(start[0], start[1]);
        ctx.lineTo(ex, ey);
        ctx.moveTo(ex - ux * 5 + uy * 3.2, ey - uy * 5 - ux * 3.2);
        ctx.lineTo(ex, ey);
        ctx.lineTo(ex - ux * 5 - uy * 3.2, ey - uy * 5 + ux * 3.2);
        ctx.stroke();
      }
      ctx.globalAlpha = 1;
    }
  }

  // Trajectories
  const track = activeTrack();
  if (STATE.packet && track) {
    const p = STATE.packet;
    const isFinal = STATE.frame === track.length - 1;
    const count = track[0].length;
    for (let i = 0; i < count; i++) {
      const outside = isFinal && p.inside && !p.inside[i];
      const color = outside ? '#ff857a' : '#5eead4';
      ctx.beginPath();
      for (let j = 0; j <= STATE.frame; j += 2) {
        const q = project(track[j][i]);
        if (j === 0) ctx.moveTo(q[0], q[1]);
        else ctx.lineTo(q[0], q[1]);
      }
      const head = project(track[STATE.frame][i]);
      ctx.lineTo(head[0], head[1]);
      ctx.strokeStyle = outside ? 'rgba(255,133,122,0.42)' : 'rgba(94,234,212,0.36)';
      ctx.lineWidth = 1.1;
      ctx.stroke();
      drawDot(ctx, head, color, 2.7, isSphere && head[2] < 0 ? 0.4 : 1);
    }

    const lvl = p.levels[STATE.frame];
    $('frame-label').textContent = p.method === 'flow'
      ? `t = ${lvl.toFixed(3)}`
      : `noise ${Math.round(lvl)}`;
  }

  updateStageTag();
  if (isSphere) drawFlatInto(dockFlatCanvas, dockFlatCtx, true);
  if ($('flat-dialog').open) drawFlatInto(flatCanvas, flatCtx, false);
}

function drawFlatInto(el, c, useCache) {
  const size = sizeCanvas(el, c);
  if (!size) return;
  const [w, h] = size;

  if (useCache) {
    const key = `${w}:${h}:${STATE.metadata ? 1 : 0}`;
    if (!flatBgCache || flatBgCache.key !== key) {
      const bg = document.createElement('canvas');
      bg.width = el.width;
      bg.height = el.height;
      const bc = bg.getContext('2d');
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      bc.setTransform(dpr, 0, 0, dpr, 0, 0);
      drawMapBackground(bc, w, h);
      if (STATE.metadata) {
        for (const p of STATE.metadata.sphere) {
          drawDot(bc, mapProject(xyzToLonLat(p), w, h), '#ffc67b', 1.25, 0.55);
        }
      }
      flatBgCache = { key, canvas: bg };
    }
    c.drawImage(flatBgCache.canvas, 0, 0, w, h);
  } else {
    drawMapBackground(c, w, h);
    if (STATE.metadata) {
      for (const p of STATE.metadata.sphere) {
        drawDot(c, mapProject(xyzToLonLat(p), w, h), '#ffc67b', 1.4, 0.65);
      }
    }
  }

  const track = activeTrack();
  if (STATE.packet && STATE.packet.dataset === 'sphere' && track) {
    const pts = track[STATE.frame];
    for (let i = 0; i < pts.length; i++) {
      const p = pts[i];
      const rad = Math.hypot(p[0], p[1], p[2]);
      const nearCrust = Math.max(0, Math.min(1, (rad - 2.0) / 5.6));
      const q = mapProject(xyzToLonLat(p), w, h);
      const dotR = (useCache ? 2.0 : 2.4) + nearCrust * 1.4;
      const alpha = 0.28 + nearCrust * 0.72;
      drawDot(c, q, '#5eead4', dotR, alpha);
    }
  }
}

function drawFlatMap() {
  drawFlatInto(flatCanvas, flatCtx, false);
}

/* ==================== INTERACTION LISTENERS ==================== */
let drag = null;
canvas.addEventListener('pointerdown', e => {
  if (e.button !== 0) return;
  canvas.setPointerCapture(e.pointerId);
  drag = { x: e.clientX, y: e.clientY };
});
canvas.addEventListener('pointermove', e => {
  if (!drag) return;
  const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
  if (STATE.dataset === 'sphere') {
    STATE.view.yaw += dx * 0.007;
    STATE.view.pitch = Math.max(-1.45, Math.min(1.45, STATE.view.pitch + dy * 0.007));
  } else {
    STATE.view.panX += dx;
    STATE.view.panY += dy;
  }
  drag = { x: e.clientX, y: e.clientY };
  draw();
});
canvas.addEventListener('pointerup', () => drag = null);
canvas.addEventListener('pointercancel', () => drag = null);
canvas.addEventListener('wheel', e => {
  e.preventDefault();
  STATE.view.zoom = Math.max(0.5, Math.min(10, STATE.view.zoom * Math.exp(-e.deltaY * 0.001)));
  draw();
}, { passive: false });
canvas.addEventListener('keydown', e => {
  if (!['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown', 'Home'].includes(e.key)) return;
  e.preventDefault();
  if (e.key === 'Home') resetView();
  else {
    const dx = e.key === 'ArrowRight' ? 1 : e.key === 'ArrowLeft' ? -1 : 0;
    const dy = e.key === 'ArrowDown' ? 1 : e.key === 'ArrowUp' ? -1 : 0;
    if (STATE.dataset === 'sphere') { STATE.view.yaw += dx * 0.14; STATE.view.pitch += dy * 0.14; }
    else { STATE.view.panX += dx * 22; STATE.view.panY += dy * 22; }
  }
  draw();
});

$('btn-zoom-in').addEventListener('click', () => { STATE.view.zoom = Math.min(10, STATE.view.zoom * 1.35); draw(); });
$('btn-zoom-out').addEventListener('click', () => { STATE.view.zoom = Math.max(0.5, STATE.view.zoom / 1.35); draw(); });
$('btn-reset-view').addEventListener('click', () => { resetView(); draw(); });

document.querySelectorAll('[data-method]').forEach(btn => {
  btn.addEventListener('click', () => {
    STATE.method = btn.dataset.method;
    clearPacket();
  });
});
document.querySelectorAll('[data-dataset]').forEach(btn => {
  btn.addEventListener('click', () => {
    STATE.dataset = btn.dataset.dataset;
    resetView();
    clearPacket();
  });
});
document.querySelectorAll('[data-preset]').forEach(btn => {
  btn.addEventListener('click', () => applyPreset(btn.dataset.preset));
});

$('btn-generate').addEventListener('click', () => runSample('generate'));
$('btn-corrupt').addEventListener('click', () => runSample('corrupt'));
$('btn-seed').addEventListener('click', () => { $('ctrl-seed').value = crypto.getRandomValues(new Uint32Array(1))[0]; });
$('btn-play').addEventListener('click', () => STATE.playing ? stopPlayback() : startPlayback());
$('btn-restart').addEventListener('click', () => {
  stopPlayback(); STATE.frame = 0; STATE.cursor = 0; $('ctrl-frame').value = 0; draw();
});
$('ctrl-frame').addEventListener('input', () => {
  stopPlayback();
  STATE.frame = Number($('ctrl-frame').value);
  STATE.cursor = STATE.frame;
  draw();
});

$('ctrl-view').addEventListener('change', () => { updateStageTag(); draw(); });
$('ctrl-sphere-view').addEventListener('change', () => { updateStageTag(); draw(); });
$('ctrl-flow-mode').addEventListener('change', () => clearPacket());
$('ctrl-corrupt-mode').addEventListener('change', () => clearPacket());
$('ctrl-solver').addEventListener('change', () => clearPacket());
$('ctrl-steps').addEventListener('change', () => clearPacket());
$('ctrl-country').addEventListener('change', () => { STATE.bgCache = null; clearPacket(); });
$('ctrl-guidance').addEventListener('input', () => {
  $('val-guidance').textContent = Number($('ctrl-guidance').value).toFixed(1);
  if ($('ctrl-arrows').checked && !STATE.packet) { STATE.fieldKey = ''; scheduleField(); }
});
$('ctrl-eta').addEventListener('input', () => { $('val-eta').textContent = Number($('ctrl-eta').value).toFixed(2); });
$('ctrl-arrows').addEventListener('change', () => {
  STATE.fieldData = null; STATE.fieldKey = '';
  syncLabControls();
  if ($('ctrl-arrows').checked) {
    $('stage-empty').hidden = STATE.dataset === 'cities';
    scheduleField();
  }
  draw();
});
$('ctrl-field-kind').addEventListener('change', () => { STATE.fieldData = null; STATE.fieldKey = ''; scheduleField(); draw(); });
$('ctrl-score-field-kind').addEventListener('change', () => { STATE.fieldData = null; STATE.fieldKey = ''; scheduleField(); draw(); });
$('ctrl-probe-level').addEventListener('input', () => {
  syncLabControls();
  STATE.fieldKey = '';
  scheduleField();
});

const flatDialog = $('flat-dialog');
$('btn-flat-map').addEventListener('click', () => { flatDialog.showModal(); drawFlatMap(); });
$('btn-expand-flat').addEventListener('click', () => { flatDialog.showModal(); drawFlatMap(); });
$('btn-close-flat').addEventListener('click', () => flatDialog.close());
flatDialog.addEventListener('click', e => {
  const r = flatDialog.getBoundingClientRect();
  if (e.target === flatDialog && (e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom)) flatDialog.close();
});

new ResizeObserver(draw).observe($('stage'));
new ResizeObserver(() => { if (STATE.dataset === 'sphere') drawFlatInto(dockFlatCanvas, dockFlatCtx, true); }).observe(dockFlatCanvas);
new ResizeObserver(() => { if (flatDialog.open) drawFlatMap(); }).observe(flatCanvas);

/* ==================== TWO-HILL BLUR EXPLORER (THEORY) ==================== */
function initBlurExplorer() {
  const sigmaEl = $('blur-sigma');
  const yEl = $('blur-y');
  if (!sigmaEl || !yEl) return;

  function mixtureAt(y, sigma) {
    const means = [-2, 2], priors = [0.7, 0.3], tau2 = 0.35 ** 2;
    const variance = tau2 + sigma ** 2;
    const logits = means.map((mu, i) => Math.log(priors[i]) - (y - mu) ** 2 / (2 * variance));
    const maxL = Math.max(...logits);
    const weights = logits.map(v => Math.exp(v - maxL));
    const total = weights.reduce((a, b) => a + b, 0);
    const centre = weights.reduce((a, w, i) => a + w * means[i], 0) / total;
    const score = (centre - y) / variance;
    return {
      score,
      mean: y + sigma ** 2 * score,
      density: Math.exp(maxL) * total / Math.sqrt(2 * Math.PI * variance),
    };
  }

  function render() {
    const sigma = Number(sigmaEl.value);
    const y = Number(yEl.value);
    const pt = mixtureAt(y, sigma);
    const sx = v => 40 + (v + 6) / 12 * 620;
    const sy = v => 184 - v * 180;
    const curve = noise => Array.from({ length: 301 }, (_, i) => {
      const at = -6 + i / 25;
      return (i ? 'L' : 'M') + sx(at).toFixed(1) + ' ' + sy(mixtureAt(at, noise).density).toFixed(1);
    }).join(' ');

    $('blur-clean').setAttribute('d', curve(0));
    $('blur-noisy').setAttribute('d', curve(sigma));
    const x0 = sx(y), x1 = sx(pt.mean), dir = Math.sign(x1 - x0);
    $('blur-observation').setAttribute('x1', x0);
    $('blur-observation').setAttribute('x2', x0);
    $('blur-arrow').setAttribute('x1', x0);
    $('blur-arrow').setAttribute('x2', x1);
    $('blur-arrowhead').setAttribute('d', dir === 0 ? '' : `M${x1} 226 L${x1 - dir * 10} 220 L${x1 - dir * 10} 232 Z`);
    $('blur-mean').setAttribute('cx', x1);
    $('blur-readout').textContent =
      `σ = ${sigma.toFixed(2)} · y = ${y.toFixed(2)} · score = ${pt.score.toFixed(3)} · σ²·score = ${(pt.mean - y).toFixed(3)} · E[x|y] = ${pt.mean.toFixed(3)}`;
  }

  sigmaEl.addEventListener('input', render);
  yEl.addEventListener('input', render);
  render();
}

/* ==================== SHARED 5 REAL COASTAL CITIES (EXACT LONGITUDES) ==================== */
// Placed at true world longitudes (+20° rotation so NY & Lisbon sit cleanly on the right)
const FIVE_COASTAL_CITIES = [
  { name: 'New York',      short: 'NY',  lon: -74,  color: '#ffc67b', lx: 10,  ly: -6, anchor: 'start' },
  { name: 'Lisbon',        short: 'LIS', lon: -9,   color: '#7cc7ff', lx: 10,  ly: 4,  anchor: 'start' },
  { name: 'Mumbai',        short: 'MUM', lon: 73,   color: '#c8a8ff', lx: 0,   ly: 18, anchor: 'middle' },
  { name: 'Tokyo',         short: 'TOK', lon: 140,  color: '#f5a97f', lx: -10, ly: 12, anchor: 'end' },
  { name: 'San Francisco', short: 'SF',  lon: -122, color: '#ff94b8', lx: -8,  ly: -8, anchor: 'end' },
].map(c => {
  const rad = (c.lon + 20) * Math.PI / 180;
  return { ...c, rad, mx: 4.0 * Math.cos(rad), my: 4.0 * Math.sin(rad) };
});

function exactFiveCityFlow(mx, my, t) {
  const sig = Math.max(0.005, 1 - t);
  const inv2s2 = -0.5 / (sig * sig);
  const logs = FIVE_COASTAL_CITIES.map(c => ((mx - t * c.mx) ** 2 + (my - t * c.my) ** 2) * inv2s2);
  const maxL = Math.max(...logs);
  const exps = logs.map(l => Math.exp(l - maxL));
  const sum = exps.reduce((a, b) => a + b, 0);
  const w = exps.map(v => v / sum);
  let meanX = 0, meanY = 0;
  for (let i = 0; i < FIVE_COASTAL_CITIES.length; i++) {
    meanX += w[i] * FIVE_COASTAL_CITIES[i].mx;
    meanY += w[i] * FIVE_COASTAL_CITIES[i].my;
  }
  return { ux: (meanX - mx) / sig, uy: (meanY - my) / sig, w };
}

function exactFiveCityVPClean(mx, my, a) {
  const sa = Math.sqrt(a);
  const s1a = Math.max(1e-4, Math.sqrt(1 - a));
  const inv2s2 = -0.5 / Math.max(1e-6, 1 - a);
  const logs = FIVE_COASTAL_CITIES.map(c => ((mx - sa * c.mx) ** 2 + (my - sa * c.my) ** 2) * inv2s2);
  const maxL = Math.max(...logs);
  const exps = logs.map(l => Math.exp(l - maxL));
  const sum = exps.reduce((a, b) => a + b, 0);
  let x0 = 0, y0 = 0;
  for (let i = 0; i < FIVE_COASTAL_CITIES.length; i++) {
    const wi = exps[i] / sum;
    x0 += wi * FIVE_COASTAL_CITIES[i].mx;
    y0 += wi * FIVE_COASTAL_CITIES[i].my;
  }
  return { x0, y0, ex: (mx - sa * x0) / s1a, ey: (my - sa * y0) / s1a };
}

const EARTH_LIN_ABAR = (() => {
  const out = new Float64Array(1000);
  let prod = 1.0;
  for (let i = 0; i < 1000; i++) {
    const b = 1e-4 + (0.02 - 1e-4) * (i / 999);
    prod *= 1 - b;
    out[i] = prod;
  }
  return out;
})();

/* ==================== CONCENTRIC-SHELLS EARTH EXPLORER (5 COASTAL CITIES, EXACT FLOW ODE) ==================== */
function initShellExplorer() {
  const depthEl = $('shell-depth');
  if (!depthEl) return;

  const cx = 225, cy = 205, R = 165, S = 4.0 / R;
  const cities = FIVE_COASTAL_CITIES.map(c => ({ ...c, x: cx + c.mx / S, y: cy + c.my / S }));

  // Precompute exact 5-city Flow Matching ODE from core start (0.93, -0.29) -> New York
  const N = 99;
  const dt = 0.99 / N;
  const traj = [];
  let mx = 0.93, my = -0.29;
  for (let i = 0; i <= N; i++) {
    const t = i * dt;
    const info = exactFiveCityFlow(mx, my, t);
    traj.push({ t, x: cx + mx / S, y: cy + my / S, ux: info.ux, uy: info.uy, w: info.w });
    if (i < N) {
      const k2 = exactFiveCityFlow(mx + 0.5 * dt * info.ux, my + 0.5 * dt * info.uy, t + 0.5 * dt);
      mx += dt * k2.ux;
      my += dt * k2.uy;
    }
  }

  $('shell-cities').innerHTML = cities.map(c =>
    `<circle cx="${c.x.toFixed(1)}" cy="${c.y.toFixed(1)}" r="6" fill="${c.color}"/>` +
    `<text x="${(c.x + c.lx).toFixed(1)}" y="${(c.y + c.ly).toFixed(1)}" text-anchor="${c.anchor}" font-family="Inter,sans-serif" font-size="12" font-weight="600" fill="${c.color}">${c.name}</text>`
  ).join('');

  const startPt = traj[0];
  const ny = cities[0];
  $('shell-start-dot').setAttribute('cx', startPt.x.toFixed(1));
  $('shell-start-dot').setAttribute('cy', startPt.y.toFixed(1));
  $('shell-straight-chord').setAttribute('x1', startPt.x.toFixed(1));
  $('shell-straight-chord').setAttribute('y1', startPt.y.toFixed(1));
  $('shell-straight-chord').setAttribute('x2', ny.x.toFixed(1));
  $('shell-straight-chord').setAttribute('y2', ny.y.toFixed(1));
  $('shell-full-curve').setAttribute('d', traj.map((p, i) => `${i ? 'L' : 'M'}${p.x.toFixed(1)} ${p.y.toFixed(1)}`).join(' '));

  function render() {
    const idx = Math.max(0, Math.min(N, Number(depthEl.value)));
    const cur = traj[idx];
    const rNow = Math.hypot(cur.x - cx, cur.y - cy);

    $('shell-active-ring').setAttribute('r', Math.max(18, rNow).toFixed(1));
    $('shell-probe').setAttribute('cx', cur.x.toFixed(1));
    $('shell-probe').setAttribute('cy', cur.y.toFixed(1));

    const traveled = traj.slice(0, idx + 1).map((p, i) => `${i ? 'L' : 'M'}${p.x.toFixed(1)} ${p.y.toFixed(1)}`).join(' ');
    $('shell-followed-path').setAttribute('d', traveled);

    $('shell-rays').innerHTML = cities.map((c, i) => {
      const wi = cur.w[i];
      if (wi < 0.015) return '';
      const op = (0.14 + 0.86 * wi).toFixed(2);
      const sw = (1.0 + 2.0 * wi).toFixed(1);
      return `<line x1="${cur.x.toFixed(1)}" y1="${cur.y.toFixed(1)}" x2="${c.x.toFixed(1)}" y2="${c.y.toFixed(1)}" stroke="${c.color}" stroke-opacity="${op}" stroke-width="${sw}" stroke-dasharray="5 4"/>`;
    }).join('');

    const uMag = Math.hypot(cur.ux, cur.uy) || 1;
    const ux = cur.ux / uMag, uy = cur.uy / uMag;
    const arrowLen = idx >= N - 2 ? 14 : 46;
    const ex = cur.x + ux * arrowLen, ey = cur.y + uy * arrowLen;
    $('shell-avg-line').setAttribute('x1', cur.x.toFixed(1));
    $('shell-avg-line').setAttribute('y1', cur.y.toFixed(1));
    $('shell-avg-line').setAttribute('x2', ex.toFixed(1));
    $('shell-avg-line').setAttribute('y2', ey.toFixed(1));

    const tipX = ex + ux * 4, tipY = ey + uy * 4;
    const bx1 = ex - ux * 8 + uy * 5.5, by1 = ey - uy * 8 - ux * 5.5;
    const bx2 = ex - ux * 8 - uy * 5.5, by2 = ey - uy * 8 + ux * 5.5;
    $('shell-avg-head').setAttribute('points', `${tipX.toFixed(1)},${tipY.toFixed(1)} ${bx1.toFixed(1)},${by1.toFixed(1)} ${bx2.toFixed(1)},${by2.toFixed(1)}`);

    const tStr = cur.t.toFixed(2);
    const stage = idx < 22 ? `Core (t = ${tStr} · all 5 coastal cities pull)`
      : idx < 62 ? `Mid-mantle (t = ${tStr} · New York & Lisbon duel)`
      : `Near crust (t = ${tStr} · New York wins)`;
    $('shell-stage-label').textContent = stage;

    const topWeights = cities
      .map((c, i) => ({ name: c.name, pct: Math.round(cur.w[i] * 100) }))
      .filter(o => o.pct >= 2)
      .sort((a, b) => b.pct - a.pct)
      .map(o => `${o.name} ${o.pct}%`)
      .join(' · ');
    $('shell-readout').textContent = `Plausible coastal cities pulling at t = ${tStr}: ${topWeights}`;
  }

  depthEl.addEventListener('input', render);
  render();
}

/* ==================== STEP-BUDGET RACE (EXACT 5-CITY DDPM vs DDIM vs FLOW) ==================== */
function initStepRaceExplorer() {
  const stepsEl = $('race-steps');
  const stepBtn = $('race-step-btn');
  const resetBtn = $('race-reset-btn');
  const allBtn = $('race-all-btn');
  const reseedBtn = $('race-reseed');
  if (!stepsEl) return;

  let seed = 17;
  let shownSteps = Number(stepsEl.value);
  let cache = null;
  const Rpx = 86, S = 4.0 / Rpx;
  const startMod = { x: 0.93, y: -0.29 };
  const nyMod = FIVE_COASTAL_CITIES[0];

  // Draw all 5 real coastal cities on every panel
  const citiesMarkup = FIVE_COASTAL_CITIES.map(c => {
    const x = c.mx / S, y = c.my / S;
    const tx = (c.mx / S) * 1.15, ty = (c.my / S) * 1.15 + 3.5;
    return `<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="${c.short === 'NY' ? 4.8 : 3.6}" fill="${c.color}"/>` +
      `<text x="${tx.toFixed(1)}" y="${ty.toFixed(1)}" text-anchor="middle" font-family="JetBrains Mono,monospace" font-size="9.5" font-weight="600" fill="${c.color}">${c.short}</text>`;
  }).join('');
  ['race-ddpm-cities', 'race-ddim-cities', 'race-flow-cities'].forEach(id => { $(id).innerHTML = citiesMarkup; });

  $('race-flow-chord').setAttribute('x1', (startMod.x / S).toFixed(1));
  $('race-flow-chord').setAttribute('y1', (startMod.y / S).toFixed(1));
  $('race-flow-chord').setAttribute('x2', (nyMod.mx / S).toFixed(1));
  $('race-flow-chord').setAttribute('y2', (nyMod.my / S).toFixed(1));

  function seededRand(s) {
    let a = (s >>> 0) || 1;
    return () => {
      a = (a + 0x6d2b79f5) >>> 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function gaussianPair(u) {
    const u1 = Math.max(1e-9, u()), u2 = u();
    const m = Math.sqrt(-2 * Math.log(u1));
    return [m * Math.cos(2 * Math.PI * u2), m * Math.sin(2 * Math.PI * u2)];
  }

  function drawTrack(pathId, dotsId, ptsMod, color) {
    const pts = ptsMod.map(p => ({ x: p.x / S, y: p.y / S }));
    $(pathId).setAttribute('d', pts.length > 1
      ? pts.map((p, i) => `${i ? 'L' : 'M'}${p.x.toFixed(1)} ${p.y.toFixed(1)}`).join(' ')
      : '');
    $(dotsId).innerHTML = pts.map((p, i) => {
      const r = i === pts.length - 1 ? 4.4 : (pts.length <= 12 ? 2.5 : 1.6);
      return `<circle cx="${p.x.toFixed(1)}" cy="${p.y.toFixed(1)}" r="${r}" fill="${color}" opacity="${i === pts.length - 1 ? 1 : 0.8}"/>`;
    }).join('');
  }

  function nearestCity(pt) {
    let best = FIVE_COASTAL_CITIES[0], bestD = Infinity;
    for (const c of FIVE_COASTAL_CITIES) {
      const d = Math.hypot(pt.x - c.mx, pt.y - c.my);
      if (d < bestD) { bestD = d; best = c; }
    }
    return { city: best, dist: bestD };
  }

  function computePaths(steps) {
    const rand = seededRand(seed);
    const idxList = Array.from({ length: steps }, (_, i) => Math.round((999 * (steps - 1 - i)) / (steps - 1)));

    const ddpmPts = [{ ...startMod }];
    let dx = startMod.x, dy = startMod.y;
    for (let i = 0; i < steps; i++) {
      const a = EARTH_LIN_ABAR[idxList[i]];
      const aPrev = i + 1 < steps ? EARTH_LIN_ABAR[idxList[i + 1]] : 1.0;
      const { x0, y0, ex, ey } = exactFiveCityVPClean(dx, dy, a);
      const sig = i + 1 < steps ? Math.sqrt((1 - aPrev) / (1 - a)) * Math.sqrt(Math.max(0, 1 - a / aPrev)) : 0;
      const dir = Math.sqrt(Math.max(0, 1 - aPrev - sig * sig));
      const [gx, gy] = gaussianPair(rand);
      dx = Math.sqrt(aPrev) * x0 + dir * ex + sig * gx;
      dy = Math.sqrt(aPrev) * y0 + dir * ey + sig * gy;
      ddpmPts.push({ x: dx, y: dy });
    }

    const ddimPts = [{ ...startMod }];
    let ix = startMod.x, iy = startMod.y;
    for (let i = 0; i < steps; i++) {
      const a = EARTH_LIN_ABAR[idxList[i]];
      const aPrev = i + 1 < steps ? EARTH_LIN_ABAR[idxList[i + 1]] : 1.0;
      const { x0, y0, ex, ey } = exactFiveCityVPClean(ix, iy, a);
      ix = Math.sqrt(aPrev) * x0 + Math.sqrt(1 - aPrev) * ex;
      iy = Math.sqrt(aPrev) * y0 + Math.sqrt(1 - aPrev) * ey;
      ddimPts.push({ x: ix, y: iy });
    }

    const flowPts = [{ ...startMod }];
    let fx = startMod.x, fy = startMod.y;
    const dt = 0.99 / steps;
    for (let i = 0; i < steps; i++) {
      const t = i * dt;
      const k1 = exactFiveCityFlow(fx, fy, t);
      const k2 = exactFiveCityFlow(fx + 0.5 * dt * k1.ux, fy + 0.5 * dt * k1.uy, t + 0.5 * dt);
      fx += dt * k2.ux;
      fy += dt * k2.uy;
      flowPts.push({ x: fx, y: fy });
    }
    return { steps, seed, ddpmPts, ddimPts, flowPts };
  }

  function render() {
    const steps = Number(stepsEl.value);
    if (!cache || cache.steps !== steps || cache.seed !== seed) {
      cache = computePaths(steps);
    }
    shownSteps = Math.max(0, Math.min(steps, shownSteps));
    $('race-steps-val').textContent = `${steps} steps`;
    $('race-progress-val').textContent = `step ${shownSteps} / ${steps}`;

    const ddpmSub = cache.ddpmPts.slice(0, shownSteps + 1);
    const ddimSub = cache.ddimPts.slice(0, shownSteps + 1);
    const flowSub = cache.flowPts.slice(0, shownSteps + 1);

    drawTrack('race-ddpm-path', 'race-ddpm-dots', ddpmSub, '#ff857a');
    drawTrack('race-ddim-path', 'race-ddim-dots', ddimSub, '#b79cff');
    drawTrack('race-flow-path', 'race-flow-dots', flowSub, '#ff7597');

    const lastD = ddpmSub[ddpmSub.length - 1];
    const lastI = ddimSub[ddimSub.length - 1];
    const lastF = flowSub[flowSub.length - 1];
    const rD = Math.hypot(lastD.x, lastD.y);
    const rI = Math.hypot(lastI.x, lastI.y);
    const rF = Math.hypot(lastF.x, lastF.y);

    if (shownSteps === 0) {
      $('race-ddpm-note').textContent = `core start (r=${rD.toFixed(2)}/4)`;
      $('race-ddim-note').textContent = `core start (r=${rI.toFixed(2)}/4)`;
      $('race-flow-note').textContent = `core start (r=${rF.toFixed(2)}/4)`;
      $('race-readout').textContent = `Step 0 / ${steps}: All three samplers start at the exact same point inside Earth’s core. Click "Step +1 →" to watch each hop side by side!`;
      return;
    }

    if (shownSteps < steps) {
      $('race-ddpm-note').textContent = `step ${shownSteps}: r=${rD.toFixed(2)}/4`;
      $('race-ddim-note').textContent = `step ${shownSteps}: r=${rI.toFixed(2)}/4`;
      $('race-flow-note').textContent = `step ${shownSteps}: r=${rF.toFixed(2)}/4`;
      $('race-readout').textContent = `Step ${shownSteps} / ${steps}: Notice how DDPM jumps noisily (σ_t·z), DDIM moves smoothly along its curved VP schedule, and Flow Matching advances steadily along its averaged velocity.`;
      return;
    }

    const nDDPM = nearestCity(lastD);
    const nDDIM = nearestCity(lastI);
    const nFlow = nearestCity(lastF);
    $('race-ddpm-note').textContent = nDDPM.dist > 0.35 ? `noisy · misses (${rD.toFixed(1)}/4)` : `zig-zags → ${nDDPM.city.short}`;
    $('race-ddim-note').textContent = nDDIM.dist > 0.35 ? `stuck mid-way (${rI.toFixed(1)}/4)` : `smooth → ${nDDIM.city.short}`;
    $('race-flow-note').textContent = `curved beam → ${nFlow.city.short}`;

    $('race-readout').textContent = steps <= 5
      ? `Finished (${steps}/${steps} steps): DDPM zig-zags wildly, DDIM gets caught between New York & Lisbon short of the crust (r = ${rI.toFixed(2)}/4), while Flow Matching curves smoothly right onto ${nFlow.city.name}.`
      : `Finished (${steps}/${steps} steps): DDIM now smoothly reaches ${nDDIM.city.name}, Flow Matching stays locked onto ${nFlow.city.name} along its gentle curve, while DDPM still zig-zags with random kicks.`;
  }

  stepsEl.addEventListener('input', () => { shownSteps = Number(stepsEl.value); render(); });
  if (stepBtn) stepBtn.addEventListener('click', () => {
    const total = Number(stepsEl.value);
    shownSteps = shownSteps >= total ? 1 : shownSteps + 1;
    render();
  });
  if (resetBtn) resetBtn.addEventListener('click', () => { shownSteps = 0; render(); });
  if (allBtn) allBtn.addEventListener('click', () => { shownSteps = Number(stepsEl.value); render(); });
  if (reseedBtn) reseedBtn.addEventListener('click', () => {
    seed = (seed * 1664525 + 1013904223) >>> 0;
    cache = null;
    render();
  });
  render();
}

/* ==================== BOOT ==================== */
async function initBackend() {
  const forceClient = new URLSearchParams(location.search).get('client') === '1';
  const badge = $('runtime-badge');
  if (!forceClient) {
    try {
      const r = await fetch('api/metadata');
      if (r.ok) {
        STATE.useClient = false;
        if (badge) badge.textContent = 'PyTorch server';
        return await r.json();
      }
    } catch (_) {}
  }
  if (typeof window.T2PClientEngine === 'function') {
    STATE.useClient = true;
    STATE.clientEngine = new window.T2PClientEngine('assets');
    if (badge) badge.textContent = 'In-browser Float16';
    return await STATE.clientEngine.loadMetadata();
  }
  throw new Error('Could not load geographic metadata');
}

window.addEventListener('DOMContentLoaded', () => {
  if (window.T2P_CHAPTERS) {
    $('view-theory').innerHTML = window.T2P_CHAPTERS.theory;
    $('view-unify').innerHTML = window.T2P_CHAPTERS.unify;
    renderMath($('view-theory'));
    renderMath($('view-unify'));
  }
  initBlurExplorer();
  initShellExplorer();
  initStepRaceExplorer();
  // Wire any inline preset buttons inside rendered chapters
  document.querySelectorAll('[data-preset]').forEach(btn => {
    if (!btn.dataset.bound) {
      btn.dataset.bound = '1';
      btn.addEventListener('click', () => applyPreset(btn.dataset.preset));
    }
  });
  window.addEventListener('hashchange', () => showRoute(location.hash));
  showRoute(location.hash);
  requestAnimationFrame(tick);

  initBackend()
    .then(data => {
      STATE.metadata = data;
      for (const c of data.countries) {
        const option = document.createElement('option');
        option.value = c.code;
        option.textContent = c.name;
        $('ctrl-country').appendChild(option);
      }
      STATE.bgCache = null;
      flatBgCache = null;
      draw();
    })
    .catch(err => { $('status-line').textContent = err.message; });
});
