/**
 * Interactive UI & 4 live canvas labs for Part 2:
 * "Steering Diffusion for 1% of the Cost: From CFG to Residual Nudge Networks"
 */
(function () {
  'use strict';

  let E = null; // loaded NudgeEngine instance

  const COUNTRY_COLORS = [
    '#f59e0b', // AR
    '#fb7185', // AU
    '#34d399', // BR
    '#c084fc', // CI
    '#60a5fa', // DE
    '#38bdf8', // GR
    '#fbbf24', // IN
    '#5eead4', // JP
    '#a78bfa', // US
  ];

  /* -------------------- Coordinate Projection (Equirectangular) -------------------- */
  function makeProj(w, h) {
    const lonMin = -170, lonMax = 175;
    const latMin = -56, latMax = 70;
    const sx = w / (lonMax - lonMin);
    const sy = h / (latMax - latMin);
    return {
      x: (lon) => (lon - lonMin) * sx,
      y: (lat) => (latMax - lat) * sy,
      invX: (px) => lonMin + px / sx,
      invY: (py) => latMax - py / sy,
      sx,
      sy,
    };
  }

  function setupCanvas(canvas, cssW, cssH) {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.round(cssW * dpr);
    canvas.height = Math.round(cssH * dpr);
    const ctx = canvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return ctx;
  }

  /* -------------------- Shared World Map Background -------------------- */
  function drawWorldMap(ctx, w, h, targetCls) {
    const P = makeProj(w, h);
    ctx.fillStyle = '#07111c';
    ctx.fillRect(0, 0, w, h);

    // Subtle graticule
    ctx.strokeStyle = 'rgba(148, 175, 208, 0.08)';
    ctx.lineWidth = 1;
    for (let lon = -150; lon <= 150; lon += 30) {
      const px = P.x(lon);
      ctx.beginPath(); ctx.moveTo(px, 0); ctx.lineTo(px, h); ctx.stroke();
    }
    for (let lat = -30; lat <= 60; lat += 30) {
      const py = P.y(lat);
      ctx.beginPath(); ctx.moveTo(0, py); ctx.lineTo(w, py); ctx.stroke();
    }

    // Null Island (0, 0) crosshair
    const nx = P.x(0), ny = P.y(0);
    ctx.strokeStyle = 'rgba(255, 198, 123, 0.22)';
    ctx.setLineDash([3, 3]);
    ctx.beginPath(); ctx.moveTo(nx - 10, ny); ctx.lineTo(nx + 10, ny); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(nx, ny - 10); ctx.lineTo(nx, ny + 10); ctx.stroke();
    ctx.setLineDash([]);

    const targetCode = targetCls !== null && targetCls !== undefined ? E.COUNTRY_CODES[targetCls] : null;
    for (const poly of E.meta.rings) {
      const isTarget = poly.code === targetCode;
      ctx.beginPath();
      for (const ring of poly.rings) {
        if (!ring.length) continue;
        ctx.moveTo(P.x(ring[0][0]), P.y(ring[0][1]));
        for (let i = 1; i < ring.length; i++) ctx.lineTo(P.x(ring[i][0]), P.y(ring[i][1]));
        ctx.closePath();
      }
      if (isTarget) {
        ctx.fillStyle = 'rgba(255, 198, 123, 0.24)';
        ctx.strokeStyle = 'rgba(255, 198, 123, 0.85)';
        ctx.lineWidth = 1.4;
      } else if (poly.home) {
        ctx.fillStyle = 'rgba(94, 234, 212, 0.08)';
        ctx.strokeStyle = 'rgba(94, 234, 212, 0.25)';
        ctx.lineWidth = 0.8;
      } else {
        ctx.fillStyle = 'rgba(130, 154, 184, 0.05)';
        ctx.strokeStyle = 'rgba(130, 154, 184, 0.14)';
        ctx.lineWidth = 0.6;
      }
      ctx.fill();
      ctx.stroke();
    }
    return P;
  }

  function drawTrails(ctx, P, frames, landedClasses, targetCls, jumpIdx = 0) {
    const nFrames = frames.length;
    const nPts = frames[0].length / 2;

    for (let i = 0; i < nPts; i++) {
      const hit = landedClasses[i] === targetCls;
      // Optional teleport jump segment (dashed purple)
      if (jumpIdx > 0 && nFrames > 1) {
        ctx.strokeStyle = hit ? 'rgba(183, 156, 255, 0.50)' : 'rgba(255, 133, 122, 0.32)';
        ctx.lineWidth = 1.1;
        ctx.setLineDash([4, 3]);
        ctx.beginPath();
        ctx.moveTo(P.x(frames[0][i * 2]), P.y(frames[0][i * 2 + 1]));
        ctx.lineTo(P.x(frames[jumpIdx][i * 2]), P.y(frames[jumpIdx][i * 2 + 1]));
        ctx.stroke();
        ctx.setLineDash([]);
      }

      // Main smooth ODE trail
      ctx.strokeStyle = hit ? 'rgba(94, 234, 212, 0.42)' : 'rgba(255, 133, 122, 0.34)';
      ctx.lineWidth = 1.15;
      ctx.beginPath();
      const s0 = jumpIdx;
      ctx.moveTo(P.x(frames[s0][i * 2]), P.y(frames[s0][i * 2 + 1]));
      for (let f = s0 + 1; f < nFrames; f++) {
        ctx.lineTo(P.x(frames[f][i * 2]), P.y(frames[f][i * 2 + 1]));
      }
      ctx.stroke();

      // Endpoint dot
      const endLon = frames[nFrames - 1][i * 2];
      const endLat = frames[nFrames - 1][i * 2 + 1];
      ctx.fillStyle = hit ? '#5eead4' : '#ff857a';
      ctx.beginPath();
      ctx.arc(P.x(endLon), P.y(endLat), hit ? 2.7 : 2.3, 0, Math.PI * 2);
      ctx.fill();
    }
  }

  function populateCountries(selectEl, defaultCode = 'JP') {
    selectEl.innerHTML = '';
    E.meta.countries.forEach((c, idx) => {
      const opt = document.createElement('option');
      opt.value = String(idx);
      opt.textContent = `${c.name} (${c.code})`;
      if (c.code === defaultCode) opt.selected = true;
      selectEl.appendChild(opt);
    });
  }

  /* -------------------- LAB 1: Uniform Wind vs 1% Position-Aware Nudge -------------------- */
  function initLab1() {
    const sel = document.getElementById('lab1-country');
    const wSlider = document.getElementById('lab1-w');
    const wVal = document.getElementById('lab1-w-val');
    const btnSeed = document.getElementById('lab1-reseed');
    const cTc = document.getElementById('lab1-canvas-tc');
    const cXtc = document.getElementById('lab1-canvas-xtc');
    const statTc = document.getElementById('lab1-stat-tc');
    const statXtc = document.getElementById('lab1-stat-xtc');

    populateCountries(sel, 'GR');
    let seed = 101;

    function render() {
      const countryIdx = Number(sel.value);
      const w = Number(wSlider.value);
      wVal.textContent = w.toFixed(1);

      const res = E.runLab1Compare({ countryIdx, w, n: 48, steps: 24, seed });
      const W = 460, H = 240;

      // Left: Time-only Nudge(t, c)
      const ctx1 = setupCanvas(cTc, W, H);
      const P1 = drawWorldMap(ctx1, W, H, countryIdx);
      drawTrails(ctx1, P1, res.tc.frames, res.tc.metrics.landedClasses, countryIdx, 0);
      // Draw small uniform wind indicator badge
      const uWind = E.nudgeTcForward(1, 0.2, countryIdx);
      const [sLon, sLat] = E.meta.prior_scale;
      const wx = uWind[0] * sLon, wy = -uWind[1] * sLat;
      const wm = Math.hypot(wx, wy) || 1;
      const cx = 42, cy = H - 34;
      ctx1.fillStyle = 'rgba(17, 24, 36, 0.85)';
      ctx1.strokeStyle = 'rgba(255, 198, 123, 0.45)';
      ctx1.beginPath(); ctx1.arc(cx, cy, 20, 0, Math.PI * 2); ctx1.fill(); ctx1.stroke();
      ctx1.strokeStyle = '#ffc67b';
      ctx1.lineWidth = 2;
      ctx1.beginPath(); ctx1.moveTo(cx, cy); ctx1.lineTo(cx + (wx / wm) * 14, cy + (wy / wm) * 14); ctx1.stroke();
      ctx1.fillStyle = '#9fb0c5';
      ctx1.font = '10px Inter, sans-serif';
      ctx1.fillText('Uniform wind', 14, H - 6);

      statTc.textContent = `Hit ${res.tc.metrics.hitPct.toFixed(0)}% · ${res.tc.metrics.medianKm.toFixed(0)} km`;
      statTc.style.color = res.tc.metrics.hitPct >= 90 ? '#5eead4' : '#ff857a';

      // Right: 1% Residual Nudge(x_t, t, c)
      const ctx2 = setupCanvas(cXtc, W, H);
      const P2 = drawWorldMap(ctx2, W, H, countryIdx);
      drawTrails(ctx2, P2, res.xtc.frames, res.xtc.metrics.landedClasses, countryIdx, 0);

      statXtc.textContent = `Hit ${res.xtc.metrics.hitPct.toFixed(0)}% · ${res.xtc.metrics.medianKm.toFixed(0)} km`;
      statXtc.style.color = res.xtc.metrics.hitPct >= 90 ? '#5eead4' : '#ffc67b';
    }

    sel.addEventListener('change', render);
    wSlider.addEventListener('input', render);
    btnSeed.addEventListener('click', () => { seed += 17; render(); });
    render();
  }

  /* -------------------- LAB 2: Vector Field & Automatic Shutoff Curve -------------------- */
  function initLab2() {
    const sel = document.getElementById('lab2-country');
    const tSlider = document.getElementById('lab2-t');
    const tVal = document.getElementById('lab2-t-val');
    const btnNudge = document.getElementById('lab2-mode-nudge');
    const btnCfg = document.getElementById('lab2-mode-cfg');
    const cField = document.getElementById('lab2-canvas-field');
    const cChart = document.getElementById('lab2-canvas-chart');
    const statField = document.getElementById('lab2-stat-field');
    const statChart = document.getElementById('lab2-stat-chart');

    populateCountries(sel, 'JP');
    let mode = 'nudge';
    let cachedCountry = -1;
    let decayCurve = [];

    function render() {
      const countryIdx = Number(sel.value);
      const t = Number(tSlider.value);
      tVal.textContent = t.toFixed(2);

      if (countryIdx !== cachedCountry) {
        decayCurve = E.runLab2DecayCurve({ countryIdx, n: 40, seed: 42 });
        cachedCountry = countryIdx;
      }

      // Left: Vector field arrows
      const W = 460, H = 260;
      const ctx = setupCanvas(cField, W, H);
      const P = drawWorldMap(ctx, W, H, countryIdx);
      const fld = E.runLab2Field({ countryIdx, tVal: t, mode, cols: 19, rows: 11 });

      const color = mode === 'nudge' ? '#5eead4' : '#b79cff';
      for (let i = 0; i < fld.n; i++) {
        const lon = fld.degPts[i * 2], lat = fld.degPts[i * 2 + 1];
        const vx = fld.degVec[i * 2], vy = fld.degVec[i * 2 + 1];
        const mNorm = Math.hypot(fld.modelVec[i * 2], fld.modelVec[i * 2 + 1]);
        const px = P.x(lon), py = P.y(lat);

        const dx = vx * P.sx;
        const dy = -vy * P.sy;
        const pixLen = Math.hypot(dx, dy);
        if (pixLen < 1e-4) continue;

        // Scale length smoothly by real model-space norm so decay is visually unmistakable
        const drawLen = Math.min(18, mNorm * 3.4);
        const ux = dx / pixLen, uy = dy / pixLen;
        const ex = px + ux * drawLen, ey = py + uy * drawLen;
        const alpha = Math.min(0.92, 0.14 + mNorm * 0.22);

        ctx.strokeStyle = color;
        ctx.globalAlpha = alpha;
        ctx.lineWidth = Math.max(0.9, Math.min(2.0, 0.7 + mNorm * 0.25));
        ctx.beginPath(); ctx.moveTo(px, py); ctx.lineTo(ex, ey); ctx.stroke();

        // Arrowhead
        if (drawLen > 4) {
          const ah = 3.5;
          ctx.beginPath();
          ctx.moveTo(ex, ey);
          ctx.lineTo(ex - ux * ah - uy * ah * 0.55, ey - uy * ah + ux * ah * 0.55);
          ctx.moveTo(ex, ey);
          ctx.lineTo(ex - ux * ah + uy * ah * 0.55, ey - uy * ah - ux * ah * 0.55);
          ctx.stroke();
        }
      }
      ctx.globalAlpha = 1;
      statField.textContent = mode === 'nudge' ? '1% NudgeNet Δ_φ(x_t, t, c)' : 'True 2× CFG (v_cond − v_free)';

      // Right: Decay chart along guided trajectories
      const ctxC = setupCanvas(cChart, W, H);
      ctxC.fillStyle = '#07111c';
      ctxC.fillRect(0, 0, W, H);

      const pad = { l: 42, r: 16, t: 22, b: 34 };
      const cw = W - pad.l - pad.r, ch = H - pad.t - pad.b;
      let maxY = 1;
      for (const pt of decayCurve) maxY = Math.max(maxY, pt.nudge, pt.cfg, pt.base);
      maxY = Math.ceil(maxY + 0.5);

      const gx = (tv) => pad.l + tv * cw;
      const gy = (v) => pad.t + ch - (v / maxY) * ch;

      // Grid & axes
      ctxC.strokeStyle = 'rgba(148, 175, 208, 0.12)';
      ctxC.lineWidth = 1;
      for (let k = 0; k <= 4; k++) {
        const val = (maxY * k) / 4;
        const y = gy(val);
        ctxC.beginPath(); ctxC.moveTo(pad.l, y); ctxC.lineTo(W - pad.r, y); ctxC.stroke();
        ctxC.fillStyle = '#7c92ad';
        ctxC.font = '10px JetBrains Mono, monospace';
        ctxC.fillText(val.toFixed(1), 8, y + 3);
      }
      for (let tv = 0; tv <= 1.001; tv += 0.25) {
        ctxC.fillStyle = '#7c92ad';
        ctxC.fillText(`t=${tv.toFixed(2)}`, gx(tv) - 14, H - 10);
      }

      const drawSeries = (key, stroke, dash = []) => {
        ctxC.strokeStyle = stroke;
        ctxC.lineWidth = 2.2;
        ctxC.setLineDash(dash);
        ctxC.beginPath();
        decayCurve.forEach((pt, idx) => {
          const x = gx(pt.t), y = gy(pt[key]);
          if (idx === 0) ctxC.moveTo(x, y); else ctxC.lineTo(x, y);
        });
        ctxC.stroke();
        ctxC.setLineDash([]);
      };

      drawSeries('base', 'rgba(255, 198, 123, 0.55)', [3, 3]);
      drawSeries('cfg', '#b79cff', [6, 4]);
      drawSeries('nudge', '#5eead4', []);

      // Vertical cursor at current t
      const curX = gx(t);
      ctxC.strokeStyle = 'rgba(255, 255, 255, 0.35)';
      ctxC.lineWidth = 1;
      ctxC.beginPath(); ctxC.moveTo(curX, pad.t); ctxC.lineTo(curX, pad.t + ch); ctxC.stroke();

      // Nearest curve sample readout
      let nearest = decayCurve[0];
      for (const pt of decayCurve) {
        if (Math.abs(pt.t - t) < Math.abs(nearest.t - t)) nearest = pt;
      }
      // Highlight dot
      ctxC.fillStyle = '#5eead4';
      ctxC.beginPath(); ctxC.arc(gx(nearest.t), gy(nearest.nudge), 4.5, 0, Math.PI * 2); ctxC.fill();

      // Legend
      ctxC.font = '11px Inter, sans-serif';
      ctxC.fillStyle = '#5eead4'; ctxC.fillText('— ||Δ_nudge||', pad.l + 6, 15);
      ctxC.fillStyle = '#b79cff'; ctxC.fillText('--- ||Δ_CFG||', pad.l + 108, 15);
      ctxC.fillStyle = '#ffc67b'; ctxC.fillText('··· ||v_base||', pad.l + 206, 15);

      statChart.textContent = `||Δ||=${nearest.nudge.toFixed(2)} · ||v_base||=${nearest.base.toFixed(2)} · cos=${nearest.cos >= 0 ? '+' : ''}${nearest.cos.toFixed(2)}`;
    }

    sel.addEventListener('change', render);
    tSlider.addEventListener('input', render);
    btnNudge.addEventListener('click', () => {
      mode = 'nudge';
      btnNudge.classList.add('active'); btnCfg.classList.remove('active');
      render();
    });
    btnCfg.addEventListener('click', () => {
      mode = 'cfg';
      btnCfg.classList.add('active'); btnNudge.classList.remove('active');
      render();
    });
    render();
  }

  /* -------------------- LAB 3: Big-Jump Teleport Sandbox -------------------- */
  function initLab3() {
    const sel = document.getElementById('lab3-country');
    const hSlider = document.getElementById('lab3-h');
    const hVal = document.getElementById('lab3-h-val');
    const wSlider = document.getElementById('lab3-w');
    const wVal = document.getElementById('lab3-w-val');
    const sSlider = document.getElementById('lab3-steps');
    const sVal = document.getElementById('lab3-steps-val');
    const btnSeed = document.getElementById('lab3-reseed');
    const canvas = document.getElementById('lab3-canvas');
    const presets = document.querySelectorAll('[data-lab3-preset]');

    const mHit = document.getElementById('lab3-m-hit');
    const mKm = document.getElementById('lab3-m-km');
    const mSpread = document.getElementById('lab3-m-spread');
    const mCalls = document.getElementById('lab3-m-calls');
    const noteEl = document.getElementById('lab3-note');

    populateCountries(sel, 'GR');
    let seed = 101;

    const PRESETS = {
      sweet: { h: 0.65, w: 1.0, s: 11, note: 'Sweet spot: 1 single nudge jump lands cleanly inside the country basin with natural spread (~1.1×), then 11 pure unconditional steps finish the coastline.' },
      fast: { h: 0.80, w: 1.0, s: 6, note: '~10× compute savings vs 32-step CFG: 1 nudge call + 13 base calls total, ~99% hit rate — notice Spread tightens slightly because H=0.80 shrinks initial noise to 0.2×.' },
      overshoot: { h: 0.50, w: 2.5, s: 16, note: 'Overshoot trap: w > 1 on a big jump pushes the gold bullseye μ_world + w(μ_c − μ_world) right past the target country into empty ocean!' },
      shell: { h: 0.10, w: 6.0, s: 28, note: 'Wrong-shell trap: even with a huge kick (w=6), you are still on shell t=0.10 where noise (1−H)=0.9 is huge — the unconditional base pulls samples right back toward other continents.' },
      early: { h: 0.30, w: 1.0, s: 22, note: 'Too early: jumping only to t=0.30 leaves (1−H)=0.70 noise, so many points spill across watershed ridges into neighboring countries once guidance shuts off.' },
    };

    function render(customNote = null) {
      const countryIdx = Number(sel.value);
      const tJump = Number(hSlider.value);
      const wJump = Number(wSlider.value);
      const restSteps = Number(sSlider.value);

      hVal.textContent = tJump.toFixed(2);
      wVal.textContent = wJump.toFixed(1);
      sVal.textContent = String(restSteps);

      const res = E.runLab3Jump({ countryIdx, tJump, wJump, restSteps, n: 48, seed });
      const W = 920, H = 370;
      const ctx = setupCanvas(canvas, W, H);
      const P = drawWorldMap(ctx, W, H, countryIdx);

      drawTrails(ctx, P, res.frames, res.metrics.landedClasses, countryIdx, res.jumpIdx);

      // Draw analytical aim bullseye H * [mu_world + w*(mu_c - mu_world)]
      if (tJump > 0.01) {
        const ax = P.x(res.aimDeg[0]), ay = P.y(res.aimDeg[1]);
        ctx.strokeStyle = '#ffc67b';
        ctx.lineWidth = 2;
        ctx.beginPath(); ctx.arc(ax, ay, 9, 0, Math.PI * 2); ctx.stroke();
        ctx.beginPath(); ctx.moveTo(ax - 13, ay); ctx.lineTo(ax + 13, ay); ctx.stroke();
        ctx.beginPath(); ctx.moveTo(ax, ay - 13); ctx.lineTo(ax, ay + 13); ctx.stroke();
        ctx.fillStyle = '#ffc67b';
        ctx.font = 'bold 11px Inter, sans-serif';
        ctx.fillText('Jump aim', Math.min(W - 68, Math.max(8, ax + 12)), Math.max(16, ay - 8));
      }

      // Legend
      ctx.fillStyle = 'rgba(11, 16, 24, 0.78)';
      ctx.fillRect(10, H - 30, 395, 22);
      ctx.font = '11px Inter, sans-serif';
      ctx.fillStyle = '#b79cff'; ctx.fillText('--- 1 single Nudge jump', 18, H - 15);
      ctx.fillStyle = '#5eead4'; ctx.fillText('— Uncond finish (hit)', 160, H - 15);
      ctx.fillStyle = '#ff857a'; ctx.fillText('— Miss', 295, H - 15);
      ctx.fillStyle = '#ffc67b'; ctx.fillText('⊕ Aim', 348, H - 15);

      mHit.textContent = `${res.metrics.hitPct.toFixed(1)}%`;
      mHit.className = 'm-val ' + (res.metrics.hitPct >= 92 ? 'good' : res.metrics.hitPct >= 70 ? 'warn' : 'bad');
      mKm.textContent = `${res.metrics.medianKm.toFixed(1)} km`;
      mSpread.textContent = `${res.metrics.spreadRatio.toFixed(2)}×`;
      mCalls.textContent = `${res.baseCalls} Base / ${res.nudgeCalls} Nudge`;
      if (customNote) noteEl.textContent = customNote;
    }

    presets.forEach((btn) => {
      btn.addEventListener('click', () => {
        presets.forEach((b) => b.classList.remove('active'));
        btn.classList.add('active');
        const p = PRESETS[btn.dataset.lab3Preset];
        hSlider.value = p.h; wSlider.value = p.w; sSlider.value = p.s;
        render(p.note);
      });
    });

    const onManual = () => {
      presets.forEach((b) => b.classList.remove('active'));
      render('Custom settings: watch the gold ⊕ jump aim — when w = 1 it aims straight at the country center; when w > 1 it overshoots past it.');
    };
    sel.addEventListener('change', () => render());
    hSlider.addEventListener('input', onManual);
    wSlider.addEventListener('input', onManual);
    sSlider.addEventListener('input', onManual);
    btnSeed.addEventListener('click', () => { seed += 13; render(); });

    render(PRESETS.sweet.note);
  }

  /* -------------------- LAB 4: Watershed Flip vs Rigid Conditional Basin -------------------- */
  function initLab4() {
    const sel = document.getElementById('lab4-country');
    const cUncond = document.getElementById('lab4-canvas-uncond');
    const cGuided = document.getElementById('lab4-canvas-guided');
    const statUncond = document.getElementById('lab4-stat-uncond');
    const statGuided = document.getElementById('lab4-stat-guided');
    const ridgeBtns = document.querySelectorAll('[data-ridge]');

    populateCountries(sel, 'DE');
    let dropLon = 8.0, dropLat = 20.0; // Real watershed ridge at t=0.35

    const RIDGES = {
      europe: { lon: 8, lat: 20, code: 'DE' },
      nullisland: { lon: 0, lat: 0, code: 'GR' },
      atlantic: { lon: -18, lat: 8, code: 'US' },
      indian: { lon: 32, lat: 6, code: 'IN' },
    };

    function drawClusterPane(canvas, res, targetCls, isGuided) {
      const W = 460, H = 250;
      const ctx = setupCanvas(canvas, W, H);
      const P = drawWorldMap(ctx, W, H, isGuided ? targetCls : null);

      const frames = res.frames;
      const nFrames = frames.length;
      const nPts = frames[0].length / 2;

      for (let i = 0; i < nPts; i++) {
        const cls = res.metrics.landedClasses[i];
        const col = isGuided
          ? (cls === targetCls ? '#5eead4' : '#ff857a')
          : COUNTRY_COLORS[cls] || '#9fb0c5';

        ctx.strokeStyle = col;
        ctx.globalAlpha = 0.65;
        ctx.lineWidth = 1.4;
        ctx.beginPath();
        ctx.moveTo(P.x(frames[0][i * 2]), P.y(frames[0][i * 2 + 1]));
        for (let f = 1; f < nFrames; f++) {
          ctx.lineTo(P.x(frames[f][i * 2]), P.y(frames[f][i * 2 + 1]));
        }
        ctx.stroke();

        ctx.globalAlpha = 1;
        ctx.fillStyle = col;
        ctx.beginPath();
        ctx.arc(P.x(frames[nFrames - 1][i * 2]), P.y(frames[nFrames - 1][i * 2 + 1]), 2.8, 0, Math.PI * 2);
        ctx.fill();
      }

      // Draw starting perturbation ring
      const sx = P.x(dropLon), sy = P.y(dropLat);
      ctx.strokeStyle = '#ffffff';
      ctx.lineWidth = 1.5;
      ctx.setLineDash([3, 2]);
      ctx.beginPath(); ctx.arc(sx, sy, 10, 0, Math.PI * 2); ctx.stroke();
      ctx.setLineDash([]);
    }

    function render() {
      const countryIdx = Number(sel.value);
      const res = E.runLab4Perturb({ lon: dropLon, lat: dropLat, tStart: 0.35, noiseDeg: 6.0, countryIdx, n: 28, steps: 20, seed: 7 });
      drawClusterPane(cUncond, res.uncond, countryIdx, false);
      drawClusterPane(cGuided, res.guided, countryIdx, true);

      statUncond.textContent = `Split across ${res.uncond.distinctCountries} ${res.uncond.distinctCountries === 1 ? 'country' : 'countries'}`;
      statUncond.style.color = res.uncond.distinctCountries > 1 ? '#ff857a' : '#ffc67b';

      statGuided.textContent = `Hit ${res.guided.metrics.hitPct.toFixed(0)}% (${res.guided.distinctCountries} ${res.guided.distinctCountries === 1 ? 'country' : 'countries'})`;
      statGuided.style.color = res.guided.metrics.hitPct >= 95 ? '#5eead4' : '#ffc67b';
    }

    function onMapClick(canvas, ev) {
      const rect = canvas.getBoundingClientRect();
      const px = ((ev.clientX - rect.left) / rect.width) * 460;
      const py = ((ev.clientY - rect.top) / rect.height) * 250;
      const P = makeProj(460, 250);
      dropLon = Math.max(-160, Math.min(165, P.invX(px)));
      dropLat = Math.max(-50, Math.min(64, P.invY(py)));
      ridgeBtns.forEach((b) => b.classList.remove('active'));
      render();
    }

    cUncond.addEventListener('click', (e) => onMapClick(cUncond, e));
    cGuided.addEventListener('click', (e) => onMapClick(cGuided, e));

    ridgeBtns.forEach((btn) => {
      btn.addEventListener('click', () => {
        ridgeBtns.forEach((b) => b.classList.remove('active'));
        btn.classList.add('active');
        const r = RIDGES[btn.dataset.ridge];
        dropLon = r.lon; dropLat = r.lat;
        sel.value = String(E.COUNTRY_CODES.indexOf(r.code));
        render();
      });
    });

    sel.addEventListener('change', render);
    render();
  }

  /* -------------------- Theme & Boot -------------------- */
  function initTheme() {
    if (window.SiteTheme) {
      window.SiteTheme.syncButtons();
      return;
    }
    const btn = document.getElementById('theme-toggle');
    if (!btn) return;
    const saved = localStorage.getItem('site-theme') || localStorage.getItem('nudge-theme');
    if (saved) document.documentElement.dataset.theme = saved;
    const syncLabel = () => {
      btn.textContent = document.documentElement.dataset.theme === 'light' ? '☾ Dark' : '☀ Light';
    };
    syncLabel();
    btn.addEventListener('click', () => {
      const next = document.documentElement.dataset.theme === 'light' ? 'dark' : 'light';
      document.documentElement.dataset.theme = next;
      localStorage.setItem('site-theme', next);
      syncLabel();
    });
  }

  async function boot() {
    initTheme();
    const banner = document.getElementById('engine-status');
    try {
      E = await window.NudgeEngine.loadInBrowser('./assets');
      banner.className = 'loading-banner ready';
      banner.innerHTML = '<span><strong>Live engine ready:</strong> 4 Float16 PyTorch models loaded in your browser (Base <code>247.8K</code> · Cond <code>248.5K</code> · Nudge(t,c) <code>6.7K</code> · Nudge(x_t,t,c) <code>2.4K / 4.7 KB</code>).</span>';
      initLab1();
      initLab2();
      initLab3();
      initLab4();
    } catch (err) {
      banner.className = 'loading-banner';
      banner.innerHTML = `<span>Could not load local Float16 assets (${err.message}). Serve this folder over HTTP (e.g. <code>python3 -m http.server</code>) instead of <code>file://</code>.</span>`;
    }
  }

  window.addEventListener('DOMContentLoaded', () => {
    if (window.renderMathInElement) {
      window.renderMathInElement(document.body, {
        delimiters: [
          { left: '$$', right: '$$', display: true },
          { left: '\\[', right: '\\]', display: true },
          { left: '$', right: '$', display: false },
          { left: '\\(', right: '\\)', display: false },
        ],
        throwOnError: false,
      });
    }
    boot();
  });
})();
