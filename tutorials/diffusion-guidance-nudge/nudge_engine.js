/**
 * Pure client-side inference engine for Part 2:
 * "Steering Diffusion for 1% of the Cost: From CFG to Residual Nudge Networks"
 *
 * Runs 4 real Float16-exported PyTorch neural networks directly in the browser (and Node):
 *   1. cities_flow      (247,810 params) — Frozen unconditional 2D FlowNet
 *   2. cities_flow_cond (248,450 params) — Full conditional FlowNet (for 2x CFG comparison)
 *   3. nudge_tc         (  6,690 params) — Uniform-wind NudgeNet(t, c)
 *   4. nudge_xtc_micro  (  2,386 params) — 1%-size position-aware ResidualNudgeNet(x_t, t, c)
 */
(function (root) {
  'use strict';

  const COUNTRY_CODES = ['AR', 'AU', 'BR', 'CI', 'DE', 'GR', 'IN', 'JP', 'US'];
  const NO_LABEL = COUNTRY_CODES.length;

  function f16ToF32(h) {
    const s = (h & 0x8000) >> 15;
    const e = (h & 0x7c00) >> 10;
    const f = h & 0x03ff;
    if (e === 0) return (s ? -1 : 1) * Math.pow(2, -14) * (f / 1024);
    if (e === 31) return f ? NaN : (s ? -Infinity : Infinity);
    return (s ? -1 : 1) * Math.pow(2, e - 15) * (1 + f / 1024);
  }

  function decodeF16Slice(u16, byteOffset, count) {
    const start = byteOffset >> 1;
    const out = new Float32Array(count);
    for (let i = 0; i < count; i++) out[i] = f16ToF32(u16[start + i]);
    return out;
  }

  function makeRng(seed) {
    let a = (seed >>> 0) || 1;
    function uniform() {
      a = (a + 0x6d2b79f5) >>> 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    }
    let spare = null;
    function randn() {
      if (spare !== null) { const v = spare; spare = null; return v; }
      let u1 = 0;
      while (u1 <= 1e-12) u1 = uniform();
      const u2 = uniform();
      const mag = Math.sqrt(-2 * Math.log(u1));
      const ang = 2 * Math.PI * u2;
      spare = mag * Math.sin(ang);
      return mag * Math.cos(ang);
    }
    return { uniform, randn };
  }

  function parseModel(manifest, arrayBuffer) {
    const u16 = new Uint16Array(arrayBuffer);
    const layers = manifest.layers.map((L) => ({
      w: decodeF16Slice(u16, L.w.offset, L.w.count),
      b: decodeF16Slice(u16, L.b.offset, L.b.count),
      outDim: L.w.shape[0],
      inDim: L.w.shape[1],
    }));
    const m = {
      name: manifest.name,
      kind: manifest.kind,
      layers,
      timeFreqs: new Float32Array(manifest.time_freqs),
      tDim: manifest.time_freqs.length * 2,
      labelEmb: manifest.label_emb
        ? decodeF16Slice(u16, manifest.label_emb.offset, manifest.label_emb.count)
        : null,
      cityMeans: manifest.city_means || null,
    };
    if (manifest.B) {
      m.B = [new Float32Array(manifest.B[0]), new Float32Array(manifest.B[1])];
      m.nFreq = m.B[0].length;
      m.bSqSum = new Float32Array(m.nFreq);
      for (let j = 0; j < m.nFreq; j++) {
        m.bSqSum[j] = m.B[0][j] * m.B[0][j] + m.B[1][j] * m.B[1][j];
      }
    }
    return m;
  }

  function mlpForward(model, input, batch, inDim) {
    let cur = input;
    let curDim = inDim;
    const nLayers = model.layers.length;
    for (let l = 0; l < nLayers; l++) {
      const { w, b, outDim } = model.layers[l];
      const next = new Float32Array(batch * outDim);
      const isLast = l === nLayers - 1;
      for (let n = 0; n < batch; n++) {
        const xOff = n * curDim;
        const yOff = n * outDim;
        for (let o = 0; o < outDim; o++) {
          let acc = b[o];
          const wOff = o * curDim;
          for (let k = 0; k < curDim; k++) acc += cur[xOff + k] * w[wOff + k];
          next[yOff + o] = isLast ? acc : acc / (1 + Math.exp(-acc));
        }
      }
      cur = next;
      curDim = outDim;
    }
    return cur;
  }

  /* Forward for FlowNet (unconditional or conditional) */
  function flowForward(model, xFlat, n, tVal, yClass) {
    if (tVal === 0 && model.cityMeans) {
      const cls = yClass !== null && yClass !== undefined && model.labelEmb ? yClass : NO_LABEL;
      const mean = model.cityMeans[cls];
      const out = new Float32Array(n * 2);
      for (let i = 0; i < n; i++) {
        out[i * 2] = mean[0] - xFlat[i * 2];
        out[i * 2 + 1] = mean[1] - xFlat[i * 2 + 1];
      }
      return out;
    }
    const tDim = model.tDim;
    const half = tDim >> 1;
    const nFreq = model.nFreq;
    const inDim = 2 + 2 * nFreq + tDim;

    const timeH = new Float32Array(tDim);
    for (let i = 0; i < half; i++) {
      const ang = tVal * model.timeFreqs[i];
      timeH[i] = Math.sin(ang);
      timeH[half + i] = Math.cos(ang);
    }
    if (model.labelEmb) {
      const cls = yClass !== null && yClass !== undefined ? yClass : NO_LABEL;
      const off = cls * tDim;
      for (let i = 0; i < tDim; i++) timeH[i] += model.labelEmb[off + i];
    }

    const oneMinusT = 1 - tVal;
    const gate = new Float32Array(nFreq);
    for (let j = 0; j < nFreq; j++) {
      gate[j] = Math.exp(-2 * Math.PI * Math.PI * oneMinusT * oneMinusT * model.bSqSum[j]);
    }

    const inp = new Float32Array(n * inDim);
    const B0 = model.B[0], B1 = model.B[1];
    for (let i = 0; i < n; i++) {
      const x0 = xFlat[i * 2], x1 = xFlat[i * 2 + 1];
      const base = i * inDim;
      inp[base] = x0;
      inp[base + 1] = x1;
      for (let j = 0; j < nFreq; j++) {
        const proj = 2 * Math.PI * (x0 * B0[j] + x1 * B1[j]);
        const g = gate[j];
        inp[base + 2 + j] = g * Math.sin(proj);
        inp[base + 2 + nFreq + j] = g * Math.cos(proj);
      }
      for (let k = 0; k < tDim; k++) inp[base + 2 + 2 * nFreq + k] = timeH[k];
    }
    return mlpForward(model, inp, n, inDim);
  }

  /* Forward for TimeOnlyNudgeNet(t, c) — outputs identical vector for all n points */
  function nudgeTcForward(model, n, tVal, yClass) {
    const tDim = model.tDim;
    const half = tDim >> 1;
    const h = new Float32Array(tDim);
    for (let i = 0; i < half; i++) {
      const ang = tVal * model.timeFreqs[i];
      h[i] = Math.sin(ang);
      h[half + i] = Math.cos(ang);
    }
    const off = yClass * tDim;
    for (let i = 0; i < tDim; i++) h[i] += model.labelEmb[off + i];
    const single = mlpForward(model, h, 1, tDim);
    const out = new Float32Array(n * 2);
    for (let i = 0; i < n; i++) {
      out[i * 2] = single[0];
      out[i * 2 + 1] = single[1];
    }
    return out;
  }

  /* Forward for ResidualNudgeNet(x_t, t, c) */
  function nudgeXtcForward(model, xFlat, n, tVal, yClass) {
    const tDim = model.tDim;
    const half = tDim >> 1;
    const nFreq = model.nFreq;
    const inDim = 2 + 2 * nFreq + tDim;

    const timeH = new Float32Array(tDim);
    for (let i = 0; i < half; i++) {
      const ang = tVal * model.timeFreqs[i];
      timeH[i] = Math.sin(ang);
      timeH[half + i] = Math.cos(ang);
    }
    const off = yClass * tDim;
    for (let i = 0; i < tDim; i++) timeH[i] += model.labelEmb[off + i];

    const oneMinusT = 1 - tVal;
    const gate = new Float32Array(nFreq);
    for (let j = 0; j < nFreq; j++) {
      gate[j] = Math.exp(-2 * Math.PI * Math.PI * oneMinusT * oneMinusT * model.bSqSum[j]);
    }

    const inp = new Float32Array(n * inDim);
    const B0 = model.B[0], B1 = model.B[1];
    for (let i = 0; i < n; i++) {
      const x0 = xFlat[i * 2], x1 = xFlat[i * 2 + 1];
      const base = i * inDim;
      inp[base] = x0;
      inp[base + 1] = x1;
      for (let j = 0; j < nFreq; j++) {
        const proj = 2 * Math.PI * (x0 * B0[j] + x1 * B1[j]);
        const g = gate[j];
        inp[base + 2 + j] = g * Math.sin(proj);
        inp[base + 2 + nFreq + j] = g * Math.cos(proj);
      }
      for (let k = 0; k < tDim; k++) inp[base + 2 + 2 * nFreq + k] = timeH[k];
    }
    return mlpForward(model, inp, n, inDim);
  }

  /* Great-circle km + hit-rate + spread metrics */
  function haversineKm(lon1, lat1, lon2, lat2) {
    const r = Math.PI / 180;
    const dLat = (lat2 - lat1) * r;
    const dLon = (lon2 - lon1) * r;
    const a = Math.sin(dLat / 2) ** 2 + Math.cos(lat1 * r) * Math.cos(lat2 * r) * Math.sin(dLon / 2) ** 2;
    return 12742 * Math.asin(Math.sqrt(Math.min(1, Math.max(0, a))));
  }

  function createEngine(assets) {
    const { meta, stats, base, cond, nudgeTc, nudgeXtc } = assets;
    const [scaleLon, scaleLat] = meta.prior_scale;

    // Pre-split city arrays per country for fast nearest-city scoring in browser
    const nCities = meta.cities.length;
    const cityLon = new Float32Array(nCities);
    const cityLat = new Float32Array(nCities);
    const cityCls = new Int16Array(nCities);
    const byCountry = Array.from({ length: COUNTRY_CODES.length }, () => []);
    for (let i = 0; i < nCities; i++) {
      cityLon[i] = meta.cities[i][0];
      cityLat[i] = meta.cities[i][1];
      cityCls[i] = meta.city_countries[i];
      byCountry[cityCls[i]].push(i);
    }

    function toDeg(xFlat, n) {
      const out = new Float32Array(n * 2);
      for (let i = 0; i < n; i++) {
        out[i * 2] = xFlat[i * 2] * scaleLon;
        out[i * 2 + 1] = xFlat[i * 2 + 1] * scaleLat;
      }
      return out;
    }

    function toModelPt(lon, lat) {
      return [lon / scaleLon, lat / scaleLat];
    }

    function evaluateFinal(finalDeg, n, targetCls) {
      let hits = 0;
      const distsTarget = new Float32Array(n);
      const landedClasses = new Int16Array(n);
      const targetIdx = byCountry[targetCls];

      for (let i = 0; i < n; i++) {
        const lon = finalDeg[i * 2], lat = finalDeg[i * 2 + 1];
        // Fast squared-degree shortlist then exact haversine on nearest
        let bestSq = Infinity, bestC = -1;
        for (let j = 0; j < nCities; j += 2) {
          const dl = (cityLon[j] - lon) * Math.cos(lat * Math.PI / 180);
          const da = cityLat[j] - lat;
          const sq = dl * dl + da * da;
          if (sq < bestSq) { bestSq = sq; bestC = cityCls[j]; }
        }
        let bestKm = Infinity;
        for (let k = 0; k < targetIdx.length; k++) {
          const j = targetIdx[k];
          const km = haversineKm(lon, lat, cityLon[j], cityLat[j]);
          if (km < bestKm) bestKm = km;
        }
        distsTarget[i] = bestKm;
        const isHit = bestC === targetCls && bestKm <= 500;
        landedClasses[i] = isHit ? targetCls : (bestC === targetCls ? -1 : bestC);
        if (isHit) hits++;
      }
      const sorted = Array.from(distsTarget).sort((a, b) => a - b);
      const medianKm = sorted[Math.floor(n / 2)];

      // Spread ratio vs ground-truth country spread
      let mx = 0, my = 0;
      for (let i = 0; i < n; i++) { mx += finalDeg[i * 2]; my += finalDeg[i * 2 + 1]; }
      mx /= n; my /= n;
      let vx = 0, vy = 0;
      for (let i = 0; i < n; i++) {
        vx += (finalDeg[i * 2] - mx) ** 2;
        vy += (finalDeg[i * 2 + 1] - my) ** 2;
      }
      const genStd = Math.sqrt((vx + vy) / n);
      const spreadRatio = genStd / Math.max(meta.country_std_deg[targetCls], 1e-6);

      return {
        hitPct: (100 * hits) / n,
        medianKm,
        spreadRatio,
        landedClasses,
      };
    }

    function integrateMidpoint(velFn, xInit, n, steps, tStart, tEnd) {
      const x = new Float32Array(xInit);
      const frames = [toDeg(x, n)];
      const dt = (tEnd - tStart) / steps;
      const mid = new Float32Array(n * 2);
      for (let s = 0; s < steps; s++) {
        const t = tStart + s * dt;
        const u1 = velFn(x, t);
        for (let i = 0; i < n * 2; i++) mid[i] = x[i] + 0.5 * dt * u1[i];
        const u2 = velFn(mid, t + 0.5 * dt);
        for (let i = 0; i < n * 2; i++) x[i] += dt * u2[i];
        frames.push(toDeg(x, n));
      }
      return { frames, finalModel: x, finalDeg: frames[frames.length - 1] };
    }

    function sampleGaussian(n, seed) {
      const rng = makeRng(seed);
      const x0 = new Float32Array(n * 2);
      for (let i = 0; i < n * 2; i++) x0[i] = rng.randn();
      return x0;
    }

    /* Lab 1: Compare Base + Nudge(t,c) vs Base + Nudge(x_t,t,c) vs Full CFG */
    function runLab1Compare({ countryIdx, w, n = 48, steps = 24, seed = 101 }) {
      const x0 = sampleGaussian(n, seed);
      const resTc = integrateMidpoint((x, t) => {
        const vb = flowForward(base, x, n, t, null);
        const dn = nudgeTcForward(nudgeTc, n, Math.max(t, 0.001), countryIdx);
        for (let i = 0; i < n * 2; i++) vb[i] += w * dn[i];
        return vb;
      }, x0, n, steps, 0, 1);

      const resXtc = integrateMidpoint((x, t) => {
        const vb = flowForward(base, x, n, t, null);
        const dn = nudgeXtcForward(nudgeXtc, x, n, Math.max(t, 0.001), countryIdx);
        for (let i = 0; i < n * 2; i++) vb[i] += w * dn[i];
        return vb;
      }, x0, n, steps, 0, 1);

      return {
        tc: { ...resTc, metrics: evaluateFinal(resTc.finalDeg, n, countryIdx) },
        xtc: { ...resXtc, metrics: evaluateFinal(resXtc.finalDeg, n, countryIdx) },
      };
    }

    /* Lab 2: Vector field grid of Δ_nudge vs Δ_CFG + decay curve along guided paths */
    function runLab2Field({ countryIdx, tVal, mode = 'nudge', cols = 20, rows = 11 }) {
      const pts = new Float32Array(cols * rows * 2);
      const degPts = new Float32Array(cols * rows * 2);
      let k = 0;
      for (let r = 0; r < rows; r++) {
        const lat = -52 + (r / (rows - 1)) * 116; // -52..64
        for (let c = 0; c < cols; c++) {
          const lon = -165 + (c / (cols - 1)) * 330; // -165..165
          degPts[k * 2] = lon;
          degPts[k * 2 + 1] = lat;
          pts[k * 2] = lon / scaleLon;
          pts[k * 2 + 1] = lat / scaleLat;
          k++;
        }
      }
      const n = cols * rows;
      const tSafe = Math.max(0.01, Math.min(0.96, tVal));
      let vec;
      if (mode === 'nudge') {
        vec = nudgeXtcForward(nudgeXtc, pts, n, tSafe, countryIdx);
      } else {
        const vc = flowForward(cond, pts, n, tSafe, countryIdx);
        const vf = flowForward(cond, pts, n, tSafe, null);
        vec = new Float32Array(n * 2);
        for (let i = 0; i < n * 2; i++) vec[i] = vc[i] - vf[i];
      }
      // Convert model velocity back to degree-space direction for accurate visual arrows
      const degVec = new Float32Array(n * 2);
      for (let i = 0; i < n; i++) {
        degVec[i * 2] = vec[i * 2] * scaleLon;
        degVec[i * 2 + 1] = vec[i * 2 + 1] * scaleLat;
      }
      return { degPts, degVec, modelVec: vec, n };
    }

    function runLab2DecayCurve({ countryIdx, n = 48, seed = 42 }) {
      const x0 = sampleGaussian(n, seed);
      const steps = 20;
      const x = new Float32Array(x0);
      const dt = 1 / steps;
      const mid = new Float32Array(n * 2);
      const curve = [];

      for (let s = 0; s < steps; s++) {
        const t = Math.max(0.02, s * dt);
        const dn = nudgeXtcForward(nudgeXtc, x, n, t, countryIdx);
        const vb = flowForward(base, x, n, t, null);
        const vc = flowForward(cond, x, n, t, countryIdx);
        const vf = flowForward(cond, x, n, t, null);

        let sumN = 0, sumC = 0, sumB = 0, sumCos = 0;
        for (let i = 0; i < n; i++) {
          const nx = dn[i * 2], ny = dn[i * 2 + 1];
          const cx = vc[i * 2] - vf[i * 2], cy = vc[i * 2 + 1] - vf[i * 2 + 1];
          const bx = vb[i * 2], by = vb[i * 2 + 1];
          const nn = Math.hypot(nx, ny), cc = Math.hypot(cx, cy), bb = Math.hypot(bx, by);
          sumN += nn; sumC += cc; sumB += bb;
          sumCos += (nx * cx + ny * cy) / Math.max(nn * cc, 1e-8);
        }
        curve.push({ t, nudge: sumN / n, cfg: sumC / n, base: sumB / n, cos: sumCos / n });

        // Midpoint step using base + nudge
        for (let i = 0; i < n * 2; i++) mid[i] = x[i] + 0.5 * dt * (vb[i] + dn[i]);
        const tMid = Math.min(0.995, t + 0.5 * dt);
        const vb2 = flowForward(base, mid, n, tMid, null);
        const dn2 = nudgeXtcForward(nudgeXtc, mid, n, tMid, countryIdx);
        for (let i = 0; i < n * 2; i++) x[i] += dt * (vb2[i] + dn2[i]);
      }
      return curve;
    }

    /* Lab 3: Big Jump t=0 -> t_jump with w_jump, then pure unconditional base */
    function runLab3Jump({ countryIdx, tJump, wJump, restSteps, n = 48, seed = 101 }) {
      const x0 = sampleGaussian(n, seed);
      const startDeg = toDeg(x0, n);

      let xAfter, jumpFrames;
      if (tJump <= 0.001) {
        xAfter = new Float32Array(x0);
        jumpFrames = [];
      } else {
        const vb0 = flowForward(base, x0, n, 0.001, null);
        const dn0 = nudgeXtcForward(nudgeXtc, x0, n, 0.001, countryIdx);
        xAfter = new Float32Array(n * 2);
        for (let i = 0; i < n * 2; i++) xAfter[i] = x0[i] + tJump * (vb0[i] + wJump * dn0[i]);
        jumpFrames = [startDeg];
      }

      const rest = integrateMidpoint(
        (x, t) => flowForward(base, x, n, t, null),
        xAfter,
        n,
        Math.max(1, restSteps),
        tJump,
        1.0
      );
      const allFrames = jumpFrames.concat(rest.frames);
      const metrics = evaluateFinal(rest.finalDeg, n, countryIdx);
      const baseCalls = (tJump > 0.001 ? 1 : 0) + 2 * Math.max(1, restSteps);
      const nudgeCalls = tJump > 0.001 ? 1 : 0;

      // Analytical target point H * [mu_world + w*(mu_c - mu_world)] in degrees
      const mw = meta.world_mean;
      const mc = meta.country_means[countryIdx];
      const aimLon = tJump * (mw[0] + wJump * (mc[0] - mw[0])) * scaleLon;
      const aimLat = tJump * (mw[1] + wJump * (mc[1] - mw[1])) * scaleLat;

      return {
        frames: allFrames,
        jumpIdx: jumpFrames.length, // frame index right after the teleport jump
        metrics,
        baseCalls,
        nudgeCalls,
        aimDeg: [aimLon, aimLat],
      };
    }

    /* Lab 4: Perturbation cluster (Watershed Flip vs Rigid Conditional Basin) */
    function runLab4Perturb({ lon, lat, tStart = 0.28, noiseDeg = 4.5, countryIdx, n = 28, steps = 20, seed = 7 }) {
      const rng = makeRng(seed);
      const xInit = new Float32Array(n * 2);
      for (let i = 0; i < n; i++) {
        const jLon = lon + rng.randn() * noiseDeg;
        const jLat = lat + rng.randn() * noiseDeg;
        xInit[i * 2] = jLon / scaleLon;
        xInit[i * 2 + 1] = jLat / scaleLat;
      }

      const resUncond = integrateMidpoint(
        (x, t) => flowForward(base, x, n, t, null),
        xInit, n, steps, tStart, 1.0
      );
      const resGuided = integrateMidpoint((x, t) => {
        const vb = flowForward(base, x, n, t, null);
        const dn = nudgeXtcForward(nudgeXtc, x, n, Math.max(t, 0.001), countryIdx);
        for (let i = 0; i < n * 2; i++) vb[i] += 1.5 * dn[i];
        return vb;
      }, xInit, n, steps, tStart, 1.0);

      const mUncond = evaluateFinal(resUncond.finalDeg, n, countryIdx);
      const mGuided = evaluateFinal(resGuided.finalDeg, n, countryIdx);

      // Count distinct countries hit by each cluster
      const uniqUncond = new Set(Array.from(mUncond.landedClasses)).size;
      const uniqGuided = new Set(Array.from(mGuided.landedClasses)).size;

      return {
        uncond: { ...resUncond, metrics: mUncond, distinctCountries: uniqUncond },
        guided: { ...resGuided, metrics: mGuided, distinctCountries: uniqGuided },
      };
    }

    return {
      meta,
      stats,
      COUNTRY_CODES,
      toDeg,
      toModelPt,
      flowForward: (which, xFlat, n, tVal, yCls) => flowForward(which === 'cond' ? cond : base, xFlat, n, tVal, yCls),
      nudgeTcForward: (n, tVal, yCls) => nudgeTcForward(nudgeTc, n, tVal, yCls),
      nudgeXtcForward: (xFlat, n, tVal, yCls) => nudgeXtcForward(nudgeXtc, xFlat, n, tVal, yCls),
      runLab1Compare,
      runLab2Field,
      runLab2DecayCurve,
      runLab3Jump,
      runLab4Perturb,
    };
  }

  async function loadInBrowser(baseUrl = './assets') {
    const fetchJson = (p) => fetch(`${baseUrl}/${p}`).then((r) => {
      if (!r.ok) throw new Error(`Failed to load ${p}: ${r.status}`);
      return r.json();
    });
    const fetchBin = (p) => fetch(`${baseUrl}/${p}`).then((r) => {
      if (!r.ok) throw new Error(`Failed to load ${p}: ${r.status}`);
      return r.arrayBuffer();
    });
    const [
      meta, stats,
      baseJ, baseB,
      condJ, condB,
      tcJ, tcB,
      xtcJ, xtcB,
    ] = await Promise.all([
      fetchJson('metadata_2d.json'),
      fetchJson('stats.json'),
      fetchJson('cities_flow.json'), fetchBin('cities_flow.bin'),
      fetchJson('cities_flow_cond.json'), fetchBin('cities_flow_cond.bin'),
      fetchJson('nudge_tc.json'), fetchBin('nudge_tc.bin'),
      fetchJson('nudge_xtc_micro.json'), fetchBin('nudge_xtc_micro.bin'),
    ]);
    return createEngine({
      meta,
      stats,
      base: parseModel(baseJ, baseB),
      cond: parseModel(condJ, condB),
      nudgeTc: parseModel(tcJ, tcB),
      nudgeXtc: parseModel(xtcJ, xtcB),
    });
  }

  const api = { parseModel, createEngine, loadInBrowser, COUNTRY_CODES };
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  else root.NudgeEngine = api;
})(typeof globalThis !== 'undefined' ? globalThis : window);
