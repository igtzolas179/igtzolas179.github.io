/**
 * Pure client-side inference engine for Trails to Places (v3).
 *
 * Runs all 6 Float16-exported neural networks (ScoreNet, FlowNet, Earth NoiseMLP,
 * SphereFlowNet), exact empirical velocity fields, live score/CFG/flow vector fields,
 * geodesic metrics, and polygon tests directly in the browser with zero backend.
 */
(function (root) {
  'use strict';

  const COUNTRY_CODES = ['AR', 'AU', 'BR', 'CI', 'DE', 'GR', 'IN', 'JP', 'US'];
  const NO_LABEL = COUNTRY_CODES.length;
  const T_STEPS = 1000;
  const SPHERE_RADIUS = 8.0;

  /* -------------------- Float16 -> Float32 -------------------- */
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

  /* -------------------- Seeded PRNG (Mulberry32 + Box-Muller) -------------------- */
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
    function randint(max) {
      return Math.floor(uniform() * max);
    }
    return { uniform, randn, randint };
  }

  /* -------------------- Diffusion Schedules -------------------- */
  const COSINE_ABAR = new Float64Array(T_STEPS);
  const COSINE_BETAS = new Float64Array(T_STEPS);
  (() => {
    const s = 0.008;
    const f = new Float64Array(T_STEPS + 1);
    for (let i = 0; i <= T_STEPS; i++) {
      const c = Math.cos(((i / T_STEPS + s) / (1 + s)) * (Math.PI / 2));
      f[i] = c * c;
    }
    for (let i = 0; i < T_STEPS; i++) {
      COSINE_ABAR[i] = i === T_STEPS - 1 ? 0.0 : f[i + 1] / f[0];
    }
    for (let i = 0; i < T_STEPS; i++) {
      const prev = i === 0 ? 1.0 : COSINE_ABAR[i - 1];
      COSINE_BETAS[i] = Math.min(1, Math.max(0, 1 - COSINE_ABAR[i] / prev));
    }
  })();

  const EARTH_BETAS = new Float64Array(T_STEPS);
  const EARTH_ALPHAS = new Float64Array(T_STEPS);
  const EARTH_ABAR = new Float64Array(T_STEPS);
  (() => {
    let prod = 1.0;
    for (let i = 0; i < T_STEPS; i++) {
      const b = 1e-4 + (0.02 - 1e-4) * (i / (T_STEPS - 1));
      EARTH_BETAS[i] = b;
      EARTH_ALPHAS[i] = 1 - b;
      prod *= 1 - b;
      EARTH_ABAR[i] = prod;
    }
  })();

  /* -------------------- Dense MLP Forward (SiLU) -------------------- */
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

  /* -------------------- Model-Specific Evaluators -------------------- */
  function scoreNetForward(model, xFlat, n, tLevel, yClass) {
    const tDim = model.t_dim;
    const half = tDim >> 1;
    const nFreq = model.nFreq;
    const inDim = 2 + 2 * nFreq + tDim;

    if (tLevel === T_STEPS - 1) {
      const cls = yClass !== null && model.labelEmb ? yClass : NO_LABEL;
      const mean = model.clean_means[cls];
      const out = new Float32Array(n * 2);
      for (let i = 0; i < n; i++) { out[i * 2] = -mean[0]; out[i * 2 + 1] = -mean[1]; }
      return out;
    }

    const h = new Float32Array(tDim);
    const tNorm = tLevel / T_STEPS;
    for (let i = 0; i < half; i++) {
      const ang = tNorm * model.scoreTimeFreqs[i];
      h[i] = Math.sin(ang);
      h[half + i] = Math.cos(ang);
    }
    if (model.labelEmb) {
      const cls = yClass !== null ? yClass : NO_LABEL;
      const off = cls * tDim;
      for (let i = 0; i < tDim; i++) h[i] += model.labelEmb[off + i];
    }

    const variance = 1 - COSINE_ABAR[tLevel];
    const gate = new Float32Array(nFreq);
    for (let j = 0; j < nFreq; j++) gate[j] = Math.exp(-2 * Math.PI * Math.PI * variance * model.bSqSum[j]);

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
      inp.set(h, base + 2 + 2 * nFreq);
    }
    return mlpForward(model, inp, n, inDim);
  }

  function flow2DForward(model, xFlat, n, tVal, yClass) {
    if (tVal === 0) {
      const cls = yClass !== null && model.labelEmb ? yClass : NO_LABEL;
      const mean = model.city_means[cls];
      const out = new Float32Array(n * 2);
      for (let i = 0; i < n; i++) {
        out[i * 2] = mean[0] - xFlat[i * 2];
        out[i * 2 + 1] = mean[1] - xFlat[i * 2 + 1];
      }
      return out;
    }
    const half = model.time_freqs.length;
    const tDim = half * 2;
    const nFreq = model.nFreq;
    const inDim = 2 + 2 * nFreq + tDim;

    const h = new Float32Array(tDim);
    for (let i = 0; i < half; i++) {
      const ang = tVal * model.time_freqs[i];
      h[i] = Math.sin(ang);
      h[half + i] = Math.cos(ang);
    }
    if (model.labelEmb) {
      const cls = yClass !== null ? yClass : NO_LABEL;
      const off = cls * tDim;
      for (let i = 0; i < tDim; i++) h[i] += model.labelEmb[off + i];
    }

    const om = (1 - tVal) * (1 - tVal);
    const gate = new Float32Array(nFreq);
    for (let j = 0; j < nFreq; j++) gate[j] = Math.exp(-2 * Math.PI * Math.PI * om * model.bSqSum[j]);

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
      inp.set(h, base + 2 + 2 * nFreq);
    }
    return mlpForward(model, inp, n, inDim);
  }

  function flow3DForward(model, xFlat, n, tVal) {
    if (tVal === 0) {
      const mean = model.data_mean;
      const out = new Float32Array(n * 3);
      for (let i = 0; i < n; i++) {
        out[i * 3] = mean[0] - xFlat[i * 3];
        out[i * 3 + 1] = mean[1] - xFlat[i * 3 + 1];
        out[i * 3 + 2] = mean[2] - xFlat[i * 3 + 2];
      }
      return out;
    }
    const half = model.time_freqs.length;
    const tDim = half * 2;
    const nFreq = model.nFreq;
    const inDim = 3 + 2 * nFreq + tDim;

    const h = new Float32Array(tDim);
    for (let i = 0; i < half; i++) {
      const ang = tVal * model.time_freqs[i];
      h[i] = Math.sin(ang);
      h[half + i] = Math.cos(ang);
    }
    const om = (1 - tVal) * (1 - tVal);
    const gate = new Float32Array(nFreq);
    for (let j = 0; j < nFreq; j++) gate[j] = Math.exp(-2 * Math.PI * Math.PI * om * model.bSqSum[j]);

    const inp = new Float32Array(n * inDim);
    const B0 = model.B[0], B1 = model.B[1], B2 = model.B[2];
    for (let i = 0; i < n; i++) {
      const x0 = xFlat[i * 3], x1 = xFlat[i * 3 + 1], x2 = xFlat[i * 3 + 2];
      const base = i * inDim;
      inp[base] = x0; inp[base + 1] = x1; inp[base + 2] = x2;
      for (let j = 0; j < nFreq; j++) {
        const proj = 2 * Math.PI * (x0 * B0[j] + x1 * B1[j] + x2 * B2[j]);
        const g = gate[j];
        inp[base + 3 + j] = g * Math.sin(proj);
        inp[base + 3 + nFreq + j] = g * Math.cos(proj);
      }
      inp.set(h, base + 3 + 2 * nFreq);
    }
    return mlpForward(model, inp, n, inDim);
  }

  function earthDDPMForward(model, xFlat, n, tIndex) {
    const tDim = model.t_dim;
    const half = tDim >> 1;
    const inDim = 3 + tDim;
    const te = new Float32Array(tDim);
    for (let i = 0; i < half; i++) {
      const freq = Math.exp(-Math.log(10000.0) * i / half);
      const ang = tIndex * freq;
      te[i] = Math.sin(ang);
      te[half + i] = Math.cos(ang);
    }
    const inp = new Float32Array(n * inDim);
    for (let i = 0; i < n; i++) {
      const base = i * inDim;
      inp[base] = xFlat[i * 3];
      inp[base + 1] = xFlat[i * 3 + 1];
      inp[base + 2] = xFlat[i * 3 + 2];
      inp.set(te, base + 3);
    }
    return mlpForward(model, inp, n, inDim);
  }

  function exactVelocityFlat(xFlat, n, dim, tVal, targetsFlat, nTargets) {
    const sigma = 1 - tVal;
    const inv2s2 = -0.5 / (sigma * sigma);
    const out = new Float32Array(n * dim);
    const logits = new Float64Array(nTargets);
    for (let i = 0; i < n; i++) {
      let maxL = -Infinity;
      const xOff = i * dim;
      for (let j = 0; j < nTargets; j++) {
        const cOff = j * dim;
        let d2 = 0;
        for (let k = 0; k < dim; k++) {
          const diff = xFlat[xOff + k] - tVal * targetsFlat[cOff + k];
          d2 += diff * diff;
        }
        const l = d2 * inv2s2;
        logits[j] = l;
        if (l > maxL) maxL = l;
      }
      let wSum = 0;
      const mean = new Float64Array(dim);
      for (let j = 0; j < nTargets; j++) {
        const w = Math.exp(logits[j] - maxL);
        wSum += w;
        const cOff = j * dim;
        for (let k = 0; k < dim; k++) mean[k] += w * targetsFlat[cOff + k];
      }
      for (let k = 0; k < dim; k++) out[xOff + k] = (mean[k] / wSum - xFlat[xOff + k]) / sigma;
    }
    return out;
  }

  /* -------------------- Geometry & Metrics -------------------- */
  function sphereToLonLat(x, y, z) {
    const r = Math.hypot(x, y, z) || 1e-12;
    return [Math.atan2(y, x) * 180 / Math.PI, Math.asin(Math.max(-1, Math.min(1, z / r))) * 180 / Math.PI];
  }

  function pointInRing(px, py, ring) {
    let inside = false;
    for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {
      const xi = ring[i][0], yi = ring[i][1];
      const xj = ring[j][0], yj = ring[j][1];
      const intersect = (yi > py) !== (yj > py) && px < ((xj - xi) * (py - yi)) / (yj - yi + 1e-30) + xi;
      if (intersect) inside = !inside;
    }
    return inside;
  }

  function pointInCountryPolys(lon, lat, polys) {
    for (let p = 0; p < polys.length; p++) {
      const rings = polys[p].rings;
      if (!pointInRing(lon, lat, rings[0])) continue;
      let inHole = false;
      for (let h = 1; h < rings.length; h++) {
        if (pointInRing(lon, lat, rings[h])) { inHole = true; break; }
      }
      if (!inHole) return true;
    }
    return false;
  }

  function nearestCityDistances(ptsLonLat, refLonLat) {
    const n = ptsLonLat.length;
    const m = refLonLat.length;
    const dists = new Float64Array(n);
    const idxs = new Int32Array(n);
    const deg2rad = Math.PI / 180;
    const refLonR = new Float64Array(m);
    const refLatR = new Float64Array(m);
    const refCos = new Float64Array(m);
    for (let j = 0; j < m; j++) {
      refLonR[j] = refLonLat[j][0] * deg2rad;
      refLatR[j] = refLonLat[j][1] * deg2rad;
      refCos[j] = Math.cos(refLatR[j]);
    }
    for (let i = 0; i < n; i++) {
      const lon1 = ptsLonLat[i][0] * deg2rad;
      const lat1 = ptsLonLat[i][1] * deg2rad;
      const cos1 = Math.cos(lat1);
      let bestH = Infinity, bestJ = 0;
      for (let j = 0; j < m; j++) {
        const sLat = Math.sin((refLatR[j] - lat1) * 0.5);
        const sLon = Math.sin((refLonR[j] - lon1) * 0.5);
        const h = sLat * sLat + cos1 * refCos[j] * sLon * sLon;
        if (h < bestH) { bestH = h; bestJ = j; }
      }
      dists[i] = 12742 * Math.asin(Math.sqrt(Math.min(1, Math.max(0, bestH))));
      idxs[i] = bestJ;
    }
    return { dists, idxs };
  }

  function percentile(arr, p) {
    const sorted = Array.from(arr).filter(Number.isFinite).sort((a, b) => a - b);
    if (!sorted.length) return null;
    const idx = (p / 100) * (sorted.length - 1);
    const lo = Math.floor(idx), hi = Math.ceil(idx);
    return sorted[lo] + (sorted[hi] - sorted[lo]) * (idx - lo);
  }

  function computeStraightness(frames, n, dim) {
    const F = frames.length;
    if (F < 2) return { median_length: 0, median_chord: 0, straightness: 1 };
    const lengths = new Float64Array(n);
    const chords = new Float64Array(n);
    const ratios = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      const off = i * dim;
      let len = 0;
      for (let f = 1; f < F; f++) {
        let d2 = 0;
        const prev = frames[f - 1], cur = frames[f];
        for (let k = 0; k < dim; k++) { const d = cur[off + k] - prev[off + k]; d2 += d * d; }
        len += Math.sqrt(d2);
      }
      let c2 = 0;
      const first = frames[0], last = frames[F - 1];
      for (let k = 0; k < dim; k++) { const d = last[off + k] - first[off + k]; c2 += d * d; }
      const chord = Math.sqrt(c2);
      lengths[i] = len;
      chords[i] = chord;
      ratios[i] = len / Math.max(chord, 1e-6);
    }
    return {
      median_length: Number(percentile(lengths, 50).toFixed(2)),
      median_chord: Number(percentile(chords, 50).toFixed(2)),
      straightness: Number(percentile(ratios, 50).toFixed(2)),
    };
  }

  /* -------------------- Engine Class -------------------- */
  class ClientEngine {
    constructor(assetBase = 'assets') {
      this.assetBase = assetBase.replace(/\/$/, '');
      this.meta = null;
      this.models = new Map();
      this.cityModelFlat = null;
      this.sphereFlat = null;
      this.sphereDeg = null;
    }

    async loadMetadata() {
      if (this.meta) return this.meta;
      const res = await fetch(`${this.assetBase}/metadata.json`);
      if (!res.ok) throw new Error('Could not load static metadata.json');
      const m = await res.json();
      this.meta = m;
      const [sx, sy] = m.prior_scale;
      this.cityModelFlat = new Float32Array(m.cities.length * 2);
      for (let i = 0; i < m.cities.length; i++) {
        this.cityModelFlat[i * 2] = m.cities[i][0] / sx;
        this.cityModelFlat[i * 2 + 1] = m.cities[i][1] / sy;
      }
      this.sphereFlat = new Float32Array(m.sphere.length * 3);
      this.sphereDeg = new Array(m.sphere.length);
      for (let i = 0; i < m.sphere.length; i++) {
        const [x, y, z] = m.sphere[i];
        this.sphereFlat[i * 3] = x;
        this.sphereFlat[i * 3 + 1] = y;
        this.sphereFlat[i * 3 + 2] = z;
        this.sphereDeg[i] = sphereToLonLat(x, y, z);
      }
      return m;
    }

    async loadModel(name) {
      if (this.models.has(name)) return this.models.get(name);
      const [manRes, binRes] = await Promise.all([
        fetch(`${this.assetBase}/${name}.json`),
        fetch(`${this.assetBase}/${name}.bin`),
      ]);
      if (!manRes.ok || !binRes.ok) throw new Error(`Could not load model ${name}`);
      const man = await manRes.json();
      const buf = await binRes.arrayBuffer();
      const u16 = new Uint16Array(buf);

      const layers = man.layers.map(L => ({
        w: decodeF16Slice(u16, L.w.offset, L.w.count),
        b: decodeF16Slice(u16, L.b.offset, L.b.count),
        outDim: L.w.shape[0],
        inDim: L.w.shape[1],
      }));
      const model = { ...man, layers };
      if (man.label_emb) model.labelEmb = decodeF16Slice(u16, man.label_emb.offset, man.label_emb.count);
      if (man.B) {
        model.nFreq = man.B[0].length;
        model.bSqSum = new Float32Array(model.nFreq);
        for (let j = 0; j < model.nFreq; j++) {
          let s = 0;
          for (let d = 0; d < man.B.length; d++) s += man.B[d][j] * man.B[d][j];
          model.bSqSum[j] = s;
        }
      }
      if (man.kind === 'score_2d') {
        const half = man.t_dim >> 1;
        model.scoreTimeFreqs = new Float32Array(half);
        for (let i = 0; i < half; i++) {
          model.scoreTimeFreqs[i] = Math.exp((Math.log(100.0) * i) / (half - 1));
        }
      }
      this.models.set(name, model);
      return model;
    }

    _cityModelForCountry(countryCode) {
      if (!countryCode) return { flat: this.cityModelFlat, count: this.meta.cities.length, deg: this.meta.cities };
      const cIdx = COUNTRY_CODES.indexOf(countryCode);
      const deg = [];
      const coords = [];
      for (let i = 0; i < this.meta.cities.length; i++) {
        if (this.meta.city_countries[i] === cIdx) {
          deg.push(this.meta.cities[i]);
          coords.push(this.cityModelFlat[i * 2], this.cityModelFlat[i * 2 + 1]);
        }
      }
      return { flat: new Float32Array(coords), count: deg.length, deg };
    }

    _framesToNested(frames, n, dim, scale) {
      return frames.map(f => {
        const pts = new Array(n);
        for (let i = 0; i < n; i++) {
          const o = i * dim;
          pts[i] = dim === 2
            ? [f[o] * scale[0], f[o + 1] * scale[1]]
            : [f[o], f[o + 1], f[o + 2]];
        }
        return pts;
      });
    }

    _summarize(lastFlat, n, dataset, country, fullFrames) {
      const dim = dataset === 'cities' ? 2 : 3;
      const straight = computeStraightness(fullFrames, n, dim);
      const [sx, sy] = this.meta.prior_scale;
      const degs = new Array(n);
      for (let i = 0; i < n; i++) {
        degs[i] = dataset === 'cities'
          ? [lastFlat[i * 2] * sx, lastFlat[i * 2 + 1] * sy]
          : sphereToLonLat(lastFlat[i * 3], lastFlat[i * 3 + 1], lastFlat[i * 3 + 2]);
      }
      const refDeg = dataset === 'cities'
        ? this._cityModelForCountry(country).deg
        : this.sphereDeg;
      const { dists, idxs } = nearestCityDistances(degs, refDeg);
      const stats = {
        median_km: percentile(dists, 50),
        p95_km: percentile(dists, 95),
        invalid: 0,
        ...straight,
      };
      let inside = null;
      const landings = [];
      if (dataset === 'cities') {
        const polys = this.meta.rings.filter(r => country ? r.code === country : r.home);
        inside = new Array(n);
        let inCount = 0;
        for (let i = 0; i < n; i++) {
          const ok = pointInCountryPolys(degs[i][0], degs[i][1], polys);
          inside[i] = ok;
          if (ok) inCount++;
        }
        stats.inside = inCount;
        stats.outside = n - inCount;
      } else {
        const radii = new Float64Array(n);
        const errs = new Float64Array(n);
        for (let i = 0; i < n; i++) {
          const r = Math.hypot(lastFlat[i * 3], lastFlat[i * 3 + 1], lastFlat[i * 3 + 2]);
          radii[i] = r;
          errs[i] = Math.abs(r - SPHERE_RADIUS);
        }
        stats.median_radius = percentile(radii, 50);
        stats.radius_error = percentile(errs, 50);
        for (let i = 0; i < Math.min(10, n); i++) {
          const [city, ctry] = this.meta.coastal_names[idxs[i]] || ['Unknown', ''];
          landings.push({ city, country: ctry, km: Number(dists[i].toFixed(1)), radius: Number(radii[i].toFixed(3)) });
        }
      }
      return { degs, stats, inside, landings };
    }

    async sample(options, onProgress) {
      await this.loadMetadata();
      const method = options.method || 'score';
      const dataset = options.dataset || 'cities';
      const action = options.action || 'generate';
      const mode = options.mode || 'field';
      const corruptMode = options.corrupt_mode || 'ode_reverse';
      const solver = options.solver || 'midpoint';
      const n = Math.min(250, Math.max(1, Number(options.n) || 64));
      const seed = Number(options.seed) >>> 0;
      const steps = Math.min(256, Math.max(4, Number(options.steps) || 128));
      const eta = method === 'ddpm' ? 1.0 : Number(options.eta ?? 0);
      const country = dataset === 'cities' ? (options.country || '') : '';
      const guidance = country ? Number(options.guidance ?? 1.0) : 1.0;
      const cIdx = country ? COUNTRY_CODES.indexOf(country) : null;
      const dim = dataset === 'cities' ? 2 : 3;
      const rng = makeRng(seed);
      const yieldTick = () => new Promise(r => setTimeout(r, 0));

      const source = new Float32Array(n * dim);
      for (let i = 0; i < source.length; i++) source[i] = rng.randn();

      const refObj = dataset === 'cities'
        ? this._cityModelForCountry(country)
        : { flat: this.sphereFlat, count: this.meta.sphere.length };

      let frames = [];
      let fullFramesForStats = null;
      let originFrames = null;
      let tweedieFrames = null;
      let levels = [];
      let diveOrigins = [];
      let description = '';

      if (method === 'flow' && (mode === 'bridges' || (action === 'corrupt' && corruptMode === 'bridges'))) {
        const dest = new Float32Array(n * dim);
        for (let i = 0; i < n; i++) {
          const idx = rng.randint(refObj.count);
          if (dataset === 'sphere' && action === 'corrupt' && i < 10) {
            const [city, ctry] = this.meta.coastal_names[idx];
            diveOrigins.push({ city, country: ctry });
          }
          for (let k = 0; k < dim; k++) dest[i * dim + k] = refObj.flat[idx * dim + k];
        }
        const M = 128;
        for (let s = 0; s <= M; s++) {
          const t = action === 'corrupt' ? 1 - s / M : s / M;
          const f = new Float32Array(n * dim);
          for (let j = 0; j < f.length; j++) f[j] = (1 - t) * source[j] + t * dest[j];
          frames.push(f);
          levels.push(t);
        }
        description = action === 'corrupt'
          ? 'Straight training bridges played in reverse (client-side).'
          : 'Independent straight training bridges: each source paired with a random training target (client-side).';
      } else if (method === 'flow' && action === 'corrupt') {
        const x = new Float32Array(n * dim);
        for (let i = 0; i < n; i++) {
          const idx = rng.randint(refObj.count);
          if (dataset === 'sphere' && i < 10) {
            const [city, ctry] = this.meta.coastal_names[idx];
            diveOrigins.push({ city, country: ctry });
          }
          for (let k = 0; k < dim; k++) x[i * dim + k] = refObj.flat[idx * dim + k];
        }
        const model = await this.loadModel(dataset === 'sphere' ? 'earth_flow' : (country ? 'cities_flow_cond' : 'cities_flow'));
        const vFn = (arr, t) => this._evalFlow(model, arr, n, t, dataset, cIdx, guidance);
        ({ frames, levels } = await this._integrateODE(vFn, x, steps, solver, 0.995, 0.0, onProgress));
        description = `Reverse ODE integration (${solver}, ${steps} steps, t: 0.995 → 0 · in-browser Float16).`;
      } else if (action === 'corrupt') {
        const x = new Float32Array(n * dim);
        for (let i = 0; i < n; i++) {
          const idx = rng.randint(refObj.count);
          if (dataset === 'sphere' && i < 10) {
            const [city, ctry] = this.meta.coastal_names[idx];
            diveOrigins.push({ city, country: ctry });
          }
          for (let k = 0; k < dim; k++) x[i * dim + k] = refObj.flat[idx * dim + k];
        }
        const betas = dataset === 'cities' ? COSINE_BETAS : EARTH_BETAS;
        const full = [new Float32Array(x)];
        for (let t = 0; t < T_STEPS; t++) {
          const sa = Math.sqrt(1 - betas[t]), sb = Math.sqrt(betas[t]);
          for (let j = 0; j < x.length; j++) x[j] = sa * x[j] + sb * rng.randn();
          full.push(new Float32Array(x));
        }
        const keep = this._keepIdx(full.length, 161);
        fullFramesForStats = full;
        frames = keep.map(i => full[i]);
        levels = keep;
        if (dataset === 'cities') {
          originFrames = keep.map(idx => {
            const sig = idx === 0 ? 1.0 : Math.sqrt(COSINE_ABAR[idx - 1]);
            const f = new Float32Array(full[idx].length);
            for (let j = 0; j < f.length; j++) f[j] = full[idx][j] * sig;
            return f;
          });
        }
        description = dataset === 'sphere'
          ? 'Forward 3D Markov dive: coastal cities contract into Earth’s unit-Gaussian core (in-browser).'
          : 'Forward VP Markov chain: fresh unit Gaussian noise at every step (in-browser).';
      } else if (method === 'flow') {
        let vFn;
        if (mode === 'exact_field') {
          vFn = (arr, t) => exactVelocityFlat(arr, n, dim, t, refObj.flat, refObj.count);
          ({ frames, levels } = await this._integrateODE(vFn, source, steps, solver, 0.0, 0.995, onProgress));
          description = `Exact empirical conditional-average flow field (${solver}, ${steps} steps · in-browser).`;
        } else {
          const model = await this.loadModel(dataset === 'sphere' ? 'earth_flow' : (country ? 'cities_flow_cond' : 'cities_flow'));
          vFn = (arr, t) => this._evalFlow(model, arr, n, t, dataset, cIdx, guidance);
          ({ frames, levels } = await this._integrateODE(vFn, source, steps, solver, 0.0, 1.0, onProgress));
          description = dataset === 'sphere'
            ? `Learned 3D SphereFlowNet (${solver}, ${steps} steps · in-browser Float16).`
            : `Learned city FlowNet (${solver}, ${steps} steps${country ? `, w=${guidance.toFixed(1)}` : ''} · in-browser Float16).`;
        }
      } else if (dataset === 'cities') {
        const model = await this.loadModel(country ? 'cities_score_cond' : 'cities_score');
        const nSteps = method === 'ddpm' ? 200 : 100;
        const schedule = this._stridedSchedule(nSteps);
        const x = new Float32Array(source);
        const lo = model.bounds[0], hi = model.bounds[1];
        frames = [new Float32Array(x)];
        originFrames = [new Float32Array(n * 2)]; // exact (0, 0) at abar_999 = 0
        tweedieFrames = [];
        levels = [T_STEPS];

        for (let s = 0; s < schedule.length; s++) {
          const t = schedule[s];
          const tPrev = s + 1 < schedule.length ? schedule[s + 1] : -1;
          const v = this._evalScoreV(model, x, n, t, cIdx, guidance);
          const a = COSINE_ABAR[t];
          const aPrev = tPrev >= 0 ? COSINE_ABAR[tPrev] : 1.0;
          const sa = Math.sqrt(a), s1a = Math.sqrt(1 - a);
          const sap = Math.sqrt(aPrev);
          const sig = tPrev >= 0 ? eta * Math.sqrt((1 - aPrev) / (1 - a)) * Math.sqrt(Math.max(0, 1 - a / aPrev)) : 0;
          const dirCoef = Math.sqrt(Math.max(0, 1 - aPrev - sig * sig));
          const guess = new Float32Array(n * 2);

          for (let i = 0; i < n; i++) {
            const o = i * 2;
            const x0_0 = Math.max(lo[0], Math.min(hi[0], sa * x[o] - s1a * v[o]));
            const x0_1 = Math.max(lo[1], Math.min(hi[1], sa * x[o + 1] - s1a * v[o + 1]));
            guess[o] = x0_0; guess[o + 1] = x0_1;
            const e0 = (x[o] - sa * x0_0) / s1a;
            const e1 = (x[o + 1] - sa * x0_1) / s1a;
            x[o] = sap * x0_0 + dirCoef * e0 + (sig > 0 ? sig * rng.randn() : 0);
            x[o + 1] = sap * x0_1 + dirCoef * e1 + (sig > 0 ? sig * rng.randn() : 0);
          }
          tweedieFrames.push(guess);
          frames.push(new Float32Array(x));
          const oz = new Float32Array(n * 2);
          for (let j = 0; j < oz.length; j++) oz[j] = x[j] * sap;
          originFrames.push(oz);
          levels.push(tPrev >= 0 ? tPrev : 0);
          if (s % 20 === 19) { if (onProgress) onProgress((s + 1) / schedule.length); await yieldTick(); }
        }
        tweedieFrames.push(new Float32Array(x));
        description = method === 'ddpm'
          ? `City DDPM stochastic chain (${nSteps} steps${country ? `, w=${guidance.toFixed(1)}` : ''} · in-browser Float16).`
          : `City DDIM (η=${eta.toFixed(2)}, ${nSteps} steps${country ? `, w=${guidance.toFixed(1)}` : ''} · in-browser Float16).`;
      } else {
        const model = await this.loadModel('earth_ddpm');
        const nSteps = method === 'ddpm' ? 200 : 100;
        const schedule = this._stridedSchedule(nSteps);
        const x = new Float32Array(source);
        frames = [new Float32Array(x)];
        tweedieFrames = [];
        levels = [T_STEPS];

        for (let s = 0; s < schedule.length; s++) {
          const t = schedule[s];
          const tPrev = s + 1 < schedule.length ? schedule[s + 1] : -1;
          const eps = earthDDPMForward(model, x, n, t);
          const a = EARTH_ABAR[t];
          const aPrev = tPrev >= 0 ? EARTH_ABAR[tPrev] : 1.0;
          const sa = Math.sqrt(a), s1a = Math.sqrt(1 - a);
          const sap = Math.sqrt(aPrev);
          const sig = tPrev >= 0 ? eta * Math.sqrt((1 - aPrev) / (1 - a)) * Math.sqrt(Math.max(0, 1 - a / aPrev)) : 0;
          const dirCoef = Math.sqrt(Math.max(0, 1 - aPrev - sig * sig));
          const guess = new Float32Array(n * 3);

          for (let i = 0; i < n; i++) {
            const o = i * 3;
            for (let k = 0; k < 3; k++) {
              const x0 = (x[o + k] - s1a * eps[o + k]) / sa;
              guess[o + k] = x0;
              x[o + k] = sap * x0 + dirCoef * eps[o + k] + (sig > 0 ? sig * rng.randn() : 0);
            }
          }
          tweedieFrames.push(guess);
          frames.push(new Float32Array(x));
          levels.push(tPrev >= 0 ? tPrev : 0);
          if (s % 25 === 24) { if (onProgress) onProgress((s + 1) / schedule.length); await yieldTick(); }
        }
        tweedieFrames.push(new Float32Array(x));
        description = method === 'ddpm'
          ? `Earth DDPM stochastic surfacing (${nSteps} steps · in-browser Float16).`
          : `Earth denoiser as score field, DDIM η=${eta.toFixed(2)} (${nSteps} steps · in-browser Float16).`;
      }

      const scale = dataset === 'cities' ? this.meta.prior_scale : [1, 1, 1];
      const keep = this._keepIdx(frames.length, 161);
      const subFrames = keep.map(i => frames[i]);
      const result = {
        method, dataset, action, mode, n, seed, dimensions: dim,
        path: this._framesToNested(subFrames, n, dim, scale),
        origin_path: originFrames ? this._framesToNested(keep.map(i => originFrames[i]), n, dim, scale) : null,
        tweedie_path: tweedieFrames ? this._framesToNested(keep.map(i => tweedieFrames[i]), Math.min(n, 48), dim, scale) : null,
        levels: keep.map(i => levels[i]),
        description,
        stats: null, inside: null, finals: null, landings: [], dive_origins: diveOrigins,
      };
      if (action === 'generate') {
        const { degs, stats, inside, landings } = this._summarize(frames[frames.length - 1], n, dataset, country, fullFramesForStats || frames);
        result.stats = stats; result.inside = inside; result.finals = degs; result.landings = landings;
      } else {
        result.stats = computeStraightness(fullFramesForStats || frames, n, dim);
      }
      return result;
    }

    async field(options) {
      await this.loadMetadata();
      const method = options.method || 'score';
      const dataset = options.dataset || 'cities';
      const fieldKind = options.field_kind || 'learned';
      const country = dataset === 'cities' ? (options.country || '') : '';
      const guidance = country ? Number(options.guidance ?? 1.0) : 1.0;
      const level = Number(options.level ?? 0.5);
      const cIdx = country ? COUNTRY_CODES.indexOf(country) : null;
      const [sx, sy] = this.meta.prior_scale;

      if (dataset === 'cities' && options.grid !== false) {
        const positions = [];
        const xFlatList = [];
        for (let iy = 0; iy < 11; iy++) {
          const lat = -52 + (120 * iy) / 10;
          for (let ix = 0; ix < 22; ix++) {
            const lon = -150 + (315 * ix) / 21;
            positions.push([lon, lat]);
            xFlatList.push(lon / sx, lat / sy);
          }
        }
        const n = positions.length;
        const xFlat = new Float32Array(xFlatList);
        let raw;
        if (method === 'score') {
          const model = await this.loadModel(country ? 'cities_score_cond' : 'cities_score');
          const lvl = Math.max(1, Math.min(T_STEPS - 1, Math.round(level)));
          if (fieldKind === 'classifier' && cIdx !== null) {
            const sCond = this._evalScoreGrad(model, xFlat, n, lvl, cIdx, 1.0);
            const sFree = this._evalScoreGrad(model, xFlat, n, lvl, null, 1.0);
            raw = new Float32Array(n * 2);
            for (let i = 0; i < raw.length; i++) raw[i] = sCond[i] - sFree[i];
          } else {
            raw = this._evalScoreGrad(model, xFlat, n, lvl, cIdx, guidance);
          }
          const vectors = new Array(n);
          for (let i = 0; i < n; i++) vectors[i] = [raw[i * 2] / sx, raw[i * 2 + 1] / sy];
          return { positions, vectors, level, method, field_kind: fieldKind };
        } else {
          const tVal = Math.min(0.99, Math.max(0, level));
          if (fieldKind === 'exact') {
            const refObj = this._cityModelForCountry(country);
            raw = exactVelocityFlat(xFlat, n, 2, tVal, refObj.flat, refObj.count);
          } else {
            const model = await this.loadModel(country ? 'cities_flow_cond' : 'cities_flow');
            raw = this._evalFlow(model, xFlat, n, tVal, 'cities', cIdx, guidance);
          }
          const vectors = new Array(n);
          for (let i = 0; i < n; i++) vectors[i] = [raw[i * 2] * sx, raw[i * 2 + 1] * sy];
          return { positions, vectors, level, method, field_kind: fieldKind };
        }
      }

      // 3D sphere particle-local vectors
      const pts = options.positions || [];
      const n = pts.length;
      const xFlat = new Float32Array(n * 3);
      for (let i = 0; i < n; i++) { xFlat[i * 3] = pts[i][0]; xFlat[i * 3 + 1] = pts[i][1]; xFlat[i * 3 + 2] = pts[i][2]; }
      let raw;
      if (method === 'score') {
        const model = await this.loadModel('earth_ddpm');
        const lvl = Math.max(1, Math.min(999, Math.round(level)));
        const eps = earthDDPMForward(model, xFlat, n, lvl);
        const s1a = Math.max(1e-4, Math.sqrt(1 - EARTH_ABAR[lvl]));
        raw = new Float32Array(n * 3);
        for (let i = 0; i < raw.length; i++) raw[i] = -eps[i] / s1a;
      } else {
        const tVal = Math.min(0.99, Math.max(0, level));
        if (fieldKind === 'exact') raw = exactVelocityFlat(xFlat, n, 3, tVal, this.sphereFlat, this.meta.sphere.length);
        else {
          const model = await this.loadModel('earth_flow');
          raw = flow3DForward(model, xFlat, n, tVal);
        }
      }
      const vectors = new Array(n);
      for (let i = 0; i < n; i++) vectors[i] = [raw[i * 3], raw[i * 3 + 1], raw[i * 3 + 2]];
      return { positions: pts, vectors, level, method, field_kind: fieldKind };
    }

    _evalScoreV(model, xFlat, n, t, cIdx, guidance) {
      if (cIdx === null) return scoreNetForward(model, xFlat, n, t, null);
      const vCond = scoreNetForward(model, xFlat, n, t, cIdx);
      if (guidance === 1.0) return vCond;
      const vFree = scoreNetForward(model, xFlat, n, t, null);
      const out = new Float32Array(n * 2);
      for (let i = 0; i < out.length; i++) out[i] = vFree[i] + guidance * (vCond[i] - vFree[i]);
      return out;
    }

    _evalScoreGrad(model, xFlat, n, t, cIdx, guidance) {
      const v = this._evalScoreV(model, xFlat, n, t, cIdx, guidance);
      const a = COSINE_ABAR[t], sa = Math.sqrt(a), s1a = Math.max(1e-4, Math.sqrt(1 - a));
      const out = new Float32Array(n * 2);
      for (let i = 0; i < out.length; i++) {
        const eps = s1a * xFlat[i] + sa * v[i];
        out[i] = -eps / s1a;
      }
      return out;
    }

    _evalFlow(model, xFlat, n, tVal, dataset, cIdx, guidance) {
      if (dataset === 'sphere') return flow3DForward(model, xFlat, n, tVal);
      if (cIdx === null) return flow2DForward(model, xFlat, n, tVal, null);
      if (guidance === 1.0) return flow2DForward(model, xFlat, n, tVal, cIdx);
      const free = flow2DForward(model, xFlat, n, tVal, null);
      if (guidance === 0.0) return free;
      const cond = flow2DForward(model, xFlat, n, tVal, cIdx);
      const out = new Float32Array(n * 2);
      for (let i = 0; i < out.length; i++) out[i] = free[i] + guidance * (cond[i] - free[i]);
      return out;
    }

    async _integrateODE(vFn, init, steps, solver, tStart, tEnd, onProgress) {
      const x = new Float32Array(init);
      const frames = [new Float32Array(x)];
      const levels = [tStart];
      const dt = (tEnd - tStart) / steps;
      for (let i = 0; i < steps; i++) {
        const t = tStart + i * dt;
        let u = vFn(x, t);
        if (solver === 'midpoint') {
          const mid = new Float32Array(x.length);
          for (let j = 0; j < x.length; j++) mid[j] = x[j] + 0.5 * dt * u[j];
          u = vFn(mid, t + 0.5 * dt);
        }
        for (let j = 0; j < x.length; j++) x[j] += dt * u[j];
        frames.push(new Float32Array(x));
        levels.push(tStart + (i + 1) * dt);
        if (i % 16 === 15) { if (onProgress) onProgress((i + 1) / steps); await new Promise(r => setTimeout(r, 0)); }
      }
      return { frames, levels };
    }

    _stridedSchedule(nSteps) {
      const out = [];
      for (let i = 0; i < nSteps; i++) {
        const t = Math.round(((T_STEPS - 1) * (nSteps - 1 - i)) / (nSteps - 1));
        if (!out.length || out[out.length - 1] !== t) out.push(t);
      }
      return out;
    }

    _keepIdx(len, maxF) {
      if (len <= maxF) return Array.from({ length: len }, (_, i) => i);
      const set = new Set();
      for (let i = 0; i < maxF; i++) set.add(Math.round((i * (len - 1)) / (maxF - 1)));
      set.add(len - 1);
      return Array.from(set).sort((a, b) => a - b);
    }
  }

  // Export for both browser window and Node.js testing!
  if (typeof module !== 'undefined' && module.exports) {
    module.exports = { ClientEngine, scoreNetForward, flow2DForward, flow3DForward, earthDDPMForward, decodeF16Slice };
  } else {
    root.T2PClientEngine = ClientEngine;
  }
})(typeof globalThis !== 'undefined' ? globalThis : window);
