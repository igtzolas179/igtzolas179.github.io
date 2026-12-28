/* Interactive Labs & Paged Router for Building Teams of Superheroes (Self-Attention) */
(() => {
  'use strict';

  /* ==================== 1. PAGED ROUTER & THEME SYNC ==================== */
  const tocLinks = Array.from(document.querySelectorAll('.toc a[href^="#"]'));
  const sections = tocLinks.map(a => document.querySelector(a.getAttribute('href'))).filter(Boolean);
  const headerEl = document.querySelector('main > header');
  const crumbEl = document.getElementById('crumb');
  const pagerEl = document.getElementById('pager');
  const pageIds = sections.map(s => s.id);
  let currentIdx = 0;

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
    if (crumbEl) crumbEl.innerHTML = `<span>Page <b>${idx + 1}</b> of ${pageIds.length}</span><span>${label}</span>`;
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
  }

  function handleRoute() {
    const hash = location.hash.replace(/^#/, '');
    showPage(hash && pageIds.includes(hash) ? hash : pageIds[0], false);
  }
  window.addEventListener('hashchange', handleRoute);
  document.addEventListener('keydown', (e) => {
    if (e.target && /^(INPUT|TEXTAREA|SELECT|BUTTON)$/.test(e.target.tagName)) return;
    if (e.metaKey || e.ctrlKey || e.altKey) return;
    if (e.key === 'ArrowRight' && currentIdx < pageIds.length - 1) showPage(pageIds[currentIdx + 1]);
    if (e.key === 'ArrowLeft' && currentIdx > 0) showPage(pageIds[currentIdx - 1]);
  });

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

  /* ==================== SHARED DATA & MATH HELPERS ==================== */
  const TRAITS = ['Flexibility', 'Flying', 'Strong Foot', 'Show-off', 'Caring'];
  const HEROES = [
    { name: 'Spider-Man', short: 'Spider', v: [0.9, 0.3, 0.7, 0.1, 0.9] },
    { name: 'Superman',   short: 'Super',  v: [0.6, 1.0, 0.5, 0.2, 0.8] },
    { name: 'Ronaldo',    short: 'Ron',    v: [0.8, 0.1, 0.9, 0.7, 0.4] },
    { name: 'Batman',     short: 'Bat',    v: [0.7, 0.2, 0.6, 0.3, 0.6] }
  ];

  function dot(a, b) {
    let s = 0;
    for (let i = 0; i < a.length; i++) s += a[i] * b[i];
    return s;
  }

  function softmaxRow(arr) {
    const finite = arr.filter(x => Number.isFinite(x));
    const mx = finite.length ? Math.max(...finite) : 0;
    const exps = arr.map(x => (Number.isFinite(x) ? Math.exp(x - mx) : 0));
    const sum = exps.reduce((a, b) => a + b, 0) || 1;
    return exps.map(e => e / sum);
  }

  function heatColor(p, hue = 'teal') {
    const clamped = Math.max(0, Math.min(1, p));
    if (hue === 'blue') return `rgba(96, 165, 250, ${(0.08 + clamped * 0.78).toFixed(2)})`;
    if (hue === 'purple') return `rgba(192, 132, 252, ${(0.08 + clamped * 0.78).toFixed(2)})`;
    if (hue === 'amber') return `rgba(245, 158, 11, ${(0.08 + clamped * 0.78).toFixed(2)})`;
    return `rgba(45, 212, 191, ${(0.08 + clamped * 0.78).toFixed(2)})`;
  }

  function cellTextColor(p) {
    return p > 0.48 ? '#0b1019' : '#e2e8f0';
  }

  /* ==================== LAB 1: ISOLATED -> CONTEXTUAL BLENDING ==================== */
  let blendW = [0.5, 0.3, 0.2];

  function renderLab1() {
    const barsEl = document.getElementById('blend-bars');
    if (!barsEl) return;
    const sum = blendW[0] + blendW[1] + blendW[2] || 1;
    const norm = blendW.map(w => w / sum);

    for (let i = 0; i < 3; i++) {
      const sl = document.getElementById(`bw-${i}`);
      if (sl) sl.value = blendW[i].toFixed(2);
      document.getElementById(`bw-val-${i}`).textContent = `${(norm[i] * 100).toFixed(0)}%`;
    }

    const blended = TRAITS.map((_, t) =>
      norm[0] * HEROES[0].v[t] + norm[1] * HEROES[1].v[t] + norm[2] * HEROES[2].v[t]
    );

    barsEl.innerHTML = TRAITS.map((trait, t) => {
      const iso = HEROES[0].v[t];
      const ctx = blended[t];
      const delta = ctx - iso;
      return `<div style="display:grid;grid-template-columns:108px 1fr 1fr 64px;gap:10px;align-items:center;font-family:var(--font-mono);font-size:12px;">
        <span>${trait}</span>
        <div>
          <div style="font-size:10px;color:var(--muted);margin-bottom:2px;">Isolated: ${iso.toFixed(2)}</div>
          <div class="bar-meter"><div class="bar-fill" style="width:${(iso * 100).toFixed(0)}%"></div></div>
        </div>
        <div>
          <div style="font-size:10px;color:var(--teal);margin-bottom:2px;">Contextual: <b>${ctx.toFixed(2)}</b></div>
          <div class="bar-meter"><div class="bar-fill teal" style="width:${(ctx * 100).toFixed(0)}%"></div></div>
        </div>
        <span style="text-align:right;color:${delta > 0.02 ? 'var(--teal)' : delta < -0.02 ? 'var(--warn)' : 'var(--muted)'};font-weight:600;">${delta >= 0 ? '+' : ''}${delta.toFixed(2)}</span>
      </div>`;
    }).join('');

    document.getElementById('blend-eq').innerHTML =
      `Spider-Man<sub>ctx</sub> = <b>${norm[0].toFixed(2)}</b>·Spider-Man + <b>${norm[1].toFixed(2)}</b>·Superman + <b>${norm[2].toFixed(2)}</b>·Ronaldo = [ ${blended.map(v => v.toFixed(2)).join(', ')} ]`;
  }

  function initLab1() {
    for (let i = 0; i < 3; i++) {
      const sl = document.getElementById(`bw-${i}`);
      if (sl) sl.addEventListener('input', () => { blendW[i] = parseFloat(sl.value); renderLab1(); });
    }
    const presets = {
      isolated: [1.0, 0.0, 0.0],
      notebook: [0.5, 0.3, 0.2],
      equal: [0.33, 0.33, 0.34],
      superman: [0.1, 0.8, 0.1]
    };
    document.querySelectorAll('[data-bpreset]').forEach(btn => {
      btn.addEventListener('click', () => {
        document.querySelectorAll('[data-bpreset]').forEach(b => b.classList.remove('on'));
        btn.classList.add('on');
        blendW = [...presets[btn.dataset.bpreset]];
        renderLab1();
      });
    });
    renderLab1();
  }

  /* ==================== LAB 2: 3 COMMITTEES (Q, K, V) & ATTENTION HEATMAP ==================== */
  // 3 interpretable committee dimensions: [Flight/Power, Strike/Footwork, Tactics/Teamwork]
  const KEYS_FIXED = [
    [0.3, 0.7, 0.9], // Spider-Man offers: agile & caring
    [1.0, 0.4, 0.8], // Superman offers: flight & power
    [0.1, 1.0, 0.3], // Ronaldo offers: pure strike/footwork
    [0.3, 0.6, 1.0]  // Batman offers: tactics & planning
  ];
  const QUERIES_BASE = [
    [0.9, 0.3, 0.4], // Spider-Man (editable via sliders!)
    [0.2, 0.5, 0.9], // Superman wants tactics
    [0.8, 0.2, 0.7], // Ronaldo wants aerial support & tactics
    [0.9, 0.8, 0.2]  // Batman wants flight & strike power
  ];
  let spQuery = [...QUERIES_BASE[0]];

  function renderLab2() {
    const scoreWrap = document.getElementById('qkv-scores');
    const attnWrap = document.getElementById('qkv-weights');
    if (!scoreWrap || !attnWrap) return;

    for (let i = 0; i < 3; i++) {
      document.getElementById(`spq-val-${i}`).textContent = spQuery[i].toFixed(2);
    }

    const Q = [spQuery, QUERIES_BASE[1], QUERIES_BASE[2], QUERIES_BASE[3]];
    const K = KEYS_FIXED;
    const invSqrt = 1 / Math.sqrt(3);

    const scores = Q.map(q => K.map(k => dot(q, k) * invSqrt));
    const weights = scores.map(row => softmaxRow(row));

    // Render Raw Scaled Scores (Q K^T / sqrt(3))
    const cols = '68px repeat(4, 1fr)';
    let sHTML = `<div class="hm-grid" style="grid-template-columns:${cols};"><span></span>`;
    HEROES.forEach(h => { sHTML += `<div class="hm-hdr">${h.short}</div>`; });
    scores.forEach((row, r) => {
      sHTML += `<div class="hm-row-lbl${r === 0 ? ' sel' : ''}">${HEROES[r].short}</div>`;
      row.forEach(val => {
        const norm = Math.max(0, Math.min(1, val / 1.4));
        sHTML += `<div class="hm-cell${r === 0 ? ' row-hi' : ''}" style="background:${heatColor(norm, 'blue')};color:${cellTextColor(norm)};">${val.toFixed(2)}</div>`;
      });
    });
    sHTML += '</div>';
    scoreWrap.innerHTML = sHTML;

    // Render Softmax Blending Matrix
    let wHTML = `<div class="hm-grid" style="grid-template-columns:${cols};"><span></span>`;
    HEROES.forEach(h => { wHTML += `<div class="hm-hdr">${h.short}</div>`; });
    weights.forEach((row, r) => {
      wHTML += `<div class="hm-row-lbl${r === 0 ? ' sel' : ''}">${HEROES[r].short}</div>`;
      row.forEach(p => {
        wHTML += `<div class="hm-cell${r === 0 ? ' row-hi' : ''}" style="background:${heatColor(p, 'teal')};color:${cellTextColor(p)};">${(p * 100).toFixed(0)}%</div>`;
      });
    });
    wHTML += '</div>';
    attnWrap.innerHTML = wHTML;

    // Show Spider-Man's top match + updated blend
    const spW = weights[0];
    let bestIdx = 0;
    for (let i = 1; i < 4; i++) if (spW[i] > spW[bestIdx]) bestIdx = i;
    document.getElementById('qkv-readout').innerHTML =
      `Spider-Man's dynamic blend = ` +
      HEROES.map((h, i) => `<b>${(spW[i] * 100).toFixed(0)}%</b> ${h.name}`).join(' + ') +
      `<br>Top match right now: <span style="color:var(--teal)"><b>${HEROES[bestIdx].name}</b></span> (best match between what Spider-Man wants to <i>get</i> and what ${HEROES[bestIdx].name} wants to <i>give</i>).`;
  }

  function initLab2() {
    for (let i = 0; i < 3; i++) {
      const sl = document.getElementById(`spq-${i}`);
      if (sl) sl.addEventListener('input', () => { spQuery[i] = parseFloat(sl.value); renderLab2(); });
    }
    const presets = {
      flight: [1.0, 0.0, 0.1],
      footwork: [0.0, 1.0, 0.0],
      tactics: [0.1, 0.1, 1.0],
      balanced: [0.5, 0.5, 0.5]
    };
    document.querySelectorAll('[data-qkvpreset]').forEach(btn => {
      btn.addEventListener('click', () => {
        document.querySelectorAll('[data-qkvpreset]').forEach(b => b.classList.remove('on'));
        btn.classList.add('on');
        spQuery = [...presets[btn.dataset.qkvpreset]];
        for (let i = 0; i < 3; i++) document.getElementById(`spq-${i}`).value = spQuery[i].toFixed(2);
        renderLab2();
      });
    });
    renderLab2();
  }

  /* ==================== LAB 3: WHY SCALE BY 1 / SQRT(d_k)? ==================== */
  let scaleOn = true;
  let dkVal = 64;

  function renderLab3() {
    const barsEl = document.getElementById('scale-bars');
    if (!barsEl) return;
    document.getElementById('dk-val').textContent = String(dkVal);

    // Deterministic unit-variance base dot products scaled as sqrt(d_k) to reflect real Var(q·k) = d_k
    const baseZ = [0.65, 1.35, -0.35, 0.20];
    const rawDots = baseZ.map(z => z * Math.sqrt(dkVal));
    const logits = scaleOn ? rawDots.map(v => v / Math.sqrt(dkVal)) : rawDots;
    const probs = softmaxRow(logits);
    const maxP = Math.max(...probs);
    const entropy = -probs.reduce((s, p) => s + (p > 1e-12 ? p * Math.log2(p) : 0), 0);

    document.getElementById('scale-maxp').textContent = `${(maxP * 100).toFixed(1)}%`;
    document.getElementById('scale-ent').textContent = `${entropy.toFixed(2)} bits`;
    document.getElementById('scale-state').textContent =
      maxP > 0.96 ? 'Saturated (tiny grads!)' : 'Healthy & smooth';
    document.getElementById('scale-state').style.color = maxP > 0.96 ? 'var(--rose)' : 'var(--teal)';

    barsEl.innerHTML = HEROES.map((h, i) => `
      <div style="display:flex;flex-direction:column;gap:4px;">
        <div style="display:flex;justify-content:space-between;font-family:var(--font-mono);font-size:12px;">
          <span>${h.name}</span>
          <span>score ${logits[i] >= 0 ? '+' : ''}${logits[i].toFixed(2)} → <b>${(probs[i] * 100).toFixed(1)}%</b></span>
        </div>
        <div class="bar-meter"><div class="bar-fill ${maxP > 0.96 && probs[i] === maxP ? 'rose' : 'teal'}" style="width:${(probs[i] * 100).toFixed(1)}%"></div></div>
      </div>
    `).join('');
  }

  function initLab3() {
    const sl = document.getElementById('dk-slider');
    if (sl) sl.addEventListener('input', () => { dkVal = parseInt(sl.value, 10); renderLab3(); });
    document.querySelectorAll('[data-scalemode]').forEach(btn => {
      btn.addEventListener('click', () => {
        document.querySelectorAll('[data-scalemode]').forEach(b => b.classList.remove('on'));
        btn.classList.add('on');
        scaleOn = btn.dataset.scalemode === 'scaled';
        renderLab3();
      });
    });
    renderLab3();
  }

  /* ==================== LAB 4: CAUSAL MASKING (tril + -inf) ==================== */
  let causalMode = 'causal'; // 'causal' | 'bidi' | 'bug_after'
  let causalRow = 2; // Ronaldo (index 2: sees Spider-Man, Superman, Ronaldo; cannot see Batman!)

  const CAUSAL_RAW = [
    [0.9, 1.4, 0.7, 1.1],
    [0.8, 1.1, 0.5, 1.3],
    [1.1, 1.5, 0.9, 1.4],
    [1.0, 1.6, 1.2, 0.8]
  ];

  function renderLab4() {
    const wrap = document.getElementById('causal-matrix');
    if (!wrap) return;

    const weights = CAUSAL_RAW.map((row, r) => {
      if (causalMode === 'bidi') return softmaxRow(row);
      if (causalMode === 'causal') {
        const masked = row.map((v, c) => (c <= r ? v : -Infinity));
        return softmaxRow(masked);
      }
      // Bug: zeroing AFTER softmax!
      const sm = softmaxRow(row);
      return sm.map((v, c) => (c <= r ? v : 0));
    });

    const cols = '74px repeat(4, 1fr) 54px';
    let html = `<div class="hm-grid" style="grid-template-columns:${cols};"><span></span>`;
    HEROES.forEach((h, i) => { html += `<div class="hm-hdr">${i + 1}. ${h.short}</div>`; });
    html += '<div class="hm-hdr">Row Σ</div>';

    weights.forEach((row, r) => {
      const rSum = row.reduce((a, b) => a + b, 0);
      html += `<div class="hm-row-lbl${r === causalRow ? ' sel' : ''}" data-crow="${r}">${r + 1}. ${HEROES[r].short}</div>`;
      row.forEach((p, c) => {
        const blocked = causalMode !== 'bidi' && c > r;
        if (blocked) {
          html += `<div class="hm-cell masked${r === causalRow ? ' row-hi' : ''}">${causalMode === 'causal' ? '-∞ → 0%' : 'zeroed'}</div>`;
        } else {
          html += `<div class="hm-cell${r === causalRow ? ' row-hi' : ''}" style="background:${heatColor(p, 'teal')};color:${cellTextColor(p)};">${(p * 100).toFixed(0)}%</div>`;
        }
      });
      const badSum = Math.abs(rSum - 1.0) > 0.02;
      html += `<div class="hm-sum${badSum ? ' bad' : ''}">${rSum.toFixed(2)}</div>`;
    });
    html += '</div>';
    wrap.innerHTML = html;

    wrap.querySelectorAll('[data-crow]').forEach(el => {
      el.addEventListener('click', () => {
        causalRow = parseInt(el.dataset.crow, 10);
        renderLab4();
      });
    });

    const hero = HEROES[causalRow].name;
    const visible = HEROES.slice(0, causalMode === 'bidi' ? 4 : causalRow + 1).map(h => h.name);
    const hidden = causalMode === 'bidi' ? [] : HEROES.slice(causalRow + 1).map(h => h.name);
    const rSum = weights[causalRow].reduce((a, b) => a + b, 0);

    document.getElementById('causal-readout').innerHTML =
      `<b>Step ${causalRow + 1} · ${hero}</b> can attend to: <span style="color:var(--teal)">${visible.join(', ')}</span>` +
      (hidden.length ? ` · Blocked future teammates: <span style="color:var(--rose)">${hidden.join(', ')}</span>` : ' · Sees the full team (bidirectional)') +
      (causalMode === 'bug_after'
        ? `<br><span style="color:var(--rose)"><b>Bug spotted!</b> Zeroing AFTER softmax breaks probability sums (Row Σ = ${rSum.toFixed(2)} ≠ 1.00). Always fill upper triangle with <code>-inf</code> BEFORE softmax!</span>`
        : `<br>Row sum = <b>${rSum.toFixed(2)}</b> (valid probability distribution).`);
  }

  function initLab4() {
    document.querySelectorAll('[data-cmode]').forEach(btn => {
      btn.addEventListener('click', () => {
        document.querySelectorAll('[data-cmode]').forEach(b => b.classList.remove('on'));
        btn.classList.add('on');
        causalMode = btn.dataset.cmode;
        renderLab4();
      });
    });
    renderLab4();
  }

  /* ==================== LAB 5: MULTI-HEAD COMMITTEES (HEROES <-> SENTENCE) ==================== */
  let mhaDomain = 'heroes'; // 'heroes' | 'tokens'
  const MHA_LABELS = {
    heroes: ['Spider', 'Super', 'Ron', 'Bat'],
    tokens: ['"The"', '"hero"', '"saved"', '"Gotham"']
  };
  const MHA_HEADS = [
    {
      title: 'Head 1 · Aerial & Power',
      tokenTitle: 'Head 1 · Subject → Verb',
      hue: 'blue',
      scores: [[1.0,0,0,0],[0.3,1.8,0,0],[0.4,1.9,0.5,0],[0.3,2.0,0.4,0.4]]
    },
    {
      title: 'Head 2 · Footwork & Speed',
      tokenTitle: 'Head 2 · Adjacent Context',
      hue: 'teal',
      scores: [[1.0,0,0,0],[1.6,0.4,0,0],[0.5,0.4,1.9,0],[0.4,0.3,1.8,0.6]]
    },
    {
      title: 'Head 3 · Tactics & Chemistry',
      tokenTitle: 'Head 3 · Long-Range Link',
      hue: 'purple',
      scores: [[1.0,0,0,0],[1.4,0.8,0,0],[1.5,0.6,0.7,0],[1.6,0.5,0.4,1.4]]
    }
  ];

  function renderLab5() {
    const gridEl = document.getElementById('mha-heads-grid');
    if (!gridEl) return;
    const labels = MHA_LABELS[mhaDomain];

    gridEl.innerHTML = MHA_HEADS.map(head => {
      const weights = head.scores.map((row, r) => softmaxRow(row.map((v, c) => (c <= r ? v : -Infinity))));
      let h = `<div class="heatmap-wrap">
        <div class="heatmap-title"><span>${mhaDomain === 'heroes' ? head.title : head.tokenTitle}</span></div>
        <div class="hm-grid" style="grid-template-columns:52px repeat(4, 1fr);"><span></span>`;
      labels.forEach(l => { h += `<div class="hm-hdr">${l}</div>`; });
      weights.forEach((row, r) => {
        h += `<div class="hm-row-lbl">${labels[r]}</div>`;
        row.forEach((p, c) => {
          if (c > r) {
            h += `<div class="hm-cell masked" style="padding:6px 2px;font-size:10px;">—</div>`;
          } else {
            h += `<div class="hm-cell" style="padding:6px 2px;font-size:10.5px;background:${heatColor(p, head.hue)};color:${cellTextColor(p)};">${(p * 100).toFixed(0)}%</div>`;
          }
        });
      });
      h += '</div></div>';
      return h;
    }).join('');

    document.getElementById('mha-readout').innerHTML = mhaDomain === 'heroes'
      ? `Look at row 4 (<b>Batman</b>): Head 1 pulls <b>Superman</b> (flight/power), Head 2 pulls <b>Ronaldo</b> (speed/strike), and Head 3 pulls <b>Spider-Man + self</b> (tactics &amp; teamwork). Concatenating all 3 heads and multiplying by <code>W_O</code> gives Batman every perspective at once!`
      : `<b>Exact same math on a sentence!</b> Every <i>team</i> is a <i>sentence</i> and every <i>superhero</i> is a <i>token</i>. On token <code>"Gotham"</code>, different heads simultaneously track syntax, adjacent words, and long-range subject links.`;
  }

  function initLab5() {
    document.querySelectorAll('[data-mhadom]').forEach(btn => {
      btn.addEventListener('click', () => {
        document.querySelectorAll('[data-mhadom]').forEach(b => b.classList.remove('on'));
        btn.classList.add('on');
        mhaDomain = btn.dataset.mhadom;
        renderLab5();
      });
    });
    renderLab5();
  }

  /* ==================== 6-BAND CODE HOVER LINKING ==================== */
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
  initCodeBands();
  handleRoute();
})();
