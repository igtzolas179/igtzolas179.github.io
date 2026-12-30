/**
 * Interactive labs for Mixed-Horizon Branching GRPO (MH-GRPO):
 *   Lab 1: Trap-state Anchor-Fork & GRPO Advantage Simulator (4 arms × 2 reward modes)
 *   Lab 2: Verified 300-Game Benchmark & Compute Frontier Explorer (all 16 JSON checkpoints)
 *   Lab 3: Turn-by-turn Unseen Secret 3516 Emergent Sacrifice Replay
 */
(function () {
  'use strict';

  /* ==================== LAB 1: ANCHOR-FORK ADVANTAGE SIMULATOR ==================== */
  const TRAP_BRANCHES = {
    game_only: {
      single: [
        { h: 1, t: 1, label: 'Branch 1 (h=1)', move: '1235 → GGG_ (greedy green-farm)', r: 1.05 },
        { h: 1, t: 1, label: 'Branch 2 (h=1)', move: '1235 → GGG_ (greedy green-farm)', r: 1.05 },
        { h: 1, t: 1, label: 'Branch 3 (h=1)', move: '5612 → 0G, 1Y (sacrifice penalized!)', r: 0.40 },
        { h: 1, t: 1, label: 'Branch 4 (h=1)', move: '1235 → GGG_ (greedy green-farm)', r: 1.05 },
      ],
      random: [
        { h: 1, t: 1, label: 'Branch 1 (H=1)', move: '1235 → GGG_ (greedy step)', r: 1.05 },
        { h: 1, t: 1, label: 'Branch 2 (H=1)', move: '1235 → GGG_ (same move)', r: 1.05 },
        { h: 1, t: 1, label: 'Branch 3 (H=1)', move: '1235 → GGG_ (same move)', r: 1.05 },
        { h: 1, t: 1, label: 'Branch 4 (H=1)', move: '1235 → GGG_ (zero variance → SKIP)', r: 1.05 },
      ],
      fixed: [
        { h: 4, t: 4, label: 'Branch 1 (h=4)', move: '1235 → 1231 → 1232 → 1233 (slow grind)', r: 1.05 },
        { h: 4, t: 2, label: 'Branch 2 (h=4→2)', move: '5612 (sacrifice) → 1236 WIN! (early stop)', r: 3.40 },
        { h: 4, t: 4, label: 'Branch 3 (h=4)', move: '5612 → 5566 → 4411 → 1231 (wanders)', r: 0.56 },
        { h: 4, t: 3, label: 'Branch 4 (h=4→3)', move: '1231 → 1235 → 1236 WIN!', r: 3.12 },
      ],
      mixed: [
        { h: 1, t: 1, label: 'Branch 1 (h=1)', move: '1235 → GGG_ (greedy baseline)', r: 1.05 },
        { h: 2, t: 2, label: 'Branch 2 (h=2)', move: '5612 (sacrifice) → 1236 WIN!', r: 3.40 },
        { h: 3, t: 3, label: 'Branch 3 (h=3)', move: '5612 → 4455 → 1231 (wanders, no win)', r: 0.58 },
        { h: 4, t: 3, label: 'Branch 4 (h=4→3)', move: '1231 → 1235 → 1236 WIN!', r: 3.12 },
      ],
    },
    info: {
      single: [
        { h: 1, t: 1, label: 'Branch 1 (h=1)', move: '1235 → GGG_ (0.72 bits)', r: 0.39 },
        { h: 1, t: 1, label: 'Branch 2 (h=1)', move: '5612 → oracle rewards 1.92 bits immediately!', r: 1.31 },
        { h: 1, t: 1, label: 'Branch 3 (h=1)', move: '1231 → GGG_ (0.72 bits)', r: 0.39 },
        { h: 1, t: 1, label: 'Branch 4 (h=1)', move: '1235 → GGG_ (0.72 bits)', r: 0.39 },
      ],
      random: [
        { h: 4, t: 4, label: 'Branch 1 (H=4)', move: 'Alternates H=1 and H=4 across steps → tug-of-war', r: 0.55 },
        { h: 4, t: 2, label: 'Branch 2 (H=4→2)', move: '5612 → 1236 WIN!', r: 2.73 },
        { h: 4, t: 4, label: 'Branch 3 (H=4)', move: 'Over-explores bits without closing', r: 0.48 },
        { h: 4, t: 4, label: 'Branch 4 (H=4)', move: 'Repeats late → KL spike (1.86)', r: 0.12 },
      ],
      fixed: [
        { h: 4, t: 4, label: 'Branch 1 (h=4)', move: '1235 → 1231 → 1232 → 1233', r: 0.52 },
        { h: 4, t: 2, label: 'Branch 2 (h=4→2)', move: '5612 → 1236 WIN!', r: 2.73 },
        { h: 4, t: 4, label: 'Branch 3 (h=4)', move: 'High-entropy wandering (no win)', r: 0.44 },
        { h: 4, t: 3, label: 'Branch 4 (h=4→3)', move: '1231 → 1235 → 1236 WIN!', r: 2.38 },
      ],
      mixed: [
        { h: 1, t: 1, label: 'Branch 1 (h=1)', move: '5612 → 1.92 bits immediately', r: 1.31 },
        { h: 2, t: 2, label: 'Branch 2 (h=2)', move: '5612 → 1236 WIN!', r: 2.73 },
        { h: 3, t: 3, label: 'Branch 3 (h=3)', move: 'Wanders without closing (loses to h=1!)', r: 0.46 },
        { h: 4, t: 3, label: 'Branch 4 (h=4→3)', move: '1231 → 1235 → 1236 WIN!', r: 2.38 },
      ],
    },
  };

  const ARM_NOTES = {
    game_only: {
      single: '<strong>Myopic trap exposed:</strong> Under pure observable feedback, greedy green-farming (<code>+1.05</code>) beats a Turn-2 sacrifice (<code>+0.40</code>). GRPO gives the sacrifice a <em>negative advantage</em> — training the LLM to avoid strategic exploration!',
      random: '<strong>Cross-step tug-of-war + skips:</strong> Sampling one shared horizon per anchor causes frequent zero-variance skips (<code>51.7%</code> in zero-oracle PosCB) and alternates between greedy <code>H=1</code> and deep <code>H=4</code> gradients across anchors — collapsing test win rate to <code>4.0%</code>.',
      fixed: '<strong>Works, but expensive:</strong> Uniform <code>h=[4,4,4,4]</code> discovers the sacrifice → win trajectory, yet burns up to <code>16 turns/anchor</code> (<code>961</code> total turns in 30 ep — <code>+43%</code> more rollouts than <code>mixed</code>) and suffers higher KL spikes on Battleship (<code>1.42</code> vs <code>0.34</code>).',
      mixed: '<strong>Direct intra-group contrast:</strong> <code>h=2</code> sacrifice → win (<code>+3.40</code>) beats greedy <code>h=1</code> (<code>+1.05</code>), while unproductive <code>h=3</code> wandering (<code>+0.58</code>) <em>loses</em> to greedy <code>h=1</code> — all inside one <code>10-turn</code> update with <code>1/(G·Tᵢ)</code> gradient parity and <code>0.0%</code> skipped anchors.',
    },
    info: {
      single: '<strong>Why oracle shaping hides myopia:</strong> Computing exact <code>Δlog₂|C|</code> on Turn 1 leaks future exploration value into a single step (<code>+1.31</code> vs <code>+0.39</code>), letting myopic <code>single</code> tie <code>mixed</code> at <code>26.0%</code> wins in the 2×2 causal ablation.',
      random: '<strong>Oscillation persists even with oracle:</strong> Alternating homogeneous horizons across steps still triggers a <code>1.86</code> peak KL spike and collapses win rate to <code>5.0%</code> (<code>p = 0.0001</code> vs <code>mixed</code>).',
      fixed: '<strong>Over-explores on dense info:</strong> Spending <code>957</code> turns chasing early bits actually drops <code>fixed</code> to <code>21.0%</code> wins (below <code>mixed</code> at <code>26.0%</code> using <code>36.7%</code> fewer turns).',
      mixed: '<strong>Cleanest signal under oracle too:</strong> Notice <code>h=1</code> beats unproductive <code>h=3</code> wandering (<code>+1.31 > +0.46</code>) while <code>h=2</code> winning beats both — cutting repeats nearly in half vs <code>single</code> (<code>11.5%</code> vs <code>20.3%</code>).',
    },
  };

  function initLab1() {
    let arm = 'mixed';
    let rewardMode = 'game_only';
    const armBtns = document.querySelectorAll('[data-lab1-arm]');
    const modeBtns = document.querySelectorAll('[data-lab1-mode]');

    function render() {
      const branches = TRAP_BRANCHES[rewardMode][arm];
      const rs = branches.map((b) => b.r);
      const mean = rs.reduce((a, b) => a + b, 0) / rs.length;
      const variance = rs.reduce((a, b) => a + (b - mean) ** 2, 0) / rs.length;
      const std = Math.sqrt(variance);
      const advs = rs.map((r) => (std < 1e-6 ? 0.0 : (r - mean) / (std + 1e-4)));
      const totalTurns = branches.reduce((a, b) => a + b.t, 0);
      const maxTurns = branches.reduce((a, b) => a + b.h, 0);

      const grid = document.getElementById('lab1-branches');
      grid.innerHTML = branches.map((b, i) => {
        const a = advs[i];
        const cls = a > 0.05 ? 'pos' : a < -0.05 ? 'neg' : 'zero';
        const gradW = (1 / (branches.length * b.t)).toFixed(3);
        return `
          <div class="branch-card ${cls}">
            <div class="branch-top">
              <span class="branch-tag">${b.label}</span>
              <span class="branch-adv ${cls}">A = ${a >= 0 ? '+' : ''}${a.toFixed(2)}</span>
            </div>
            <div class="branch-moves">${b.move}</div>
            <div class="branch-meta">
              <span>R = ${b.r >= 0 ? '+' : ''}${b.r.toFixed(2)}</span>
              <span>Tᵢ=${b.t} · w=${gradW}/turn</span>
            </div>
          </div>`;
      }).join('');

      document.getElementById('lab1-turns').textContent = `${totalTurns} / ${maxTurns} max`;
      document.getElementById('lab1-std').textContent = std < 1e-6 ? '0.00 (SKIP!)' : std.toFixed(2);
      document.getElementById('lab1-std').className = std < 1e-6 ? 'm-val bad' : 'm-val good';
      document.getElementById('lab1-mean').textContent = `${mean >= 0 ? '+' : ''}${mean.toFixed(2)}`;
      document.getElementById('lab1-parity').textContent = '25.0% / branch';
      document.getElementById('lab1-note').innerHTML = ARM_NOTES[rewardMode][arm];
    }

    armBtns.forEach((btn) => {
      btn.addEventListener('click', () => {
        arm = btn.dataset.lab1Arm;
        armBtns.forEach((b) => b.classList.toggle('active', b === btn));
        render();
      });
    });
    modeBtns.forEach((btn) => {
      btn.addEventListener('click', () => {
        rewardMode = btn.dataset.lab1Mode;
        modeBtns.forEach((b) => b.classList.toggle('active', b === btn));
        render();
      });
    });
    render();
  }

  /* ==================== LAB 2: VERIFIED 300-GAME BENCHMARK EXPLORER ==================== */
  const BENCHMARKS = {
    poscb_go: {
      title: 'Zero-Oracle 4-Digit Positional Code Breaker (100 Unseen Games, seed=9999)',
      metrics: [
        { key: 'win', label: 'Win Rate (%) ↑', max: 45, unit: '%', higherBetter: true },
        { key: 'turns', label: 'Train Rollout Turns ↓', max: 1050, unit: 't', higherBetter: false },
        { key: 'skip', label: 'Skipped Anchors (%) ↓', max: 60, unit: '%', higherBetter: false },
        { key: 'fast', label: 'Fast Wins ≤4 (%) ↑', max: 25, unit: '%', higherBetter: true },
      ],
      rows: [
        { name: 'Base Qwen3-1.7B', win: 6.0, ci: '[2, 11]', turns: 0, skip: 0, fast: 6.0, kl: '—', color: '#64748b' },
        { name: 'single [1,1,1,1] (Ep 30)', win: 24.0, ci: '[16, 33]', turns: 348, skip: 25.3, fast: 12.0, kl: '0.404', color: '#ef4444' },
        { name: 'random [H,H,H,H] (Ep 30)', win: 4.0, ci: '[1, 8]', turns: 720, skip: 51.7, fast: 4.0, kl: '0.632', color: '#f59e0b' },
        { name: 'fixed [4,4,4,4] (Ep 20†)', win: 32.0, ci: '[23, 41]', turns: 640, skip: 1.4, fast: 17.0, kl: '—', color: '#a78bfa' },
        { name: 'fixed [4,4,4,4] (Ep 30)', win: 38.0, ci: '[29, 48]', turns: 961, skip: 1.4, fast: 15.0, kl: '0.176', color: '#7c3aed' },
        { name: 'mixed [1,2,3,4] (Ours)', win: 38.0, ci: '[29, 47]', turns: 672, skip: 0.0, fast: 20.0, kl: '0.193', color: '#10b981', hi: true },
      ],
      note: '<strong>Verified paired permutation tests (20,000 resamples):</strong> <code>mixed</code> vs Base: <strong>+32.0% wins (p &lt; 0.0001)</strong> · vs <code>single</code>: <strong>+14.0% wins (p = 0.0375)</strong> · vs <code>random</code>: <strong>+34.0% wins (p &lt; 0.0001)</strong> · vs compute-matched <code>fixed</code> Ep 20: <code>+6.0%</code> numerical lead (<code>p = 0.4122</code>, statistical tie) · vs full <code>fixed</code> Ep 30: tied at <code>38.0%</code> using <strong>30.1% fewer rollout turns</strong>.',
    },
    poscb_info: {
      title: 'Oracle-Shaped Positional Code Breaker (2×2 Causal Control, 100 Unseen Games)',
      metrics: [
        { key: 'win', label: 'Win Rate (%) ↑', max: 40, unit: '%', higherBetter: true },
        { key: 'turns', label: 'Train Rollout Turns ↓', max: 1050, unit: 't', higherBetter: false },
        { key: 'skip', label: 'Skipped Anchors (%) ↓', max: 75, unit: '%', higherBetter: false },
        { key: 'rep', label: 'Repeat Rate (%) ↓', max: 35, unit: '%', higherBetter: false },
      ],
      rows: [
        { name: 'single [1,1,1,1] (Oracle)', win: 26.0, ci: '[18, 35]', turns: 352, skip: 67.0, rep: 20.3, kl: '0.217', color: '#ef4444' },
        { name: 'random [H,H,H,H] (Oracle)', win: 5.0, ci: '[1, 10]', turns: 735, skip: 25.0, rep: 26.0, kl: '1.862', color: '#f59e0b' },
        { name: 'fixed [4,4,4,4] (Oracle)', win: 21.0, ci: '[13, 29]', turns: 957, skip: 5.9, rep: 15.7, kl: '0.137', color: '#7c3aed' },
        { name: 'mixed [1,2,3,4] (Oracle)', win: 26.0, ci: '[18, 35]', turns: 606, skip: 5.9, rep: 11.5, kl: '0.197', color: '#10b981', hi: true },
      ],
      note: '<strong>Causal finding:</strong> Dense oracle <code>Δlog₂|C|</code> leaks multi-turn exploration value into Turn 1, letting myopic <code>single</code> tie <code>mixed</code> at <code>26.0%</code> (<code>p = 1.00</code>) — though <code>mixed</code> still cuts skips 11× (<code>5.9%</code> vs <code>67.0%</code>), halves repeats (<code>11.5%</code> vs <code>20.3%</code>), beats <code>random</code> (<code>p = 0.0001</code>), and beats <code>fixed</code> (<code>26%</code> vs <code>21%</code>) at <code>-36.7%</code> turns. Removing the oracle lifts <code>mixed</code> from <code>26% → 38%</code>.',
    },
    battleship: {
      title: 'Secondary Cross-Domain Check: Pure-RL 5×5 Battleship (100 Unseen Boards)',
      metrics: [
        { key: 'win', label: '25-Shot Completion (%) ↑', max: 100, unit: '%', higherBetter: true },
        { key: 'shots', label: 'Avg Shots (Random=22.23) ↓', max: 25, unit: 's', higherBetter: false },
        { key: 'kl', label: 'Peak Anchor KL ↓', max: 1.6, unit: '', higherBetter: false },
        { key: 'rep', label: 'Repeat Rate (%) ↓', max: 48, unit: '%', higherBetter: false },
      ],
      rows: [
        { name: 'Math: Random (0% rep)', win: 100.0, ci: '—', shots: 22.23, kl: 0.0, rep: 0.0, color: '#38bdf8' },
        { name: 'Base Qwen3-1.7B', win: 5.0, ci: '[1, 10]', shots: 24.75, kl: 0.0, rep: 44.6, color: '#64748b' },
        { name: 'single (Ep 30, 480t)', win: 20.0, ci: '[12, 28]', shots: 24.09, kl: 0.84, rep: 35.7, color: '#ef4444' },
        { name: 'random (Ep 30, 1205t)', win: 56.0, ci: '[46, 66]', shots: 23.55, kl: 0.39, rep: 15.5, color: '#f59e0b' },
        { name: 'fixed (Ep 20†, ~1220t)', win: 80.0, ci: '[72, 88]', shots: 22.38, kl: 1.42, rep: 4.9, color: '#a78bfa' },
        { name: 'fixed (Ep 30, 1835t)', win: 94.0, ci: '[89, 98]', shots: 22.18, kl: 1.42, rep: 1.2, color: '#7c3aed' },
        { name: 'mixed (Ours, 1182t)', win: 65.0, ci: '[56, 74]', shots: 22.59, kl: 0.34, rep: 9.6, color: '#10b981', hi: true },
      ],
      note: '<strong>Candid trade-off:</strong> Neither <code>mixed</code> (<code>22.59</code>) nor <code>fixed</code> (<code>22.18–22.38</code>) beats non-repeating random guessing (<code>22.23</code> shots, all <code>p ≥ 0.44</code>) — so 30-ep Battleship mainly measures <em>repeat elimination &amp; KL stability</em>. <code>mixed</code> beats <code>single</code> (<code>p &lt; 10⁻⁴</code>) and <code>random</code> (<code>-0.96</code> shots, <code>p = 0.0108</code>) with <strong>4.2× calmer KL</strong> (<code>0.34</code> vs <code>1.42</code>) and <code>0.0%</code> skips, while <code>fixed</code> suppresses late repeats faster (<code>80%</code> Ep 20 / <code>94%</code> Ep 30 vs <code>65%</code>, <code>p = 0.0166</code>).',
    },
  };

  function initLab2() {
    let suiteKey = 'poscb_go';
    let metricIdx = 0;
    const suiteBtns = document.querySelectorAll('[data-lab2-suite]');
    const metricBox = document.getElementById('lab2-metrics');

    function renderMetrics() {
      const suite = BENCHMARKS[suiteKey];
      metricBox.innerHTML = suite.metrics.map((m, i) =>
        `<button type="button" class="pill-btn${i === metricIdx ? ' active green' : ''}" data-lab2-m="${i}">${m.label}</button>`
      ).join('');
      metricBox.querySelectorAll('[data-lab2-m]').forEach((b) => {
        b.addEventListener('click', () => {
          metricIdx = Number(b.dataset.lab2M);
          renderMetrics();
          renderBars();
        });
      });
    }

    function renderBars() {
      const suite = BENCHMARKS[suiteKey];
      const m = suite.metrics[metricIdx];
      document.getElementById('lab2-subtitle').textContent = suite.title;
      document.getElementById('lab2-bars').innerHTML = suite.rows.map((row) => {
        const val = row[m.key];
        const pct = Math.max(2, Math.min(100, (val / m.max) * 100));
        const valText = m.key === 'win' && row.ci !== '—'
          ? `<b>${val.toFixed(1)}%</b> ${row.ci}`
          : `<b>${m.key === 'shots' || m.key === 'kl' ? val.toFixed(2) : val}</b>${m.unit}`;
        return `
          <div class="bar-row">
            <div class="bar-label${row.hi ? ' hi' : ''}" title="${row.name}">${row.name}</div>
            <div class="bar-track">
              <div class="bar-fill" style="width:${pct.toFixed(1)}%;background:${row.color};"></div>
            </div>
            <div class="bar-val">${valText}</div>
          </div>`;
      }).join('');
      document.getElementById('lab2-note').innerHTML = suite.note;
    }

    suiteBtns.forEach((btn) => {
      btn.addEventListener('click', () => {
        suiteKey = btn.dataset.lab2Suite;
        metricIdx = 0;
        suiteBtns.forEach((b) => b.classList.toggle('active', b === btn));
        renderMetrics();
        renderBars();
      });
    });

    renderMetrics();
    renderBars();
  }

  /* ==================== LAB 3: EMERGENT SACRIFICE REPLAY (3516) ==================== */
  function initLab3() {
    let step = 3;
    const steps = document.querySelectorAll('[data-replay-step]');
    const btns = document.querySelectorAll('[data-replay-btn]');

    function render() {
      steps.forEach((el) => {
        const idx = Number(el.dataset.replayStep);
        el.classList.toggle('shown', idx <= step);
        el.classList.toggle('active', idx === step);
      });
      btns.forEach((b) => {
        b.classList.toggle('active', Number(b.dataset.replayBtn) === step);
      });
    }

    btns.forEach((b) => {
      b.addEventListener('click', () => {
        step = Number(b.dataset.replayBtn);
        render();
      });
    });
    render();
  }

  /* ==================== BOOT ==================== */
  window.addEventListener('DOMContentLoaded', () => {
    if (window.SiteTheme) window.SiteTheme.syncButtons();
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
    initLab1();
    initLab2();
    initLab3();
  });
})();
