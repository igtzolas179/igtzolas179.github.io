(function () {
  "use strict";

  const DATA = window.TREE_TUTORIAL_DATA;
  if (!DATA) return;

  const WIDE_PAGES = new Set(["gbm-regression", "gbm-classification"]);

  function esc(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function sigmoid(z) {
    if (z >= 0) {
      const e = Math.exp(-z);
      return 1 / (1 + e);
    }
    const e = Math.exp(z);
    return e / (1 + e);
  }

  function bce(z, y) {
    const p = Math.min(1 - 1e-9, Math.max(1e-9, sigmoid(z)));
    return -(y * Math.log(p) + (1 - y) * Math.log(1 - p));
  }

  function entropy(probs) {
    let h = 0;
    for (const p of probs) {
      if (p > 1e-12) h -= p * Math.log2(p);
    }
    return h;
  }

  function fmt(x, d = 3) {
    return Number(x).toFixed(d);
  }

  // ==================== KATEX AUTO-RENDER ====================
  function renderMathIn(el) {
    if (!el || typeof window.renderMathInElement !== "function") return;
    window.renderMathInElement(el, {
      delimiters: [
        { left: "\\[", right: "\\]", display: true },
        { left: "\\(", right: "\\)", display: false }
      ],
      throwOnError: false
    });
  }

  function tryRenderAllMath() {
    if (typeof window.renderMathInElement === "function") {
      renderMathIn(document.querySelector("main"));
    } else {
      window.addEventListener("load", () => renderMathIn(document.querySelector("main")), { once: true });
    }
  }

  // ==================== PAGING & THEME TOGGLE ====================
  const toc = document.querySelector(".toc");
  const tocLinks = Array.from(toc.querySelectorAll("a"));
  const pageOrder = tocLinks.map((a) => a.getAttribute("href").slice(1));
  const mainEl = document.querySelector("main");
  const headerEl = mainEl.querySelector("header");
  const crumbEl = document.getElementById("crumb");
  const pagerEl = document.getElementById("pager");
  const sections = Array.from(mainEl.children).filter((c) => c.tagName === "SECTION");
  const sectionById = {};
  sections.forEach((s) => { sectionById[s.id] = s; });

  function tocLabel(id) {
    const a = tocLinks[pageOrder.indexOf(id)];
    if (!a) return id;
    const clone = a.cloneNode(true);
    const n = clone.querySelector(".n");
    if (n) n.remove();
    return clone.textContent.trim();
  }

  let currentPage = "glance";

  function showPage(id) {
    if (!sectionById[id]) id = "glance";
    currentPage = id;
    sections.forEach((s) => s.classList.toggle("off", s.id !== id));
    if (headerEl) headerEl.classList.toggle("off", id !== "glance");
    document.body.classList.toggle("wide-page", WIDE_PAGES.has(id));

    crumbEl.textContent = id === "glance" ? "" : "Tree Models from Scratch  ›  " + tocLabel(id);
    crumbEl.classList.toggle("off", !crumbEl.textContent);

    tocLinks.forEach((a, i) => a.classList.toggle("active", pageOrder[i] === id));
    const idx = pageOrder.indexOf(id);
    const prev = pageOrder[idx - 1];
    const next = pageOrder[idx + 1];
    pagerEl.innerHTML =
      (prev ? `<a class="prev" href="#${prev}"><span>← Previous</span>${esc(tocLabel(prev))}</a>` : "<span></span>") +
      (next ? `<a class="next" href="#${next}"><span>Next →</span>${esc(tocLabel(next))}</a>` : "<span></span>");

    const act = tocLinks[idx];
    if (act && toc.scrollWidth > toc.clientWidth) {
      toc.scrollLeft = act.offsetLeft - toc.clientWidth / 2 + act.offsetWidth / 2;
    }
    window.scrollTo(0, 0);
  }

  function handleRoute() {
    const id = decodeURIComponent(location.hash.slice(1)) || "glance";
    showPage(id);
  }

  window.addEventListener("hashchange", handleRoute);

  // Theme toggle
  const themeBtn = document.getElementById("theme-toggle");
  function currentTheme() {
    const explicit = document.documentElement.getAttribute("data-theme");
    if (explicit) return explicit;
    return window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
  }
  function syncThemeBtn() {
    if (themeBtn) themeBtn.textContent = currentTheme() === "dark" ? "☀ Light" : "☾ Dark";
  }
  if (themeBtn) {
    themeBtn.addEventListener("click", () => {
      const next = currentTheme() === "dark" ? "light" : "dark";
      if (window.SiteTheme) window.SiteTheme.set(next);
      else document.documentElement.setAttribute("data-theme", next);
      syncThemeBtn();
    });
    syncThemeBtn();
  }

  // ==================== GENERIC BINARY TREE SVG RENDERER ====================
  function renderBinaryTreeSVG(root, opts = {}) {
    const maxW = opts.width || 680;
    const levelH = opts.levelH || 84;
    const boxW = opts.boxW || 134;
    const boxH = opts.boxH || 50;

    function depthOf(node) {
      if (!node || node.leaf) return 1;
      return 1 + Math.max(depthOf(node.left), depthOf(node.right));
    }
    const maxD = depthOf(root);
    const height = Math.max(130, maxD * levelH + 26);

    const nodes = [];
    const edges = [];

    function layout(node, depth, x0, x1) {
      const cx = (x0 + x1) / 2;
      const cy = 34 + depth * levelH;
      nodes.push({ node, cx, cy });
      if (!node.leaf) {
        const mid = (x0 + x1) / 2;
        const leftChild = layout(node.left, depth + 1, x0, mid);
        const rightChild = layout(node.right, depth + 1, mid, x1);
        edges.push({ x1: cx, y1: cy + boxH / 2, x2: leftChild.cx, y2: leftChild.cy - boxH / 2, label: opts.leftLabel || "True" });
        edges.push({ x1: cx, y1: cy + boxH / 2, x2: rightChild.cx, y2: rightChild.cy - boxH / 2, label: opts.rightLabel || "False" });
      }
      return { cx, cy };
    }

    layout(root, 0, 12, maxW - 12);

    const edgeSvg = edges.map((e) => {
      const mx = (e.x1 + e.x2) / 2;
      const my = (e.y1 + e.y2) / 2;
      return `
        <line x1="${e.x1}" y1="${e.y1}" x2="${e.x2}" y2="${e.y2}" stroke="var(--muted)" stroke-width="1.5" opacity="0.65"/>
        <rect x="${mx - 18}" y="${my - 8}" width="36" height="15" rx="4" fill="var(--surface)"/>
        <text x="${mx}" y="${my + 3}" text-anchor="middle" font-family="var(--font-mono)" font-size="9.5" fill="var(--muted)">${esc(e.label)}</text>
      `;
    }).join("");

    const nodeSvg = nodes.map(({ node, cx, cy }) => {
      const w = Math.min(boxW, Math.max(96, (maxW - 24) / Math.pow(2, Math.min(3, maxD - 1)) - 8));
      const x = cx - w / 2;
      const y = cy - boxH / 2;
      if (node.leaf) {
        const fill = node.tone === "warn" ? "var(--warn-soft)" : "var(--critic-soft)";
        const stroke = node.tone === "warn" ? "var(--warn)" : "var(--critic)";
        const title = node.title || node.label || "";
        const sub = node.sub || "";
        return `
          <g>
            <rect x="${x}" y="${y}" width="${w}" height="${boxH}" rx="8" fill="${fill}" stroke="${stroke}" stroke-width="1.5"/>
            <text x="${cx}" y="${cy - 4}" text-anchor="middle" font-size="11.5" font-weight="600" fill="${stroke}">${esc(title)}</text>
            <text x="${cx}" y="${cy + 13}" text-anchor="middle" font-family="var(--font-mono)" font-size="10" fill="var(--muted)">${esc(sub)}</text>
          </g>
        `;
      }
      return `
        <g>
          <rect x="${x}" y="${y}" width="${w}" height="${boxH}" rx="8" fill="var(--accent-soft)" stroke="var(--accent)" stroke-width="1.5"/>
          <text x="${cx}" y="${cy - 4}" text-anchor="middle" font-family="var(--font-mono)" font-size="11" font-weight="600" fill="var(--fg)">${esc(node.title)}</text>
          <text x="${cx}" y="${cy + 13}" text-anchor="middle" font-family="var(--font-mono)" font-size="10" fill="var(--muted)">${esc(node.sub || "")}</text>
        </g>
      `;
    }).join("");

    return `<svg viewBox="0 0 ${maxW} ${height}" role="img" aria-label="Decision tree diagram">${edgeSvg}${nodeSvg}</svg>`;
  }

  // ==================== LAB 1: WEATHER ENTROPY ====================
  (function initWeatherLab() {
    const ITEMS = [
      { key: "sunny", activity: "0-swimming", weight: 50 },
      { key: "rainy", activity: "1-coffee", weight: 12.5 },
      { key: "snowy", activity: "2-skiing", weight: 12.5 },
      { key: "foggy", activity: "3-stay_home", weight: 25 }
    ];
    const PRESETS = {
      notebook: [50, 12.5, 12.5, 25],
      uniform: [25, 25, 25, 25],
      skewed: [85, 5, 5, 5],
      certain: [100, 0, 0, 0]
    };
    const slidersWrap = document.getElementById("weather-sliders");
    slidersWrap.innerHTML = ITEMS.map((it, idx) => `
      <div class="slider-row">
        <div class="s-head">
          <span>${it.key} → ${it.activity}</span>
          <output id="w-out-${idx}">0.000</output>
        </div>
        <input id="w-sl-${idx}" type="range" min="0" max="100" step="0.5" value="${it.weight}">
      </div>
    `).join("");

    const inputs = ITEMS.map((_, i) => document.getElementById(`w-sl-${i}`));
    const outputs = ITEMS.map((_, i) => document.getElementById(`w-out-${i}`));

    function buildGreedyTree(activeItems) {
      const total = activeItems.reduce((s, it) => s + it.p, 0);
      const norm = activeItems.map((it) => ({ ...it, rp: total > 0 ? it.p / total : 0 }));
      if (norm.length === 1) {
        return {
          leaf: true,
          title: norm[0].activity,
          sub: `p=${fmt(norm[0].p, 3)} · H=0.00`,
          depthSum: 0
        };
      }
      // Pick the single feature with highest relative probability (maximizes information gain)
      norm.sort((a, b) => b.rp - a.rp);
      const best = norm[0];
      const rest = norm.slice(1);
      const hNode = entropy(norm.map((it) => it.rp));
      const right = {
        leaf: true,
        title: best.activity,
        sub: `p=${fmt(best.p, 3)} · H=0.00`
      };
      const left = buildGreedyTree(rest);
      return {
        leaf: false,
        title: `${best.key} <= 0.5`,
        sub: `H=${fmt(hNode, 2)} bits`,
        left,
        right
      };
    }

    function expectedDepth(node, d = 0) {
      if (node.leaf) {
        const m = node.sub.match(/p=([0-9.]+)/);
        return (m ? parseFloat(m[1]) : 0) * d;
      }
      return expectedDepth(node.left, d + 1) + expectedDepth(node.right, d + 1);
    }

    function render() {
      let raw = inputs.map((el) => parseFloat(el.value));
      let sum = raw.reduce((a, b) => a + b, 0);
      if (sum <= 0) { raw = [1, 0, 0, 0]; sum = 1; }
      const probs = raw.map((v) => v / sum);
      probs.forEach((p, i) => { outputs[i].textContent = `p = ${fmt(p, 3)}`; });

      const H = entropy(probs);
      const active = ITEMS.map((it, i) => ({ ...it, p: probs[i] })).filter((it) => it.p > 1e-6);
      const tree = buildGreedyTree(active);
      const expQ = active.length <= 1 ? 0 : expectedDepth(tree, 0);

      document.getElementById("w-entropy").textContent = `${fmt(H, 3)} bits`;
      document.getElementById("w-root-split").textContent = active.length <= 1 ? "none (pure)" : tree.title.replace(" <= 0.5", "");
      document.getElementById("w-avg-depth").textContent = fmt(expQ, 2);
      document.getElementById("weather-tree-svg").innerHTML = renderBinaryTreeSVG(tree, {
        width: 680, levelH: 82, boxW: 152, boxH: 48, leftLabel: "No (0)", rightLabel: "Yes (1)"
      });
      document.getElementById("weather-readout").innerHTML =
        active.length <= 1
          ? `Entropy is <b>0.000 bits</b>: only <b>${active[0].activity}</b> can happen, so no split is needed.`
          : `Shannon entropy is <b>${fmt(H, 3)} bits</b>. Splitting first on <b>${tree.title.replace(" <= 0.5", "")}</b> peels off the largest probability mass immediately, giving an expected tree depth of <b>${fmt(expQ, 2)} questions</b>.`;
    }

    inputs.forEach((el) => el.addEventListener("input", () => {
      document.querySelectorAll("[data-wpreset]").forEach((b) => b.classList.remove("on"));
      render();
    }));

    document.querySelectorAll("[data-wpreset]").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("[data-wpreset]").forEach((b) => b.classList.toggle("on", b === btn));
        const vals = PRESETS[btn.dataset.wpreset];
        vals.forEach((v, i) => { inputs[i].value = v; });
        render();
      });
    });

    render();
  })();

  // ==================== LAB 2: GUESS WHO ====================
  (function initGuessWho() {
    const GW = DATA.guessWho;
    let secretIdx = 0; // Tom
    let history = []; // [{featIdx, answer}]

    function aliveRows() {
      return GW.rows.filter((r) => history.every((h) => r.attrs[h.featIdx] === h.answer));
    }

    function infoGain(rows, featIdx) {
      const n = rows.length;
      if (n <= 1) return 0;
      const yes = rows.filter((r) => r.attrs[featIdx] === 1).length;
      const no = n - yes;
      if (yes === 0 || no === 0) return 0;
      const hParent = Math.log2(n);
      const hChild = (yes / n) * Math.log2(yes) + (no / n) * Math.log2(no);
      return hParent - hChild;
    }

    function renderCodePath(alive) {
      const featNames = GW.features.map((f) => f.replace(/ /g, "_").replace(/-/g, "_"));
      const lines = [`def tree_model(${featNames.slice(0, 6).join(", ")}, ...):`];
      let indent = "    ";
      history.forEach((h) => {
        const fname = featNames[h.featIdx];
        if (h.answer === 0) {
          lines.push(`${indent}if (${fname} <= 0.5):  # No`);
        } else {
          lines.push(`${indent}else:  # if (${fname} > 0.5) -> Yes`);
        }
        indent += "    ";
      });
      if (alive.length === 1) {
        lines.push(`${indent}return 'Aha it is ${alive[0].name}!'`);
      } else {
        lines.push(`${indent}# ${alive.length} candidates left: ${alive.slice(0, 5).map((r) => r.name).join(", ")}${alive.length > 5 ? ", ..." : ""}`);
      }
      return lines.join("\n");
    }

    function render() {
      const secret = GW.rows[secretIdx];
      const alive = aliveRows();
      const aliveSet = new Set(alive.map((r) => r.name));
      const h = alive.length > 1 ? Math.log2(alive.length) : 0;

      document.getElementById("gw-secret").textContent = `Secret: ${secret.name}`;
      document.getElementById("gw-remaining").textContent = `${alive.length} / ${GW.rows.length}`;
      document.getElementById("gw-entropy").textContent = `${fmt(h, 3)} bits`;
      document.getElementById("gw-steps").textContent = String(history.length);

      // Character cards
      const board = document.getElementById("gw-board");
      board.innerHTML = GW.rows.map((r, i) => {
        const isAlive = aliveSet.has(r.name);
        const isSecret = i === secretIdx;
        const activeTraits = GW.features.filter((_, fi) => r.attrs[fi] === 1).slice(0, 3);
        return `
          <button type="button" class="gw-card${isAlive ? "" : " elim"}${isSecret ? " picked" : ""}" data-gwchar="${i}">
            <span class="gw-name">${esc(r.name)}${isSecret ? " ★" : ""}</span>
            <span class="gw-tags">${esc(activeTraits.join(", ") || "no extra traits")}</span>
          </button>
        `;
      }).join("");
      board.querySelectorAll("[data-gwchar]").forEach((b) => {
        b.addEventListener("click", () => {
          secretIdx = parseInt(b.dataset.gwchar, 10);
          history = [];
          render();
        });
      });

      // Questions ranked by IG
      const asked = new Set(history.map((x) => x.featIdx));
      const scored = GW.features.map((f, fi) => ({
        fi,
        name: f,
        ig: asked.has(fi) ? -1 : infoGain(alive, fi),
        yes: alive.filter((r) => r.attrs[fi] === 1).length
      })).sort((a, b) => b.ig - a.ig);

      const bestIG = scored[0] ? scored[0].ig : 0;
      const qWrap = document.getElementById("gw-questions");
      qWrap.innerHTML = scored.map((q) => {
        const disabled = alive.length <= 1 || q.ig <= 1e-9;
        const isBest = !disabled && Math.abs(q.ig - bestIG) < 1e-9;
        return `
          <button type="button" class="gw-qbtn${isBest ? " best" : ""}" data-gwq="${q.fi}" ${disabled ? "disabled" : ""}>
            <span>${esc(q.name)}?</span>
            <span class="ig">${q.ig < 0 ? "asked" : `IG ${fmt(q.ig, 2)} (${q.yes}/${alive.length - q.yes})`}</span>
          </button>
        `;
      }).join("");

      qWrap.querySelectorAll("[data-gwq]").forEach((btn) => {
        btn.addEventListener("click", () => {
          const fi = parseInt(btn.dataset.gwq, 10);
          history.push({ featIdx: fi, answer: secret.attrs[fi] });
          render();
        });
      });

      document.getElementById("gw-auto-btn").disabled = alive.length <= 1 || bestIG <= 1e-9;
      document.getElementById("gw-code").textContent = renderCodePath(alive);

      if (alive.length === 1) {
        document.getElementById("gw-readout").innerHTML =
          `<b>Aha, it is ${esc(alive[0].name)}!</b> Found in <b>${history.length} questions</b> (entropy dropped from 4.585 bits to 0.000 bits).`;
      } else {
        const best = scored[0];
        document.getElementById("gw-readout").innerHTML =
          `Entropy is <b>${fmt(h, 3)} bits</b> across ${alive.length} remaining people. Best next split: <b>"${esc(best.name)}?"</b> (splits ${best.yes} Yes vs. ${alive.length - best.yes} No, Information Gain = <b>${fmt(best.ig, 3)} bits</b>).`;
      }
    }

    document.getElementById("gw-auto-btn").addEventListener("click", () => {
      const alive = aliveRows();
      if (alive.length <= 1) return;
      const asked = new Set(history.map((x) => x.featIdx));
      let bestFi = -1, bestVal = -1;
      GW.features.forEach((_, fi) => {
        if (asked.has(fi)) return;
        const val = infoGain(alive, fi);
        if (val > bestVal) { bestVal = val; bestFi = fi; }
      });
      if (bestFi >= 0 && bestVal > 0) {
        history.push({ featIdx: bestFi, answer: GW.rows[secretIdx].attrs[bestFi] });
        render();
      }
    });
    document.getElementById("gw-random-btn").addEventListener("click", () => {
      secretIdx = Math.floor(Math.random() * GW.rows.length);
      history = [];
      render();
    });
    document.getElementById("gw-reset-btn").addEventListener("click", () => {
      history = [];
      render();
    });

    render();
  })();

  // ==================== LAB 3: 12-BALL WEIGHING ====================
  (function initWeighingLab() {
    let selectedK = 4;
    let mcResults = null; // {k: {L, E, H, ent}}

    function exactProbs(k) {
      const pEq = (12 - 2 * k) / 12;
      const pLeftH = k / 12;
      const pLeftL = k / 12;
      return { leftH: pLeftH, eq: pEq, leftL: pLeftL, ent: entropy([pLeftH, pEq, pLeftL]) };
    }

    function renderScale(k, probs) {
      const off = 12 - 2 * k;
      const drawBalls = (n, xStart, y, color) => {
        let out = "";
        for (let i = 0; i < n; i++) {
          const col = i % 3;
          const row = Math.floor(i / 3);
          out += `<circle cx="${xStart + col * 18}" cy="${y - row * 17}" r="7" fill="${color}" stroke="var(--surface)" stroke-width="1.2"/>`;
        }
        return out;
      };
      const barY = 148;
      const bar = (label, p, x, color) => {
        const w = 78;
        const h = Math.max(2, p * 46);
        return `
          <rect x="${x}" y="${barY + 46 - h}" width="${w}" height="${h}" rx="4" fill="${color}" opacity="0.85"/>
          <text x="${x + w / 2}" y="${barY + 40 - h}" text-anchor="middle" font-family="var(--font-mono)" font-size="10.5" fill="var(--fg)">${(p * 100).toFixed(1)}%</text>
          <text x="${x + w / 2}" y="${barY + 62}" text-anchor="middle" font-family="var(--font-mono)" font-size="9.5" fill="var(--muted)">${label}</text>
        `;
      };
      return `<svg viewBox="0 0 320 222">
        <line x1="160" y1="22" x2="160" y2="112" stroke="var(--muted)" stroke-width="3"/>
        <polygon points="140,118 180,118 160,104" fill="var(--muted)"/>
        <line x1="56" y1="42" x2="264" y2="42" stroke="var(--fg)" stroke-width="3" stroke-linecap="round"/>
        <line x1="68" y1="42" x2="68" y2="86" stroke="var(--muted)" stroke-width="1.5"/>
        <line x1="252" y1="42" x2="252" y2="86" stroke="var(--muted)" stroke-width="1.5"/>
        <rect x="34" y="86" width="68" height="8" rx="4" fill="var(--accent)"/>
        <rect x="218" y="86" width="68" height="8" rx="4" fill="var(--accent)"/>
        ${drawBalls(k, 50, 77, "var(--accent)")}
        ${drawBalls(k, 234, 77, "var(--accent)")}
        ${off > 0 ? `<text x="160" y="132" text-anchor="middle" font-family="var(--font-mono)" font-size="10.5" fill="var(--muted)">Off-scale: ${off} balls</text>` : `<text x="160" y="132" text-anchor="middle" font-family="var(--font-mono)" font-size="10.5" fill="var(--warn)">Off-scale: 0 balls (Equilibrium impossible!)</text>`}
        ${bar("Left Heavier", probs.leftH, 24, "var(--accent)")}
        ${bar("Equilibrium", probs.eq, 121, "var(--critic)")}
        ${bar("Left Lighter", probs.leftL, 218, "var(--frozen)")}
      </svg>`;
    }

    function renderCurve() {
      const ks = [2, 3, 4, 5, 6];
      const W = 320, H = 222, pad = { l: 40, r: 16, t: 22, b: 36 };
      const pw = W - pad.l - pad.r, ph = H - pad.t - pad.b;
      const maxY = 1.75;
      const xOf = (k) => pad.l + ((k - 2) / 4) * pw;
      const yOf = (e) => pad.t + (1 - e / maxY) * ph;
      const log2_3 = Math.log2(3);

      const pts = ks.map((k) => `${xOf(k)},${yOf(exactProbs(k).ent)}`).join(" ");
      let grid = "";
      [0, 0.5, 1.0, 1.5].forEach((v) => {
        const y = yOf(v);
        grid += `<line x1="${pad.l}" y1="${y}" x2="${W - pad.r}" y2="${y}" stroke="var(--line)" stroke-width="1"/>`;
        grid += `<text x="${pad.l - 6}" y="${y + 4}" text-anchor="end" font-family="var(--font-mono)" font-size="10" fill="var(--muted)">${v.toFixed(1)}</text>`;
      });
      const yMax = yOf(log2_3);
      grid += `<line x1="${pad.l}" y1="${yMax}" x2="${W - pad.r}" y2="${yMax}" stroke="var(--critic)" stroke-dasharray="4 3" stroke-width="1.2"/>`;
      grid += `<text x="${W - pad.r}" y="${yMax - 5}" text-anchor="end" font-family="var(--font-mono)" font-size="9.5" fill="var(--critic)">log₂(3) = 1.585</text>`;

      let dots = "";
      ks.forEach((k) => {
        const p = exactProbs(k);
        const cx = xOf(k), cy = yOf(p.ent);
        const sel = k === selectedK;
        dots += `<circle cx="${cx}" cy="${cy}" r="${sel ? 7 : 4.5}" fill="${sel ? "var(--critic)" : "var(--accent)"}" stroke="var(--surface)" stroke-width="2" style="cursor:pointer" data-wkdot="${k}"/>`;
        dots += `<text x="${cx}" y="${H - 14}" text-anchor="middle" font-family="var(--font-mono)" font-size="11" font-weight="${sel ? "700" : "400"}" fill="${sel ? "var(--fg)" : "var(--muted)"}">${k}v${k}</text>`;
        if (mcResults && mcResults[k]) {
          const mcy = yOf(mcResults[k].ent);
          dots += `<circle cx="${cx}" cy="${mcy}" r="3" fill="var(--warn)"/>`;
        }
      });

      return `<svg viewBox="0 0 ${W} ${H}">
        ${grid}
        <polyline points="${pts}" fill="none" stroke="var(--accent)" stroke-width="2.4"/>
        ${dots}
      </svg>`;
    }

    function render() {
      const p = exactProbs(selectedK);
      const mc = mcResults ? mcResults[selectedK] : null;
      document.querySelectorAll("[data-k]").forEach((b) => b.classList.toggle("on", parseInt(b.dataset.k, 10) === selectedK));
      document.getElementById("weigh-setup-lbl").textContent = `${selectedK} left · ${selectedK} right · ${12 - 2 * selectedK} off-scale`;
      document.getElementById("weigh-scale-svg").innerHTML = renderScale(selectedK, mc || p);
      const curveEl = document.getElementById("weigh-curve-svg");
      curveEl.innerHTML = renderCurve();
      curveEl.querySelectorAll("[data-wkdot]").forEach((el) => {
        el.addEventListener("click", () => { selectedK = parseInt(el.dataset.wkdot, 10); render(); });
      });

      document.getElementById("weigh-metrics").innerHTML = `
        <div class="metric-card"><div class="metric-val critic">${fmt(p.ent, 4)} bits</div><div class="metric-lbl">Exact entropy H(k=${selectedK})</div></div>
        <div class="metric-card"><div class="metric-val accent">${(p.eq * 100).toFixed(1)}%</div><div class="metric-lbl">P(Equilibrium) = (12 − 2k) / 12</div></div>
        <div class="metric-card"><div class="metric-val frozen">${(p.leftH * 100).toFixed(1)}% / ${(p.leftL * 100).toFixed(1)}%</div><div class="metric-lbl">P(Left Heavier) / P(Left Lighter)</div></div>
        <div class="metric-card"><div class="metric-val warn">${mc ? fmt(mc.ent, 4) + " bits" : "—"}</div><div class="metric-lbl">10k Monte Carlo entropy</div></div>
      `;

      document.getElementById("weigh-readout").innerHTML =
        selectedK === 4
          ? `<b>Optimal first weighing (4 vs 4):</b> all three scale outcomes occur with exact probability <b>1/3</b>, reaching the theoretical 3-outcome ceiling of <b>log₂(3) = 1.5850 bits</b>.`
          : selectedK === 6
            ? `<b>6 vs 6 collapses to 1.000 bit:</b> leaving 0 balls off the scale makes Equilibrium impossible, wasting the third branch of the balance scale.`
            : `<b>${selectedK} vs ${selectedK}</b> yields <b>${fmt(p.ent, 3)} bits</b> — ${fmt(Math.log2(3) - p.ent, 3)} bits below the 4-vs-4 optimum because the three outcomes are unbalanced.`;
    }

    document.querySelectorAll("[data-k]").forEach((btn) => {
      btn.addEventListener("click", () => { selectedK = parseInt(btn.dataset.k, 10); render(); });
    });

    document.getElementById("weigh-mc-btn").addEventListener("click", () => {
      const N = 10000;
      mcResults = {};
      [2, 3, 4, 5, 6].forEach((k) => {
        let cLH = 0, cLL = 0, cEq = 0;
        for (let t = 0; t < N; t++) {
          const oddIdx = Math.floor(Math.random() * 12);
          const heavier = Math.random() < 0.5;
          if (oddIdx < k) { if (heavier) cLH++; else cLL++; }
          else if (oddIdx < 2 * k) { if (heavier) cLL++; else cLH++; }
          else { cEq++; }
        }
        const leftH = cLH / N, leftL = cLL / N, eq = cEq / N;
        mcResults[k] = { leftH, leftL, eq, ent: entropy([leftH, eq, leftL]) };
      });
      render();
    });

    render();
  })();

  // ==================== LAB 4: TITANIC TREE & DRUG DOSAGE REGRESSION ====================
  (function initTitanicAndDrug() {
    // Titanic tree viewer
    function toDisplayTree(node) {
      if (node.leaf) {
        const tot = node.value[0] + node.value[1];
        const pSurv = tot > 0 ? node.value[1] / tot : 0;
        return {
          leaf: true,
          title: node.label,
          sub: `n=${node.samples} · p(1)=${fmt(pSurv, 2)}`,
          tone: pSurv >= 0.5 ? "critic" : "warn"
        };
      }
      return {
        leaf: false,
        title: `${node.feature} <= ${node.threshold}`,
        sub: `n=${node.samples} · gini=${fmt(node.impurity, 2)}`,
        left: toDisplayTree(node.left),
        right: toDisplayTree(node.right)
      };
    }

    function countLeaves(node) {
      return node.leaf ? 1 : countLeaves(node.left) + countLeaves(node.right);
    }

    function renderTitanic(depth) {
      const entry = DATA.titanicTrees[String(depth)];
      document.querySelectorAll("[data-tdepth]").forEach((b) => b.classList.toggle("on", b.dataset.tdepth === String(depth)));
      document.getElementById("tit-depth-val").textContent = depth;
      document.getElementById("tit-acc-val").textContent = `${(entry.trainAcc * 100).toFixed(2)}%`;
      document.getElementById("tit-leaves-val").textContent = String(countLeaves(entry.tree));
      document.getElementById("titanic-tree-svg").innerHTML = renderBinaryTreeSVG(toDisplayTree(entry.tree), {
        width: depth === 3 ? 860 : 680,
        levelH: 82,
        boxW: depth === 3 ? 104 : 148,
        boxH: 48,
        leftLabel: "≤",
        rightLabel: ">"
      });
    }

    document.querySelectorAll("[data-tdepth]").forEach((btn) => {
      btn.addEventListener("click", () => renderTitanic(parseInt(btn.dataset.tdepth, 10)));
    });
    renderTitanic(2);

    // Live 1D CART Regression Tree on Drug Dosage
    const pts = DATA.drugData;

    function fitCart1D(arr, maxDepth, depth = 0) {
      const n = arr.length;
      const mean = arr.reduce((s, p) => s + p.y, 0) / n;
      const mse = arr.reduce((s, p) => s + (p.y - mean) ** 2, 0) / n;
      if (depth >= maxDepth || n <= 2 || mse < 1e-6) {
        return { leaf: true, mean, n, mse, xMin: arr[0].x, xMax: arr[n - 1].x };
      }
      let bestSplit = null, bestLoss = Infinity;
      for (let i = 1; i < n; i++) {
        if (arr[i].x === arr[i - 1].x) continue;
        const L = arr.slice(0, i), R = arr.slice(i);
        const mL = L.reduce((s, p) => s + p.y, 0) / L.length;
        const mR = R.reduce((s, p) => s + p.y, 0) / R.length;
        const sse = L.reduce((s, p) => s + (p.y - mL) ** 2, 0) + R.reduce((s, p) => s + (p.y - mR) ** 2, 0);
        if (sse < bestLoss) {
          bestLoss = sse;
          bestSplit = { thr: (arr[i - 1].x + arr[i].x) / 2, L, R };
        }
      }
      if (!bestSplit) return { leaf: true, mean, n, mse, xMin: arr[0].x, xMax: arr[n - 1].x };
      return {
        leaf: false,
        thr: bestSplit.thr,
        n,
        mse,
        left: fitCart1D(bestSplit.L, maxDepth, depth + 1),
        right: fitCart1D(bestSplit.R, maxDepth, depth + 1)
      };
    }

    function predictCart1D(node, x) {
      if (node.leaf) return node.mean;
      return x <= node.thr ? predictCart1D(node.left, x) : predictCart1D(node.right, x);
    }

    function collectLeaves(node, out = []) {
      if (node.leaf) out.push(node);
      else { collectLeaves(node.left, out); collectLeaves(node.right, out); }
      return out;
    }

    function toCartDisplay(node) {
      if (node.leaf) {
        return { leaf: true, title: `ŷ = ${fmt(node.mean, 1)}`, sub: `n=${node.n} · mse=${fmt(node.mse, 1)}` };
      }
      return {
        leaf: false,
        title: `dosage <= ${node.thr}`,
        sub: `n=${node.n} · mse=${fmt(node.mse, 1)}`,
        left: toCartDisplay(node.left),
        right: toCartDisplay(node.right)
      };
    }

    function renderDrug(depth) {
      document.querySelectorAll("[data-ddepth]").forEach((b) => b.classList.toggle("on", b.dataset.ddepth === String(depth)));
      const tree = fitCart1D(pts, depth);
      const leaves = collectLeaves(tree);
      const totalMse = pts.reduce((s, p) => s + (p.y - predictCart1D(tree, p.x)) ** 2, 0) / pts.length;

      document.getElementById("drug-depth").textContent = depth;
      document.getElementById("drug-leaves").textContent = String(leaves.length);
      document.getElementById("drug-mse").textContent = fmt(totalMse, 2);

      // Scatter + Step plot SVG
      const W = 680, H = 250, pad = { l: 48, r: 18, t: 18, b: 36 };
      const pw = W - pad.l - pad.r, ph = H - pad.t - pad.b;
      const xOf = (x) => pad.l + ((x - 1) / 39) * pw;
      const yOf = (y) => pad.t + (1 - Math.max(-5, Math.min(110, y)) / 110) * ph;

      let grid = "";
      [0, 25, 50, 75, 100].forEach((v) => {
        const y = yOf(v);
        grid += `<line x1="${pad.l}" y1="${y}" x2="${W - pad.r}" y2="${y}" stroke="var(--line)" stroke-width="1"/>`;
        grid += `<text x="${pad.l - 8}" y="${y + 4}" text-anchor="end" font-family="var(--font-mono)" font-size="10.5" fill="var(--muted)">${v}</text>`;
      });
      [1, 10, 20, 30, 40].forEach((x) => {
        const cx = xOf(x);
        grid += `<text x="${cx}" y="${H - 12}" text-anchor="middle" font-family="var(--font-mono)" font-size="10.5" fill="var(--muted)">${x}</text>`;
      });

      // Step curve across x=1..40
      let stepPath = "";
      leaves.forEach((lf, idx) => {
        const x1 = xOf(Math.max(1, lf.xMin - 0.45));
        const x2 = xOf(Math.min(40, lf.xMax + 0.45));
        const y = yOf(lf.mean);
        if (idx === 0) stepPath += `M ${x1} ${y} L ${x2} ${y}`;
        else stepPath += ` L ${x1} ${y} L ${x2} ${y}`;
      });

      const dots = pts.map((p) =>
        `<circle cx="${xOf(p.x)}" cy="${yOf(p.y)}" r="4" fill="var(--accent)" opacity="0.85"/>`
      ).join("");

      document.getElementById("drug-chart-svg").innerHTML = `<svg viewBox="0 0 ${W} ${H}">
        ${grid}
        <path d="${stepPath}" fill="none" stroke="var(--critic)" stroke-width="3"/>
        ${dots}
        <text x="${W / 2}" y="${H - 1}" text-anchor="middle" font-family="var(--font-mono)" font-size="10.5" fill="var(--muted)">drug_dosage (green line = regression tree step prediction)</text>
      </svg>`;

      if (depth <= 3) {
        document.getElementById("drug-tree-svg").innerHTML = renderBinaryTreeSVG(toCartDisplay(tree), {
          width: depth === 3 ? 820 : 680, levelH: 76, boxW: depth === 3 ? 102 : 142, boxH: 44, leftLabel: "≤", rightLabel: ">"
        });
      } else {
        document.getElementById("drug-tree-svg").innerHTML = `<p style="font-family:var(--font-mono);font-size:12.5px;color:var(--muted);margin:0;">At depth ${depth} the tree has ${leaves.length} leaves — watch the step function above snap tightly onto every plateau (and start fitting noise inside them).</p>`;
      }

      document.getElementById("drug-readout").innerHTML =
        depth === 1 ? `Depth 1 only gets <b>2 horizontal steps</b> (MSE = ${fmt(totalMse, 1)}) — high bias: it can't isolate the central peak at dosage 16–25.`
        : depth === 2 ? `Depth 2 (your notebook) isolates the 100% peak with <b>4 plateaus</b> (MSE drops sharply to <b>${fmt(totalMse, 1)}</b>).`
        : depth === 3 ? `Depth 3 resolves all 5 regimes (0 → 10 → 100 → 40 → 0), bringing MSE down to <b>${fmt(totalMse, 2)}</b>.`
        : `Depth ${depth} creates <b>${leaves.length} constant steps</b> (MSE = <b>${fmt(totalMse, 2)}</b>) — beyond depth 3 it begins chasing tiny random fluctuations inside each plateau.`;
    }

    document.querySelectorAll("[data-ddepth]").forEach((btn) => {
      btn.addEventListener("click", () => renderDrug(parseInt(btn.dataset.ddepth, 10)));
    });
    renderDrug(2);
  })();

  // ==================== LAB 5: BOSTON BIAS-VARIANCE ====================
  (function initBiasVariance() {
    const BV = DATA.bostonBV;
    let mode = "both";
    let selDepth = 6;

    function render() {
      document.querySelectorAll("[data-bvmode]").forEach((b) => b.classList.toggle("on", b.dataset.bvmode === mode));
      document.getElementById("bv-depth-out").textContent = selDepth;

      const dtPt = BV.dtCurve[selDepth - 1];
      const rfPt = BV.rfCurve[selDepth - 1];
      document.getElementById("bv-dt-train").textContent = fmt(dtPt.train, 2);
      document.getElementById("bv-dt-test").textContent = fmt(dtPt.test, 2);
      document.getElementById("bv-rf-train").textContent = fmt(rfPt.train, 2);
      document.getElementById("bv-rf-test").textContent = fmt(rfPt.test, 2);

      const W = 680, H = 280, pad = { l: 50, r: 22, t: 22, b: 38 };
      const pw = W - pad.l - pad.r, ph = H - pad.t - pad.b;
      const maxY = 55;
      const xOf = (d) => pad.l + ((d - 1) / 19) * pw;
      const yOf = (m) => pad.t + (1 - Math.min(maxY, m) / maxY) * ph;

      let grid = "";
      [0, 10, 20, 30, 40, 50].forEach((v) => {
        const y = yOf(v);
        grid += `<line x1="${pad.l}" y1="${y}" x2="${W - pad.r}" y2="${y}" stroke="var(--line)" stroke-width="1"/>`;
        grid += `<text x="${pad.l - 8}" y="${y + 4}" text-anchor="end" font-family="var(--font-mono)" font-size="10.5" fill="var(--muted)">${v}</text>`;
      });
      [1, 5, 10, 15, 20].forEach((d) => {
        grid += `<text x="${xOf(d)}" y="${H - 14}" text-anchor="middle" font-family="var(--font-mono)" font-size="10.5" fill="var(--muted)">${d}</text>`;
      });

      const poly = (arr, key, color, dash = "") => {
        const pts = arr.map((r) => `${xOf(r.depth)},${yOf(r[key])}`).join(" ");
        return `<polyline points="${pts}" fill="none" stroke="${color}" stroke-width="2.4" ${dash ? `stroke-dasharray="${dash}"` : ""}/>`;
      };

      let lines = "";
      if (mode === "dt" || mode === "both") {
        lines += poly(BV.dtCurve, "train", "var(--warn)", "5 4");
        lines += poly(BV.dtCurve, "test", "var(--warn)");
      }
      if (mode === "rf" || mode === "both") {
        lines += poly(BV.rfCurve, "train", "var(--critic)", "5 4");
        lines += poly(BV.rfCurve, "test", "var(--critic)");
      }

      const sx = xOf(selDepth);
      let markers = `<line x1="${sx}" y1="${pad.t}" x2="${sx}" y2="${H - pad.b}" stroke="var(--accent)" stroke-dasharray="3 3" stroke-width="1.5"/>`;
      if (mode === "dt" || mode === "both") {
        markers += `<circle cx="${sx}" cy="${yOf(dtPt.train)}" r="4.5" fill="var(--surface)" stroke="var(--warn)" stroke-width="2"/>`;
        markers += `<circle cx="${sx}" cy="${yOf(dtPt.test)}" r="5.5" fill="var(--warn)"/>`;
      }
      if (mode === "rf" || mode === "both") {
        markers += `<circle cx="${sx}" cy="${yOf(rfPt.train)}" r="4.5" fill="var(--surface)" stroke="var(--critic)" stroke-width="2"/>`;
        markers += `<circle cx="${sx}" cy="${yOf(rfPt.test)}" r="5.5" fill="var(--critic)"/>`;
      }

      const legend = `
        <g font-family="var(--font-mono)" font-size="10.5">
          <line x1="${W - 210}" y1="16" x2="${W - 188}" y2="16" stroke="var(--warn)" stroke-width="2.4"/>
          <text x="${W - 182}" y="20" fill="var(--fg)">DT test (dashed = train)</text>
          <line x1="${W - 210}" y1="33" x2="${W - 188}" y2="33" stroke="var(--critic)" stroke-width="2.4"/>
          <text x="${W - 182}" y="37" fill="var(--fg)">RF test (dashed = train)</text>
        </g>
      `;

      document.getElementById("bv-chart-svg").innerHTML = `<svg viewBox="0 0 ${W} ${H}">
        ${grid}${lines}${markers}${legend}
        <text x="${pad.l + 4}" y="${H - 2}" font-family="var(--font-mono)" font-size="10" fill="var(--muted)">← HIGH BIAS (underfit)</text>
        <text x="${W - pad.r - 4}" y="${H - 2}" text-anchor="end" font-family="var(--font-mono)" font-size="10" fill="var(--muted)">HIGH VARIANCE (memorization) →</text>
      </svg>`;

      const regime = selDepth <= 2
        ? "<b>High bias (underfitting):</b> both train and test errors are high — the tree is too shallow to capture housing patterns."
        : selDepth <= 6
          ? `<b>Sweet spot for a single tree:</b> Decision Tree test MSE drops to <b>${fmt(dtPt.test, 2)}</b>, while Random Forest is already down to <b>${fmt(rfPt.test, 2)}</b>.`
          : `<b>High variance (memorization):</b> the single Decision Tree memorizes training houses (train MSE = <b>${fmt(dtPt.train, 2)}</b>, test MSE = <b>${fmt(dtPt.test, 2)}</b>). Averaging 100 bootstrap trees in the Random Forest holds test MSE flat around <b>${fmt(rfPt.test, 2)}</b>.`;
      document.getElementById("bv-readout").innerHTML = regime;
    }

    document.getElementById("bv-depth-slider").addEventListener("input", (e) => {
      selDepth = parseInt(e.target.value, 10);
      render();
    });
    document.querySelectorAll("[data-bvmode]").forEach((b) => {
      b.addEventListener("click", () => { mode = b.dataset.bvmode; render(); });
    });
    render();
  })();

  // ==================== LAB 6: BOOTSTRAP 63.2% & TITANIC RF ====================
  (function initBootstrapLab() {
    const N = 100;
    const gridEl = document.getElementById("bag-grid");
    let totalBags = 0;
    let sumUniqueFrac = 0;
    let counts = new Array(N).fill(0);

    function drawOneBag() {
      counts = new Array(N).fill(0);
      for (let i = 0; i < N; i++) {
        counts[Math.floor(Math.random() * N)]++;
      }
      const unique = counts.filter((c) => c > 0).length;
      totalBags++;
      sumUniqueFrac += unique / N;
      return unique;
    }

    function render(lastUnique) {
      gridEl.innerHTML = counts.map((c, idx) => {
        const cls = c === 0 ? "c0" : c === 1 ? "c1" : c === 2 ? "c2" : "c3";
        return `<div class="bag-cell ${cls}" title="Row #${idx + 1}: drawn ${c}×">${c}×</div>`;
      }).join("");
      const oob = N - lastUnique;
      const avg = totalBags > 0 ? (sumUniqueFrac / totalBags) * 100 : 0;
      document.getElementById("bag-unique").textContent = `${lastUnique} / ${N} (${lastUnique}%)`;
      document.getElementById("bag-oob").textContent = `${oob} / ${N} (${oob}%)`;
      document.getElementById("bag-avg").textContent = totalBags > 0 ? `${avg.toFixed(2)}% (${totalBags} bags)` : "—";
      document.getElementById("bag-readout").innerHTML =
        `In this bag, <b>${lastUnique}</b> unique rows trained the tree while <b>${oob}</b> rows were left out-of-bag (0×). Across <b>${totalBags}</b> bootstrap draws, the empirical coverage is <b>${avg.toFixed(2)}%</b> vs. theoretical <b>63.21%</b>.`;
    }

    document.getElementById("bag-draw-btn").addEventListener("click", () => render(drawOneBag()));
    document.getElementById("bag-500-btn").addEventListener("click", () => {
      let last = 0;
      for (let i = 0; i < 500; i++) last = drawOneBag();
      render(last);
    });
    document.getElementById("bag-reset-btn").addEventListener("click", () => {
      totalBags = 0; sumUniqueFrac = 0;
      render(drawOneBag());
    });
    render(drawOneBag());

    // Titanic RF feature importances bar chart
    const imps = DATA.titanicRF.importances;
    const W = 680, rowH = 30, H = imps.length * rowH + 28;
    const maxImp = Math.max(...imps.map((d) => d.importance));
    const bars = imps.map((d, i) => {
      const y = 14 + i * rowH;
      const bw = (d.importance / maxImp) * 440;
      return `
        <text x="92" y="${y + 16}" text-anchor="end" font-family="var(--font-mono)" font-size="12" fill="var(--fg)">${esc(d.feature)}</text>
        <rect x="104" y="${y + 4}" width="${bw}" height="18" rx="4" fill="var(--critic)" opacity="0.82"/>
        <text x="${112 + bw}" y="${y + 17}" font-family="var(--font-mono)" font-size="11.5" fill="var(--muted)">${(d.importance * 100).toFixed(1)}%</text>
      `;
    }).join("");
    document.getElementById("rf-imp-svg").innerHTML = `<svg viewBox="0 0 ${W} ${H}">${bars}</svg>`;
  })();

  // ==================== SHARED CLUSTER BADGE COLORS ====================
  const CLUSTER_COLORS = [
    { bg: "var(--band-0-soft)", fg: "var(--band-0)" },
    { bg: "var(--band-1-soft)", fg: "var(--band-1)" },
    { bg: "var(--band-2-soft)", fg: "var(--band-2)" },
    { bg: "var(--band-3-soft)", fg: "var(--band-3)" },
    { bg: "var(--band-4-soft)", fg: "var(--band-4)" },
    { bg: "var(--band-5-soft)", fg: "var(--band-5)" },
    { bg: "var(--warn-soft)", fg: "var(--warn)" },
    { bg: "var(--critic-soft)", fg: "var(--critic)" }
  ];

  function clusterPill(cid) {
    const c = CLUSTER_COLORS[cid % CLUSTER_COLORS.length];
    return `<span class="cluster-pill" style="background:${c.bg};color:${c.fg}">Leaf ${cid}</span>`;
  }

  function gradBarHtml(val, maxAbs) {
    const pct = Math.min(100, (Math.abs(val) / Math.max(1e-6, maxAbs)) * 100);
    const col = val >= 0 ? "rgba(214,95,95,0.28)" : "rgba(95,186,125,0.28)";
    const dir = val >= 0 ? "to left" : "to right";
    return `<span class="grad-bar-bg" style="background:linear-gradient(${dir}, ${col} ${pct.toFixed(0)}%, transparent ${pct.toFixed(0)}%)">${val >= 0 ? "+" : ""}${fmt(val, 3)}</span>`;
  }

  // ==================== LAB 7: 7-STEP GBM REGRESSION ====================
  (function initGbmRegLab() {
    const REG = DATA.gbmReg;
    let treeIdx = 1;
    let step = 7;
    let selectedRowIdx = 0; // row 0 in Boston Housing
    let lrPreview = 0.10;

    const STEP_NOTES = {
      1: "<b>Step 1 · Ask for an initial prediction:</b> before building any tree, what single number would we predict for every house?",
      2: "<b>Step 2 · Set the constant baseline:</b> minimizing MSE across all 506 houses yields the mean price <b>22.5328</b> (<code>Linear_0</code>).",
      3: "<b>Step 3 · Per-row gradients:</b> visit EACH row independently and compute the partial derivative of squared error <code>∂L/∂ŷ = 2(ŷ − Price)</code> via PyTorch autograd.",
      4: "<b>Step 4 · Fit a regression tree to the gradients:</b> rows whose predictions affect the loss similarly are grouped into the same leaf cluster (<code>Clusters</code>).",
      5: "<b>Step 5 · Sort rows by cluster / leaf ID:</b> sorting makes it obvious that each leaf gathers houses with similar gradients.",
      6: "<b>Step 6 · Optimize one scalar delta per cluster:</b> for EACH leaf independently, PyTorch Adam finds the single additive margin <code>Leaf_Prediction</code> that minimizes that cluster's MSE.",
      7: "<b>Step 7 · Update predictions linearly:</b> <code>Linear_new = Linear_prev + η × Leaf_Prediction</code> (with <code>η = 0.1</code>), then repeat for the next tree."
    };

    const treePills = document.getElementById("reg-tree-pills");
    treePills.innerHTML = [1, 2, 3, 4, 5].map((t) =>
      `<button type="button" class="pill-btn${t === treeIdx ? " on" : ""}" data-rtree="${t}">Tree ${t}</button>`
    ).join("");
    treePills.querySelectorAll("[data-rtree]").forEach((b) => {
      b.addEventListener("click", () => {
        treeIdx = parseInt(b.dataset.rtree, 10);
        render();
      });
    });

    const stepBar = document.getElementById("reg-step-bar");
    stepBar.innerHTML = [1, 2, 3, 4, 5, 6, 7].map((s) =>
      `<button type="button" class="step-btn${s === step ? " primary" : ""}" data-rstep="${s}">Step ${s}</button>`
    ).join("");
    stepBar.querySelectorAll("[data-rstep]").forEach((b) => {
      b.addEventListener("click", () => {
        step = parseInt(b.dataset.rstep, 10);
        render();
      });
    });

    function renderStep3Svg(row, prevCol, gradCol) {
      const yTrue = row.Price;
      const yHat = row[prevCol];
      const grad = row[gradCol];
      const span = Math.max(8, Math.abs(yHat - yTrue) * 1.8);
      const lo = yTrue - span, hi = yTrue + span;
      const W = 340, H = 195, pad = { l: 42, r: 16, t: 16, b: 30 };
      const pw = W - pad.l - pad.r, ph = H - pad.t - pad.b;
      const maxL = Math.max(25, span * span);
      const xOf = (v) => pad.l + ((v - lo) / (hi - lo)) * pw;
      const yOf = (l) => pad.t + (1 - Math.min(maxL, l) / maxL) * ph;

      const pts = [];
      for (let i = 0; i <= 60; i++) {
        const v = lo + (hi - lo) * (i / 60);
        pts.push(`${xOf(v)},${yOf((v - yTrue) ** 2)}`);
      }
      const curL = (yHat - yTrue) ** 2;
      const dTangent = span * 0.35;
      const t1x = yHat - dTangent, t1y = curL + grad * (-dTangent);
      const t2x = yHat + dTangent, t2y = curL + grad * (dTangent);

      document.getElementById("reg-s3-title").textContent = `Row ${row.idx} (Price = ${row.Price})`;
      document.getElementById("reg-s3-svg").innerHTML = `<svg viewBox="0 0 ${W} ${H}">
        <line x1="${pad.l}" y1="${H - pad.b}" x2="${W - pad.r}" y2="${H - pad.b}" stroke="var(--line)"/>
        <line x1="${xOf(yTrue)}" y1="${pad.t}" x2="${xOf(yTrue)}" y2="${H - pad.b}" stroke="var(--critic)" stroke-dasharray="4 3"/>
        <polyline points="${pts.join(" ")}" fill="none" stroke="var(--accent)" stroke-width="2.2"/>
        <line x1="${xOf(t1x)}" y1="${yOf(t1y)}" x2="${xOf(t2x)}" y2="${yOf(t2y)}" stroke="var(--warn)" stroke-width="2.2"/>
        <circle cx="${xOf(yHat)}" cy="${yOf(curL)}" r="5" fill="var(--warn)"/>
        <text x="${xOf(yTrue)}" y="${H - 10}" text-anchor="middle" font-family="var(--font-mono)" font-size="10" fill="var(--critic)">y=${yTrue}</text>
        <text x="${xOf(yHat)}" y="${Math.max(14, yOf(curL) - 8)}" text-anchor="middle" font-family="var(--font-mono)" font-size="10" fill="var(--warn)">ŷ=${fmt(yHat, 2)}</text>
      </svg>`;
      document.getElementById("reg-s3-text").innerHTML =
        `Loss (${row.Price} − ${fmt(yHat, 2)})² = <b>${fmt(curL, 2)}</b>. Tangent slope: <b>∂L/∂ŷ = 2(${fmt(yHat, 2)} − ${row.Price}) = ${grad >= 0 ? "+" : ""}${fmt(grad, 3)}</b>. ${grad < 0 ? "Negative slope → increasing ŷ reduces loss." : "Positive slope → decreasing ŷ reduces loss."}`;
    }

    function renderStep6Svg(clusterId) {
      const cstat = REG.clusterStats[String(treeIdx)].find((c) => c.cluster === clusterId) || REG.clusterStats[String(treeIdx)][0];
      const opt = cstat.optDelta;
      const residuals = cstat.allResiduals;
      const span = Math.max(12, Math.abs(opt) * 1.4);
      const lo = opt - span, hi = opt + span;

      const evalMse = (delta) => {
        let s = 0;
        for (let i = 0; i < residuals.length; i++) s += (residuals[i] - delta) ** 2;
        return s / residuals.length;
      };

      const xs = [], ys = [];
      for (let i = 0; i <= 50; i++) {
        const d = lo + (hi - lo) * (i / 50);
        xs.push(d);
        ys.push(evalMse(d));
      }
      const minY = Math.min(...ys), maxY = Math.max(...ys);
      const W = 340, H = 195, pad = { l: 44, r: 16, t: 16, b: 30 };
      const pw = W - pad.l - pad.r, ph = H - pad.t - pad.b;
      const xOf = (v) => pad.l + ((v - lo) / (hi - lo)) * pw;
      const yOf = (m) => pad.t + (1 - (m - minY * 0.9) / Math.max(1e-6, maxY - minY * 0.9)) * ph;

      const pts = xs.map((x, i) => `${xOf(x)},${yOf(ys[i])}`).join(" ");
      const optMse = evalMse(opt);

      document.getElementById("reg-s6-title").textContent = `Leaf ${cstat.cluster} (${cstat.count} of 506 houses)`;
      document.getElementById("reg-s6-svg").innerHTML = `<svg viewBox="0 0 ${W} ${H}">
        <line x1="${pad.l}" y1="${H - pad.b}" x2="${W - pad.r}" y2="${H - pad.b}" stroke="var(--line)"/>
        <line x1="${xOf(0)}" y1="${pad.t}" x2="${xOf(0)}" y2="${H - pad.b}" stroke="var(--muted)" stroke-dasharray="3 3" opacity="0.5"/>
        <line x1="${xOf(opt)}" y1="${pad.t}" x2="${xOf(opt)}" y2="${H - pad.b}" stroke="var(--critic)" stroke-dasharray="4 3"/>
        <polyline points="${pts}" fill="none" stroke="var(--frozen)" stroke-width="2.3"/>
        <circle cx="${xOf(opt)}" cy="${yOf(optMse)}" r="5.5" fill="var(--critic)"/>
        <text x="${xOf(opt)}" y="${H - 10}" text-anchor="middle" font-family="var(--font-mono)" font-size="10" fill="var(--critic)">δ*=${opt >= 0 ? "+" : ""}${fmt(opt, 2)}</text>
        <text x="${pad.l - 4}" y="${pad.t + 8}" text-anchor="end" font-family="var(--font-mono)" font-size="9.5" fill="var(--muted)">${fmt(maxY, 0)}</text>
        <text x="${pad.l - 4}" y="${H - pad.b}" text-anchor="end" font-family="var(--font-mono)" font-size="9.5" fill="var(--muted)">${fmt(minY, 0)}</text>
      </svg>`;
      document.getElementById("reg-s6-text").innerHTML =
        `Across all <b>${cstat.count} houses</b> in Leaf ${cstat.cluster}, Adam minimizes cluster MSE at scalar delta <b>δ* = ${opt >= 0 ? "+" : ""}${fmt(opt, 3)}</b> (reducing cluster MSE from ${fmt(evalMse(0), 1)} to ${fmt(optMse, 1)} if applied at η=1).`;
    }

    function render() {
      treePills.querySelectorAll("[data-rtree]").forEach((b) => b.classList.toggle("on", parseInt(b.dataset.rtree, 10) === treeIdx));
      stepBar.querySelectorAll("[data-rstep]").forEach((b) => b.classList.toggle("primary", parseInt(b.dataset.rstep, 10) === step));

      const prevCol = `Linear_${treeIdx - 1}`;
      const gradCol = `Gradients_${treeIdx - 1}_${treeIdx}`;
      const clusCol = `Clusters_${treeIdx}`;
      const leafCol = `Leaf_Prediction_${treeIdx}`;
      const nextCol = `Linear_${treeIdx}`;

      document.getElementById("reg-step-note").innerHTML =
        treeIdx === 1 ? STEP_NOTES[step]
        : `<b>Tree ${treeIdx} · Step ${step}:</b> same 7-step loop starting from <code>${prevCol}</code> → computing <code>${gradCol}</code> → clustering into <code>${clusCol}</code> → optimizing <code>${leafCol}</code> → updating to <code>${nextCol}</code>.`;

      document.getElementById("reg-metrics").innerHTML = `
        <div class="metric-card"><div class="metric-val accent">${fmt(REG.mseByTree[treeIdx - 1], 2)} → ${fmt(REG.mseByTree[treeIdx], 2)}</div><div class="metric-lbl">Train MSE (Tree ${treeIdx - 1} → Tree ${treeIdx})</div></div>
        <div class="metric-card"><div class="metric-val critic">${fmt(REG.mseByTree[5], 2)} vs ${fmt(REG.sklearnMse5, 2)}</div><div class="metric-lbl">5-Tree MSE: Custom vs sklearn</div></div>
        <div class="metric-card"><div class="metric-val frozen">${fmt(REG.maxDiffSklearn, 4)}</div><div class="metric-lbl">Max pred diff vs sklearn (506 rows)</div></div>
        <div class="metric-card"><div class="metric-val warn">${REG.clusterStats[String(treeIdx)].length} leaves</div><div class="metric-lbl">max_depth = ${REG.maxDepth}, η = ${REG.lr}</div></div>
      `;

      // Rows (sort by cluster on Steps 5-7)
      let rows = REG.rows.slice();
      if (step >= 5) rows.sort((a, b) => a[clusCol] - b[clusCol] || a.idx - b.idx);
      const maxAbsGrad = Math.max(...rows.map((r) => Math.abs(r[gradCol])));

      const cols = [
        { k: "idx", lbl: "Row" },
        { k: "RM", lbl: "RM" },
        { k: "LSTAT", lbl: "LSTAT" },
        { k: "CRIM", lbl: "CRIM" },
        { k: "Price", lbl: "Price (y)" },
        { k: "_prev", lbl: prevCol }
      ];
      if (step >= 3) cols.push({ k: gradCol, lbl: gradCol });
      if (step >= 4) cols.push({ k: clusCol, lbl: clusCol });
      if (step >= 6) cols.push({ k: leafCol, lbl: leafCol });
      if (step >= 7) cols.push({ k: nextCol, lbl: nextCol });

      const thead = `<thead><tr>${cols.map((c) => `<th>${esc(c.lbl)}</th>`).join("")}</tr></thead>`;
      const tbody = rows.map((r) => {
        const isSel = r.idx === selectedRowIdx;
        const tds = cols.map((c) => {
          if (c.k === "idx") return `<td>#${r.idx}</td>`;
          if (c.k === "Price") return `<td class="col-target">${fmt(r.Price, 1)}</td>`;
          if (c.k === "_prev") {
            if (step === 1 && treeIdx === 1) return `<td class="unknown">???</td>`;
            return `<td style="background:var(--accent-soft)">${fmt(r[prevCol], 3)}</td>`;
          }
          if (c.k === gradCol) return `<td class="col-grad">${gradBarHtml(r[gradCol], maxAbsGrad)}</td>`;
          if (c.k === clusCol) return `<td>${clusterPill(r[clusCol])}</td>`;
          if (c.k === leafCol) return `<td style="background:var(--frozen-soft)">${r[leafCol] >= 0 ? "+" : ""}${fmt(r[leafCol], 3)}</td>`;
          if (c.k === nextCol) return `<td style="background:var(--critic-soft);font-weight:600">${fmt(r[nextCol], 3)}</td>`;
          return `<td>${fmt(r[c.k], 2)}</td>`;
        }).join("");
        return `<tr class="${isSel ? "sel-row" : ""}" data-rrow="${r.idx}">${tds}</tr>`;
      }).join("");

      const tbl = document.getElementById("reg-table");
      tbl.innerHTML = thead + `<tbody>${tbody}</tbody>`;
      tbl.querySelectorAll("[data-rrow]").forEach((tr) => {
        tr.addEventListener("click", () => {
          selectedRowIdx = parseInt(tr.dataset.rrow, 10);
          render();
        });
      });

      const activeRow = REG.rows.find((r) => r.idx === selectedRowIdx) || REG.rows[0];
      renderStep3Svg(activeRow, prevCol, gradCol);
      renderStep6Svg(activeRow[clusCol]);

      const previewNew = activeRow[prevCol] + lrPreview * activeRow[leafCol];
      document.getElementById("reg-lr-lbl").textContent = `η = ${lrPreview.toFixed(2)}`;
      document.getElementById("reg-s7-text").innerHTML =
        `For <b>Row #${activeRow.idx}</b> (Price = ${activeRow.Price}): <code>${fmt(activeRow[prevCol], 3)} + ${lrPreview.toFixed(2)} × (${activeRow[leafCol] >= 0 ? "+" : ""}${fmt(activeRow[leafCol], 3)}) = <b>${fmt(previewNew, 3)}</b></code>. At the notebook's <code>η = 0.10</code>, MSE across all 506 houses drops steadily: <b>${REG.mseByTree.map((m, i) => `T${i}: ${fmt(m, 1)}`).join(" → ")}</b>.`;
    }

    document.getElementById("reg-lr-slider").addEventListener("input", (e) => {
      lrPreview = parseFloat(e.target.value);
      render();
    });

    render();
  })();

  // ==================== LAB 8: LINKED PROBABILITY <-> LOG-ODDS ====================
  (function initLogOddsLab() {
    let curZ = -0.636;

    function drawDual() {
      const p = sigmoid(curZ);
      document.getElementById("lo-z-slider").value = curZ;
      document.getElementById("lo-z-out").textContent = fmt(curZ, 3);
      document.getElementById("lo-p-out").textContent = fmt(p, 4);

      const W = 330, H = 205, pad = { l: 42, r: 16, t: 16, b: 30 };
      const pw = W - pad.l - pad.r, ph = H - pad.t - pad.b;
      const xOf = (z) => pad.l + ((z + 8) / 16) * pw;
      const yProb = (pv) => pad.t + (1 - pv) * ph;
      const yLog = (zv) => pad.t + (1 - (zv + 8) / 16) * ph;

      const zs = [];
      for (let z = -8; z <= 8.001; z += 0.25) zs.push(z);
      const probPts = zs.map((z) => `${xOf(z)},${yProb(sigmoid(z))}`).join(" ");
      const logPts = zs.map((z) => `${xOf(z)},${yLog(z)}`).join(" ");

      const cx = xOf(curZ);
      const cyP = yProb(p);
      const cyL = yLog(curZ);

      const probSvg = `<svg viewBox="0 0 ${W} ${H}" data-lo-svg="1" style="cursor:crosshair">
        ${[0, 0.25, 0.5, 0.75, 1].map((v) => `<line x1="${pad.l}" y1="${yProb(v)}" x2="${W - pad.r}" y2="${yProb(v)}" stroke="var(--line)"/><text x="${pad.l - 6}" y="${yProb(v) + 4}" text-anchor="end" font-family="var(--font-mono)" font-size="9.5" fill="var(--muted)">${v.toFixed(2)}</text>`).join("")}
        <line x1="${cx}" y1="${pad.t}" x2="${cx}" y2="${H - pad.b}" stroke="var(--accent)" stroke-dasharray="3 3"/>
        <line x1="${pad.l}" y1="${cyP}" x2="${cx}" y2="${cyP}" stroke="var(--critic)" stroke-dasharray="3 3"/>
        <polyline points="${probPts}" fill="none" stroke="var(--critic)" stroke-width="2.5"/>
        <circle cx="${cx}" cy="${cyP}" r="6" fill="var(--accent)" stroke="var(--surface)" stroke-width="2"/>
        <text x="${cx}" y="${H - 10}" text-anchor="middle" font-family="var(--font-mono)" font-size="10" fill="var(--accent)">z=${fmt(curZ, 2)}</text>
      </svg>`;

      const logSvg = `<svg viewBox="0 0 ${W} ${H}" data-lo-svg="1" style="cursor:crosshair">
        ${[-8, -4, 0, 4, 8].map((v) => `<line x1="${pad.l}" y1="${yLog(v)}" x2="${W - pad.r}" y2="${yLog(v)}" stroke="var(--line)"/><text x="${pad.l - 6}" y="${yLog(v) + 4}" text-anchor="end" font-family="var(--font-mono)" font-size="9.5" fill="var(--muted)">${v}</text>`).join("")}
        <line x1="${cx}" y1="${pad.t}" x2="${cx}" y2="${H - pad.b}" stroke="var(--accent)" stroke-dasharray="3 3"/>
        <line x1="${pad.l}" y1="${cyL}" x2="${cx}" y2="${cyL}" stroke="var(--frozen)" stroke-dasharray="3 3"/>
        <polyline points="${logPts}" fill="none" stroke="var(--frozen)" stroke-width="2.5"/>
        <circle cx="${cx}" cy="${cyL}" r="6" fill="var(--accent)" stroke="var(--surface)" stroke-width="2"/>
        <text x="${cx}" y="${H - 10}" text-anchor="middle" font-family="var(--font-mono)" font-size="10" fill="var(--accent)">z=${fmt(curZ, 2)}</text>
      </svg>`;

      const pBox = document.getElementById("lo-prob-svg");
      const lBox = document.getElementById("lo-logodds-svg");
      pBox.innerHTML = probSvg;
      lBox.innerHTML = logSvg;

      [pBox, lBox].forEach((box) => {
        const svg = box.querySelector("svg");
        const onMove = (e) => {
          const rect = svg.getBoundingClientRect();
          const rx = ((e.clientX - rect.left) / rect.width) * W;
          const z = Math.max(-8, Math.min(8, ((rx - pad.l) / pw) * 16 - 8));
          curZ = Math.round(z * 20) / 20;
          drawDual();
        };
        svg.addEventListener("pointermove", (e) => { if (e.buttons === 1 || e.pointerType === "mouse") onMove(e); });
        svg.addEventListener("click", onMove);
      });

      const pNext = sigmoid(curZ + 1);
      document.getElementById("lo-readout").innerHTML =
        `At log-odds <b>z = ${fmt(curZ, 3)}</b>, probability is <b>p = ${fmt(p, 4)}</b> (odds = <b>${fmt(p / Math.max(1e-9, 1 - p), 3)}</b>). Adding a linear step <b>+1.0</b> in log-odds moves probability by <b>+${fmt(pNext - p, 4)}</b> (to ${fmt(pNext, 4)}) — huge near z=0, gentle near the tails, and never breaking out of (0, 1).`;
    }

    document.getElementById("lo-z-slider").addEventListener("input", (e) => { curZ = parseFloat(e.target.value); drawDual(); });
    document.getElementById("lo-step-plus").addEventListener("click", () => { curZ = Math.min(8, curZ + 1); drawDual(); });
    document.getElementById("lo-step-minus").addEventListener("click", () => { curZ = Math.max(-8, curZ - 1); drawDual(); });
    document.getElementById("lo-init-btn").addEventListener("click", () => { curZ = -0.636; drawDual(); });
    drawDual();
  })();

  // ==================== LAB 9: 7-STEP GBM CLASSIFICATION ====================
  (function initGbmClfLab() {
    const CLF = DATA.gbmClf;
    let treeIdx = 1;
    let step = 7;
    let selectedRowIdx = 0;

    const STEP_NOTES = {
      1: "<b>Step 1 · Ask for an initial log-odds / probability:</b> before any tree, what single log-odds minimizes binary cross-entropy across all 156 passengers?",
      2: "<b>Step 2 · Set initial log-odds &amp; probability:</b> <code>Logodds_0 = −0.6360</code> ↔ <code>Probs_0 = 0.3462</code> (exact dataset survival ratio 54/156).",
      3: "<b>Step 3 · Per-row BCE gradients:</b> visit EACH row independently and compute <code>∂BCE/∂z = σ(z) − y</code> via PyTorch autograd (notice: <code>+0.346</code> when Survived=0, <code>−0.654</code> when Survived=1).",
      4: "<b>Step 4 · Cluster rows by gradient:</b> fit a <code>DecisionTreeRegressor</code> to the gradients so passengers with similar loss sensitivity land in the same leaf.",
      5: "<b>Step 5 · Sort by cluster / leaf ID:</b> inspect how each leaf groups passengers with similar survival patterns and gradients.",
      6: "<b>Step 6 · Optimize one scalar log-odds delta per leaf:</b> PyTorch Adam finds the single <code>Leaf_Prediction</code> added in log-odds space that minimizes that cluster's binary cross-entropy.",
      7: "<b>Step 7 · Linear update in log-odds, sigmoid to probability:</b> <code>Logodds_1 = Logodds_0 + η × Leaf_Prediction_1</code>, then <code>Probs_1 = σ(Logodds_1)</code>."
    };

    const treePills = document.getElementById("clf-tree-pills");
    treePills.innerHTML = [1, 2, 3].map((t) =>
      `<button type="button" class="pill-btn${t === treeIdx ? " on" : ""}" data-ctree="${t}">Tree ${t}</button>`
    ).join("");
    treePills.querySelectorAll("[data-ctree]").forEach((b) => {
      b.addEventListener("click", () => { treeIdx = parseInt(b.dataset.ctree, 10); render(); });
    });

    const stepBar = document.getElementById("clf-step-bar");
    stepBar.innerHTML = [1, 2, 3, 4, 5, 6, 7].map((s) =>
      `<button type="button" class="step-btn${s === step ? " primary" : ""}" data-cstep="${s}">Step ${s}</button>`
    ).join("");
    stepBar.querySelectorAll("[data-cstep]").forEach((b) => {
      b.addEventListener("click", () => { step = parseInt(b.dataset.cstep, 10); render(); });
    });

    function renderStep3Svg(row, prevLoCol, gradCol) {
      const zCur = row[prevLoCol];
      const y = row.Survived;
      const g = row[gradCol];
      const lo = zCur - 4, hi = zCur + 4;
      const W = 340, H = 195, pad = { l: 42, r: 16, t: 16, b: 30 };
      const pw = W - pad.l - pad.r, ph = H - pad.t - pad.b;

      const xs = [], ys = [];
      for (let i = 0; i <= 60; i++) {
        const z = lo + (hi - lo) * (i / 60);
        xs.push(z);
        ys.push(bce(z, y));
      }
      const maxL = Math.max(3, Math.max(...ys));
      const xOf = (z) => pad.l + ((z - lo) / (hi - lo)) * pw;
      const yOf = (l) => pad.t + (1 - Math.min(maxL, l) / maxL) * ph;

      const curL = bce(zCur, y);
      const t1 = zCur - 1.4, t2 = zCur + 1.4;
      document.getElementById("clf-s3-title").textContent = `Row #${row.idx} (Survived = ${y})`;
      document.getElementById("clf-s3-svg").innerHTML = `<svg viewBox="0 0 ${W} ${H}">
        <line x1="${pad.l}" y1="${H - pad.b}" x2="${W - pad.r}" y2="${H - pad.b}" stroke="var(--line)"/>
        <polyline points="${xs.map((x, i) => `${xOf(x)},${yOf(ys[i])}`).join(" ")}" fill="none" stroke="var(--accent)" stroke-width="2.2"/>
        <line x1="${xOf(t1)}" y1="${yOf(curL + g * (t1 - zCur))}" x2="${xOf(t2)}" y2="${yOf(curL + g * (t2 - zCur))}" stroke="var(--warn)" stroke-width="2.2"/>
        <circle cx="${xOf(zCur)}" cy="${yOf(curL)}" r="5" fill="var(--warn)"/>
        <text x="${xOf(zCur)}" y="${H - 10}" text-anchor="middle" font-family="var(--font-mono)" font-size="10" fill="var(--warn)">z=${fmt(zCur, 2)}</text>
      </svg>`;
      document.getElementById("clf-s3-text").innerHTML =
        `Current <code>z = ${fmt(zCur, 3)}</code> (<code>p = ${fmt(sigmoid(zCur), 3)}</code>), target <code>y = ${y}</code>. BCE gradient: <b>σ(z) − y = ${g >= 0 ? "+" : ""}${fmt(g, 4)}</b>.`;
    }

    function renderStep6Svg(clusterId) {
      const cstat = CLF.clusterStats[String(treeIdx)].find((c) => c.cluster === clusterId) || CLF.clusterStats[String(treeIdx)][0];
      const opt = cstat.optDelta;
      const lo = Math.min(-4, opt - 2.5), hi = Math.max(4, opt + 2.5);
      const evalBce = (delta) => {
        let s = 0;
        for (let i = 0; i < cstat.targets.length; i++) s += bce(cstat.prevLogodds[i] + delta, cstat.targets[i]);
        return s / cstat.targets.length;
      };
      const xs = [], ys = [];
      for (let i = 0; i <= 50; i++) {
        const d = lo + (hi - lo) * (i / 50);
        xs.push(d);
        ys.push(evalBce(d));
      }
      const minY = Math.min(...ys), maxY = Math.max(...ys);
      const W = 340, H = 195, pad = { l: 44, r: 16, t: 16, b: 30 };
      const pw = W - pad.l - pad.r, ph = H - pad.t - pad.b;
      const xOf = (v) => pad.l + ((v - lo) / (hi - lo)) * pw;
      const yOf = (m) => pad.t + (1 - (m - minY * 0.9) / Math.max(1e-6, maxY - minY * 0.9)) * ph;
      const optLoss = evalBce(opt);

      document.getElementById("clf-s6-title").textContent = `Leaf ${cstat.cluster} (${cstat.survivedCount}/${cstat.count} survived)`;
      document.getElementById("clf-s6-svg").innerHTML = `<svg viewBox="0 0 ${W} ${H}">
        <line x1="${pad.l}" y1="${H - pad.b}" x2="${W - pad.r}" y2="${H - pad.b}" stroke="var(--line)"/>
        <line x1="${xOf(0)}" y1="${pad.t}" x2="${xOf(0)}" y2="${H - pad.b}" stroke="var(--muted)" stroke-dasharray="3 3" opacity="0.5"/>
        <line x1="${xOf(opt)}" y1="${pad.t}" x2="${xOf(opt)}" y2="${H - pad.b}" stroke="var(--critic)" stroke-dasharray="4 3"/>
        <polyline points="${xs.map((x, i) => `${xOf(x)},${yOf(ys[i])}`).join(" ")}" fill="none" stroke="var(--frozen)" stroke-width="2.3"/>
        <circle cx="${xOf(opt)}" cy="${yOf(optLoss)}" r="5.5" fill="var(--critic)"/>
        <text x="${xOf(opt)}" y="${H - 10}" text-anchor="middle" font-family="var(--font-mono)" font-size="10" fill="var(--critic)">δ*=${opt >= 0 ? "+" : ""}${fmt(opt, 2)}</text>
      </svg>`;
      document.getElementById("clf-s6-text").innerHTML =
        `In Leaf ${cstat.cluster} (<b>${cstat.survivedCount} of ${cstat.count}</b> survived), PyTorch Adam finds optimal log-odds delta <b>δ* = ${opt >= 0 ? "+" : ""}${fmt(opt, 3)}</b>, cutting cluster BCE from ${fmt(evalBce(0), 3)} to ${fmt(optLoss, 3)}.`;
    }

    function render() {
      treePills.querySelectorAll("[data-ctree]").forEach((b) => b.classList.toggle("on", parseInt(b.dataset.ctree, 10) === treeIdx));
      stepBar.querySelectorAll("[data-cstep]").forEach((b) => b.classList.toggle("primary", parseInt(b.dataset.cstep, 10) === step));

      const prevLo = `Logodds_${treeIdx - 1}`;
      const prevPr = `Probs_${treeIdx - 1}`;
      const gradCol = `Gradients_${treeIdx - 1}_${treeIdx}`;
      const clusCol = `Clusters_${treeIdx}`;
      const leafCol = `Leaf_Prediction_${treeIdx}`;
      const nextLo = `Logodds_${treeIdx}`;
      const nextPr = `Probs_${treeIdx}`;

      document.getElementById("clf-step-note").innerHTML =
        treeIdx === 1 ? STEP_NOTES[step]
        : `<b>Tree ${treeIdx} · Step ${step}:</b> compute <code>${gradCol}</code> from <code>${prevLo}</code> → cluster into <code>${clusCol}</code> → optimize log-odds delta <code>${leafCol}</code> → update <code>${nextLo}</code> &amp; <code>${nextPr}</code>.`;

      document.getElementById("clf-metrics").innerHTML = `
        <div class="metric-card"><div class="metric-val accent">${fmt(CLF.bceByTree[treeIdx - 1], 4)} → ${fmt(CLF.bceByTree[treeIdx], 4)}</div><div class="metric-lbl">Binary cross-entropy (T${treeIdx - 1} → T${treeIdx})</div></div>
        <div class="metric-card"><div class="metric-val critic">${fmt(CLF.initialLogodds, 4)} / ${fmt(CLF.initialProb, 4)}</div><div class="metric-lbl">Initial Log-odds / Prob (54/156)</div></div>
        <div class="metric-card"><div class="metric-val frozen">${CLF.clusterStats[String(treeIdx)].length} leaves</div><div class="metric-lbl">max_depth = ${CLF.maxDepth}, η = ${CLF.lr}</div></div>
      `;

      let rows = CLF.rows.slice();
      if (step >= 5) rows.sort((a, b) => a[clusCol] - b[clusCol] || a.idx - b.idx);
      const maxAbsGrad = Math.max(...rows.map((r) => Math.abs(r[gradCol])));

      const cols = [
        { k: "idx", lbl: "Row" },
        { k: "Pclass", lbl: "Pclass" },
        { k: "Age", lbl: "Age" },
        { k: "Sex_male", lbl: "Sex_m" },
        { k: "Fare", lbl: "Fare" },
        { k: "Survived", lbl: "Survived" },
        { k: "_prevLo", lbl: prevLo },
        { k: "_prevPr", lbl: prevPr }
      ];
      if (step >= 3) cols.push({ k: gradCol, lbl: gradCol });
      if (step >= 4) cols.push({ k: clusCol, lbl: clusCol });
      if (step >= 6) cols.push({ k: leafCol, lbl: leafCol });
      if (step >= 7) { cols.push({ k: nextLo, lbl: nextLo }); cols.push({ k: nextPr, lbl: nextPr }); }

      const probTint = (p) => `rgba(13, 148, 136, ${(0.06 + p * 0.28).toFixed(2)})`;
      const logTint = (z) => `rgba(225, 29, 72, ${(0.06 + Math.min(1, Math.abs(z) / 3) * 0.20).toFixed(2)})`;

      const thead = `<thead><tr>${cols.map((c) => `<th>${esc(c.lbl)}</th>`).join("")}</tr></thead>`;
      const tbody = rows.map((r) => {
        const isSel = r.idx === selectedRowIdx;
        const tds = cols.map((c) => {
          if (c.k === "idx") return `<td>#${r.idx}</td>`;
          if (c.k === "Survived") return `<td class="col-target">${r.Survived}</td>`;
          if (c.k === "_prevLo") return (step === 1 && treeIdx === 1) ? `<td class="unknown">???</td>` : `<td style="background:${logTint(r[prevLo])}">${fmt(r[prevLo], 3)}</td>`;
          if (c.k === "_prevPr") return (step === 1 && treeIdx === 1) ? `<td class="unknown">???</td>` : `<td style="background:${probTint(r[prevPr])}">${fmt(r[prevPr], 3)}</td>`;
          if (c.k === gradCol) return `<td class="col-grad">${gradBarHtml(r[gradCol], maxAbsGrad)}</td>`;
          if (c.k === clusCol) return `<td>${clusterPill(r[clusCol])}</td>`;
          if (c.k === leafCol) return `<td style="background:var(--frozen-soft)">${r[leafCol] >= 0 ? "+" : ""}${fmt(r[leafCol], 3)}</td>`;
          if (c.k === nextLo) return `<td style="background:${logTint(r[nextLo])};font-weight:600">${fmt(r[nextLo], 3)}</td>`;
          if (c.k === nextPr) return `<td style="background:${probTint(r[nextPr])};font-weight:600">${fmt(r[nextPr], 3)}</td>`;
          return `<td>${c.k === "Fare" ? fmt(r[c.k], 1) : r[c.k]}</td>`;
        }).join("");
        return `<tr class="${isSel ? "sel-row" : ""}" data-crow="${r.idx}">${tds}</tr>`;
      }).join("");

      const tbl = document.getElementById("clf-table");
      tbl.innerHTML = thead + `<tbody>${tbody}</tbody>`;
      tbl.querySelectorAll("[data-crow]").forEach((tr) => {
        tr.addEventListener("click", () => { selectedRowIdx = parseInt(tr.dataset.crow, 10); render(); });
      });

      const activeRow = CLF.rows.find((r) => r.idx === selectedRowIdx) || CLF.rows[0];
      renderStep3Svg(activeRow, prevLo, gradCol);
      renderStep6Svg(activeRow[clusCol]);
    }

    render();
  })();

  // ==================== STEP 3.3: 6-BAND CODE <-> CONCEPT LINKER ====================
  (function initCodeLinker() {
    const lines = DATA.customGbmLines || [];
    const BANDS = [
      { band: 0, start: 41, end: 74 },   // LossFunctionMinimizer
      { band: 1, start: 92, end: 122 },  // ResidualsCalculator
      { band: 2, start: 126, end: 131 }, // fit_regression_tree_classifier_to_residuals
      { band: 3, start: 190, end: 200 }, // Initialization in fit()
      { band: 4, start: 201, end: 242 }, // Boosting loop in fit()
      { band: 5, start: 244, end: 257 }  // predict()
    ];

    function bandForLine(ln) {
      for (const b of BANDS) {
        if (ln >= b.start && ln <= b.end) return b.band;
      }
      return null;
    }

    const bodyEl = document.getElementById("gbm-code-body");
    const srcEl = document.getElementById("gbm-code-src");
    const mapEl = document.getElementById("gbm-code-map");

    bodyEl.innerHTML = lines.map((text, idx) => {
      const ln = idx + 1;
      const b = bandForLine(ln);
      const cls = b !== null ? `src-line band-${b}` : "src-line";
      const attr = b !== null ? ` data-band="${b}"` : "";
      return `<div class="${cls}"${attr} data-ln="${ln}"><span class="ln">${ln}</span><span class="tx">${esc(text || " ")}</span></div>`;
    }).join("");

    let pinnedBand = null;

    function applyFocus(band) {
      const active = band !== null ? String(band) : null;
      srcEl.classList.toggle("has-focus", active !== null);
      mapEl.classList.toggle("has-focus", active !== null);
      srcEl.querySelectorAll(".src-line").forEach((el) => {
        el.classList.toggle("is-focused", active !== null && el.getAttribute("data-band") === active);
      });
      mapEl.querySelectorAll("li").forEach((li) => {
        li.classList.toggle("is-focused", active !== null && li.getAttribute("data-band") === active);
      });
    }

    mapEl.querySelectorAll("li[data-band]").forEach((li) => {
      const b = li.getAttribute("data-band");
      li.addEventListener("mouseenter", () => { if (pinnedBand === null) applyFocus(b); });
      li.addEventListener("mouseleave", () => { if (pinnedBand === null) applyFocus(null); });
      li.addEventListener("click", (e) => {
        if (e.target.closest("a")) return;
        pinnedBand = pinnedBand === b ? null : b;
        applyFocus(pinnedBand);
        if (pinnedBand !== null) {
          const first = srcEl.querySelector(`.src-line[data-band="${pinnedBand}"]`);
          if (first) first.scrollIntoView({ behavior: "smooth", block: "center" });
        }
      });
    });

    srcEl.querySelectorAll(".src-line[data-band]").forEach((lineEl) => {
      const b = lineEl.getAttribute("data-band");
      lineEl.addEventListener("mouseenter", () => { if (pinnedBand === null) applyFocus(b); });
      lineEl.addEventListener("mouseleave", () => { if (pinnedBand === null) applyFocus(null); });
      lineEl.addEventListener("click", () => {
        pinnedBand = pinnedBand === b ? null : b;
        applyFocus(pinnedBand);
      });
    });
  })();

  // Initial route & KaTeX render
  handleRoute();
  tryRenderAllMath();
})();
