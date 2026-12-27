'use strict';

window.T2P_CHAPTERS = {
  theory: `
  <header class="prose-head">
    <p class="eyebrow">Mathematical Intuition · Part I to Part III</p>
    <h1>Score-Based Diffusion, from First Principles</h1>
    <p class="lead">
      How to fit a probability landscape without computing its normalising constant, why each data point acts like
      a negative electric charge, why empty space breaks naive sampling, and how Tweedie’s formula turns score
      estimation into ordinary denoising.
    </p>
  </header>

  <nav class="toc" id="toc-theory" aria-label="Score intuition contents">
    <h2>Contents</h2>
    <div class="toc-group">
      <b>Part I — Estimating the score from data</b>
      <a href="#s01"><i>01</i><span>We have samples, not a density. What is there to fit?</span></a>
      <a href="#s02"><i>02</i><span>The score is a direction field</span></a>
      <a href="#s03"><i>03</i><span>Fitting it without ever evaluating p — Hyvärinen’s objective</span></a>
      <a href="#s04"><i>04</i><span>Vote one: go level here</span></a>
      <a href="#s05"><i>05</i><span>Vote two: let the surrounding arrows converge here (the charge analogy)</span></a>
      <a href="#s06"><i>06</i><span>The two together: peak-like geometry, settled by compromise</span></a>
      <a href="#s07"><i>07</i><span>Reality check in high dimensions</span></a>
    </div>
    <div class="toc-group">
      <b>Part II — Trying to sample</b>
      <a href="#s08"><i>08</i><span>With only arrows, how do you draw a sample? Langevin dynamics</span></a>
      <a href="#s09"><i>09</i><span>Why it fails: the arrows are fiction where there is no data</span></a>
    </div>
    <div class="toc-group">
      <b>Part III — Noise, Tweedie’s formula, and the noise ladder</b>
      <a href="#s10"><i>10</i><span>Broaden the distribution until it covers the space</span></a>
      <a href="#s11"><i>11</i><span>Blur the hills — interactive two-hill explorer</span></a>
      <a href="#s12"><i>12</i><span>Tweedie: the blurred arrow points back at clean data</span></a>
      <a href="#s13"><i>13</i><span>The training loop, concretely</span></a>
      <a href="#s14"><i>14</i><span>Annealed Langevin: walk down the noise ladder</span></a>
      <a href="#s15"><i>15</i><span>The whole argument in nine steps</span></a>
    </div>
  </nav>

  <div class="part"><b>Part I — Estimating the score from data</b><span>from a pile of points to a field of arrows</span></div>

  <section class="sec" id="s01">
    <div class="rail">01<br>setup</div>
    <div class="body">
      <h2>We have samples, not a density. What is there to fit?</h2>
      <p>
        We hold a finite set of points \\(x_1, \\dots, x_n\\) drawn from an unknown density \\(p(x)\\), and want new
        points from the same distribution. One flexible way to model \\(p\\) is an energy model,
        \\(p(x) = e^{-E(x)} / Z\\), where the normalising constant \\(Z = \\int e^{-E(x)}\\,dx\\) is an intractable
        integral in high dimensions.
      </p>
      <p>Take the gradient of the log-density with respect to \\(x\\), and the obstruction disappears:</p>
      <div class="math-block">$$\\nabla_x \\log p(x) = \\nabla_x\\bigl(-E(x) - \\log Z\\bigr) = -\\nabla_x E(x) \\qquad (\\nabla_x \\log Z = 0)$$</div>
      <div class="key">
        The <strong>score</strong> tells us how probability changes locally, without ever needing \\(Z\\). For a smooth
        positive density on a connected domain, the exact score field determines \\(\\log p\\) up to an additive
        constant—and Part II shows it is also enough to drive a sampler.
      </div>
    </div>
  </section>

  <section class="sec" id="s02">
    <div class="rail">02<br>the object</div>
    <div class="body">
      <h2>The score is a direction field</h2>
      <div class="math-block">$$s(x) = \\nabla_x \\log p(x)$$</div>
      <p>
        At every point in data space, \\(s(x)\\) gives an arrow: the direction in which log-probability increases
        fastest, with a length saying how steeply. Around a Gaussian peak the arrows point inward and shrink toward the
        centre. A neural network whose output has the same shape as its input represents such a vector field directly.
      </p>
      <figure>
        <svg viewBox="0 0 700 210" role="img" aria-label="A vector field whose arrows converge inward toward a cluster of data points.">
          <g stroke="var(--accent)" stroke-width="2.2" fill="none" stroke-linecap="round">
            <path d="M250 42 l28 24"/><path d="M450 42 l-28 24"/>
            <path d="M240 168 l30 -22"/><path d="M460 168 l-30 -22"/>
            <path d="M190 105 l40 0"/><path d="M510 105 l-40 0"/>
            <path d="M350 28 l0 34"/><path d="M350 182 l0 -34"/>
          </g>
          <g fill="var(--accent)">
            <polygon points="281,69 269,67 275,57"/><polygon points="419,69 431,67 425,57"/>
            <polygon points="273,143 271,155 262,148"/><polygon points="427,143 429,155 438,148"/>
            <polygon points="234,105 222,111 222,99"/><polygon points="466,105 478,111 478,99"/>
            <polygon points="350,66 342,54 358,54"/><polygon points="350,144 342,156 358,156"/>
          </g>
          <g fill="var(--gold)" opacity=".85">
            <circle cx="350" cy="105" r="5"/><circle cx="332" cy="94" r="5"/><circle cx="366" cy="116" r="5"/>
            <circle cx="340" cy="120" r="5"/><circle cx="362" cy="92" r="5"/><circle cx="326" cy="110" r="5"/>
          </g>
          <text x="556" y="110" font-size="13" font-family="Inter,sans-serif" fill="var(--soft)">arrows ≡ ∇ log p</text>
        </svg>
        <figcaption>The score field around a cluster of data mass.</figcaption>
      </figure>
    </div>
  </section>

  <section class="sec" id="s03">
    <div class="rail">03<br>objective</div>
    <div class="body">
      <h2>Fitting it without ever evaluating \\(p\\)</h2>
      <p>
        We want \\(s_\\theta\\) to match \\(\\nabla \\log p\\), so the natural loss is half the squared error between
        them. At first glance it contains the very thing we do not have—but expanding the square and integrating by
        parts makes \\(\\nabla \\log p\\) vanish:
      </p>
      <div class="math-block">$$\\begin{aligned}
\\tfrac{1}{2}\\,\\mathbb{E}_p\\!\\left[\\|s_\\theta(x) - \\nabla \\log p(x)\\|^2\\right]
  &= \\tfrac{1}{2}\\,\\mathbb{E}_p\\!\\left[\\|s_\\theta(x)\\|^2\\right] - \\mathbb{E}_p\\!\\left[s_\\theta(x) \\cdot \\nabla \\log p(x)\\right] + \\text{const} \\\\
J(\\theta) &= \\mathbb{E}_p\\!\\left[\\tfrac{1}{2}\\|s_\\theta(x)\\|^2 + \\operatorname{tr}\\bigl(\\nabla s_\\theta(x)\\bigr)\\right] \\qquad \\text{(Hyvärinen, 2005)}
\\end{aligned}$$</div>
      <p>
        The unknown density is gone. Both surviving terms are evaluated <em>at the training samples we already hold</em>.
        The second term—the trace of the Jacobian—is the divergence \\(\\nabla \\cdot s_\\theta\\). What does each term
        ask for?
      </p>
      <details>
        <summary>Where the sign change comes from</summary>
        <div class="math-block">$$-\\int p(x)\\, s(x) \\cdot \\nabla \\log p(x)\\,dx = -\\int s(x) \\cdot \\nabla p(x)\\,dx = \\int p(x)\\,(\\nabla \\cdot s(x))\\,dx$$</div>
        <p>
          Integration by parts moves the derivative from \\(p\\) onto \\(s\\), assuming differentiability, finite
          expectations, and a vanishing boundary term (\\(p(x)s(x) \\to 0\\) at infinity). Raw point masses violate
          this—which is one reason Part III smooths the data with Gaussian noise.
        </p>
      </details>
    </div>
  </section>

  <section class="sec" id="s04">
    <div class="rail">04<br>vote one</div>
    <div class="body">
      <h2>Vote one: go level here</h2>
      <p>
        Picture \\(\\log p(x)\\) as terrain: high ground is probable, low ground is not. The first term penalises
        squared slope at each sample, pushing toward flat ground under its own feet:
      </p>
      <div class="math-block">$$\\tfrac{1}{2}\\|s(x)\\|^2 \\to 0 \\quad\\Longleftrightarrow\\quad \\nabla \\log p(x) \\to 0$$</div>
      <figure>
        <svg viewBox="0 0 700 200" role="img" aria-label="Left: a sample sitting on a steep slope, penalised. Right: a sample on a flat summit, preferred.">
          <path d="M45 175 C120 172,160 150,215 80 C245 42,275 38,302 74 C330 114,352 152,372 172" fill="none" stroke="var(--faint)" stroke-width="2.6"/>
          <circle cx="150" cy="156" r="6" fill="var(--mark)"/>
          <line x1="104" y1="172" x2="196" y2="134" stroke="var(--mark)" stroke-width="2.4"/>
          <text x="196" y="124" font-size="13" font-family="JetBrains Mono,monospace" fill="var(--mark)">steep: ‖s‖ large</text>
          <text x="172" y="196" text-anchor="middle" font-size="13" font-family="Inter,sans-serif" fill="var(--soft)">penalised</text>
          <path d="M400 175 C470 170,505 140,558 92 C585 68,612 68,640 92 C665 114,680 140,690 160" fill="none" stroke="var(--accent)" stroke-width="2.6"/>
          <circle cx="599" cy="79" r="6" fill="var(--accent)"/>
          <line x1="556" y1="79" x2="642" y2="79" stroke="var(--accent)" stroke-width="2.4"/>
          <text x="599" y="62" text-anchor="middle" font-size="13" font-family="JetBrains Mono,monospace" fill="var(--accent)">level: s ≈ 0</text>
          <text x="560" y="196" text-anchor="middle" font-size="13" font-family="Inter,sans-serif" fill="var(--soft)">preferred</text>
        </svg>
        <figcaption>The first term is a vote against standing on a slope—but on its own it cannot tell a summit from a valley or a plateau.</figcaption>
      </figure>
    </div>
  </section>

  <section class="sec" id="s05">
    <div class="rail">05<br>vote two</div>
    <div class="body">
      <h2>Vote two: let the surrounding arrows converge here</h2>
      <p>
        Draw a tiny sphere around a point and count arrows flowing out minus arrows flowing in. Net outward flux per
        unit volume is the divergence: positive means a <strong>source</strong>, negative means a <strong>sink</strong>.
      </p>
      <div class="math-block">$$\\nabla \\cdot s = \\sum_i \\frac{\\partial s_i}{\\partial x_i} = \\operatorname{tr}(\\nabla s)$$</div>
      <figure>
        <svg viewBox="0 0 700 190" role="img" aria-label="Left: arrows flowing inward into a sink (negative divergence). Right: arrows flowing outward from a source (positive divergence).">
          <circle cx="190" cy="88" r="56" fill="none" stroke="var(--rule)" stroke-width="1.6" stroke-dasharray="5 6"/>
          <g stroke="var(--accent)" stroke-width="2.4" fill="none" stroke-linecap="round">
            <path d="M118 42 l28 26"/><path d="M262 42 l-28 26"/><path d="M118 134 l28 -26"/><path d="M262 134 l-28 -26"/>
            <path d="M96 88 l34 0"/><path d="M284 88 l-34 0"/>
          </g>
          <g fill="var(--accent)">
            <polygon points="150,72 137,70 143,59"/><polygon points="230,72 243,70 237,59"/>
            <polygon points="143,117 137,106 150,104"/><polygon points="237,117 243,106 230,104"/>
            <polygon points="134,88 121,94 121,82"/><polygon points="246,88 259,94 259,82"/>
          </g>
          <circle cx="190" cy="88" r="7" fill="var(--gold)"/>
          <text x="190" y="176" text-anchor="middle" font-size="13" font-family="Inter,sans-serif" fill="var(--soft)">more flows in than out → ∇·s &lt; 0 → sink</text>
          <circle cx="510" cy="88" r="56" fill="none" stroke="var(--rule)" stroke-width="1.6" stroke-dasharray="5 6"/>
          <g stroke="var(--faint)" stroke-width="2.4" fill="none" stroke-linecap="round" opacity=".75">
            <path d="M494 72 l-28 -26"/><path d="M526 72 l28 -26"/><path d="M494 104 l-28 26"/><path d="M526 104 l28 26"/>
            <path d="M478 88 l-34 0"/><path d="M542 88 l34 0"/>
          </g>
          <g fill="var(--faint)" opacity=".75">
            <polygon points="463,43 476,45 470,56"/><polygon points="557,43 544,45 550,56"/>
            <polygon points="463,133 476,131 470,120"/><polygon points="557,133 544,131 550,120"/>
            <polygon points="440,88 453,82 453,94"/><polygon points="580,88 567,82 567,94"/>
          </g>
          <circle cx="510" cy="88" r="7" fill="var(--faint)"/>
          <text x="510" y="176" text-anchor="middle" font-size="13" font-family="Inter,sans-serif" fill="var(--soft)">more flows out than in → ∇·s &gt; 0 → source</text>
        </svg>
        <figcaption>Divergence is net outward flux through a vanishing sphere.</figcaption>
      </figure>
      <h3>The electric-charge picture</h3>
      <p>
        Minimising \\(+\\operatorname{tr}(\\nabla s)\\) rewards negative divergence at every observation. This is Gauss’s
        law read backwards (\\(\\nabla \\cdot E = \\rho / \\varepsilon_0\\)): a negative electric charge is a sink where
        field lines terminate. Picture each training sample as a <strong>fixed negative charge pinned into the score
        field</strong>, voting for surrounding arrows to converge inward.
      </p>
      <div class="caveat">
        <h3>The analogy is the sink, not Coulomb’s law</h3>
        The score is not an electrostatic field: there is no \\(1/r^2\\) falloff and samples exert no force on one
        another. The exact weighted-pull formula appears in section 07 once we smooth with Gaussian noise.
      </div>
    </div>
  </section>

  <section class="sec" id="s06">
    <div class="rail">06<br>together</div>
    <div class="body">
      <h2>Level ground plus inward flow votes for a peak</h2>
      <p>
        In 1D, zero slope with negative second derivative is the textbook test for a local maximum. In \\(n\\)
        dimensions, small \\(\\|\\nabla \\log p\\|\\) with negative trace \\(\\operatorname{tr}(\\nabla^2 \\log p) < 0\\)
        votes for peak-like geometry on balance across directions:
      </p>
      <div class="math-block">$$\\begin{aligned}
\\text{1D:}&\\quad (\\log p)'(x) = 0 \\quad\\text{and}\\quad (\\log p)''(x) < 0 \\\\
n\\text{D:}&\\quad \\|\\nabla \\log p(x)\\| \\text{ small} \\quad\\text{and}\\quad \\operatorname{tr}\\bigl(\\nabla^2 \\log p(x)\\bigr) < 0
\\end{aligned}$$</div>
      <p>
        Every sample casts these two votes on the <strong>same global function</strong> \\(s_\\theta\\). They cannot
        all be granted simultaneously—the balance between resisting large arrows (\\(\\tfrac{1}{2}\\|s\\|^2\\)) and
        rewarding contraction (\\(\\nabla \\cdot s\\)) settles on the true score.
      </p>
      <details>
        <summary>See the exact compromise for a 1D Gaussian</summary>
        <p>Let \\(x \\sim \\mathcal{N}(0, \\tau^2)\\) and try \\(s(x) = -k x\\) (divergence \\(-k\\)):</p>
        <div class="math-block">$$J(k) = \\tfrac{1}{2} k^2 \\mathbb{E}[x^2] - k = \\tfrac{1}{2} k^2 \\tau^2 - k \\;\\Longrightarrow\\; J'(k) = k\\tau^2 - 1 = 0 \\;\\Longrightarrow\\; s(x) = -\\frac{x}{\\tau^2}$$</div>
        <p>The compromise recovers the exact Gaussian score: zero at the centre, nonzero at typical samples.</p>
      </details>
    </div>
  </section>

  <section class="sec" id="s07">
    <div class="rail">07<br>reality<br>check</div>
    <div class="body">
      <h2>Where the picture needs care in high dimensions</h2>
      <p>
        In high dimensions, a typical sample is nowhere near a mode. Draw from a \\(d\\)-dimensional Gaussian of width
        \\(r\\) and samples concentrate on a thin shell at radius \\(\\approx r\\sqrt{d}\\), where the true score has
        norm \\(\\approx \\sqrt{d}/r\\)—large, not small. The two votes describe competing pressures in the objective,
        not a prophecy that \\(s(x) \\approx 0\\) at data points.
      </p>
      <p>Smooth the empirical dataset with a Gaussian of width \\(\\sigma\\), and the score takes an exact closed form:</p>
      <div class="math-block">$$s(x) = \\sum_i w_i(x)\\,\\frac{x_i - x}{\\sigma^2}, \\qquad w_i(x) = \\operatorname{softmax}_i\\!\\left(-\\frac{\\|x - x_i\\|^2}{2\\sigma^2}\\right)$$</div>
      <p>
        A weighted pull toward plausible training origins. Notice the caveat too: fit the empirical score perfectly at
        tiny \\(\\sigma\\) and you have merely memorised the training set.
      </p>
    </div>
  </section>

  <div class="part"><b>Part II — Trying to sample</b><span>what arrows can do, and where they break</span></div>

  <section class="sec" id="s08">
    <div class="rail">08<br>langevin</div>
    <div class="body">
      <h2>With only arrows, how do you draw a sample?</h2>
      <p>
        We have no density \\(p(x)\\) and no normalising constant \\(Z\\)—only \\(\\nabla \\log p(x)\\). Remarkably,
        Langevin dynamics needs nothing else:
      </p>
      <div class="math-block">$$x \\leftarrow x + \\underbrace{\\frac{\\eta}{2}\\,s(x)}_{\\text{drift uphill}} + \\underbrace{\\sqrt{\\eta}\\,z}_{\\text{keeps it a sample}}, \\qquad z \\sim \\mathcal{N}(0, I)$$</div>
      <p>
        Without the random kick \\(\\sqrt{\\eta}\\,z\\), every trajectory slides into the nearest local peak and parks
        there. With it, the continuous-time process has \\(p(x)\\) as its stationary distribution—closing the loop from
        section 01 without ever touching \\(Z\\).
      </p>
    </div>
  </section>

  <section class="sec" id="s09">
    <div class="rail">09<br>the gap</div>
    <div class="body">
      <h2>Why naive score sampling fails</h2>
      <p>Two obstacles break Langevin sampling on real data:</p>
      <ol>
        <li><strong>Empty space has no supervision.</strong> The objective averages over \\(p_{\\text{data}}\\), so far
          from data—precisely where a random starting point lands—the arrows are arbitrary network extrapolation. On a
          thin manifold, the clean score is not even defined off the manifold.</li>
        <li><strong>Isolated modes trap the chain.</strong> When clusters (like continents across an ocean) are
          separated by near-zero density, small Langevin steps almost never cross the gap, producing wrong relative mode
          weights.</li>
      </ol>
      <div class="key">
        The score we can learn lives near the data. The score a sampler needs must exist everywhere and connect
        distant modes. Part III closes that gap with noise.
      </div>
    </div>
  </section>

  <div class="part"><b>Part III — Noise, Tweedie, and the ladder</b><span>turning score estimation into denoising</span></div>

  <section class="sec" id="s10">
    <div class="rail">10<br>blur</div>
    <div class="body">
      <h2>Broaden the distribution until it covers the space</h2>
      <p>
        Convolve the data with Gaussian noise of width \\(\\sigma\\). Mass spreads everywhere, so the blurred density
        \\(p_\\sigma\\) is smooth, strictly positive, and has a well-defined score at every point. Large \\(\\sigma\\)
        fills empty space and bridges separated modes, but blurs out detail; small \\(\\sigma\\) preserves detail, but
        loses far-field coverage.
      </p>
      <p>
        So we do not pick one \\(\\sigma\\): we train a single conditioned network \\(s_\\theta(x, t)\\) across an
        entire ladder of noise levels, walking from coarse-and-global down to fine-and-local.
      </p>
    </div>
  </section>

  <section class="sec" id="s11">
    <div class="rail">11<br>two hills</div>
    <div class="body">
      <h2>Blur the hills, keep the question about origins</h2>
      <p>
        Under Gaussian blur, neighbouring peaks move and merge—so the score at a point can even flip direction as
        \\(\\sigma\\) changes. Drag the sliders below to see how the blurred density and Tweedie’s posterior mean move:
      </p>
      <div class="explorer" id="blur-explorer">
        <h3>Interactive Two-Hill Explorer</h3>
        <p class="muted">Clean data: 70% / 30% Gaussian mixture at −2 and +2 (width 0.35). Orange arrow jumps from observation \\(y\\) to posterior mean \\(\\mathbb{E}[x \\mid y]\\).</p>
        <div class="explorer-controls">
          <label for="blur-sigma">Noise width σ <input id="blur-sigma" type="range" min="0.1" max="3" step="0.05" value="1"></label>
          <label for="blur-y">Observation y <input id="blur-y" type="range" min="-4" max="4" step="0.05" value="0"></label>
        </div>
        <svg id="blur-plot" viewBox="0 0 700 255" role="img" aria-label="Interactive Gaussian mixture before and after noise, with posterior mean arrow.">
          <path id="blur-clean" fill="none" stroke="var(--purple)" stroke-width="2.5"/>
          <path id="blur-noisy" fill="none" stroke="var(--accent)" stroke-width="2.5" stroke-dasharray="7 5"/>
          <path d="M40 184 H660" stroke="var(--rule)"/>
          <g fill="var(--soft)" font-family="Inter,sans-serif" font-size="13">
            <text x="40" y="203">−6</text><text x="346" y="203">0</text><text x="646" y="203">+6</text>
          </g>
          <line id="blur-observation" y1="26" y2="184" stroke="var(--ink)" stroke-dasharray="3 5"/>
          <line id="blur-arrow" y1="226" y2="226" stroke="var(--mark)" stroke-width="3"/>
          <path id="blur-arrowhead" fill="var(--mark)"/>
          <circle id="blur-mean" cy="226" r="5" fill="var(--mark)"/>
        </svg>
        <p class="muted">Solid purple: clean density · dashed teal: noisy density · orange: \\(y \\to \\mathbb{E}[x \\mid y]\\)</p>
        <output id="blur-readout" aria-live="polite"></output>
      </div>
      <p>
        Want to see this exact merging and splitting on the world map?
        <button class="btn small secondary" type="button" data-preset="score-sinks">Watch global sinks split on the 2D map →</button>
      </p>
    </div>
  </section>

  <section class="sec" id="s12">
    <div class="rail">12<br>tweedie</div>
    <div class="body">
      <h2>Tweedie: the blurred arrow points back at clean data</h2>
      <p>
        Fix a noisy observation \\(y\\). Which clean points \\(x\\) could have produced it? Two pressures compete: the
        noise prefers origins near \\(y\\), while the data prior prefers regions with higher density. Differentiating
        the Gaussian convolution hands back Tweedie’s formula in three lines:
      </p>
      <div class="math-block">$$\\begin{aligned}
p_\\sigma(y) &= \\int p(x)\\,\\mathcal{N}(y; x, \\sigma^2 I)\\,dx \\\\
\\nabla_y \\log p_\\sigma(y) &= \\frac{\\nabla_y p_\\sigma(y)}{p_\\sigma(y)} = \\mathbb{E}\\!\\left[\\frac{x - y}{\\sigma^2} \\;\\Big|\\; y\\right] \\\\
\\mathbb{E}[x \\mid y] &= y + \\sigma^2\\,\\nabla_y \\log p_\\sigma(y)
\\end{aligned}$$</div>
      <p>
        Read that second line slowly: <strong>the score of the blurred density is literally the average displacement
        from \\(y\\) back to its plausible clean origins</strong>, divided by \\(\\sigma^2\\). Slope measures how
        lopsided the cloud of plausible origins is around \\(y\\).
      </p>
      <div class="key">
        Denoiser and score are the exact same object in different clothes:
        \\(s_\\sigma(y) = (\\mathbb{E}[x \\mid y] - y) / \\sigma^2\\).
        We never need \\(p(x)\\), \\(Z\\), or a Jacobian trace—just supervised regression onto the noise we injected.
      </div>
      <div class="caveat">
        <h3>Why one Tweedie jump is not a sampler</h3>
        At large \\(\\sigma\\), plausible origins span the whole world, so their average \\(\\mathbb{E}[x \\mid y]\\)
        lands in the middle of the map (the dataset centroid), not on a real city. Turning that blurred average into a
        sharp sample is what multi-step sampling does.
      </div>
    </div>
  </section>

  <section class="sec" id="s13">
    <div class="rail">13<br>training</div>
    <div class="body">
      <h2>The training loop, concretely</h2>
      <p>Everything in Part III collapses into one ordinary regression loop across all noise levels simultaneously:</p>
      <div class="eq">for each batch:
    x   ~ dataset                 <span class="c">// a clean sample</span>
    i   ~ Uniform{1 .. L}         <span class="c">// random noise level per example</span>
    eps ~ N(0, I)
    y   = x + σ_i · eps           <span class="c">// corrupted copy</span>

    loss = <b>‖ σ_i · s_θ(y, i) + eps ‖²</b>
    update θ</div>
      <p>
        Each individual target points toward a different clean sample, so the loss never hits zero. Because many
        different clean points can produce nearly the same noisy \\(y\\), least-squares regression automatically learns
        their conditional mean—which is the exact score (or equivalently, the conditional mean noise
        \\(-\\sigma_i s_\\theta\\)).
      </p>
    </div>
  </section>

  <section class="sec" id="s14">
    <div class="rail">14<br>sampler</div>
    <div class="body">
      <h2>Annealed Langevin: walk down the noise ladder</h2>
      <div class="eq">x ~ N(μ_data, σ_L² I)                  <span class="c">// approximate prior when σ_L ≫ data spread</span>

for i = L down to 1:
    step = η · (σ_i / σ_1)²
    repeat T times:
        x = x + (step / 2) · s_θ(x, i) + √step · z,   z ~ N(0, I)

x = x + σ_1² · s_θ(x, 1)               <span class="c">// final Tweedie step strips residual σ_1 blur</span></div>
      <p>
        At the top of an additive-noise ladder, \\(p_{\\sigma_L}\\) is <em>approximately</em> Gaussian once
        \\(\\sigma_L\\) dominates the spread of the data (whereas the variance-preserving cosine schedule in our city
        app shrinks the signal to exact zero, making \\(\\mathcal{N}(0, I)\\) an exact prior). High noise lets the
        chain cross between distant regions; low noise sharpens local coastlines and cities.
      </p>
    </div>
  </section>

  <section class="sec" id="s15">
    <div class="rail">15<br>summary</div>
    <div class="body">
      <h2>The whole argument in nine steps</h2>
      <div class="ladder">
        <div class="rung"><code>the problem</code><span>We hold samples and want new ones without computing \\(Z\\).</span></div>
        <div class="rung"><code>the score</code><span>\\(\\nabla \\log p\\) drops \\(Z\\) while preserving all local geometry.</span></div>
        <div class="rung"><code>the objective</code><span>Integration by parts gives \\(\\tfrac{1}{2}\\|s\\|^2 + \\operatorname{tr}(\\nabla s)\\): level ground + inward sink.</span></div>
        <div class="rung"><code>sampling</code><span>Langevin dynamics needs only arrows: drift uphill, jitter to stay a draw.</span></div>
        <div class="rung"><code>the failure</code><span>Arrows are unconstrained in empty space, and isolated modes trap the chain.</span></div>
        <div class="rung"><code>noise ladder</code><span>Blurring spreads mass everywhere; a ladder of \\(\\sigma\\) trades coverage for detail.</span></div>
        <div class="rung"><code>tweedie</code><span>\\(s(y) = (\\mathbb{E}[x|y] - y)/\\sigma^2\\) links blurred slope directly to plausible clean origins.</span></div>
        <div class="rung"><code>training</code><span>One forward/backward pass: add noise, regress onto it. No Jacobian needed.</span></div>
        <div class="rung"><code>sampling</code><span>Walk down the noise ladder—via Langevin, DDPM, DDIM, or a flow ODE.</span></div>
      </div>
      <p style="margin-top:12px;">
        <a class="btn primary" href="#unify">Continue to Methods &amp; Unification →</a>
      </p>
    </div>
  </section>
  `,

  unify: `
  <header class="prose-head">
    <p class="eyebrow">DDPM · Score Diffusion · Flow Matching · One Mathematical Frame</p>
    <h1>Methods &amp; Unification</h1>
    <p class="lead">
      How DDPM’s 3D Earth dives, Null Island’s 2D DDIM map, and Flow Matching’s straight bridges all reduce to the
      same conditional-expectation geometry—and how our six trained neural models compare on real coordinates.
    </p>
  </header>

  <nav class="toc" aria-label="Unification contents">
    <h2>Contents</h2>
    <div class="toc-group">
      <a href="#u01"><i>01</i><span>The Unifying Equation: Tweedie’s score and Flow Matching’s velocity</span></a>
      <a href="#u02"><i>02</i><span>3D Earth: diving from cities by the sea to the core (DDPM vs. Flow)</span></a>
      <a href="#u-ddpm-to-flow"><i>03</i><span>From DDPM to Flow Matching: filling Earth’s concentric shells with arrows</span></a>
      <a href="#u03"><i>04</i><span>2D Cities: Null Island (0, 0), v-prediction, and DDIM</span></a>
      <a href="#u04"><i>05</i><span>Country Requests &amp; Classifier-Free Guidance (CFG)</span></a>
      <a href="#u05"><i>06</i><span>Flow Matching: straight bridges, crossings, and the continuity equation</span></a>
      <a href="#u06"><i>07</i><span>Side-by-side contract, VAE baseline &amp; methodological notes</span></a>
    </div>
  </nav>

  <section class="sec" id="u01">
    <div class="rail">01<br>unify</div>
    <div class="body">
      <h2>One equation underneath all three methods</h2>
      <p>
        DDPM, Score Diffusion, and Flow Matching are often taught as three separate inventions with incompatible
        notation. Place Tweedie’s score formula next to the exact Flow Matching velocity field, and the family
        resemblance snaps into focus:
      </p>
      <div class="unify-box">
        <h3>The Conditional-Mean Bridge</h3>
        <div class="math-block">$$\\begin{aligned}
\\text{Score Diffusion}\\;(y = x + \\sigma\\varepsilon):&\\quad s_\\sigma(y) = \\frac{\\mathbb{E}[x \\mid y] - y}{\\sigma^2} \\\\[6pt]
\\text{Flow Matching}\\;(x_t = (1-t)z + t c):&\\quad u^*(x, t) = \\frac{\\mathbb{E}[c \\mid x_t = x] - x}{1 - t}
\\end{aligned}$$</div>
        <p>
          In both cases, the ideal field at state \\(x\\) points directly from \\(x\\) toward
          <strong>the average clean place plausible from here</strong>, scaled by how much uncertainty remains
          (\\(1/\\sigma^2\\) vs. \\(1/(1-t)\\)).
        </p>
      </div>
      <p>
        In fact, Gaussian diffusion’s <strong>Probability Flow ODE</strong> is a flow-matching velocity field whose
        interpolation schedule uses curved coefficients \\((\\sqrt{\\bar{\\alpha}_t},\\,\\sqrt{1-\\bar{\\alpha}_t})\\)
        instead of straight lines \\((t,\\,1-t)\\). Conversely, linear flow matching converts directly into a score
        field at any \\(0 < t < 1\\) because \\(x_t \\mid c \\sim \\mathcal{N}(tc,\\,(1-t)^2 I)\\) is still a Gaussian
        kernel.
      </p>
      <div class="key">
        <strong>What actually differs between the three tutorials is design, not magic:</strong>
        (1) the forward path (curved VP schedule vs. straight bridges),
        (2) the regression target (\\(\\varepsilon\\), \\(v\\), or \\(c - z\\)), and
        (3) the sampler (stochastic Markov chain vs. deterministic DDIM / ODE integration).
      </div>
    </div>
  </section>

  <section class="sec" id="u02">
    <div class="rail">02<br>earth dive</div>
    <div class="body">
      <h2>3D Earth: diving from a city by the sea to Earth’s kernel</h2>
      <p>
        We represent 1,293 coastal locations as 3D Cartesian vectors on a sphere of radius \\(8\\)—avoiding
        longitude’s \\(\\pm 180^\\circ\\) wraparound seam and polar distortion. A 3D standard Gaussian
        \\(\\mathcal{N}(0, I)\\) has typical radius \\(\\sqrt{3} \\approx 1.73\\), forming a compact cloud deep inside
        Earth’s core.
      </p>
      <figure>
        <img src="figures/forward_dive.png" loading="lazy" alt="A coastal city contracting toward Earth's coordinate centre.">
        <figcaption>Mean forward dive path from the coastal shell toward Earth’s coordinate core. In the live lab, forward corruption runs the full stochastic Markov chain.</figcaption>
      </figure>
      <p>
        In this consolidated v3 release, <strong>all three methods run trained neural MLPs</strong> on the exact same
        1,293 coastal points (no snapping, no projection onto radius 8), with the exact empirical flow field also
        available as a mathematical reference overlay:
      </p>
      <div class="table-scroll">
        <table>
          <thead><tr><th>3D Coastal Sampler (256 samples, same seed 42)</th><th>Path / Chord</th><th>Total Turning</th><th>Median Radius (target 8.0)</th><th>Median Angular Error</th></tr></thead>
          <tbody>
            <tr><td><strong>DDPM</strong> (1,000 stochastic steps)</td><td><strong>19.13×</strong> (151.8 / 7.94)</td><td>~89,900°</td><td>7.953 (±0.065)</td><td>166.9 km</td></tr>
            <tr><td><strong>DDIM</strong> (1,000 steps, \\(\\eta = 0\\))</td><td>1.03× (6.82 / 6.63)</td><td>2,972°</td><td>7.947 (±0.071)</td><td>178.8 km</td></tr>
            <tr><td><strong>DDIM</strong> (strided, 4 steps)</td><td>1.06×</td><td>—</td><td>7.688 (±0.315)</td><td>287.7 km</td></tr>
            <tr><td><strong>SphereFlowNet</strong> (4 midpoint steps)</td><td><strong>1.02×</strong> (6.81 / 6.69)</td><td>38°</td><td><strong>8.004</strong> (±0.023)</td><td><strong>70.9 km</strong></td></tr>
            <tr><td><strong>SphereFlowNet</strong> (128 midpoint steps)</td><td>1.03× (6.88 / 6.69)</td><td>120°</td><td><strong>8.001</strong> (±0.012)</td><td><strong>71.8 km</strong></td></tr>
          </tbody>
        </table>
      </div>
      <h3>Why Flow Matching draws straight beams where DDPM zig-zags</h3>
      <p>
        Watch the same Gaussian particles climb from Earth’s core to the coasts under all three samplers, and two
        distinct effects appear:
      </p>
      <ol>
        <li><strong>Stochastic jitter vs. deterministic transport:</strong> Plain DDPM injects fresh noise
          \\(\\sqrt{\\beta_t}\\,z\\) at every reverse step, forcing particles to travel <strong>151.8 units</strong> to
          cross a <strong>7.94-unit</strong> chord (19× longer than a straight line, ~90,000° of tiny zig-zags).</li>
        <li><strong>Curved VP schedule vs. constant-velocity bridges:</strong> Even deterministic DDIM (\\(\\eta = 0\\))
          follows variance-preserving coefficients \\((\\sqrt{\\bar{\\alpha}_t},\\,\\sqrt{1-\\bar{\\alpha}_t})\\)—a
          curved quarter-circle in signal-noise space—so taking only 4 strided steps undershoots Earth’s crust
          (\\(r = 7.69\\), 288 km). Flow Matching trains on constant-velocity straight bridges \\((1-t)z + tc\\), so
          even <strong>4 midpoint steps</strong> (or 8 Euler steps) land right on the radius-8 shell (\\(r = 8.004\\),
          71 km).</li>
      </ol>
      <div class="key">
        <strong>Three phases of a 3D Flow journey from Earth’s kernel to the sea:</strong><br>
        1. <strong>Core turn (\\(t \\in [0, 0.2)\\), \\(r \\approx 1.6\\)):</strong> ~79° of bending as crossing bridges near the origin average out and each particle commits to a hemisphere.<br>
        2. <strong>Mantle beam (\\(t \\in [0.2, 0.8)\\), \\(r = 2.6 \\to 5.6\\)):</strong> almost dead straight (~6° of turn per 20% of time)—all plausible coastal cities in that cone share nearly the same outward ray.<br>
        3. <strong>Coastal landfall (\\(t \\in [0.8, 1.0)\\), \\(r = 7.2 \\to 8.0\\)):</strong> a gentle ~11° tangential curve as the particle settles onto a specific shoreline.
      </div>
      <p>
        <button class="btn small primary" type="button" data-preset="earth-dive">Watch coastal cities dive to the core →</button>
        <button class="btn small secondary" type="button" data-preset="earth-flow-4">Try 4-step Flow Earth beam →</button>
      </p>
    </div>
  </section>

  <section class="sec" id="u-ddpm-to-flow">
    <div class="rail">03<br>DDPM →<br>Flow</div>
    <div class="body">
      <h2>From DDPM to Flow Matching: concentric shells filled with arrows</h2>
      <p>
        Cut Earth in half into nested concentric shells—from the inner core (\\(t = T\\)), through the middle of the
        mantle (\\(t = M\\)), to just below the crust (\\(t = 1\\)), and finally the surface cities (\\(t = 0\\), such
        as New York or Rio).
      </p>
      <p>
        At every shell, training takes a corrupted point \\(x_t\\) and asks the network for a <strong>direction back
        toward the starting city</strong>. Repeat this across every city and every shell, and the whole interior of
        the sphere fills up with arrows—a learned wayfinding field.
      </p>

      <div class="explorer" id="shell-explorer">
        <h3>Interactive Cross-Section: 5 Cities, Learned Directions vs. Actual Curved Path</h3>
        <p class="muted">
          <strong>Important:</strong> Flow Matching is <em>not</em> a straight line from your starting point to New York!
          Drag <strong>Stage</strong> from the core to the crust to see the <strong>5 competing city pulls</strong>
          (dashed), the <strong>learned average arrow</strong> (teal), and the <strong>actual path followed</strong>
          (pink) bending away from the faint straight chord.
        </p>
        <div class="explorer-controls" style="grid-template-columns:1fr;">
          <label for="shell-depth">
            <span>Journey stage: <strong id="shell-stage-label">Mid-mantle (t = 0.40)</strong></span>
            <input id="shell-depth" type="range" min="0" max="99" step="1" value="40">
          </label>
        </div>
        <svg id="shell-plot" viewBox="0 0 700 410" role="img" aria-label="Earth cross-section with 5 coastal cities showing competing pulls, the teal learned direction, and the pink curved Flow Matching trajectory.">
          <defs>
            <radialGradient id="shellCoreGlow">
              <stop offset="0%" stop-color="#5eead4" stop-opacity="0.30"/>
              <stop offset="100%" stop-color="#5eead4" stop-opacity="0"/>
            </radialGradient>
          </defs>
          <!-- Earth concentric shells -->
          <circle cx="225" cy="205" r="165" fill="rgba(94,234,212,0.03)" stroke="var(--gold)" stroke-width="2" stroke-opacity="0.72"/>
          <circle cx="225" cy="205" r="132" fill="none" stroke="var(--rule)" stroke-width="1.2" stroke-dasharray="4 5"/>
          <circle cx="225" cy="205" r="88" fill="none" stroke="var(--rule)" stroke-width="1.2" stroke-dasharray="4 5"/>
          <circle cx="225" cy="205" r="44" fill="url(#shellCoreGlow)"/>
          <circle cx="225" cy="205" r="36" fill="none" stroke="var(--accent)" stroke-width="1.1" stroke-opacity="0.5"/>

          <!-- Dynamic active shell ring -->
          <circle id="shell-active-ring" cx="225" cy="205" r="80" fill="none" stroke="var(--accent)" stroke-width="1.5" stroke-opacity="0.45"/>

          <!-- Faint straight chord (start -> New York) to highlight that Flow bends! -->
          <line id="shell-straight-chord" stroke="var(--faint)" stroke-width="1.4" stroke-dasharray="2 5" opacity="0.65"/>

          <!-- Faint full future ODE curve preview + bold pink traveled path -->
          <path id="shell-full-curve" fill="none" stroke="#ff7597" stroke-width="1.6" stroke-dasharray="3 4" opacity="0.32"/>
          <path id="shell-followed-path" fill="none" stroke="#ff7597" stroke-width="3.2" stroke-linecap="round" stroke-linejoin="round"/>

          <!-- Dynamic 5-city competing training pull rays -->
          <g id="shell-rays"></g>

          <!-- Learned velocity arrow (teal) tangent to the actual path -->
          <line id="shell-avg-line" stroke="var(--accent)" stroke-width="3.2" stroke-linecap="round"/>
          <polygon id="shell-avg-head" fill="var(--accent)"/>

          <!-- Start marker & moving particle -->
          <circle id="shell-start-dot" r="4" fill="var(--faint)"/>
          <circle id="shell-probe" r="6.5" fill="var(--ink)" stroke="#ff7597" stroke-width="2.4"/>

          <!-- Shell labels -->
          <g fill="var(--soft)" font-family="JetBrains Mono,monospace" font-size="11">
            <text x="225" y="226" text-anchor="middle" fill="var(--accent)" opacity="0.8">core</text>
            <text x="225" y="130" text-anchor="middle" opacity="0.75">mantle</text>
            <text x="225" y="24" text-anchor="middle" fill="var(--gold)">5 coastal cities · real longitudes around Earth</text>
          </g>

          <!-- 5 coastal cities rendered dynamically -->
          <g id="shell-cities"></g>

          <!-- Clean right-hand legend -->
          <g font-family="Inter,sans-serif" font-size="12.5" fill="var(--soft)">
            <text x="448" y="88" fill="var(--ink)" font-weight="650">What you are seeing</text>

            <line x1="448" y1="112" x2="474" y2="112" stroke="#ffc67b" stroke-width="2" stroke-dasharray="4 3"/>
            <text x="482" y="116" fill="var(--ink)">Competing city pulls</text>
            <text x="482" y="133" font-size="11.5">Straight training pulls to each</text>
            <text x="482" y="148" font-size="11.5">plausible city (brighter = stronger).</text>

            <line x1="448" y1="176" x2="474" y2="176" stroke="var(--accent)" stroke-width="3.2"/>
            <text x="482" y="180" fill="var(--accent)" font-weight="600">Learned direction u*(x, t)</text>
            <text x="482" y="197" font-size="11.5">Weighted average of the pulls</text>
            <text x="482" y="212" font-size="11.5">at this position and stage.</text>

            <line x1="448" y1="240" x2="474" y2="240" stroke="#ff7597" stroke-width="3.2"/>
            <text x="482" y="244" fill="#ff7597" font-weight="600">Actual followed path</text>
            <text x="482" y="261" font-size="11.5">Curves smoothly as competing</text>
            <text x="482" y="276" font-size="11.5">cities drop out one by one.</text>

            <line x1="448" y1="304" x2="474" y2="304" stroke="var(--faint)" stroke-width="1.6" stroke-dasharray="2 4"/>
            <text x="482" y="308">Straight line start → NY</text>
            <text x="482" y="325" font-size="11.5">Shown for reference only—the</text>
            <text x="482" y="340" font-size="11.5">particle does not walk this line!</text>
          </g>
        </svg>
        <output id="shell-readout" aria-live="polite"></output>
      </div>

      <h3>Why Flow Matching curves—yet still beats DDPM on steps</h3>
      <p>
        Notice the subtle distinction right in the picture above (with five real oceanfront cities placed at their true
        longitudes around Earth—<strong>New York, Lisbon, Mumbai, Tokyo, and San Francisco</strong>): <strong>the
        individual training bridges are straight, but the generated Flow Matching route is curved.</strong> Why?
      </p>
      <ul>
        <li><strong>Inside the core (\\(t \\approx 0\\)):</strong> all five coastal cities pull from every side, so the
          averaged teal arrow points toward their shared middle—not straight at New York.</li>
        <li><strong>Mid-mantle (\\(t \\approx 0.4\\)):</strong> Tokyo, Mumbai, and San Francisco fade out, leaving
          <strong>New York and Lisbon</strong> dueling across the Atlantic (~57% vs. 43%)—so the pink path bends
          smoothly between them.</li>
        <li><strong>Near the crust (\\(t \\approx 0.75\\)):</strong> New York wins cleanly (100%), and the final stretch
          straightens out to the shore.</li>
      </ul>

      <h3>Why this bridges DDPM straight into Flow Matching</h3>
      <p>
        Once you see Earth filled with nested shells of arrows, the jump from DDPM to Flow Matching becomes effortless:
      </p>
      <ul>
        <li><strong>In DDPM:</strong> each shell is a fuzzy Gaussian cloud whose average radius shrinks from the crust
          toward the core. The network predicts the added noise \\(\\varepsilon\\)—its negative \\(-\\varepsilon\\)
          points back toward the shrunken city on shell \\(t\\), and the reverse step nudges the point outward to
          shell \\(t-1\\) (plus a little fresh noise).</li>
        <li><strong>In Flow Matching:</strong> we skip the shrinking noise schedule and train directly on the
          <strong>straight arrow from \\(x_t\\) on shell \\(t\\) to the surface city \\(c\\)</strong>. Averaging those
          overlapping straight pulls produces the smooth pink curve above.</li>
      </ul>
      <div class="math-block">$$\\begin{aligned}
\\text{DDPM target:}&\\quad -\\varepsilon \\;\\text{points back toward the city on shell } t \\\\[4pt]
\\text{Flow Matching target:}&\\quad u^*(x_t, t) = \\frac{\\mathbb{E}[c \\mid x_t] - x_t}{1 - t} \\;\\text{averages the pulls straight to the surface}
\\end{aligned}$$</div>
      <div class="key">
        <strong>One sentence to keep:</strong> DDPM learns a direction back toward the starting cities at every
        concentric shell and steps outward noisily; Flow Matching averages straight city-bound pulls into one smooth,
        gently curved highway to the surface.
      </div>

      <h3>Why they need very different numbers of steps (and where DDIM fits)</h3>
      <p>
        The number of sampling steps you need comes down to one simple question: <strong>how fast do the arrows change
        as you climb through the shells?</strong>
      </p>
      <ul>
        <li><strong>DDPM (many steps):</strong> gets shoved sideways by fresh random noise at every shell <em>and</em>
          climbs a curved schedule—so an arrow goes stale immediately and you need hundreds of tiny steps.</li>
        <li><strong>DDIM (the middle ground):</strong> uses the <em>exact same</em> trained DDPM network, but
          <strong>turns off the sideways random shoves</strong> (\\(\\eta = 0\\)). The path turns smooth right away,
          yet it still follows DDPM’s curved schedule—so 4 giant leaps cut the corner, while ~16–30 steps hug the curve
          cleanly.</li>
        <li><strong>Flow Matching (fewest steps):</strong> has no sideways shoves <em>and</em> its path only bends
          gently where cities compete—becoming nearly straight through the mantle—so the same signpost stays accurate
          over much larger leaps.</li>
      </ul>

      <div class="explorer" id="step-race-explorer">
        <h3>Interactive Step-Budget Race: Exact 5-City Sampling (Core → Coasts)</h3>
        <p class="muted">
          All three panels below run the <strong>exact 5-city equations</strong> from the same core starting point
          (with the same 5 coastal cities around the globe). Start at <strong>4 steps</strong>: DDPM scatters with
          noise, DDIM gets stuck midway between New York and Lisbon, while Flow Matching follows its smooth curved
          path cleanly onto New York.
        </p>
        <div class="race-toolbar">
          <label for="race-steps">
            <span>Total steps: <strong id="race-steps-val">4 steps</strong> · <strong id="race-progress-val">showing 4 / 4</strong></span>
            <input id="race-steps" type="range" min="4" max="40" step="1" value="4">
          </label>
          <div class="race-btns">
            <button id="race-step-btn" class="btn small primary" type="button" title="Advance one sampling step at a time">Step +1 →</button>
            <button id="race-reset-btn" class="btn small quiet" type="button" title="Rewind to step 0 in Earth's core">Reset (0)</button>
            <button id="race-all-btn" class="btn small quiet" type="button" title="Jump to final step">Show all</button>
            <button id="race-reseed" class="btn small quiet" type="button" title="Draw fresh DDPM random kicks">New noise ↻</button>
          </div>
        </div>
        <svg id="race-plot" viewBox="0 0 700 280" role="img" aria-label="Three Earth cross-sections with 5 coastal cities comparing exact DDPM, DDIM, and Flow Matching at the same step budget.">
          <!-- Panel 1: DDPM -->
          <g transform="translate(116, 136)">
            <circle r="86" fill="rgba(255,133,122,0.03)" stroke="var(--gold)" stroke-width="1.5" stroke-opacity="0.65"/>
            <circle r="58" fill="none" stroke="var(--rule)" stroke-dasharray="3 4"/>
            <circle r="32" fill="none" stroke="var(--rule)" stroke-dasharray="3 4"/>
            <circle r="16" fill="rgba(94,234,212,0.12)" stroke="var(--accent)" stroke-opacity="0.4"/>
            <g id="race-ddpm-cities"></g>
            <path id="race-ddpm-path" fill="none" stroke="#ff857a" stroke-width="2.2" stroke-linejoin="round"/>
            <g id="race-ddpm-dots"></g>
            <text x="0" y="-114" text-anchor="middle" font-family="Inter,sans-serif" font-size="13" font-weight="650" fill="#ff857a">1 · DDPM (η = 1)</text>
            <text id="race-ddpm-note" x="0" y="122" text-anchor="middle" font-family="JetBrains Mono,monospace" font-size="10.5" fill="var(--soft)"></text>
          </g>
          <!-- Panel 2: DDIM -->
          <g transform="translate(350, 136)">
            <circle r="86" fill="rgba(183,156,255,0.03)" stroke="var(--gold)" stroke-width="1.5" stroke-opacity="0.65"/>
            <circle r="58" fill="none" stroke="var(--rule)" stroke-dasharray="3 4"/>
            <circle r="32" fill="none" stroke="var(--rule)" stroke-dasharray="3 4"/>
            <circle r="16" fill="rgba(94,234,212,0.12)" stroke="var(--accent)" stroke-opacity="0.4"/>
            <g id="race-ddim-cities"></g>
            <path id="race-ddim-path" fill="none" stroke="#b79cff" stroke-width="2.4" stroke-linejoin="round"/>
            <g id="race-ddim-dots"></g>
            <text x="0" y="-114" text-anchor="middle" font-family="Inter,sans-serif" font-size="13" font-weight="650" fill="#b79cff">2 · DDIM (η = 0)</text>
            <text id="race-ddim-note" x="0" y="122" text-anchor="middle" font-family="JetBrains Mono,monospace" font-size="10.5" fill="var(--soft)"></text>
          </g>
          <!-- Panel 3: Flow Matching -->
          <g transform="translate(584, 136)">
            <circle r="86" fill="rgba(94,234,212,0.03)" stroke="var(--gold)" stroke-width="1.5" stroke-opacity="0.65"/>
            <circle r="58" fill="none" stroke="var(--rule)" stroke-dasharray="3 4"/>
            <circle r="32" fill="none" stroke="var(--rule)" stroke-dasharray="3 4"/>
            <circle r="16" fill="rgba(94,234,212,0.12)" stroke="var(--accent)" stroke-opacity="0.4"/>
            <g id="race-flow-cities"></g>
            <line id="race-flow-chord" stroke="var(--faint)" stroke-width="1.2" stroke-dasharray="2 4" opacity="0.6"/>
            <path id="race-flow-path" fill="none" stroke="#ff7597" stroke-width="2.5" stroke-linejoin="round"/>
            <g id="race-flow-dots"></g>
            <text x="0" y="-114" text-anchor="middle" font-family="Inter,sans-serif" font-size="13" font-weight="650" fill="#ff7597">3 · Flow Matching</text>
            <text id="race-flow-note" x="0" y="122" text-anchor="middle" font-family="JetBrains Mono,monospace" font-size="10.5" fill="var(--soft)"></text>
          </g>
        </svg>
        <div class="race-eq-grid">
          <div class="race-eq-card ddpm">
            <h4>1 · DDPM update (stochastic)</h4>
            <div class="eq-formula">$$x_{s} = \\sqrt{\\bar{\\alpha}_{s}}\\,\\hat{x}_0 + \\sqrt{1 - \\bar{\\alpha}_{s} - \\sigma_t^2}\\,\\hat{\\varepsilon} + \\sigma_t z$$</div>
            <p>Uses clean estimate \\(\\hat{x}_0\\) + noise \\(\\hat{\\varepsilon}\\), then adds fresh random kick \\(\\sigma_t z\\). See <a href="#u03">Null Island &amp; VP</a>.</p>
          </div>
          <div class="race-eq-card ddim">
            <h4>2 · DDIM update (\\(\\eta = 0\\))</h4>
            <div class="eq-formula">$$x_{s} = \\sqrt{\\bar{\\alpha}_{s}}\\,\\hat{x}_0 + \\sqrt{1 - \\bar{\\alpha}_{s}}\\,\\hat{\\varepsilon}$$</div>
            <p>Same denoiser as DDPM with \\(\\sigma_t = 0\\): smooth, zero random kicks, still curved by \\(\\sqrt{\\bar{\\alpha}_t}\\). See <a href="#u03">DDIM formula</a>.</p>
          </div>
          <div class="race-eq-card flow">
            <h4>3 · Flow Matching (Midpoint ODE)</h4>
            <div class="eq-formula">$$k_1 = u^*(x_t, t), \\quad x_{t+h} = x_t + h\\,u^*\\!\\bigl(x_t + \\tfrac{h}{2}k_1,\\, t + \\tfrac{h}{2}\\bigr)$$</div>
            <p>Follows the averaged city velocity \\(u^* = (\\mathbb{E}[c|x_t]-x_t)/(1-t)\\) with no noise kick. See <a href="#u05">Flow Matching</a>.</p>
          </div>
        </div>
        <output id="race-readout" aria-live="polite"></output>
      </div>
    </div>
  </section>

  <section class="sec" id="u03">
    <div class="rail">04<br>null island</div>
    <div class="body">
      <h2>2D Cities: blooming out of Null Island (0, 0)</h2>
      <p>
        Our 2D dataset contains 12,948 real city coordinates across nine countries. We divide longitude and latitude
        by \\(\\operatorname{std}/3\\) <em>without shifting the mean</em>, so model origin \\((0, 0)\\) is Null Island
        (0° E, 0° N) and one unit Gaussian spans roughly 27.9° longitude by 8.2° latitude.
      </p>
      <p>Three engineering choices make the 2D city diffusion model crisp and honest:</p>
      <ul>
        <li><strong>Exact zero terminal SNR:</strong> our cosine schedule ends at \\(\\bar{\\alpha}_{999} = 0\\)
          exactly, so every city’s terminal latent is truly \\(\\mathcal{N}(0, I)\\) with zero residual signal leak.</li>
        <li><strong>Velocity (\\(v\\)) prediction:</strong> predicting
          \\(v = \\sqrt{\\bar{\\alpha}}\\,\\varepsilon - \\sqrt{1-\\bar{\\alpha}}\\,x_0\\) avoids dividing by
          \\(\\sqrt{\\bar{\\alpha}}\\) at high noise. For \\(0 < \\bar{\\alpha} \\le 1\\), unweighted \\(v\\)-error
          equals \\(\\varepsilon\\)-error divided by \\(\\bar{\\alpha}\\), giving the same ideal optimum per level with
          healthier high-noise weighting.</li>
        <li><strong>The Null Island rescaled view:</strong> displaying \\(z_t = \\sqrt{\\bar{\\alpha}_t}\\,x_t\\) starts
          every trajectory at exactly \\((0, 0)\\) and ends at the generated city. In the Interactive Lab, you can flip
          instantly between \\(z_t\\), the raw Gaussian cloud \\(x_t\\), and Tweedie’s clean estimate
          \\(\\mathbb{E}[x_0 \\mid x_t]\\) on the same seed.</li>
      </ul>
      <figure>
        <img src="figures/03_reverse.png" loading="lazy" alt="Rescaled diffusion routes blooming out from Null Island into nine countries.">
        <figcaption>Rescaled DDIM trajectories \\(z_t = \\sqrt{\\bar{\\alpha}_t}\\,x_t\\) emerging from Null Island (0, 0) into cities across nine countries.</figcaption>
      </figure>
      <div class="math-block">$$\\begin{aligned}
\\hat{x}_0 &= \\sqrt{\\bar{\\alpha}_t}\\,x_t - \\sqrt{1 - \\bar{\\alpha}_t}\\,v_\\theta, \\qquad
\\hat{\\varepsilon} = \\sqrt{1 - \\bar{\\alpha}_t}\\,x_t + \\sqrt{\\bar{\\alpha}_t}\\,v_\\theta \\\\[4pt]
x_{t-1} &= \\sqrt{\\bar{\\alpha}_{t-1}}\\,\\hat{x}_0 + \\sqrt{1 - \\bar{\\alpha}_{t-1} - \\sigma_{\\text{step}}^2}\\,\\hat{\\varepsilon} + \\sigma_{\\text{step}}\\,z
\\end{aligned}$$</div>
      <p>
        Set \\(\\eta = 0\\) (so \\(\\sigma_{\\text{step}} = 0\\)) for deterministic DDIM; set \\(\\eta = 1\\) to recover
        stochastic DDPM posterior variance. Notice that DDIM is <em>not</em> DDPM with its noise deleted—its
        recombination coefficients explicitly preserve the spread already present in the initial Gaussian cloud.
      </p>
      <figure>
        <img src="figures/05_score_field.png" loading="lazy" alt="Learned score field at high noise versus low noise.">
        <figcaption>Same trained ScoreNet at high noise (one global sink) vs. low noise (distinct country basins). Inspect this live in the Playground.</figcaption>
      </figure>
      <p>
        <button class="btn small primary" type="button" data-preset="null-island">Launch Null Island (0, 0) map →</button>
      </p>
    </div>
  </section>

  <section class="sec" id="u04">
    <div class="rail">05<br>guidance</div>
    <div class="body">
      <h2>Asking for a country: Classifier-Free Guidance (CFG)</h2>
      <p>
        By Bayes’ rule, the conditional score splits into the unconditional score plus an implicit classifier gradient:
        \\(\\nabla \\log p_t(x \\mid y) = \\nabla \\log p_t(x) + \\nabla \\log p(y \\mid x_t)\\). We train one shared
        model with 15% <code>NO_LABEL</code> examples (drawn from the true city mix) and balanced labelled examples
        across the nine countries, then blend at sampling time:
      </p>
      <div class="math-block">$$v_w = v_{\\text{free}} + w\\,(v_{\\text{cond}} - v_{\\text{free}}), \\qquad \\nabla_x \\log p(\\text{country} \\mid x_t) = s_{\\text{cond}} - s_{\\text{free}}$$</div>
      <p>
        Note the convention: our \\(w = 1\\) is the plain conditional model, whereas Ho &amp; Salimans write
        \\((1 + w_{\\text{HS}})\\varepsilon_{\\text{cond}} - w_{\\text{HS}}\\varepsilon_{\\text{free}}\\), so
        \\(w_{\\text{ours}} = w_{\\text{HS}} + 1\\).
      </p>
      <figure>
        <img src="figures/09_guidance_field.png" loading="lazy" alt="Implicit classifier gradient pointing toward Japan, Brazil, and Germany.">
        <figcaption>The classifier that was never trained: \\(\\nabla \\log p(\\text{country} \\mid x_t)\\) recovered as the difference of two score predictions.</figcaption>
      </figure>
      <figure>
        <img src="figures/08_guidance.png" loading="lazy" alt="Japan requests across guidance strengths 0, 1, 2, and 4.">
        <figcaption>Raising guidance strengthens country membership up to a sweet spot (\\(w \\approx 2\\) gives 98.0% inside Japan) before over-extrapolating (\\(w = 4\\) drops to 92.8%).</figcaption>
      </figure>
      <p>
        <button class="btn small primary" type="button" data-preset="japan-cfg">Try asking for Japan (CFG) →</button>
        <button class="btn small secondary" type="button" data-preset="classifier-greece">Inspect live implicit classifier (Greece) →</button>
      </p>
    </div>
  </section>

  <section class="sec" id="u05">
    <div class="rail">06<br>flow</div>
    <div class="body">
      <h2>Flow Matching: straight lessons, curved journeys</h2>
      <p>
        Instead of a 1,000-step noise schedule, pair a Gaussian draw \\(z \\sim \\mathcal{N}(0, I)\\) and a city
        \\(c\\) independently, and connect them with a straight bridge \\(x_t = (1 - t)z + tc\\) of constant velocity
        \\(c - z\\). Individual bridges cross everywhere—so when a time-conditioned network \\(u_\\theta(x, t)\\)
        minimises squared error, it learns the conditional average velocity of all plausible bridges passing through
        \\((x, t)\\):
      </p>
      <div class="math-block">$$\\mathcal{L}(\\theta) = \\mathbb{E}\\!\\left[\\|u_\\theta(x_t, t) - (c - z)\\|^2\\right], \\qquad u^*(x, t) = \\mathbb{E}[c - z \\mid x_t = x] = \\frac{\\mathbb{E}[c \\mid x_t = x] - x}{1 - t}$$</div>
      <figure>
        <img src="figures/01_pairs_and_routes.png" loading="lazy" alt="Straight independently paired bridges next to curved generated ODE routes.">
        <figcaption>Left: straight training bridges with assigned endpoints. Right: the same Gaussian starts following the learned shared ODE field—paths curve to avoid crossings.</figcaption>
      </figure>
      <details>
        <summary>Proof in 3 lines: why averaging velocities preserves the exact marginal densities</summary>
        <p>For any smooth test function \\(f\\), differentiate its expectation along the bridges:</p>
        <div class="math-block">$$\\frac{d}{dt}\\,\\mathbb{E}[f(x_t)] = \\mathbb{E}[\\nabla f(x_t) \\cdot (c - z)] = \\mathbb{E}\\!\\bigl[\\nabla f(x_t) \\cdot \\mathbb{E}[c - z \\mid x_t]\\bigr] = \\mathbb{E}[\\nabla f(x_t) \\cdot u^*(x_t, t)]$$</div>
        <p>
          This is the weak form of the continuity equation \\(\\partial_t p_t + \\nabla \\cdot (p_t u^*) = 0\\).
          Integrating the averaged field transports the Gaussian cloud through the exact same intermediate
          distributions \\(p_t\\) as the crossing bridges.
        </p>
      </details>
      <p>
        <button class="btn small primary" type="button" data-preset="flow-bridges">Compare straight bridges vs. ODE routes →</button>
      </p>
    </div>
  </section>

  <section class="sec" id="u06">
    <div class="rail">07<br>compare</div>
    <div class="body">
      <h2>At a glance &amp; methodological notes</h2>
      <div class="table-scroll">
        <table>
          <thead><tr><th>Aspect</th><th>DDPM</th><th>Score Diffusion (DDIM)</th><th>Flow Matching</th></tr></thead>
          <tbody>
            <tr><td>Forward path</td><td>VP Markov chain (\\(t: 0 \\to 1000\\))</td><td>Same VP chain</td><td>Straight bridges \\(x_t = (1-t)z + tc\\) (\\(t: 0 \\to 1\\))</td></tr>
            <tr><td>Training target</td><td>Added noise \\(\\varepsilon\\) (3D) or \\(v\\) (2D)</td><td>\\(v = \\sqrt{\\bar{\\alpha}}\\,\\varepsilon - \\sqrt{1-\\bar{\\alpha}}\\,x_0\\)</td><td>Transport velocity \\(u = c - z\\)</td></tr>
            <tr><td>Sampling rule</td><td>Gaussian reverse transition + fresh noise</td><td>Deterministic/tunable DDIM recombination</td><td>Euler / Midpoint ODE integration of \\(dx/dt = u\\)</td></tr>
            <tr><td>Field geometry</td><td>Implicit score \\(-\\varepsilon / \\sqrt{1-\\bar{\\alpha}}\\)</td><td>Explicit score \\(\\nabla \\log p_t(x)\\)</td><td>Explicit transport velocity \\(u(x, t)\\)</td></tr>
          </tbody>
        </table>
      </div>

      <details>
        <summary>Historical VAE comparison &amp; why iterative refinement helps</summary>
        <figure style="margin-top:12px;">
          <img src="figures/10_vae.png" loading="lazy" alt="Diffusion samples versus a 2D and 16D VAE baseline on world cities.">
          <figcaption>Historical comparison on the earlier \\(\\varepsilon\\)-checkpoint: a 2D-latent VAE smears points across oceans (77.5% inside vs. 94.3% for diffusion), while an untuned 16D-latent VAE suffers posterior collapse. Tuned VAEs with KL annealing or free bits can mitigate collapse; the contrast illustrates why iterative refinement avoids one-shot mean regression.</figcaption>
        </figure>
      </details>

      <details>
        <summary>Scope, measurement caveats, and further reading</summary>
        <ul>
          <li><strong>Empirical fit, not unseen-city generalization:</strong> these models intentionally fit finite geographic point sets to make high-dimensional density transport visually inspectable.</li>
          <li><strong>Coarse outlines:</strong> Natural Earth polygons classify a few real coastal/island training cities (e.g. 6 of 118 Greek cities) as outside; always read median and 95th-percentile km distances alongside inside/outside percentages.</li>
          <li><strong>Coordinate transforms for vector fields:</strong> 2D score gradients transform inversely to axis scaling (\\(s_{\\text{deg}} = s_{\\text{model}} / \\text{scale}\\)), whereas flow velocities transform directly (\\(u_{\\text{deg}} = u_{\\text{model}} \\cdot \\text{scale}\\)).</li>
          <li><strong>Key references:</strong> Hyvärinen (2005) <em>Score Matching</em>; Vincent (2011) <em>DSM</em>; Song &amp; Ermon (2019) <em>NCSN</em>; Ho et al. (2020) <em>DDPM</em>; Song et al. (2021) <em>DDIM &amp; Score SDEs</em>; Ho &amp; Salimans (2022) <em>CFG</em>; Lipman et al. (2023) <em>Flow Matching</em>; Liu et al. (2023) <em>Rectified Flow</em>; Lin et al. (2024) <em>Zero Terminal SNR</em>.</li>
        </ul>
      </details>
    </div>
  </section>
  `,
};
