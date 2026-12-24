# Engineering Notes & Tutorials (GitHub Pages Blog)

A zero-build, pure HTML/CSS/JS blog and interactive tutorial site — styled with a warm editorial aesthetic and designed to grow cleanly as you add more tutorials and articles.

---

## Structure

```text
.
├── index.html                              # Blog home page (Tutorials, Posts, About, tag filters)
├── style.css                               # Shared stylesheet for home & standard posts
├── posts.js                                # Single registry of all tutorials and posts
├── posts/
│   └── _template.html                      # Starter template for new written posts
└── tutorials/
    ├── cuda-on-t4/
    │   ├── index.html                      # Interactive CUDA on a Tesla T4 tutorial (5 parts)
    │   ├── colab_t4_lab.ipynb              # Companion Google Colab T4 notebook
    │   └── src/
    │       ├── vector_add_cpu.py           # Zero-GPU CPU index-math walkthrough
    │       ├── vector_add.cu               # Timed & verified vector addition
    │       ├── matrix_multiplication_1.cu  # Naive global-memory matmul
    │       └── matrix_multiplication_2_fast.cu  # Tiled shared-memory matmul (+ -DSKIP_SYNC_B lab)
    ├── diffusion-trails-to-places/
    │   ├── index.html                      # Interactive DDPM, Score Diffusion & Flow Matching tutorial
    │   ├── client_engine.js                # Zero-backend Float16 browser inference engine (6 neural models)
    │   ├── assets/                         # Exported Float16 checkpoints + city/coastal GeoJSON metadata
    │   └── vendor/katex/                   # Bundled offline KaTeX math typesetting
    └── rl-fundamentals/
        ├── index.html                      # Interactive Deep RL Fundamentals (DP → PPO & DQN → SAC)
        ├── dqn.py / double_dqn.py          # Standalone DQN / Double DQN examples
        └── minimalRL/                      # Sample PyTorch code adapted from seungeunrho/minimalRL (MIT)
```

---

## Credits & Attribution

- The PyTorch sample implementations used in **Deep RL Fundamentals** (`tutorials/rl-fundamentals/minimalRL/`) are sourced and adapted from [seungeunrho/minimalRL](https://github.com/seungeunrho/minimalRL) under the [MIT License](tutorials/rl-fundamentals/minimalRL/LICENSE).

---

## How to add a new tutorial or post

1. **Create the page:**
   - For a written post: copy `posts/_template.html` to `posts/my-post.html`.
   - For a rich interactive tutorial: create `tutorials/my-topic/index.html` (and link back to `../../index.html`).
2. **Register it in [posts.js](posts.js):** add one object to `window.POSTS` with `section: "Tutorials"` or `section: "Posts"`. The home page and tag filters update automatically.

---

## Preview locally

No static-site generator or build step needed — open `index.html` directly in your browser:

```bash
open index.html        # macOS
```

Or walk through the CUDA index math on CPU (no GPU required):

```bash
python3 tutorials/cuda-on-t4/src/vector_add_cpu.py --size 10 --threads 4
python3 tutorials/cuda-on-t4/src/vector_add_cpu.py --size 1000000 --threads 256
```

---

## Deploying on GitHub Pages

- **Recommended for a personal multi-post blog:** push this folder to a repo named `<your-username>.github.io` so your blog lives cleanly at `https://<your-username>.github.io/` and the CUDA tutorial lives at `https://<your-username>.github.io/tutorials/cuda-on-t4/`.
- Replace `<your-username>` and `<your-repo>` in `posts.js` and `tutorials/cuda-on-t4/colab_t4_lab.ipynb` before pushing.
- In GitHub: **Settings → Pages → Build and deployment → Deploy from a branch (`main` / `/ (root)`)**.
