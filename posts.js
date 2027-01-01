// Single registry of every tutorial and blog post on this site.
// To publish a new piece:
//   1. Create its folder/file under tutorials/<slug>/index.html or posts/<slug>.html
//   2. Add one entry to the POSTS array below.

window.SITE_CONFIG = {
  title: "Engineering Notes & Tutorials",
  kicker: "Systems · AI · Robotics · GPUs",
  headline: "Visual tutorials and field notes on how machines actually work.",
  intro: "Interactive guides and short technical essays built from first principles — concrete numbers, clean mental models, and runnable code.",
  about: "A personal notebook of interactive tutorials and technical posts. Everything here is plain HTML, CSS, and JavaScript with zero build step.",
  githubUrl: "https://github.com/igtzolas179"
};

window.POSTS = [
  {
    title: "Trails to Places: DDPM, Score-Based Diffusion & Flow Matching",
    section: "Tutorials",
    featured: true,
    visual: "diffusion",
    accent: "teal",
    date: "2026-12-24",
    format: "Interactive · 6 in-browser models + 3D Earth & 2D Map",
    readTime: "30 min",
    url: "./tutorials/diffusion-trails-to-places/index.html",
    summary: "From Κοντορεβιθούλης dropping rice in the forest to live neural sampling in your browser. Dive from 1,293 coastal cities into Earth's core, bloom out of Null Island (0, 0) into nine countries, watch learned score sinks split across noise levels, inspect the implicit CFG classifier field, and see why 4-step Flow Matching cuts straight through Earth's mantle where DDPM zig-zags 19×.",
    tags: ["Diffusion", "Flow Matching", "Score Matching", "Generative Models"],
    extras: [
      { label: "Part 2: 1% Residual Nudge Guidance", url: "./tutorials/diffusion-guidance-nudge/index.html" },
      { label: "Training & PyTorch repo", url: "https://github.com/igtzolas179/diffusion-trails-to-places", external: true }
    ]
  },
  {
    title: "Steering Diffusion for 1% of the Cost: Residual Nudge Networks (Part 2)",
    section: "Tutorials",
    featured: true,
    visual: "diffusion",
    accent: "teal",
    date: "2026-12-30",
    format: "Interactive · 4 in-browser Float16 models + 4 live labs",
    readTime: "15 min",
    url: "./tutorials/diffusion-guidance-nudge/index.html",
    summary: "Can a tiny 2,386-parameter (4.7 KB) residual network steer a frozen unconditional Flow Matching model to any country with 100% accuracy — and what happens if you only call it once? Compare uniform winds vs. position-aware nudges, watch ||Δ|| drop 65× automatically as trajectories enter Japan, test single-jump teleportation (13 base / 1 nudge calls), and click watershed ridges to see why conditional fields feel rigid to noise.",
    tags: ["Diffusion", "Flow Matching", "CFG", "Guidance", "PyTorch"],
    extras: [
      { label: "Part 1: Trails to Places", url: "./tutorials/diffusion-trails-to-places/index.html" },
      { label: "Training & PyTorch repo", url: "https://github.com/igtzolas179/diffusion-trails-to-places", external: true }
    ]
  },
  {
    title: "Mixed-Horizon Branching GRPO (MH-GRPO): Multi-Turn Post-Training for LLMs",
    section: "Tutorials",
    featured: true,
    visual: "mhgrpo",
    accent: "blue",
    date: "2026-12-30",
    format: "Research Paper · 3 Live Labs + 300-Game Verified Benchmarks",
    readTime: "20 min",
    url: "./tutorials/mixed-horizon-grpo/index.html",
    summary: "Fork G=4 branches from the same intermediate board state (Anchor) with heterogeneous lookahead horizons h=[1,2,3,4] inside one GRPO advantage group — trained from scratch in PyTorch on Qwen3-1.7B/4B (1% LoRA, zero SFT, zero tools) on a single 32 GB M1 Max. Lifts Zero-Oracle Code Breaker wins 6.3× (6% → 38%, p < 10⁻⁴) with 30.1% fewer rollout turns than uniform fixed depth, 0.0% skipped anchors, and 4.2× calmer KL on 5×5 Battleship.",
    tags: ["GRPO", "LLM Post-Training", "RL", "PyTorch", "Research"],
    extras: [
      { label: "Paper PDF", url: "https://github.com/igtzolas179/mixed-horizon-grpo/blob/main/paper/MH_GRPO_Paper.pdf", external: true },
      { label: "Code & Eval JSONs", url: "https://github.com/igtzolas179/mixed-horizon-grpo", external: true }
    ]
  },
  {
    title: "How CUDA Runs on a GPU (Tesla T4)",
    section: "Tutorials", // "Tutorials" or "Posts"
    featured: true,
    visual: "cuda",
    accent: "emerald",
    date: "2026-12-22",
    format: "Interactive · 7 parts + Triton & 40-SM simulator",
    readTime: "20 min",
    url: "./tutorials/cuda-on-t4/index.html",
    summary: "One district, forty schools, four teachers per school. Zoom from CPU memory to a single warp lane, run a live 40-SM 4-resource placement simulator, break __syncthreads() in tiled matrix multiplication, explore coalescing & warp divergence, and bridge CUDA's student POV straight to Triton's class POV.",
    tags: ["CUDA", "Triton", "GPU", "Tesla T4", "Systems"],
    extras: [
      { label: "Colab T4 lab", url: "https://colab.research.google.com/github/igtzolas179/igtzolas179.github.io/blob/main/tutorials/cuda-on-t4/colab_t4_lab.ipynb", external: true },
      { label: "Source (.cu)", url: "./tutorials/cuda-on-t4/src/vector_add.cu" }
    ]
  },
  {
    title: "Tree Models from Scratch: Decision Trees, Random Forests & Gradient Boosting",
    section: "Tutorials",
    featured: true,
    visual: "trees",
    accent: "purple",
    date: "2026-12-24",
    format: "Interactive · 11 pages + 9 labs",
    readTime: "35 min",
    url: "./tutorials/tree-models-from-scratch/index.html",
    summary: "An intuition-first progression from Shannon entropy (weather, Guess Who?, and the 12-ball balance puzzle) through the Boston Housing bias–variance cliff and the 63.2% Random Forest bootstrap rule to a from-scratch PyTorch Gradient Boosting implementation — complete with linked Probability ↔ Log-odds charts, interactive 7-step boosting tables, and line-linked code.",
    tags: ["Decision Trees", "Random Forest", "Gradient Boosting", "PyTorch", "ML"],
    extras: [
      { label: "Notebooks & PyTorch repo", url: "https://github.com/igtzolas179/tree-models-from-scratch", external: true }
    ]
  },
  {
    title: "Deep RL Fundamentals: Dynamic Programming to PPO & DQN to SAC",
    section: "Tutorials",
    featured: true,
    visual: "rl",
    accent: "blue",
    date: "2026-12-24",
    format: "Interactive · 11 steps + 5 labs",
    readTime: "45 min",
    url: "./tutorials/rl-fundamentals/index.html",
    summary: "A complete, paged visual guide from tabular Dynamic Programming through on-policy policy gradients (REINFORCE, Actor-Critic, A2C/A3C, GAE, PPO) to off-policy continuous control (DQN, Double DQN, DDPG, TD3, SAC) — with 5 embedded interactive labs, animated sand-tray PPO clipping, and line-linked PyTorch code adapted from seungeunrho/minimalRL.",
    tags: ["RL", "Deep Learning", "PPO", "SAC", "PyTorch"],
    extras: [
      { label: "Sample code (minimalRL)", url: "./tutorials/rl-fundamentals/minimalRL/index.html" },
      { label: "Upstream minimalRL", url: "https://github.com/seungeunrho/minimalRL", external: true }
    ]
  },
  {
    title: "Building Teams of Superheroes: Dissecting Transformer Self-Attention",
    section: "Tutorials",
    featured: false,
    visual: "attention",
    accent: "rose",
    date: "2026-12-28",
    format: "Interactive · 8 steps + 5 live labs",
    readTime: "25 min",
    url: "./tutorials/transformer-superheroes/index.html",
    summary: "Dissect Transformer Self-Attention from first principles using superhero teams (Spider-Man, Superman, Ronaldo, Batman). Blend isolated traits into contextual embeddings, explore Q/K/V as three expert committees, watch unscaled Softmax collapse without 1/√d_k, test causal -∞ masking, and compare 3 multi-head committees side-by-side — before revealing how every team is a sentence of tokens.",
    tags: ["Transformers", "Self-Attention", "LLMs", "PyTorch"],
    extras: [
      { label: "Colab Notebook", url: "https://colab.research.google.com/github/igtzolas179/igtzolas179.github.io/blob/main/tutorials/transformer-superheroes/BuildingTeamsOfSuperheroes.ipynb", external: true },
      { label: "Medium Article", url: "https://medium.com/@ioannis.g.tzolas/transformer-intuitions-nlp-b387be0034a1", external: true },
      { label: "PyTorch (.py)", url: "./tutorials/transformer-superheroes/src/superhero_attention.py" }
    ]
  },
  {
    title: "Neural Networks as a Journalist: From Dot Products to Graph Neural Networks",
    section: "Tutorials",
    featured: false,
    visual: "gnn",
    accent: "amber",
    date: "2026-12-24",
    format: "Interactive · 10 steps + 6 live labs",
    readTime: "30 min",
    url: "./tutorials/nn-journalist/index.html",
    summary: "One metaphor across the deep-learning stack: embeddings are profiles, dot products are questions, matrices are questionnaires, and ReLU filters negative answers. Watch a single neuron rotate its question arrow, see ReLU fold XOR space, and train a real 2-layer GCN live in your browser to separate Zachary's 34-person Karate Club from only two labeled leaders.",
    tags: ["Neural Networks", "GNN", "GCN", "GAT", "PyTorch"],
    extras: [
      { label: "PyTorch GCN (.py)", url: "./tutorials/nn-journalist/src/journalist_gcn.py" },
      { label: "Single Neuron (.py)", url: "./tutorials/nn-journalist/src/single_neuron.py" }
    ]
  }
  // Example future post:
  // {
  //   title: "Your Next Post Title",
  //   section: "Posts",
  //   featured: false,
  //   date: "2027-01-10",
  //   format: "Article",
  //   readTime: "6 min",
  //   url: "./posts/your-next-post.html",
  //   summary: "A concise two-sentence summary of what the reader will learn.",
  //   tags: ["Robotics", "ROS 2"]
  // }
];
