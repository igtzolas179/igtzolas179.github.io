"""
Building Teams of Superheroes — Self-Attention, Causal Masking & Multi-Head Attention.
Clean, standalone pure-PyTorch implementation (bugs from draft notebook fixed):
  - Multiplies Q @ K^T (not Q @ Q^T)
  - Scales dot products by 1 / sqrt(d_k) before softmax
  - Applies causal lower-triangular -inf mask BEFORE softmax
  - Includes final output projection W_O after concatenating multi-head committees

Run:
    python3 superhero_attention.py
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalSelfAttentionHead(nn.Module):
    """One committee of experts asking 3 questionnaires (Q, K, V) to every team member."""

    def __init__(self, d_model: int, d_head: int):
        super().__init__()
        self.d_head = d_head
        self.query = nn.Linear(d_model, d_head, bias=False)  # what a hero wants to GET
        self.key = nn.Linear(d_model, d_head, bias=False)    # what a hero wants to GIVE
        self.value = nn.Linear(d_model, d_head, bias=False)  # what a hero POSSESSES

    def forward(self, teams: torch.Tensor, causal: bool = True):
        # teams: (batch_size / n_teams, seq_len / n_heroes, d_model / n_characteristics)
        B, T, _ = teams.shape

        q = self.query(teams)  # (B, T, d_head) — what each member looks for
        k = self.key(teams)    # (B, T, d_head) — what each member can offer
        v = self.value(teams)  # (B, T, d_head) — what each member contributes

        # Match every hero's Query against every teammate's Key, scaled by 1 / sqrt(d_head)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_head)  # (B, T, T)

        if causal:
            mask = torch.tril(torch.ones((T, T), device=teams.device, dtype=torch.bool))
            scores = scores.masked_fill(~mask, float("-inf"))

        weights = F.softmax(scores, dim=-1)  # each row sums to 1.0
        updated = weights @ v                # contextual embeddings: (B, T, d_head)
        return updated, weights


class MultiHeadSelfAttention(nn.Module):
    """Multiple specialized committees running in parallel, then mixed via W_O."""

    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        d_head = d_model // n_heads
        self.heads = nn.ModuleList(
            [CausalSelfAttentionHead(d_model, d_head) for _ in range(n_heads)]
        )
        self.out_proj = nn.Linear(d_model, d_model, bias=False)  # W_O mixing matrix

    def forward(self, teams: torch.Tensor, causal: bool = True):
        head_outputs = []
        head_weights = []
        for head in self.heads:
            out, w = head(teams, causal=causal)
            head_outputs.append(out)
            head_weights.append(w)

        concat = torch.cat(head_outputs, dim=-1)  # (B, T, d_model)
        return self.out_proj(concat), head_weights


def main():
    torch.manual_seed(42)

    # 4 superheroes with 5 characteristics: [flexibility, flying, strong_foot, show_off, caring]
    heroes = ["Spider-Man", "Superman", "Ronaldo", "Batman"]
    team = torch.tensor(
        [
            [0.9, 0.3, 0.7, 0.1, 0.9],  # Spider-Man
            [0.6, 1.0, 0.5, 0.2, 0.8],  # Superman
            [0.8, 0.1, 0.9, 0.7, 0.4],  # Ronaldo
            [0.7, 0.2, 0.6, 0.3, 0.6],  # Batman
        ],
        dtype=torch.float32,
    ).unsqueeze(0)  # batch of 1 team -> shape (1, 4, 5)

    # Project 5 hero traits into d_model = 12 (3 committees x 4 questions each)
    embed_proj = nn.Linear(5, 12, bias=False)
    mha = MultiHeadSelfAttention(d_model=12, n_heads=3)

    x = embed_proj(team)
    contextual, weights = mha(x, causal=True)

    print(f"Input team shape:       {tuple(team.shape)}")
    print(f"Contextual team shape:  {tuple(contextual.shape)}")
    print("\nHead 0 causal blending matrix (rows sum to 1.0, upper triangle = 0.0):")
    w0 = weights[0][0]
    for name, row in zip(heroes, w0):
        vals = "  ".join(f"{v.item():.2f}" for v in row)
        print(f"  {name:<11s} -> [ {vals} ]  (sum={row.sum().item():.2f})")


if __name__ == "__main__":
    main()
