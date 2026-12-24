"""
JournalistNetwork — 2-Layer Graph Convolutional Network on Zachary's Karate Club.
Standalone pure-PyTorch implementation (zero torch_geometric / visdom required).
Adapted and modernized from graph_convolutional_network.ipynb:
  - Uses D_tilde^(-1/2) @ (A + I) @ D_tilde^(-1/2) (degree of A_tilde, not A)
  - Removes final-layer ReLU before CrossEntropyLoss so logits span all 4 quadrants
  - Semi-supervised: labels ONLY 2 of 34 members (node 0 = Mr. Hi, node 33 = Officer John A.)

Run:
    python3 journalist_gcn.py
"""
import torch
import torch.nn as nn
import torch.optim as optim

# Exact 78 undirected edges of Zachary's (1977) Karate Club (34 members)
KARATE_EDGES = [
    (0, 1), (0, 2), (0, 3), (0, 4), (0, 5), (0, 6), (0, 7), (0, 8),
    (0, 10), (0, 11), (0, 12), (0, 13), (0, 17), (0, 19), (0, 21), (0, 31),
    (1, 2), (1, 3), (1, 7), (1, 13), (1, 17), (1, 19), (1, 21), (1, 30),
    (2, 3), (2, 7), (2, 8), (2, 9), (2, 13), (2, 27), (2, 28), (2, 32),
    (3, 7), (3, 12), (3, 13), (4, 6), (4, 10), (5, 6), (5, 10), (5, 16),
    (6, 16), (8, 30), (8, 32), (8, 33), (9, 33), (13, 33), (14, 32), (14, 33),
    (15, 32), (15, 33), (18, 32), (18, 33), (19, 33), (20, 32), (20, 33),
    (22, 32), (22, 33), (23, 25), (23, 27), (23, 29), (23, 32), (23, 33),
    (24, 25), (24, 27), (24, 31), (25, 31), (26, 29), (26, 33), (27, 33),
    (28, 31), (28, 33), (29, 32), (29, 33), (30, 32), (30, 33), (31, 32),
    (31, 33), (32, 33),
]

# Ground-truth split after the club conflict (0 = Mr. Hi, 1 = Officer John A.)
ACTUAL_FACTIONS = torch.tensor(
    [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 1, 0,
     0, 1, 0, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    dtype=torch.long,
)


def build_normalized_adjacency(num_nodes: int = 34) -> torch.Tensor:
    A = torch.zeros((num_nodes, num_nodes), dtype=torch.float32)
    for u, v in KARATE_EDGES:
        A[u, v] = 1.0
        A[v, u] = 1.0

    # Add self-loops so every member keeps their own opinion during aggregation
    A_tilde = A + torch.eye(num_nodes)

    # Symmetric normalization: D_tilde^(-1/2) @ A_tilde @ D_tilde^(-1/2)
    deg_tilde = A_tilde.sum(dim=1)
    inv_sqrt_deg = torch.diag(deg_tilde.pow(-0.5))
    return inv_sqrt_deg @ A_tilde @ inv_sqrt_deg


class JournalistNetwork(nn.Module):
    """
    2-layer GCN framed as two rounds of interviews + neighbor aggregation:
      Round 1: hand every member Questionnaire 1 (W1), mix answers with friends, ReLU
      Round 2: hand every member Questionnaire 2 (W2), mix answers with friends -> 2D logits
    """

    def __init__(self, in_features: int = 34, hidden_features: int = 10, out_features: int = 2):
        super().__init__()
        self.questionnaire_1 = nn.Linear(in_features, hidden_features)
        self.questionnaire_2 = nn.Linear(hidden_features, out_features)
        self.relu = nn.ReLU()

    def forward(self, X: torch.Tensor, A_hat: torch.Tensor) -> torch.Tensor:
        # Round 1: ask questions (X @ W1^T), combine across direct friends (A_hat @ ...), gate with ReLU
        h = self.questionnaire_1(X)
        h = A_hat @ h
        h = self.relu(h)

        # Round 2: ask follow-up questions (W2), combine across friends again (2-hop receptive field)
        logits = self.questionnaire_2(h)
        logits = A_hat @ logits
        return logits  # No final ReLU before CrossEntropyLoss


def main():
    torch.manual_seed(42)
    N = 34
    X = torch.eye(N)  # One-hot identity feature per member
    A_hat = build_normalized_adjacency(N)

    # Semi-supervised labels: ONLY the 2 club leaders are labeled (-1 = ignored by CrossEntropyLoss)
    target_grouping = torch.full((N,), -1, dtype=torch.long)
    target_grouping[0] = 0       # Mr. Hi
    target_grouping[33] = 1      # Officer John A.

    model = JournalistNetwork(in_features=N, hidden_features=10, out_features=2)
    optimizer = optim.Adam(model.parameters(), lr=0.03)
    criterion = nn.CrossEntropyLoss(ignore_index=-1)

    for epoch in range(1, 201):
        logits = model(X, A_hat)
        loss = criterion(logits, target_grouping)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if epoch in (1, 10, 25, 60, 200):
            with torch.no_grad():
                preds = logits.argmax(dim=1)
                correct = (preds == ACTUAL_FACTIONS).sum().item()
            print(f"epoch {epoch:3d} | loss={loss.item():.4f} | club accuracy={correct}/{N} ({100*correct/N:.1f}%)")


if __name__ == "__main__":
    main()
