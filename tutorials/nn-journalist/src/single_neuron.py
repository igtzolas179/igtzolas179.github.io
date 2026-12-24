"""
Single Neuron as a Journalist — Learning One Question via Gradient Descent.
Adapted and modernized (visdom-free) from introduction_neural_nets.ipynb.

Run:
    python3 single_neuron.py
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim


def make_two_rays(seed: int = 42):
    torch.manual_seed(seed)
    x_values = torch.arange(1.0, 30.1).reshape(-1, 1)
    class_0_y = (1.0 / 3.0) * x_values + torch.randn_like(x_values)
    class_1_y = 1.5 * x_values + torch.randn_like(x_values)

    X = torch.cat(
        [
            torch.cat([x_values, class_0_y], dim=1),
            torch.cat([x_values, class_1_y], dim=1),
        ],
        dim=0,
    )
    y = torch.cat(
        [torch.zeros(len(x_values), 1), torch.ones(len(x_values), 1)],
        dim=0,
    )
    return X, y


class SingleNeuronJournalist(nn.Module):
    """Asks a single linear question: answer = w · x (no bias)."""

    def __init__(self):
        super().__init__()
        self.question = nn.Linear(2, 1, bias=False)

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        return self.question(X)


def main():
    X, y = make_two_rays()
    model = SingleNeuronJournalist()
    optimizer = optim.Adam(model.parameters(), lr=0.02)

    for epoch in range(1, 601):
        answers = model(X)
        loss = F.binary_cross_entropy_with_logits(answers, y)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if epoch in (1, 50, 150, 300, 600):
            with torch.no_grad():
                preds = (torch.sigmoid(answers) >= 0.5).float()
                acc = (preds == y).float().mean().item() * 100.0
                w0, w1 = model.question.weight[0].tolist()
                boundary_slope = -w0 / (w1 + 1e-8)
            print(
                f"epoch {epoch:3d} | loss={loss.item():.4f} | acc={acc:5.1f}% "
                f"| w=[{w0:+.3f}, {w1:+.3f}] | boundary slope={boundary_slope:+.3f}"
            )


if __name__ == "__main__":
    main()
