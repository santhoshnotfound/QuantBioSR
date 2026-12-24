import torch
import torch.nn as nn


class ResidualDnCNN(nn.Module):
    """Full-resolution residual CNN, without batch normalization."""
    def __init__(self):
        super().__init__()
        self.input = nn.Conv2d(1, 64, 3, padding=1)
        self.hidden = nn.ModuleList([nn.Conv2d(64, 64, 3, padding=1) for _ in range(12)])
        self.output = nn.Conv2d(64, 1, 3, padding=1)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        y = self.relu(self.input(x))
        for layer in self.hidden:
            y = self.relu(layer(y))
        return x + self.output(y)


if __name__ == "__main__":
    model = ResidualDnCNN()
    with torch.no_grad():
        y = model(torch.rand(1, 1, 128, 128))
    print("Output shape:", tuple(y.shape))
    print("Parameters:", sum(p.numel() for p in model.parameters()))
    print("Convolution weights:", sum(m.weight.numel() for m in model.modules() if isinstance(m, nn.Conv2d)))
