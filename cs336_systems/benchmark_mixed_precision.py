from torch import nn
import torch

class ToyModel(nn.Module):
    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_features, 10, bias=False)
        self.ln = nn.LayerNorm(10)
        self.fc2 = nn.Linear(10, out_features, bias=False)
        self.relu = nn.ReLU()

    def forward(self, x):
        print(f"input params: {self.x.dtype}")
        print(f"fc1 params: {self.fc1.weight.dtype}")
        print(f"ln params: {self.ln.weight.dtype}")
        print(f"fc2 params: {self.fc2.weight.dtype}")
        x = self.fc1.forward(x)
        print(f"fc1/ff output: {x.dtype}")
        x = self.relu.forward(x)
        x = self.ln.forward(x)
        print(f"ln/layernorm output: {x.dtype}")
        x = self.fc2.forward(x)
        print(f"logits: {x.dtype}")
        return x

if __name__ == "__main__":
    model = ToyModel(10, 10)
    device = "cuda"
    dtype = torch.float16
    # dtype = torch.bf16
    model.to(device)

    with torch.autocast(device_type=device, dtype=dtype):
        x = torch.rand(1, 10, device=device, dtype=dtype)
        y = model(x)

        loss = (y**2).sum()
        print(f"loss: {loss.dtype}")

        loss.backward()
        print(f"fc1 gradient: {model.fc1.weight.grad.dtype}")