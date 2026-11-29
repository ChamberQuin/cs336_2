from typing import Iterable

from jaxtyping import Float, Int
import torch

def softmax(x: Float[torch.Tensor, " ..."], dim: int, temperature: float = 1.0) -> Float[torch.Tensor, " ..."]:
    # 由于 softmax 对“给所有输入同时加上同一个常数”是不变的，取指定维度的 max，用 x[i] - max 来保证 x[i].exp() ∈ (0, 1]，降低 exp 溢出 inf 的风险
    max = torch.max(x, dim = dim, keepdim=True).values
    shifted = torch.sub(x, max)
    exp = torch.exp(shifted / temperature)
    sum = torch.sum(exp, dim = dim, keepdim=True)
    return exp / sum

def cross_entropy(inputs: Float[torch.Tensor, " batch vocab"], targets: Int[torch.Tensor, " batch"]) -> Float[torch.Tensor, ""]:
    max = torch.max(inputs, dim = -1, keepdim = True).values
    inputs = inputs - max

    target_logits = torch.gather(inputs, dim = 1, index = targets.unsqueeze(1))

    loss = torch.log(torch.sum(torch.exp(inputs), dim = -1)) - target_logits
    return torch.mean(loss)

def gradient_clipping(params: Iterable[torch.nn.Parameter], max_lr_norm: float) -> float:
    eps = 1e-6

    grads = sum([torch.sum(p.grad**2) for p in params if p.grad is not None])
    norm = torch.sqrt(grads)

    if norm >= max_lr_norm:
        scale_factor = max_lr_norm / (norm + eps)
        for p in params:
            if p.grad is None:
                continue
            p.grad.mul_(scale_factor)
    return norm