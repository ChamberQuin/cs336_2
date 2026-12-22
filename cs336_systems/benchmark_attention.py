import torch
from torch import nn, Tensor
from jaxtyping import Float
import einx
import pandas as pd

from cs336_systems.benchmark import benchmark_fn, timeit_perf
from cs336_systems.cs336_1.model import scaled_dot_product_attention

DEVICE = 'cuda'
PRINT_VERBOSE = False
MB = 1024**2
ENABLE_COMPILE = False

class NaiveSelfAttention(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, Q: Float[Tensor, " ... seq_len d_h"], K: Float[Tensor, " ... seq_len d_h"], V: Float[Tensor, " ... seq_len d_h"]) -> Float[Tensor, " ... seq_len d_h"]:
        *b, seq_len, d_h = Q.size()

        # 给 seq 插入长度为 1 的维度，让 pytorch 比较时通过广播生成 (query, key) 形状的 mask
        seq = torch.arange(seq_len, device=Q.device)
        # 构造 query 列向量
        qi = einx.rearrange('query -> b... query 1', seq, b = [1] * len(b))
        # 构造 key 行向量
        kj = einx.rearrange('key -> b... 1 key', seq, b=[1] * len(b))
        # 构造 mask
        causal_mask = qi >= kj

        return scaled_dot_product_attention(Q=Q, K=K, V=V, mask=causal_mask)

@timeit_perf(sync_cuda=True, verbose=False)
def forward_pass(attention, Q, K, V):
    y = attention(Q, K, V)

@timeit_perf(sync_cuda=True, verbose=False)
def backward_only(loss):
    loss.backward(retain_graph=True)

def benchmark_backward(d_h, seq_len):
    device = DEVICE
    Q = torch.rand(seq_len, d_h, device=device, requires_grad=True)
    K = torch.rand(seq_len, d_h, device=device, requires_grad=True)
    V = torch.rand(seq_len, d_h, device=device, requires_grad=True)

    attention = NaiveSelfAttention()
    # 禁用 compiler 复用内存空间，否则不能开 retain_graph 对同一个 loss 多次求求导
    if ENABLE_COMPILE:
        torch._functorch.config.donated_buffer = False
        attention = torch.compile(attention)
    attention = attention.to(device)

    y = attention(Q, K, V)
    loss = y.mean()

    def backward():
        Q.grad = K.grad = V.grad = None
        return backward_only(loss)

    torch.cuda.reset_peak_memory_stats(device)
    time = benchmark_fn(backward, "backward", warmup_iters=5, execution_rounds=100, should_print=PRINT_VERBOSE)
    allocated = torch.cuda.memory_allocated(device) / MB
    reserved = torch.cuda.memory_reserved(device) / MB
    peak_allocated = torch.cuda.max_memory_allocated(device) / MB

    return {
        "backward_time": time,
        "backward_mem_alloc": allocated,
        "backward_mem_reserved": reserved,
        "backward_peak_alloc": peak_allocated,
    }

def benchmark_forward(d_h, seq_len):
    device = DEVICE
    Q = torch.rand(seq_len, d_h, device=device)
    K = torch.rand(seq_len, d_h, device=device)
    V = torch.rand(seq_len, d_h, device=device)

    attention = NaiveSelfAttention()
    if ENABLE_COMPILE:
        attention = torch.compile(attention)
    attention = attention.to(device)

    def forward():
        return forward_pass(attention, Q, K, V)

    with torch.no_grad():
        torch.cuda.reset_peak_memory_stats(device)
        time = benchmark_fn(forward, "forward", warmup_iters=5, execution_rounds=100, should_print=PRINT_VERBOSE)
        allocated = torch.cuda.memory_allocated(device) / MB
        reserved = torch.cuda.memory_reserved(device) / MB
        peak_allocated = torch.cuda.max_memory_allocated(device) / MB

    return {
        "forward_time": time,
        "forward_mem_alloc": allocated,
        "forward_mem_reserved": reserved,
        "forward_peak_alloc": peak_allocated,
    }

def benchmark_attention(d_h, seq_len, run_backward=True):
    try:
        forward_res = benchmark_forward(d_h, seq_len)
        if run_backward:
            backward_res = benchmark_backward(d_h, seq_len)
        else:
            backward_res = {
                "backward_time": None,
                "backward_mem_alloc": None,
                "backward_mem_reserved": None,
                "backward_peak_alloc": None
            }
        res = {**forward_res, **backward_res}
        res['d_h'] = d_h
        res['seq_len'] = seq_len
        return res
    except Exception as e:
        print(f"Error benchmark d_h={d_h} seq_len={seq_len} {e}")
        return {
            'd_h': d_h,
            'seq_len': seq_len,
            'forward_time': None,
            'forward_mem_alloc': None,
            'forward_mem_reserved': None,
            'forward_peak_alloc': None,
            'backward_time': None,
            'backward_mem_alloc': None,
            'backward_mem_reserved': None,
            'backward_peak_alloc': None,
        }

def benchmark_naive_attention():
    d_h_list = [16, 32, 64, 128]
    seq_len_list = [256, 1024, 4096, 8192, 16384]
    results = []

    for d_h in d_h_list:
        for seq_len in seq_len_list:
            print(f"Benchmark d_h={d_h}, seq_len={seq_len}...")
            result = benchmark_attention(d_h, seq_len)
            results.append(result)

    df = pd.DataFrame(results)
    columns = [
        'd_h', 'seq_len', 
        'forward_time', 'forward_mem_alloc', 'forward_mem_reserved', 'forward_peak_alloc',
        'backward_time', 'backward_mem_alloc', 'backward_mem_reserved', 'backward_peak_alloc',
    ]
    df = df[columns]

    print(f"Attention Benchmark")
    print(df.to_markdown(index=False, floatfmt=".4f"))

    with open('attention_benchmark.md', 'w') as f:
        f.write("# Attention Benchmark\n\n")
        f.write(df.to_markdown(index=False, floatfmt=".4f"))

if __name__ == "__main__":
    benchmark_naive_attention()
