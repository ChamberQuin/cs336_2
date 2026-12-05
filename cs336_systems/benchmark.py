
from copy import deepcopy
from functools import wraps
import statistics
import timeit

import torch
import pandas as pd
import matplotlib.pyplot as plt

from cs336_systems.cs336_1.model import Transformer
from cs336_systems.cs336_1.nn_util import cross_entropy
from cs336_systems.util import is_cuda_available
import cs336_systems.cs336_1.model as model_module

VOCAB_SIZE = 10000
BATCH_SIZE = 4
CONTEXT_LENGTH = 512
ROPE_THETA = 10000.0
DEVICE = "cuda" if is_cuda_available() else "cpu"

WARMUP_ITER = 5
ENABLE_ANNOTATED_SCALED_DOT_PRODUCT_ATTENTION = True

small_model_conf = {
    "d_model": 768,
    "d_ff": 3072,
    "num_layers": 12,
    "num_heads": 12,
    "context_length": 512
}

medium_model_conf = {
    "d_model": 1024,
    "d_ff": 4096,
    "num_layers": 24,
    "num_heads": 16,
    "context_length": 512
}

large_model_conf = {
    "d_model": 1280,
    "d_ff": 5120,
    "num_layers": 36,
    "num_heads": 20,
    "context_length": 512
}

xl_model_conf = {
    "d_model": 2560,
    "d_ff": 10240,
    "num_layers": 32,
    "num_heads": 32,
    "context_length": 512
}

b10_model_conf = {
    "d_model": 4608,
    "d_ff": 12288,
    "num_layers": 50,
    "num_heads": 36,
    "context_length": 512
}

model_confs = {
    "small": small_model_conf,
    "medium": medium_model_conf,
    "large": large_model_conf,
}

def init_lm(d_model, d_ff, num_layers, num_heads, context_length):
    lm = Transformer(VOCAB_SIZE, context_length, d_model, num_layers, num_heads, d_ff, ROPE_THETA, DEVICE)
    return lm

def generate_batch(context_length: int, batch_size = BATCH_SIZE, device = DEVICE):
    return torch.randint(low=0, high=VOCAB_SIZE, size=(batch_size, context_length), device=device)

# func: call torch.cuda.synchronize() after each step
def benchmark_fn(func, func_name, warmup_iters=WARMUP_ITER, execution_rounds=10, should_print=True):
    for i in range(warmup_iters):
        func()

    times = timeit.repeat(func, number=1, repeat=execution_rounds)

    avg = statistics.mean(times)
    std = statistics.stdev(times)
    median = statistics.median(times)
    max_time = max(times)

    if should_print:
        print(f"benchmark func: {func_name} {avg} {std} {median} {max_time}")
    
    return avg

def timeit_perf(sync_cuda = True, verbose = True):
    def decorator(fn):
        @wraps(fn)
        def wrapper(*args, **kwargs):
            if sync_cuda and is_cuda_available():
                torch.cuda.synchronize()
            start = timeit.default_timer()
            result = fn(*args, **kwargs)
            if sync_cuda and is_cuda_available():
                torch.cuda.synchronize()
            elapsed = timeit.default_timer() - start
            if verbose:
                print(f"[{fn.__name__}] elapsed {elapsed:6f} sec")
            return elapsed
        return wrapper
    return decorator

@timeit_perf(sync_cuda=True, verbose=True)
def forward_pass(lm, data):
    lm.forward(data)

def benchmark_forward(lm):
    context_length = lm.context_length
    data = generate_batch(context_length)
    func = lambda: forward_pass(lm, data)
    return benchmark_fn(func, "forward_pass")

@timeit_perf(sync_cuda=True, verbose=True)
def backward_pass(lm, x, y):
    y_pred = lm.forward(x)
    loss = cross_entropy(y_pred, y)
    loss.backward()

def benchmark_backward(lm):
    context_length = lm.context_length
    x = generate_batch(context_length)
    y = generate_batch(context_length)
    func = lambda: backward_pass(lm, x, y)
    return benchmark_fn(func, "backward_pass")

# 输入格式 {"model": [], "fwd": [], "bwd": []}
def plot_benchmark(data_frame):
    df = pd.DataFrame(data_frame)
    print(df)

    ax = df.plot.bar(
        x="model",
        y=["fwd", "bwd"],
        figsize=(8, 4),
        rot=0,
        stacked=False,
    )
    ax.set_ylabel("Time(s)")
    ax.set_title("Model Benchmark")
    ax.legend(["Forward", "Backward"])
    # 自动调整布局
    plt.tight_layout()
    plt.savefig("model_benchmark.png", dpi=160)
    plt.close()

def benchmark_model_list():
    results = {"model": [], "fwd": [], "bwd":[]}

    for model_name, model_conf in model_confs.items():
        model_conf = deepcopy(model_conf)
        lm = init_lm(**model_conf)
        fwd_avg = benchmark_forward(lm)
        bwd_avg = benchmark_backward(lm)
        results["model"].append(model_name)
        results["fwd"].append(fwd_avg)
        results["bwd"].append(bwd_avg)

    plot_benchmark(results)

def swap_scaled_dot_product_attention():
    if ENABLE_ANNOTATED_SCALED_DOT_PRODUCT_ATTENTION:
        model_module.scaled_dot_product_attention = (
            model_module.annotated_scaled_dot_product_attention
        )

if __name__ == "__main__":
    swap_scaled_dot_product_attention()

    lm = init_lm(**small_model_conf)

    # benchmark_forward(lm)
    # benchmark_backward(lm)
    benchmark_model_list()
    
