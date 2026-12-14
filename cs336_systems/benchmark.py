
from contextlib import nullcontext
from copy import deepcopy
from functools import wraps
import statistics
import timeit

import torch
import pandas as pd
import matplotlib.pyplot as plt

from cs336_systems.cs336_1.model import Transformer
from cs336_basics.model import BasicsTransformerLM
from cs336_systems.cs336_1.nn_util import cross_entropy
from cs336_systems.cs336_1.optimizer import AdamW
from cs336_systems.util import is_cuda_available
import cs336_systems.cs336_1.model as model_module

VOCAB_SIZE = 10000
BATCH_SIZE = 4
CONTEXT_LENGTH = 512
ROPE_THETA = 10000.0
DEVICE = "cuda" if is_cuda_available() else "cpu"

WARMUP_ITER = 3
EXECUTION_ROUND = 5
ENABLE_ANNOTATED_SCALED_DOT_PRODUCT_ATTENTION = False
ENABLE_MIXED_PRECISION = False 
ENABLE_MEMORY_PROFILE = False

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
    lm.to(DEVICE)
    return lm

def init_lm_baseline(d_model, d_ff, num_layers, num_heads, context_length):
    lm = BasicsTransformerLM(VOCAB_SIZE, context_length, d_model, num_layers, num_heads, d_ff, ROPE_THETA)
    lm.to(DEVICE)
    return lm

def generate_batch(context_length: int, batch_size = BATCH_SIZE, device = DEVICE):
    return torch.randint(low=0, high=VOCAB_SIZE, size=(batch_size, context_length), device=device)

# func: call torch.cuda.synchronize() after each step
def benchmark_fn(func, func_name, warmup_iters=WARMUP_ITER, execution_rounds=3, should_print=True):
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
            if is_cuda_available():
                if sync_cuda:
                    torch.cuda.synchronize()
                
                if ENABLE_MEMORY_PROFILE:
                    torch.cuda.memory._record_memory_history(max_entries = 1000000)

                if ENABLE_MIXED_PRECISION:
                    with torch.autocast(DEVICE, dtype=torch.bfloat16):
                        start = timeit.default_timer()
                        result = fn(*args, **kwargs)
                else:
                    start = timeit.default_timer()
                    result = fn(*args, **kwargs)

                if sync_cuda:
                    torch.cuda.synchronize()
                
                if ENABLE_MEMORY_PROFILE:
                    torch.cuda.memory._record_memory_history(enabled=None)
                    torch.cuda.memory._dump_snapshot("memory_snapshot_.pickle")
            else:
                start = timeit.default_timer()
                result = fn(*args, **kwargs)

            elapsed = timeit.default_timer() - start

            if verbose:
                print(f"[{fn.__name__}] elapsed {elapsed:6f} sec")

            return elapsed
        return wrapper
    return decorator

@timeit_perf(sync_cuda=True, verbose=True)
def forward_pass(lm, data, context_manager):
    with context_manager:
        lm.forward(data)

@torch.no_grad()
def benchmark_forward(lm, context_manager = nullcontext()):
    context_length = lm.context_length
    data = generate_batch(context_length)
    func = lambda: forward_pass(lm, data, context_manager)
    return benchmark_fn(func, "forward_pass")

@timeit_perf(sync_cuda=True, verbose=True)
def backward_pass(lm, x, y, context_manager):
    with context_manager:
        y_pred = lm.forward(x)
        loss = cross_entropy(y_pred, y)
        loss.backward()

def benchmark_backward(lm, context_manager = nullcontext()):
    context_length = lm.context_length
    x = generate_batch(context_length)
    y = generate_batch(context_length)
    func = lambda: backward_pass(lm, x, y, context_manager)
    return benchmark_fn(func, "backward_pass")

# 输入格式: {"small": {"fp32": {"fwd": 1, "bwd": 2}, "bf16": {"fwd": 1, "bwd": 2}}}
def plot_benchmark(data_frame):
    df = pd.json_normalize(list(data_frame.values()), sep="/")
    df.index = list(data_frame.keys())

    cols = ["fp32/fwd", "fp32/bwd", "fp16/fwd", "fp16/bwd", "bf16/fwd", "bf16/bwd"]
    ax = df[cols].plot.bar(
        figsize=(8, 4),
        rot=0,
        stacked=False,
    )

    ax.set_xlabel("Model")
    ax.set_ylabel("Time(s)")
    ax.legend(title="dtype / phrase")
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)

    # 自动调整布局
    plt.tight_layout()
    plt.savefig("model_benchmark.png", dpi=160)
    plt.close()

def benchmark_mixed_precision():
    # model -> dtype -> phrase
    results: dict[str, dict[str, dict[str, float]]] = {}

    for model_name, model_conf in model_confs.items():
        results[model_name] = {}
        model_conf = deepcopy(model_conf)
        model_conf["context_length"] = 128
        
        lm = init_lm(**model_conf)

        fwd_avg = benchmark_forward(lm)
        bwd_avg = benchmark_backward(lm)
        results[model_name]["fp32"] = {"fwd": fwd_avg, "bwd": bwd_avg}

        context_manager = torch.autocast(device_type=DEVICE, dtype=torch.float16)
        fwd_avg = benchmark_forward(lm, context_manager)
        bwd_avg = benchmark_backward(lm, context_manager)
        results[model_name]["fp16"] = {"fwd": fwd_avg, "bwd": bwd_avg}

        context_manager = torch.autocast(device_type=DEVICE, dtype=torch.bfloat16)
        fwd_avg = benchmark_forward(lm, context_manager)
        bwd_avg = benchmark_backward(lm, context_manager)
        results[model_name]["bf16"] = {"fwd": fwd_avg, "bwd": bwd_avg}

    print(f"results: {results}")
    plot_benchmark(results)

def benchmark_memory():
    model_conf = deepcopy(small_model_conf)
    context_length = 2048
    model_conf["context_length"] = context_length
    
    # lm = init_lm(**model_conf)
    lm = init_lm_baseline(**model_conf)
    optimizer = AdamW(lm.parameters())
    
    x = generate_batch(context_length)
    y = generate_batch(context_length)

    # for _ in range(1):
    #     y_pred = lm.forward(x)
    #     loss = cross_entropy(y_pred, y)
    #     optimizer.zero_grad()
    #     loss.backward()
    #     optimizer.step()
    
    torch.cuda.memory._record_memory_history(max_entries = 1000000)
    ctx = torch.autocast(device_type=DEVICE, dtype=torch.bfloat16)
    # ctx = nullcontext()
    for _ in range(3):
        with ctx:
            y_pred = lm.forward(x)
            loss = cross_entropy(y_pred, y)

        # 仍然能使用混合精度，因为退出 autocast 只是停止自动选择精度，不改变 forward 阶段已有 tensor 的 dtype，也不会撤销 forward 中发生的类型转换。
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

        # weight_new, optimizer_state_new = optimizer_fn(grad, optimizer_state_old, weight_old)

    torch.cuda.memory._dump_snapshot("memory_small_2048.pickle")
    torch.cuda.memory._record_memory_history(enabled=None)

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
    # benchmark_mixed_precision()
    benchmark_memory()
