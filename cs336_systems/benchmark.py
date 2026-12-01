
from functools import wraps
import statistics
import timeit

import torch

from cs336_systems.cs336_1.model import Transformer
from cs336_systems.cs336_1.nn_util import cross_entropy

VOCAB_SIZE = 10000
BATCH_SIZE = 4
CONTEXT_LENGTH = 512
ROPE_THETA = 10000.0
DEVICE = "cuda"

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

def init_lm(d_model, d_ff, num_layers, num_heads, context_length):
    lm = Transformer(VOCAB_SIZE, context_length, d_model, num_layers, num_heads, d_ff, ROPE_THETA)
    return lm

def generate_batch(context_length: int, batch_size = BATCH_SIZE, device = DEVICE):
    return torch.randint(low=0, high=VOCAB_SIZE, size=(batch_size, context_length), device=device)

# func: call torch.cuda.synchronize() after each step
def benchmark_fn(func, func_name, args):
    for i in range(args.warmup_iters):
        func()

    times = timeit.repeat(func(), number=1, repeat=args.execution_rounds)

    avg = statistics.mean(times)
    std = statistics.stdev(times)
    median = statistics.median(times)
    max_time = max(times)

    if args.should_print:
        print(f"benchmark func: {func_name} {avg} {std} {median} {max_time}")

def timeit_perf(sync_cuda = True, verbose = True):
    def decorator(fn):
        @wraps(fn)
        def wrapper(*args, **kwargs):
            if sync_cuda:
                torch.cuda.synchronize()
            start = timeit.default_timer()
            fn()
            if sync_cuda:
                torch.cuda.synchronize()
            elapsed = timeit.default_timer() - start
            if verbose:
                print(f"[{fn.__name__}] elapsed {elapsed:6f} sec")
            return elapsed
        return wrapper
    return decorator

@timeit_perf(verbose=True)
def forward_pass(lm, data):
    lm.forward(data)

def benchmark_forward(lm, args):
    context_length = lm.context_length
    data = generate_batch(context_length)
    func = lambda: forward_pass(lm, data)
    benchmark_fn(func, "forward_pass", args)

@timeit_perf(verbose=True)
def backward_pass(lm, x, y):
    y_pred = lm.forward(x)
    loss = cross_entropy(y_pred, y)
    loss.backward()

def benchmark_backward(lm, args):
    context_length = lm.context_length
    x = generate_batch(context_length)
    y = generate_batch(context_length)
    func = lambda: backward_pass(lm, x, y)
    benchmark_fn(func, "backward_pass", args)

if __name__ == "__main__":
    args = {
        "warmup_iters": 5,
        "execution_rounds": 10,
        "should_print": True,
    }
    
    lm = init_lm(**small_model_conf)

    benchmark_forward(lm, args)
    # benchmark_backward(lm, args)