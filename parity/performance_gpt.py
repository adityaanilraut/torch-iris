"""Training workloads carried over from the Iris bottleneck notebook."""

from collections import defaultdict
from statistics import median
from time import perf_counter

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils._python_dispatch import TorchDispatchMode
import torch_iris


class Block(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.ln1 = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.proj = nn.Linear(width, width)
        self.ln2 = nn.LayerNorm(width)
        self.fc1 = nn.Linear(width, 4 * width)
        self.fc2 = nn.Linear(4 * width, width)

    def forward(self, x):
        batch, length, width = x.shape
        q, k, v = (t.view(batch, length, self.heads, width // self.heads).transpose(1, 2)
                   for t in self.qkv(self.ln1(x)).split(width, dim=-1))
        attention = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(attention.transpose(1, 2).reshape(batch, length, width))
        return x + self.fc2(F.gelu(self.fc1(self.ln2(x))))


class GPT(nn.Module):
    def __init__(self, width, layers, heads, vocab, context):
        super().__init__()
        self.token = nn.Embedding(vocab, width)
        self.position = nn.Embedding(context, width)
        self.blocks = nn.Sequential(*(Block(width, heads) for _ in range(layers)))
        self.lnf = nn.LayerNorm(width)
        self.head = nn.Linear(width, vocab, bias=False)
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(module.weight, std=0.02)

    def forward(self, x):
        positions = torch.arange(x.size(1), device=x.device)
        return self.head(self.lnf(self.blocks(self.token(x) + self.position(positions))))


class SynchronizedTrace(TorchDispatchMode):
    def __init__(self):
        self.runs = []
        self.conversions = []

    def __enter__(self):
        self.runs.append(defaultdict(list))
        self.conversions.append(defaultdict(list))
        return super().__enter__()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        torch_iris.synchronize()
        start = perf_counter()
        value = func(*args, **(kwargs or {}))
        torch_iris.synchronize()
        elapsed = 1000 * (perf_counter() - start)
        self.runs[-1][str(func)].append(elapsed)
        if func == torch.ops.aten._to_copy.default:
            source = args[0]
            key = f"{source.device.type}/{source.dtype} -> {value.device.type}/{value.dtype}"
            if source.stride() != value.stride():
                key += " (strides changed)"
            self.conversions[-1][key].append(elapsed)
        return value

    @staticmethod
    def summarize(runs):
        return {op: {"calls_per_pass": [len(run.get(op, ())) for run in runs],
                     "median_total_ms": median(sum(run.get(op, ())) for run in runs)}
                for op in sorted(set().union(*runs))}

    def summary(self, warmup):
        return self.summarize(self.runs[warmup:])

    def conversion_summary(self, warmup):
        return self.summarize(self.conversions[warmup:])


def prepare_gpt(case):
    device = "iris:0"
    small = case.startswith("gpt-small")
    medium = case.startswith("gpt-mid")
    amp = not case.endswith("fp32")
    fused = "-fused-" in case
    tracing = case.endswith("trace")
    phase_timing = "-phases-" in case
    inference = "-inference-" in case
    batch = 4 if "-b4-" in case else 2 if "-b2-" in case else 1
    if small:
        width, layers, heads, vocab, context = 192, 3, 3, 4096, 128
    elif medium:
        width, layers, heads, vocab, context = 384, 6, 6, 8192, 256
    else:
        width, layers, heads, vocab, context = 768, 12, 12, 32000, 256
    accumulation = 1 if small or tracing else 4 // batch
    model = GPT(width, layers, heads, vocab, context).to(device)
    model.head.weight = model.token.weight
    metadata = {"parameters": sum(p.numel() for p in model.parameters()), "width": width,
                "layers": layers, "heads": heads, "vocab": vocab, "context": context,
                "batch": batch, "accumulation": accumulation, "amp": amp, "fused_adamw": fused}
    if inference:
        model.eval()
        inputs = torch.randint(vocab, (batch, context), device=device)

        @torch.inference_mode()
        def predict():
            return model(inputs)

        return predict, {**metadata, "tokens_per_step": batch * context}

    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, foreach=False, fused=fused)
    scaler = torch_iris.GradScaler(enabled=amp)
    data = torch.randint(vocab, (accumulation, batch, context + 1), device=device)
    trace = SynchronizedTrace() if tracing else None
    phase_samples = []

    def measure(phases, name, since):
        torch_iris.synchronize()
        now = perf_counter()
        phases[name] += (now - since) * 1000
        return now

    def microbatch(i, phases=None):
        x = data[i, :, :-1].contiguous()
        y = data[i, :, 1:].contiguous()
        if phases is not None:
            torch_iris.synchronize()
            start = perf_counter()
        with torch.autocast("iris", dtype=torch.float16, enabled=amp):
            logits = model(x)
            if phases is not None:
                start = measure(phases, "forward", start)
            loss = F.cross_entropy(logits.reshape(-1, vocab), y.reshape(-1)) / accumulation
        if phases is not None:
            start = measure(phases, "loss", start)
        scaler.scale(loss).backward()
        if phases is not None:
            measure(phases, "backward", start)
        return loss.detach()

    def step():
        optimizer.zero_grad(set_to_none=True)
        if trace is not None:
            with trace:
                return microbatch(0)
        phases = defaultdict(float) if phase_timing else None
        for i in range(accumulation):
            loss = microbatch(i, phases)
        if phase_timing:
            start = perf_counter()
        scaler.step(optimizer)
        scaler.update()
        if phase_timing:
            measure(phases, "optimizer", start)
            phase_samples.append(phases)
        return loss

    if trace is None:
        metadata["tokens_per_step"] = batch * context * accumulation
        metadata["check_training"] = lambda: int(optimizer.state[model.token.weight]["step"].item())
    else:
        metadata["trace"] = trace
    if phase_timing:
        metadata["phase_samples"] = phase_samples
    return step, metadata
