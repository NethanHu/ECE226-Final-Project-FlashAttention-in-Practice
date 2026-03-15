import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import gc
import os
import csv
import torch._dynamo

# ---------------------------------------------------------
# Naive Attention 模块 (用于被 torch.compile 编译)
# ---------------------------------------------------------
class NaiveBatchedAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int, context_len: int):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_size = d_model // num_heads
        self.scale = math.sqrt(self.head_size)
        self.c_attn = nn.Linear(d_model, 3 * d_model, bias=False)
        self.c_proj = nn.Linear(d_model, d_model, bias=False)
        self.register_buffer("bias", torch.tril(torch.ones(context_len, context_len)).view(1, 1, context_len, context_len))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.size()
        qkv = self.c_attn(x)
        q, k, v = qkv.split(self.d_model, dim=2)
        k = k.view(B, T, self.num_heads, self.head_size).transpose(1, 2)
        q = q.view(B, T, self.num_heads, self.head_size).transpose(1, 2)
        v = v.view(B, T, self.num_heads, self.head_size).transpose(1, 2)
        
        att = (q @ k.transpose(-2, -1)) * (1.0 / self.scale)
        att = att.masked_fill(self.bias[:, :, :T, :T] == 0, float('-inf'))
        att = F.softmax(att, dim=-1)
        
        y = att @ v
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.c_proj(y)

# ---------------------------------------------------------
# 计时函数
# ---------------------------------------------------------
def benchmark_forward(model, x, num_warmup=10, num_iters=30):
    model.eval()
    with torch.no_grad():
        for _ in range(num_warmup):
            _ = model(x)
    torch.cuda.synchronize()

    start_events = [torch.cuda.Event(enable_timing=True) for _ in range(num_iters)]
    end_events = [torch.cuda.Event(enable_timing=True) for _ in range(num_iters)]

    with torch.no_grad():
        for i in range(num_iters):
            start_events[i].record()
            _ = model(x)
            end_events[i].record()

    torch.cuda.synchronize()
    times = [s.elapsed_time(e) for s, e in zip(start_events, end_events)]
    return np.mean(times)

# ---------------------------------------------------------
# 主程序
# ---------------------------------------------------------
def run_memory_benchmark():
    device = torch.device("cuda")
    print(f"Running on device: {torch.cuda.get_device_name(device)}")
    print("Testing torch.compile: Head Dimension Alignment (Simulating 24-Layer Network)")
    
    batch_size = 4
    num_heads = 16
    seq_len = 4096  
    NUM_LAYERS = 24  # 💡 新增：模拟 24 层 Transformer 的累积效应
    
    pairs = [
        {"tier": "Head=63 vs 64", "unaligned": 1008, "aligned": 1024}, 
        {"tier": "Head=127 vs 128", "unaligned": 2032, "aligned": 2048},
    ]
    
    csv_filename = "benchmark_memory_headdim.csv"
    import csv
    with open(csv_filename, mode='w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(['Tier', 'Type', 'D_Model', 'Time_ms'])

    print("-" * 65)
    print(f"{'Tier':<18} | {'Type':<10} | {'D_Model':<8} | {'Time 24-Layers (ms)':<15}")
    print("-" * 65)

    for pair in pairs:
        for seq_type in ["unaligned", "aligned"]:
            d_model = pair[seq_type]
            x = torch.randn(batch_size, seq_len, d_model, device=device, dtype=torch.float16)
            
            torch._dynamo.reset()
            base_model = NaiveBatchedAttention(d_model, num_heads, seq_len).to(device).half()
            base_model.eval()
            model = torch.compile(base_model, mode="reduce-overhead")
            
            try:
                with torch.no_grad():
                    _ = model(x)
                # 💡 增加 num_iters 到 50 彻底消除偶然性，并乘以 24 层
                base_time = benchmark_forward(model, x, num_iters=50)
                total_time = base_time * NUM_LAYERS
                time_str = f"{total_time:.3f}"
            except RuntimeError as e:
                if "out of memory" in str(e).lower():
                    time_str = "OOM"
                else:
                    raise e
            
            print(f"{pair['tier']:<18} | {seq_type:<10} | {d_model:<8} | {time_str:<15}")
            
            with open(csv_filename, mode='a', newline='') as csvfile:
                writer = csv.writer(csvfile)
                writer.writerow([pair['tier'], seq_type, d_model, time_str])
            
            del base_model
            del model
            del x
            import gc
            gc.collect()
            torch.cuda.empty_cache()

    print("-" * 65)
    print(f"✅ 维度对齐测试完成，结果已保存至 {csv_filename}")

if __name__ == "__main__":
    run_memory_benchmark()