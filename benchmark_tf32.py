import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import gc
import csv

# ---------------------------------------------------------
# Naive Attention 模块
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
def run_tf32_benchmark():
    device = torch.device("cuda")
    print(f"Running on device: {torch.cuda.get_device_name(device)}")
    print("Testing Hardware Math Modes: TF32 (Tensor Cores) vs Pure FP32 (CUDA Cores)")
    
    batch_size = 4
    d_model = 1024
    num_heads = 16
    
    # 因为 FP32 非常占显存，我们测到 2048 即可，足以说明问题
    seq_lengths = [256, 512, 1024, 2048]
    
    csv_filename = "benchmark_tf32.csv"
    with open(csv_filename, mode='w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(['Seq_Len', 'TF32_State', 'Time_ms'])

    print("-" * 55)
    print(f"{'Seq_Len':<10} | {'TF32 State':<15} | {'Time (ms)':<15}")
    print("-" * 55)

    for seq_len in seq_lengths:
        # ⚠️ 核心细节：必须是 torch.float32，绝不能是 half！
        x = torch.randn(batch_size, seq_len, d_model, device=device, dtype=torch.float32)
        model = NaiveBatchedAttention(d_model, num_heads, seq_len).to(device) # 不加 .half()
        
        # --- 测试 1：强制关闭 TF32 (使用纯 CUDA Cores) ---
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        
        try:
            time_fp32 = benchmark_forward(model, x)
            str_fp32 = f"{time_fp32:.3f}"
        except RuntimeError as e:
            str_fp32 = "OOM" if "out of memory" in str(e).lower() else "Error"
            
        print(f"{seq_len:<10} | {'OFF (FP32)':<15} | {str_fp32:<15}")
        with open(csv_filename, mode='a', newline='') as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow([seq_len, 'OFF', str_fp32])

        # --- 测试 2：开启 TF32 (召唤 Tensor Cores) ---
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        
        try:
            time_tf32 = benchmark_forward(model, x)
            str_tf32 = f"{time_tf32:.3f}"
        except RuntimeError as e:
            str_tf32 = "OOM" if "out of memory" in str(e).lower() else "Error"
            
        print(f"{seq_len:<10} | {'ON (TF32)':<15} | {str_tf32:<15}")
        with open(csv_filename, mode='a', newline='') as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow([seq_len, 'ON', str_tf32])
            
        del model
        del x
        gc.collect()
        torch.cuda.empty_cache()

    print("-" * 55)
    print(f"✅ TF32 硬件加速测试完成，结果已保存至 {csv_filename}")

if __name__ == "__main__":
    run_tf32_benchmark()