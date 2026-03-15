import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import gc
import argparse

import os
import csv

import torch._dynamo

from triton_flash_attn import triton_flash_attention

try:
    import flash_attn_custom_cuda
except ImportError:
    print("⚠️ 无法导入 flash_attn_custom_cuda！请确保已运行: python setup.py install")
    # 就算没编译好，我们也允许继续跑 naive 和 compiled

# ---------------------------------------------------------
# 1. Naive Batched Attention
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
# 2. Custom CUDA Wrapper
# ---------------------------------------------------------
class CustomCUDAAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int):
        super().__init__()
        self.num_heads = num_heads
        self.head_size = d_model // num_heads
        assert self.head_size == 64, "当前 CUDA Kernel 仅支持 head_dim=64"
        self.scale = 1.0 / math.sqrt(self.head_size)
        self.c_attn = nn.Linear(d_model, 3 * d_model, bias=False)
        self.c_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.size()
        qkv = self.c_attn(x)
        q, k, v = qkv.split(C, dim=2)
        
        q = q.view(B, T, self.num_heads, self.head_size).transpose(1, 2).contiguous()
        k = k.view(B, T, self.num_heads, self.head_size).transpose(1, 2).contiguous()
        v = v.view(B, T, self.num_heads, self.head_size).transpose(1, 2).contiguous()
        
        out_fp32 = flash_attn_custom_cuda.forward(q.float(), k.float(), v.float(), self.scale)
        out = out_fp32.to(x.dtype) 
        
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.c_proj(out)

class CustomTritonAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int):
        super().__init__()
        self.num_heads = num_heads
        self.head_size = d_model // num_heads
        self.scale = 1.0 / math.sqrt(self.head_size)
        self.c_attn = nn.Linear(d_model, 3 * d_model, bias=False)
        self.c_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.size()
        qkv = self.c_attn(x)
        q, k, v = qkv.split(C, dim=2)
        
        # 改变形状为 [Batch, Seq_Len, Heads, Head_Dim]
        q = q.view(B, T, self.num_heads, self.head_size)
        k = k.view(B, T, self.num_heads, self.head_size)
        v = v.view(B, T, self.num_heads, self.head_size)
        
        # 纯血 FP16 进入 Triton Kernel，没有强制转换开销！
        out = triton_flash_attention(q, k, v, self.scale)
        
        # 恢复形状
        out = out.view(B, T, C)
        return self.c_proj(out)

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
def run_benchmarks(model_type):
    device = torch.device("cuda")
    print(f"Running on device: {torch.cuda.get_device_name(device)}")
    print(f"Testing Model:   {model_type.upper()}")
    
    batch_size = 4
    d_model = 1024
    num_heads = 16
    
    # seq_lengths = [32, 64, 128, 256, 512, 1024, 2048, 4096]
    seq_lengths = list(range(200, 6001, 200))
    csv_filename = "benchmark_results.csv"

    # 初始化 CSV 文件（如果不存在则写入表头）
    file_exists = os.path.isfile(csv_filename)
    with open(csv_filename, mode='a', newline='') as csvfile:
        writer = csv.writer(csvfile)
        if not file_exists:
            writer.writerow(['Model', 'Seq_Len', 'Time_ms'])

    print("-" * 40)
    print(f"{'Seq_Len':<10} | {'Time (ms)':<15}")
    print("-" * 40)

    for seq_len in seq_lengths:
        x = torch.randn(batch_size, seq_len, d_model, device=device, dtype=torch.float16)
        time_str = "Error"
        model = None

        try:
            if model_type == "naive":
                model = NaiveBatchedAttention(d_model, num_heads, seq_len).to(device).half()
                model.eval()
                time_val = benchmark_forward(model, x)
                time_str = f"{time_val:.3f}"
                
            elif model_type == "compiled":
                # 👈 核心修复 1：每次循环前强制清空编译器的全局缓存
                torch._dynamo.reset() 
                
                base_model = NaiveBatchedAttention(d_model, num_heads, seq_len).to(device).half()
                base_model.eval()
                
                # 👈 核心修复 2：去掉 dynamic=True，让它针对当前具体的 seq_len 做极致的静态优化
                model = torch.compile(base_model, mode="reduce-overhead")
                
                with torch.no_grad():
                    _ = model(x) # 预热触发编译
                time_val = benchmark_forward(model, x)
                time_str = f"{time_val:.3f}"
                del base_model
            
            elif model_type == "triton":
                model = CustomTritonAttention(d_model, num_heads).to(device).half()
                model.eval()
                time_val = benchmark_forward(model, x)
                time_str = f"{time_val:.3f}"

            elif model_type == "cuda":
                model = CustomCUDAAttention(d_model, num_heads).to(device).half()
                model.eval()
                time_val = benchmark_forward(model, x)
                time_str = f"{time_val:.3f}"

        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                time_str = "OOM"
            else:
                raise e

        print(f"{seq_len:<10} | {time_str:<15}")
        
        # 将结果追加写入 CSV
        with open(csv_filename, mode='a', newline='') as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow([model_type, seq_len, time_str])
        
        # 极致内存清理
        if model is not None:
            del model
        del x
        gc.collect()
        torch.cuda.empty_cache()

    print("-" * 40)
    print(f"✅ 当前模型测试完成，结果已保存至 {csv_filename}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Attention Benchmark")
    parser.add_argument(
        "--model", 
        type=str, 
        choices=["naive", "compiled", "triton", "cuda"], 
        default="naive",
        help="选择要测试的模型类型：naive, compiled, triton 或者 cuda"
    )
    args = parser.parse_args()
    
    run_benchmarks(args.model)