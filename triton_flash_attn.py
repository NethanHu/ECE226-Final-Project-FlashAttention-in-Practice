import torch
import triton
import triton.language as tl

@triton.jit
def _flash_attn_fwd_kernel(
    Q, K, V, sm_scale,
    Out,
    stride_qz, stride_qh, stride_qm, stride_qk,
    stride_kz, stride_kh, stride_kn, stride_kk,
    stride_vz, stride_vh, stride_vk, stride_vn,
    stride_oz, stride_oh, stride_om, stride_on,
    Z, H, N_CTX,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, HEAD_DIM: tl.constexpr
):
    # 获取当前 block 的索引
    start_m = tl.program_id(0)
    off_hz = tl.program_id(1)
    
    # 获取 batch 和 head 的偏移
    off_z = off_hz // H
    off_h = off_hz % H

    # 定位 Q 的基指针
    q_offset = off_z.to(tl.int64) * stride_qz + off_h.to(tl.int64) * stride_qh
    k_offset = off_z.to(tl.int64) * stride_kz + off_h.to(tl.int64) * stride_kh
    v_offset = off_z.to(tl.int64) * stride_vz + off_h.to(tl.int64) * stride_vh
    o_offset = off_z.to(tl.int64) * stride_oz + off_h.to(tl.int64) * stride_oh

    # Block 级别的偏移量
    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, HEAD_DIM)

    # Q, K, V 的具体数据指针
    q_ptrs = Q + q_offset + offs_m[:, None] * stride_qm + offs_k[None, :] * stride_qk
    k_ptrs = K + k_offset + offs_n[:, None] * stride_kn + offs_k[None, :] * stride_kk
    v_ptrs = V + v_offset + offs_n[:, None] * stride_vk + offs_k[None, :] * stride_vn
    
    # 寄存器中的累加器和中间变量
    m_i = tl.zeros([BLOCK_M], dtype=tl.float32) - float("inf")
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

    # 加载 Q (留在 SRAM/Registers)
    q = tl.load(q_ptrs, mask=offs_m[:, None] < N_CTX, other=0.0)

    # 内层循环：遍历 K 和 V 的块 (Tiling)
    # 对于 Causal Mask，我们只需要计算到对角线即可
    for start_n in range(0, (start_m + 1) * BLOCK_M, BLOCK_N):
        start_n = tl.multiple_of(start_n, BLOCK_N)
        
        # 掩码控制越界
        offs_n_curr = start_n + offs_n
        k_mask = offs_n_curr[:, None] < N_CTX
        v_mask = offs_n_curr[:, None] < N_CTX

        # 加载 K 和 V 的块
        k = tl.load(k_ptrs, mask=k_mask, other=0.0)
        v = tl.load(v_ptrs, mask=v_mask, other=0.0)

        # Q @ K^T
        qk = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
        qk += tl.dot(q, tl.trans(k))
        qk *= sm_scale

        # 应用 Causal Mask
        causal_mask = offs_m[:, None] >= offs_n_curr[None, :]
        qk = tl.where(causal_mask, qk, float("-inf"))

        # Online Softmax
        m_ij = tl.max(qk, 1)
        m_i_new = tl.maximum(m_i, m_ij)
        alpha = tl.exp(m_i - m_i_new)
        p = tl.exp(qk - m_i_new[:, None])
        
        # 更新累加器
        acc *= alpha[:, None]
        acc += tl.dot(p.to(tl.float16), v)
        
        # 更新统计量
        l_i = l_i * alpha + tl.sum(p, 1)
        m_i = m_i_new
        
        # 指针步进
        k_ptrs += BLOCK_N * stride_kn
        v_ptrs += BLOCK_N * stride_vk

    # 归一化并写回输出
    acc = acc / l_i[:, None]
    
    offs_n_out = tl.arange(0, HEAD_DIM)
    o_ptrs = Out + o_offset + offs_m[:, None] * stride_om + offs_n_out[None, :] * stride_on
    tl.store(o_ptrs, acc.to(tl.float16), mask=offs_m[:, None] < N_CTX)

# Python 包装器
def triton_flash_attention(q, k, v, sm_scale):
    # 获取形状
    Z, N_CTX, H, HEAD_DIM = q.shape
    
    # 确保内存连续
    q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
    out = torch.empty_like(q)

    # 设置 Triton Kernel 自动调优的超参数块大小
    BLOCK_M = 128
    BLOCK_N = 64

    # 启动 1D Grid
    grid = (triton.cdiv(N_CTX, BLOCK_M), Z * H, 1)

    # 调用 Kernel
    _flash_attn_fwd_kernel[grid](
        q, k, v, sm_scale,
        out,
        q.stride(0), q.stride(2), q.stride(1), q.stride(3),
        k.stride(0), k.stride(2), k.stride(1), k.stride(3),
        v.stride(0), v.stride(2), v.stride(1), v.stride(3),
        out.stride(0), out.stride(2), out.stride(1), out.stride(3),
        Z, H, N_CTX,
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, HEAD_DIM=HEAD_DIM,
    )
    return out