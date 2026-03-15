#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <math.h>
#include <float.h>

// ----------------------------------------------------
// 硬件参数设定 (可以根据你的 3090 进行 Tune)
// 为了代码简洁，我们假设 head_dim = 64
// ----------------------------------------------------
#define Br 32  // Q 的行数块大小
#define Bc 32  // K, V 的列数块大小
#define d 64   // Head Dimension

// 宏：检查 CUDA 错误
#define CHECK_CUDA(x) TORCH_CHECK(x.device().is_cuda(), #x " must be a CUDA tensor")
#define CHECK_CONTIGUOUS(x) TORCH_CHECK(x.is_contiguous(), #x " must be contiguous")
#define CHECK_INPUT(x) CHECK_CUDA(x); CHECK_CONTIGUOUS(x)

__global__ void flash_attn_forward_tiled_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    float* __restrict__ O,
    const int batch_size,
    const int num_heads,
    const int seq_len,
    const float scale
) {
    // Grid 映射:
    // blockIdx.x = 处理的 Q 的行块 (Row Tile)
    // blockIdx.y = Head 维度
    // blockIdx.z = Batch 维度
    int bx = blockIdx.x;
    int head_idx = blockIdx.y;
    int batch_idx = blockIdx.z;

    // Block 映射: 
    // 每个线程处理当前 Block (Br) 中的一行
    int tx = threadIdx.x; 
    if (tx >= Br) return;

    // 当前线程对应的全局行号
    int row = bx * Br + tx; 
    
    // 计算当前 batch 和 head 的数据偏移量
    int qkv_offset = (batch_idx * num_heads + head_idx) * seq_len * d;

    // 1. 分配极速共享内存 (SRAM) 用于存放 K 和 V 的 Tile
    __shared__ float s_K[Bc][d];
    __shared__ float s_V[Bc][d];

    // 2. 分配线程私有的寄存器 (Registers)
    float r_Q[d];           // 存放当前线程负责的那一行 Q
    float r_O[d] = {0.0f};  // 存放输出累加器
    float m = -FLT_MAX;     // Online Softmax 的局部最大值
    float l = 0.0f;         // Online Softmax 的指数和

    // 3. 将 Q 的当前行加载到寄存器中
    if (row < seq_len) {
        for (int i = 0; i < d; ++i) {
            r_Q[i] = Q[qkv_offset + row * d + i];
        }
    }

    // 4. 外层循环：遍历 K 和 V 的 Tile
    int num_tiles = (seq_len + Bc - 1) / Bc;
    for (int c = 0; c < num_tiles; ++c) {
        
        // --- 阶段 A：协同加载 K 和 V 到共享内存 ---
        int col = c * Bc + tx; // 利用 32 个线程，刚好一人搬运一行
        if (col < seq_len) {
            for (int i = 0; i < d; ++i) {
                s_K[tx][i] = K[qkv_offset + col * d + i];
                s_V[tx][i] = V[qkv_offset + col * d + i];
            }
        }
        __syncthreads(); // 必须同步！等待所有人把 SRAM 填满

        // 如果当前线程负责的行已经超出 sequence length，就不计算了
        // if (row >= seq_len) continue;

        // --- 阶段 B：计算 Attention Score ---
        if (row < seq_len) {
            float m_prev = m;
            float m_curr = m_prev;
            float s_scores[Bc]; // 存在寄存器里的小数组，非常快

            for (int j = 0; j < Bc; ++j) {
                int col_idx = c * Bc + j;
                if (col_idx < seq_len && col_idx <= row) { // Causal Mask: 只看当前和之前的 Token
                    float score = 0.0f;
                    // Dot Product
                    for (int i = 0; i < d; ++i) {
                        score += r_Q[i] * s_K[j][i]; 
                    }
                    score *= scale;
                    s_scores[j] = score;
                    m_curr = fmaxf(m_curr, score); // 更新局部最大值
                } else {
                    s_scores[j] = -FLT_MAX; // 被 Mask 掉的地方
                }
            }

            // --- 阶段 C：Online Softmax 缩放与累加 ---
            float exp_diff = expf(m_prev - m_curr); 
            l *= exp_diff;
            for (int i = 0; i < d; ++i) {
                r_O[i] *= exp_diff; 
            }

            for (int j = 0; j < Bc; ++j) {
                int col_idx = c * Bc + j;
                if (col_idx < seq_len && col_idx <= row) {
                    float p = expf(s_scores[j] - m_curr); // 当前的 exp 分数
                    l += p;
                    for (int i = 0; i < d; ++i) {
                        r_O[i] += p * s_V[j][i]; // 累加新的 V
                    }
                }
            }
            m = m_curr;
        }
        __syncthreads(); // 等待所有线程算完，再进入下一个 Tile 的加载
    }

    // 5. 最终除以分母 l，并写回全局内存 (HBM)
    if (row < seq_len) {
        for (int i = 0; i < d; ++i) {
            O[qkv_offset + row * d + i] = r_O[i] / l;
        }
    }
}

// PyTorch 的 C++ 接口函数
torch::Tensor flash_attention_forward_cuda(
    torch::Tensor Q,
    torch::Tensor K,
    torch::Tensor V,
    float scale
) {
    // 检查输入是否连续和在 GPU 上
    CHECK_INPUT(Q);
    CHECK_INPUT(K);
    CHECK_INPUT(V);

    const int batch_size = Q.size(0);
    const int num_heads = Q.size(1);
    const int seq_len = Q.size(2);
    const int head_dim = Q.size(3);

    // 为了教学版本的简便，我们在此断言 head_dim = 64
    TORCH_CHECK(head_dim == d, "This kernel is hardcoded for head_dim=64 for SRAM simplicity.");

    auto O = torch::zeros_like(Q);

    // 设定 Grid 和 Block 维度
    // blockDim.x = Br (每个 Block 有 Br 个线程)
    // gridDim.x = 处理多少个 Q 的块
    // gridDim.y = num_heads
    // gridDim.z = batch_size
    dim3 gridDim((seq_len + Br - 1) / Br, num_heads, batch_size);
    dim3 blockDim(Br);

    flash_attn_forward_tiled_kernel<<<gridDim, blockDim>>>(
        Q.data_ptr<float>(),
        K.data_ptr<float>(),
        V.data_ptr<float>(),
        O.data_ptr<float>(),
        batch_size,
        num_heads,
        seq_len,
        scale
    );

    cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) {
        throw std::runtime_error("CUDA kernel failed: " + std::string(cudaGetErrorString(error)));
    }

    return O;
}

// 绑定到 Python
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("forward", &flash_attention_forward_cuda, "FlashAttention Forward (CUDA)");
}