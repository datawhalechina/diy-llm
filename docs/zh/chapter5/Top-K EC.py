import torch
import torch.nn as nn
import torch.nn.functional as F

# 按字节切分输入
def byte_tokenize(text):
    return list(text.encode("utf-8"))

# 可学习的Byte Embedding
class ByteEmbedding(nn.Module):
    def __init__(self, dim=32):
        super().__init__()
        self.embed = nn.Embedding(256, dim)
    def forward(self, byte_ids):
        return self.embed(byte_ids)

# Expert FFN
class Expert(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim*4),
            nn.ReLU(),
            nn.Linear(dim*4, dim)
        )
    def forward(self, x):
        return self.ffn(x)

# EC MoE
class EC_MoE(nn.Module):
    def __init__(self, dim, num_experts, k):
        super().__init__()
        self.num_experts = num_experts
        self.k = k
        self.router = nn.Linear(dim, num_experts)
        self.experts = nn.ModuleList([Expert(dim) for _ in range(num_experts)])

    def forward(self, x, tokens=None, verbose=False):
        B_total = x.size(0)
        gate_scores = F.softmax(self.router(x), dim=-1)  # [B_total, E]

        # EC：每个专家从有效 token 中选择至多 k 个。
        scores_T = gate_scores.transpose(0, 1)  # [E, B_total]
        topk_scores, topk_idx = scores_T.topk(min(self.k, B_total), dim=-1)

        # 可视化路由
        if verbose and tokens is not None:
            self.visualize(tokens, topk_idx, topk_scores)

        if verbose:
            print("\n========== 专家负载统计（Expert → Tokens） ==========")
            for e in range(self.num_experts):
                print(f"Expert {e}: {topk_idx.size(1)} tokens")

            # 按位置统计，一个字符可能对应多个字节。
            counts = torch.bincount(topk_idx.reshape(-1), minlength=B_total)
            unused = torch.where(counts == 0)[0]
            print(f"\n未被任何专家选中的 token 数量：{unused.numel()}")
            if tokens is not None:
                for idx in unused.tolist():
                    print(f"Token {idx}: '{tokens[idx]}'")

        # 每行对应一个专家，直接取出选中的 token 和可反传的权重。
        out = torch.zeros_like(x)
        for e_id, expert in enumerate(self.experts):
            rows = topk_idx[e_id]
            weights = topk_scores[e_id].unsqueeze(1)
            out.index_add_(0, rows, expert(x[rows]) * weights)
        return out

    # 路由可视化（专家选token）
    def visualize(self, tokens, topk_idx, topk_scores):
        E = topk_idx.shape[0]
        print("\n========== EC MoE 路由可视化 ==========\n")
        for e in range(E):
            print(f"Expert {e} 选择的 token:")
            for t_idx, s in zip(topk_idx[e].tolist(), topk_scores[e].tolist()):
                print(f"   Token {t_idx:3d}: '{tokens[t_idx]}'  score={s:.4f}")
            print("-"*40)


# 运行示例（Batch > 1）
if __name__ == "__main__":
    sentences = ["MoE是很强大的机制！", "专家混合模型非常高效。"]

    # byte-tokenize + padding
    byte_lists = [byte_tokenize(s) for s in sentences]
    max_len = max(len(b) for b in byte_lists)
    padded_bytes = [bl + [0]*(max_len - len(bl)) for bl in byte_lists]
    byte_ids = torch.tensor(padded_bytes)  # [B, L]

    _, L = byte_ids.shape

    embed = ByteEmbedding(dim=32)
    x = embed(byte_ids)                 # [B, L, D]
    # 按实际长度排除填充，字节 0 本身也是合法输入。
    lengths = torch.tensor([len(bl) for bl in byte_lists])
    valid = torch.arange(L) < lengths[:, None]
    x_flat = x[valid]  # [有效字节数, D]

    # 展平的token字符，用于打印
    tokens_flat = []
    for sen in sentences:
        for ch in sen:
            byte_len = len(ch.encode("utf-8"))  # 中文会是3
            tokens_flat.extend([ch] * byte_len)

    ec_moe = EC_MoE(dim=32, num_experts=10, k=2)
    out_flat = ec_moe(x_flat, tokens=tokens_flat, verbose=True)

    # 恢复 [B, L, D]，填充位置保持为零。
    out = torch.zeros_like(x)
    out[valid] = out_flat
    print("\nEC MoE输出shape:", out.shape)
