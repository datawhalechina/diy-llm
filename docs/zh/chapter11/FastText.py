# FastText简易代码实现（其分类效果容易受到数据量大小以及参数设置影响）
import zlib
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

# --- 超参数设置 ---
PAD_IDX = 0  # 专用填充索引：0 严格保留给 PAD，真实哈希桶映射到 1..num_buckets，避免冲突
H = 16  # Embedding（嵌入）维度，即每个 n-gram 特征被表示为一个 16 维向量
K = 2  # 分类数：二分类（正面 1 / 负面 0）
num_epochs = 1000  # 训练轮数
lr = 3e-2  # 学习率
num_buckets = 16  # 哈希桶数量：模拟真实 fastText 中的千万级哈希空间，这里为了演示设为 16
ngram = 2  # n-gram 词袋大小：同时考虑单个词和相邻的两个词对
batch_size = 2  # 批处理大小（>1 以演示变长序列的 PAD 对齐与掩码均值池化）

# 数据准备
texts = [
    "I love this product",
    "This is terrible",
    "Amazing experience",
    "I hate it",
    "Pretty good",
    "Worst ever"
]
labels = [1, 0, 1, 0, 1, 0]  # 1代表正面，0代表负面


def deterministic_hash(text: str) -> int:
    """使用确定性 CRC32 哈希，避免 Python 内置 hash() 跨进程随机化导致模型失效。"""
    return zlib.crc32(text.encode("utf-8"))


# 词袋n-gram获取函数
def get_ngrams(tokens, n):
    """
    生成n-gram词组，这是FastText捕捉局部词序的关键。
    """
    ngrams = []
    for i in range(len(tokens)):
        for j in range(1, n + 1):
            if i + j <= len(tokens):
                ngrams.append(" ".join(tokens[i:i + j]))
    return ngrams


def hash_ngrams(tokens, num_buckets, ngram):
    """
    确定性哈希映射：将 n-gram 映射到 1..num_buckets，0 严格保留给 PAD。
    """
    ngrams = get_ngrams(tokens, ngram)
    if not ngrams:
        return torch.tensor([PAD_IDX], dtype=torch.long)
    # 映射到 [1, num_buckets]，避免与 PAD_IDX=0 冲突
    return torch.tensor(
        [(deterministic_hash(g) % num_buckets) + 1 for g in ngrams],
        dtype=torch.long,
    )


class TextDataset(Dataset):
    def __init__(self, texts, labels, num_buckets=num_buckets, ngram=ngram):
        self.texts = texts
        self.labels = torch.tensor(labels, dtype=torch.long)
        self.num_buckets = num_buckets
        self.ngram = ngram

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        # 预处理：转小写、分词、确定性哈希化（索引范围 1..num_buckets）
        tokens = self.texts[idx].lower().split()
        hashed_ids = hash_ngrams(tokens, self.num_buckets, self.ngram)
        label = self.labels[idx]
        return hashed_ids, label


def collate_fn(batch):
    """
    整理函数：处理同一个Batch中长度不一的句子，使用 PAD_IDX=0 进行右侧填充。
    """
    max_len = max(len(x[0]) for x in batch)
    padded = []
    labels = []

    for hashed_ids, label in batch:
        pad_len = max_len - len(hashed_ids)
        # 在右侧填充 PAD_IDX=0（0 不对应任何真实哈希桶）
        padded_ids = F.pad(hashed_ids, (0, pad_len), value=PAD_IDX)
        padded.append(padded_ids)
        labels.append(label)

    return torch.stack(padded), torch.tensor(labels, dtype=torch.long)


class FastTextClassifier(nn.Module):
    def __init__(self, num_buckets, embed_dim, num_classes):
        super().__init__()
        # 嵌入层大小设为 num_buckets + 1，索引 0 严格作为 padding_idx（向量恒为 0 且不更新梯度）
        self.embedding = nn.Embedding(num_buckets + 1, embed_dim, padding_idx=PAD_IDX)
        # 全连接层：从掩码平均后的嵌入特征映射到分类空间
        self.fc = nn.Linear(embed_dim, num_classes)

    def forward(self, x):
        # 获得嵌入向量: [Batch_Size, Seq_Len, Embed_Dim]
        embedded = self.embedding(x)

        # 掩码平均池化：仅对非 PAD 位置求均值，避免填充位置稀释特征表示
        non_pad_mask = (x != PAD_IDX).unsqueeze(-1).to(embedded.dtype)  # [Batch_Size, Seq_Len, 1]
        lengths = (x != PAD_IDX).sum(dim=1, keepdim=True).clamp(min=1).to(embedded.dtype)  # [Batch_Size, 1]
        avg_embedded = (embedded * non_pad_mask).sum(dim=1) / lengths  # [Batch_Size, Embed_Dim]

        # 输出分类逻辑值: [Batch_Size, Num_Classes]
        logits = self.fc(avg_embedded)
        return logits


if __name__ == "__main__":
    torch.manual_seed(42)

    # 实例化数据加载器
    dataset = TextDataset(texts, labels, num_buckets=num_buckets, ngram=ngram)
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_fn
    )

    # 初始化模型、优化器和损失函数
    model = FastTextClassifier(num_buckets, H, K)
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)  # 使用随机梯度下降
    criterion = nn.CrossEntropyLoss()  # 交叉熵损失适用于分类
    print("开始训练...")
    for epoch in range(num_epochs):
        total_loss = 0.0
        for x, y in dataloader:
            optimizer.zero_grad()  # 梯度清零
            logits = model(x)  # 前向传播
            loss = criterion(logits, y)  # 计算损失
            loss.backward()  # 反向传播
            optimizer.step()  # 更新参数
            total_loss += loss.item()

        # 每 100 轮打印一次进度
        if (epoch + 1) % 100 == 0:
            print(f"Epoch {epoch + 1}/{num_epochs}, Loss={total_loss:.4f}")

    test_text = "I hate this product"
    print("\n--- 测试 ---")
    tokens = test_text.lower().split()
    # 将测试文本转化为模型可接受的哈希Tensor并增加Batch维度
    hashed_ids = hash_ngrams(tokens, num_buckets, ngram).unsqueeze(0)

    model.eval()  # 切换到评估模式
    with torch.no_grad():
        logits = model(hashed_ids)
        probs = F.softmax(logits, dim=1)  # 计算概率分布
    print("输入文本:", test_text)
    print(f"预测概率: 正面={probs[0][1]:.4f}, 负面={probs[0][0]:.4f}")
    print("预测类别:", "正面" if torch.argmax(probs).item() == 1 else "负面")
