# NanoCrush — 6.2M 参数的中文对话小模型

（此readme由AI撰写）

一组 4 个同架构的中文「聊天体」小模型：**字符级词表、6,246,720 参数、9 层 Transformer、上下文 192 字符**。
权重是普通的 PyTorch 存档（`ckpt.pt`），**不需要 GPU**，CPU 上 2 线程约 30 ms/字，甚至可以只用 NumPy 推理（无需 torch）。

> 定位是玩具/研究级模型：能接话、能对上对话格式，但会跑题、重复、胡说八道。别拿去做正经业务。

## 模型一览

| 目录 | 配置名（ckpt 内） | 层数 | n_embd / 头 | MLP | 参数量 | 上下文 | 训练步数 | best_val | ckpt 大小 |
|---|---|---|---|---|---|---|---|---|---|
| `NanoCrush-1.1-Sat-5.2M/` | NanoCrush-1.1-Sat-5.1M | 9 | 192 / 6×32 | 768 | 6,246,720 | 192 | 16,000 | 3.4001 | 61,831,277 B |
| `NanoCrush-1.2-Sat-5.1M/` | NanoCrush-1.2-Sat-5.1M | 9 | 192 / 6×32 | 768 | 6,246,720 | 192 | 26,000 | 3.2154 | 61,837,613 B |
| `NanoCrush-1.3-Sat-5.1M/` | NanoCrush-1.3-Sat-5.1M | 9 | 192 / 6×32 | 768 | 6,246,720 | 192 | 8,000 | 3.3168 | 61,831,277 B |
| `NanoCrush-1.3-Sun/` | NanoCrush-1.3-Sun | 9 | 192 / 6×32 | 768 | 6,246,720 | 192 | 12,000 | **3.1560** | 61,837,613 B |

- `best_val`：训练时的验证集交叉熵（越低越好，3.16 ≈ 困惑度 23.5）。**1.3-Sun 最低**，四者里效果最好。
- `1.1-Sat` 目录名写 5.2M、ckpt 里的 `config.name` 写的是 `NanoCrush-1.1-Sat-5.1M`（原包如此）；实际参数量四个完全一致。
- `1.3-Sun` 额外带一个 `best.pt`（step 7750，best_val 与 ckpt.pt 相同 3.1560）。

### 校验和（SHA-256）

| 文件 | SHA-256 |
|---|---|
| `NanoCrush-1.1-Sat-5.2M/ckpt.pt` | `13a76dd47064e75cc7360bb5344367a11801ae3d9ada0fd8ad3f486938185615` |
| `NanoCrush-1.2-Sat-5.1M/ckpt.pt` | `6d8bfdceb6d9d630a86058e08703e7098fecb960fa1733d93bd06d86cfd4939e` |
| `NanoCrush-1.3-Sat-5.1M/ckpt.pt` | `ce1881239bb86e4dab87cb0fc86cc25b6bb6c34716cc8bc3a5c38bcd3bd278da` |
| `NanoCrush-1.3-Sun/ckpt.pt` | `fbaadd8c24e0f8552fb71ad1e5882b946cb433ef143926af97235f708086f389` |
| `NanoCrush-1.3-Sun/best.pt` | `56252be1df0064665f570302f52d644e7a3edc4eb0afb4345cf676f21f2e2587` |
| `vocab.json`（四个模型完全相同） | `dba4213a9395205e89cb923aa0e12957a5c5a5fedbf0b17577d5067b01a43fb1` |

## 仓库结构

```
.
├── NanoCrush-1.1-Sat-5.2M/{all.bin, ckpt.pt, vocab.json}
├── NanoCrush-1.2-Sat-5.1M/{all.bin, ckpt.pt, vocab.json}
├── NanoCrush-1.3-Sat-5.1M/{all.bin, ckpt.pt, vocab.json}
└── NanoCrush-1.3-Sun/{all.bin, best.pt, ckpt.pt, vocab.json}
```

### 文件说明

| 文件 | 内容 |
|---|---|
| `ckpt.pt` | PyTorch 存档（zip 格式，`torch.save` 的 dict）：`{"model": OrderedDict(113 个 float32 张量), "opt": AdamW 状态, "step": 训练步数, "best_val": 验证损失, "config": {...}}`。**62 MB 里只有 24.99 MB 是权重**，其余是优化器动量状态。 |
| `vocab.json` | 长 5744 的**字符**表（每项 1 个字符、互不重复）：5344 个汉字 + 85 个 ASCII + 72 个全角字符 + 243 个其他符号。`id 0 = "\n"`。 |
| `all.bin` | **训练语料的 token 流**（`uint16` 小端、按 `vocab.json` 取 id），不是权重。四份长度不同：14,764,018 / 14,908,242 / 8,686,826 / 7,397,075 token，内容是 `u: …` / `v: …` 的双人中文聊天记录。 |
| `best.pt` | 仅 1.3-Sun：训练途中验证损失最低的检查点（同样带优化器状态）。 |

> 上传到 GitHub 时：`ckpt.pt` 61.8 MB 未超过单文件 100 MB 限制，但四个仓库加起来 ~350 MB，建议开 Git LFS；`all.bin`（语料）可用 `.gitignore` 排除，或按需上传。
> 想瘦身可以把优化器状态去掉，权重本体只有约 25 MB：
>
> ```python
> import torch
> ck = torch.load("ckpt.pt", map_location="cpu", weights_only=False)
> torch.save({"model": ck["model"], "config": ck["config"], "step": ck["step"], "best_val": ck["best_val"]}, "model_only.pt")
> ```

## 架构

Decoder-only Transformer，**字符级**，pre-norm 残差，全部使用带 γ/β 的 LayerNorm（eps=1e-5，不是 RMSNorm），无 RoPE、无 dropout、无 biasless 层：

```
x = tok_emb[idx] + pos_emb[0..T-1]              # 学习式绝对位置编码，T ≤ 192
for i in 1..9:
    x += Attn ( LN1(x) )                        # 多头自注意力：qkv = x@W_qkv + b (576 维)
                                                #   6 头 × 32 维，缩放 1/√32，causal mask
    x += MLP  ( LN2(x) )                        # Linear(192→768) → GELU(tanh 近似) → Linear(768→192)
logits = LN_final(x) @ head.T                   # head (5744×192) 与 tok_emb 不共享权重
```

### 参数量核算（6,246,720）

| 部分 | 形状 | 参数 |
|---|---|---|
| `tok_emb.weight` | 5744×192 | 1,102,848 |
| `pos_emb.weight` | 192×192 | 36,864 |
| `head.weight` | 5744×192 | 1,102,848 |
| `norm`（最终 LN） | 2×192 | 384 |
| 每层：`norm1` / `norm2`（LN γ/β） | 2 × 2×192 | 768 |
| 每层：`qkv.weight` + `qkv.bias` | 576×192 + 576 | 111,168 |
| 每层：`proj.weight` + `proj.bias` | 192×192 + 192 | 37,056 |
| 每层：`mlp.0`（768×192+768） | 147,456 + 768 | 148,224 |
| 每层：`mlp.2`（192×768+192） | 147,456 + 192 | 147,648 |
| **合计** | 1,102,848×2 + 36,864 + 384 + 9×444,864 | **6,246,720** |

### 张量命名（`ckpt["model"]` 里的键）

```
tok_emb.weight, pos_emb.weight, norm.weight, norm.bias, head.weight
blocks.{0..8}.norm1.weight/bias, blocks.{i}.norm2.weight/bias
blocks.{i}.qkv.weight (576×192), blocks.{i}.qkv.bias (576,)
blocks.{i}.proj.weight (192×192), blocks.{i}.proj.bias (192,)
blocks.{i}.mlp.0.weight (768×192), blocks.{i}.mlp.0.bias (768,)
blocks.{i}.mlp.2.weight (192×768), blocks.{i}.mlp.2.bias (192,)
```

训练超参（`ckpt["opt"]["param_groups"]`）：AdamW，`lr = 4e-5`，`betas = (0.9, 0.95)`，`weight_decay = 0.1`。

## 用法

### PyTorch（自包含参考实现，已验证与 NumPy 版 logits 一致，最大误差 1.5e-5）

> 懒人版：每个 Release 的压缩包里都带了一份 `infer.py`（下面这段代码 + 命令行入口），解压后 `python infer.py "你好" 48` 直接出结果；仓库里同一份在根目录 `infer.py`。

```python
import json
import torch
import torch.nn.functional as F


class NanoCrush(torch.nn.Module):
    def __init__(self, model_dir):
        super().__init__()
        ck = torch.load(f"{model_dir}/ckpt.pt", map_location="cpu", weights_only=False)  # torch≥2.6 必须 False
        self.cfg, self.step, self.best_val = ck["config"], ck.get("step"), ck.get("best_val")
        sd = ck["model"]
        self.vocab = json.load(open(f"{model_dir}/vocab.json", encoding="utf-8"))
        self.stoi = {c: i for i, c in enumerate(self.vocab)}
        self.C, self.H, self.Tmax = self.cfg["n_embd"], self.cfg["n_head"], self.cfg["block_size"]
        self.D = self.C // self.H
        self.tok_emb, self.pos_emb, self.head = sd["tok_emb.weight"], sd["pos_emb.weight"], sd["head.weight"]
        self.ln_f = (sd["norm.weight"], sd["norm.bias"])
        self.blocks = [{k: (sd[f"blocks.{i}.{k}.weight"], sd[f"blocks.{i}.{k}.bias"])
                        for k in ("norm1", "norm2", "qkv", "proj", "mlp.0", "mlp.2")}
                       for i in range(self.cfg["n_layer"])]

    @staticmethod
    def _ln(x, w, b, eps=1e-5):
        return (x - x.mean(-1, keepdim=True)) / torch.sqrt(x.var(-1, unbiased=False, keepdim=True) + eps) * w + b

    def forward(self, idx):                      # idx: (T,) long, T ≤ 192
        T = idx.shape[0]
        x = self.tok_emb[idx] + self.pos_emb[:T]
        for b in self.blocks:
            h = F.linear(self._ln(x, *b["norm1"]), *b["qkv"]).view(T, 3, self.H, self.D)
            q, k, v = h[:, 0].transpose(0, 1), h[:, 1].transpose(0, 1), h[:, 2].transpose(0, 1)
            att = (q @ k.transpose(-2, -1)) / self.D ** 0.5
            att = att.masked_fill(torch.triu(torch.ones(T, T, dtype=torch.bool), 1), float("-inf")).softmax(-1)
            x = x + F.linear((att @ v).transpose(0, 1).reshape(T, self.C), *b["proj"])
            h = F.gelu(F.linear(self._ln(x, *b["norm2"]), *b["mlp.0"]), approximate="tanh")
            x = x + F.linear(h, *b["mlp.2"])
        return F.linear(self._ln(x, *self.ln_f), self.head)

    @torch.no_grad()
    def generate(self, prompt, max_tokens=64, temperature=0.7, top_p=0.9,
                 stop=("\nu:", "\nv:", "\nsystem:")):
        ids = [self.stoi.get(c, 0) for c in prompt]
        out = []
        for _ in range(max_tokens):
            logits = self.forward(torch.tensor(ids[-self.Tmax:], dtype=torch.long))[-1]
            if temperature <= 0:
                nxt = int(logits.argmax())
            else:
                p = (logits / temperature).softmax(-1)
                sp, si = p.sort(descending=True)
                keep = sp.cumsum(-1) <= top_p
                keep[0] = True
                si = si[keep]
                nxt = int(si[torch.multinomial(p[si] / p[si].sum(), 1)])
            ids.append(nxt)
            out.append(self.vocab[nxt])
            text = "".join(out)
            if any(text.find(s) >= 0 for s in stop):
                break
        text = "".join(out)
        for s in stop:
            i = text.find(s)
            if i >= 0:
                text = text[:i]
        return text


m = NanoCrush("NanoCrush-1.3-Sun")
print(m.generate("u: 你好\nv: ", 48, 0.7, 0.9))
```

### 纯 NumPy（不装 torch）

`ckpt.pt` 只是 zip + pickle，用一个自定义 `pickle.Unpickler` 还原 `torch._utils._rebuild_tensor_v2` 就能取出全部张量，前向就是上面那几十行矩阵乘。
实测：CPU 2 线程 **约 30 ms / 字**（64 个 token ≈ 1.9 s），内存占用 ~60 MB；注意部署时把 `OMP_NUM_THREADS` / `OPENBLAS_NUM_THREADS` 调小，否则 numpy 会把所有核吃满。
**重要**：`vocab.json` 里 `id 0` 是 `"\n"`，未知字符映射到 0 会变成换行——喂输入前最好先过滤词表外的字符。

## 对话格式

训练语料是两人聊天记录，格式固定：

```
u: 你好
v: 你今天回来，我回去了
u: 你咋还不回来
v: 快回来了，我在哪里
```

- 角色前缀：`u: `（用户）、`v: `（模型），语料里还出现过 `system: `；**前缀后的空格不能省**。
- 生成时把 prompt 末尾补上 `\nv: `，然后遇到 `\nu:` / `\nv:` / `\nsystem:` 就停止（这些串就是停止词）。
- 词表里没有 `<|endoftext|>` 之类的特殊符号，全靠上面的说话人标记切分发言。
- 建议 `temperature ∈ [0.6, 0.9]`、`top_p = 0.9`、`max_tokens ≤ 128`、上下文 ≤ 192 字符（超出会自动截到最近 192 个字符）。

## 示例输出

`temperature=0.7, top_p=0.9, max_tokens=48`，NumPy 推理，随机种子固定为 7：

| 模型 | 输入 | 输出 |
|---|---|---|
| 1.1-Sat | `u: 你好` | 你的小时候才是1000块的 / `u: 我还不知道。。。` / `v: 我也是200块钱` / `u: 你现在太无聊了` |
| 1.2-Sat | `u: 你好` | 你的头像都是帅 / `u: 有点丑` / `v: 那不是那个头发` … |
| 1.3-Sat | `u: 你好` | 你的小手，我的小手机还没开 / `u: 我看不到，你的手机是我的手机` … |
| 1.3-Sun | `u: 你好` | 今天回来，我回去了 / `u: 你咋还不回来` / `v: 快回来了，我在哪里` … |
| 1.3-Sun | `u: 今天好累啊` | 今天好累啊 / `u: 明天早上来` / `v: 那是睡了吧` / `u: 我也是` … |

（模型只会续写对话，会自动脑补下一轮的 `u:` / `v:`，想要单轮回答就靠停止词截断。）

## 已知限制

- **6.2M 参数 + 字符级**，容量很小：常见问题是答非所问、复读、句子写一半、人名/话题乱飘；`best_val ≠ 3.2` 只代表它拟合了语料分布。
- 上下文只有 **192 个字符**（不是 token），多轮对话很快就被截断。
- **没有任何安全对齐**：语料来自真实聊天记录，模型可能复现脏话、歧视性言论或隐私片段，请勿直接面向公众提供服务。
- 只认识中文（简体）和极少量 ASCII/全角符号，繁体、日文、emoji 基本都是未知字符（→ 换行）。
- 训练语料来源与授权请以原发布方为准；本仓库只包含权重、词表和（可选的）语料 token 流。

## License

权重与词表按原发布方许可分发；`README` 与示例代码可视为 MIT。
