#!/usr/bin/env python3
"""NanoCrush 最小推理示例（PyTorch，CPU 即可）。

用法:
    python infer.py "你好"            # 生成 48 个字符
    python infer.py "你好" 96 0.8     # 指定 max_tokens 与 temperature

放到模型目录里直接跑（旁边要有 ckpt.pt 与 vocab.json）。
"""
import json
import os
import sys

import torch
import torch.nn.functional as F


class NanoCrush(torch.nn.Module):
    def __init__(self, model_dir):
        super().__init__()
        ck = torch.load(os.path.join(model_dir, "ckpt.pt"), map_location="cpu", weights_only=False)
        self.cfg, self.step, self.best_val = ck["config"], ck.get("step"), ck.get("best_val")
        sd = ck["model"]
        self.vocab = json.load(open(os.path.join(model_dir, "vocab.json"), encoding="utf-8"))
        self.stoi = {c: i for i, c in enumerate(self.vocab)}
        self.C, self.H, self.Tmax = self.cfg["n_embd"], self.cfg["n_head"], self.cfg["block_size"]
        self.D = self.C // self.H
        self.tok_emb = sd["tok_emb.weight"]
        self.pos_emb = sd["pos_emb.weight"]
        self.head = sd["head.weight"]
        self.ln_f = (sd["norm.weight"], sd["norm.bias"])
        self.blocks = [{k: (sd[f"blocks.{i}.{k}.weight"], sd[f"blocks.{i}.{k}.bias"])
                        for k in ("norm1", "norm2", "qkv", "proj", "mlp.0", "mlp.2")}
                       for i in range(self.cfg["n_layer"])]

    @staticmethod
    def _ln(x, w, b, eps=1e-5):
        return (x - x.mean(-1, keepdim=True)) / torch.sqrt(x.var(-1, unbiased=False, keepdim=True) + eps) * w + b

    def forward(self, idx):                       # idx: (T,) long, T <= 192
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
    def generate(self, prompt, max_tokens=48, temperature=0.7, top_p=0.9,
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


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    q = sys.argv[1] if len(sys.argv) > 1 else "你好"
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 48
    temp = float(sys.argv[3]) if len(sys.argv) > 3 else 0.7
    m = NanoCrush(here)
    print(f"[{os.path.basename(here)}] step={m.step} best_val={m.best_val:.4f} cfg={m.cfg}", file=sys.stderr)
    torch.manual_seed(7)
    print(m.generate(f"u: {q}\nv: ", n, temp, 0.9))


if __name__ == "__main__":
    main()
