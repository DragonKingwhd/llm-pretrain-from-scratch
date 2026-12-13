# llm-pretrain-from-scratch

从零预训练一个 **123M 参数量** 的现代架构中文大语言模型（LLM）学习与实验记录。

## 项目配置概览

| 维度 | 配置详情 |
| --- | --- |
| **硬件环境** | Google Colab（Google AI Ultra）· NVIDIA A100 80GB（`BF16` + `torch.compile` + FlashAttention-2） |
| **模型规模** | ~123M 参数（16 层, `d_model=768`, 12 Q-heads / 4 KV-heads GQA, `d_ff=2304` SwiGLU, RMSNorm, RoPE, Weight Tying） |
| **分词器** | 从零训练的 Byte-Level BPE（`vocab_size=16384`） |
| **预训练语料** | `opencsg/Fineweb-Edu-Chinese-V2.1`（150,000 篇，约 2.62 亿 tokens / 2,000 steps） |
| **实测吞吐** | ~180k–191k tokens/s（`BATCH_SIZE=32`, `SEQ_LEN=1024`, `GRAD_ACCUM=4`） |

## 仓库结构

```text
llm-pretrain-from-scratch/
├── .gitignore
├── README.md
└── notebooks/
    └── pretrain_123m_colab.ipynb   # Google Colab A100 80GB 从零预训练完整 Notebook
```

## 训练日志与复盘记录

理论初始随机 Loss：$\ln(16384) \approx 9.70$

| Step | Train Loss | Val Loss | 吞吐量 | 生成效果观察 |
| --- | --- | --- | --- | --- |
| 1 | 9.8439 | - | 2.4k tok/s | 首次 `torch.compile` 编译完成，处于随机初始化状态 |
| 20 | 8.3764 | - | 191.3k tok/s | Loss 快速下降，算力跑满 |
| 40 | 7.9048 | - | 180.8k tok/s | 持续稳定收敛 |
| 200 | _待补充_ | _待补充_ | _待补充_ | _待补充_ |
| 400 | _待补充_ | _待补充_ | _待补充_ | _待补充_ |
| 600 | _待补充_ | _待补充_ | _待补充_ | _待补充_ |
| 800 | _待补充_ | _待补充_ | _待补充_ | _待补充_ |
| 1000 | _待补充_ | _待补充_ | _待补充_ | _待补充_ |
| 1200 | _待补充_ | _待补充_ | _待补充_ | _待补充_ |
| 1400 | _待补充_ | _待补充_ | _待补充_ | _待补充_ |
| 1600 | _待补充_ | _待补充_ | _待补充_ | _待补充_ |
| 1800 | _待补充_ | _待补充_ | _待补充_ | _待补充_ |
| 2000 | _待补充_ | _待补充_ | _待补充_ | _待补充_ |

## 学习路线（Roadmap）

- [x] Step 1: 环境与 A100 80GB 跑通
- [x] Step 2: 从零训练 16K BPE 分词器与构建 `memmap` 数据集
- [ ] Step 3: 完成 123M Base 模型预训练与复盘
- [ ] Step 4: SFT 指令微调（变成对话助手）
