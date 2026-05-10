# 从零学习大模型 & AI Agent：GitHub 高质量开源项目完全指南

> 本文档整理了 GitHub 上最优质的开源项目，帮助你系统性地学习从零搭建大语言模型（LLM）以及构建 AI Agent。所有项目按照学习难度分级，并提供了推荐的学习路径。

---

## 目录

- [第一部分：从零学习搭建大模型](#第一部分从零学习搭建大模型)
  - [1.1 入门级：理解核心原理](#11-入门级理解核心原理)
  - [1.2 进阶级：动手实践](#12-进阶级动手实践)
  - [1.3 高级/生产级：训练与微调](#13-高级生产级训练与微调)
  - [1.4 推理与部署](#14-推理与部署)
  - [1.5 推荐学习路径](#15-推荐学习路径)
- [第二部分：学习搭建 AI Agent](#第二部分学习搭建-ai-agent)
  - [2.1 入门级：理解 Agent 概念](#21-入门级理解-agent-概念)
  - [2.2 进阶级：主流框架](#22-进阶级主流框架)
  - [2.3 高级/生产级：企业级应用](#23-高级生产级企业级应用)
  - [2.4 综合资源合集](#24-综合资源合集)
  - [2.5 推荐学习路径](#25-推荐学习路径)
- [第三部分：综合建议](#第三部分综合建议)

---

## 第一部分：从零学习搭建大模型

### 1.1 入门级：理解核心原理

在动手搭建大模型之前，首先需要理解深度学习的基石——反向传播与自动求导，以及 Transformer 架构的核心思想。

#### [karpathy/micrograd](https://github.com/karpathy/micrograd)

| 属性 | 内容 |
|------|------|
| **Stars** | 15,800+ |
| **作者** | Andrej Karpathy（OpenAI 联合创始人、前 Tesla AI 总监） |
| **语言** | Python |
| **难度** | ⭐ 入门 |

一个微型的标量值自动求导引擎，以及基于它构建的微型神经网络库（API 类似 PyTorch）。整个项目的核心代码不到 **200 行**，是理解反向传播和自动微分的最佳起点。

**为什么推荐**：Karpathy 的代码以极致简洁著称。读完 micrograd，你会彻底理解「训练神经网络」到底在做什么——前向传播计算输出，反向传播计算梯度，梯度下降更新参数。这三个概念是所有深度学习（包括 LLM）的基石。

**核心收获**：
- 理解计算图（Computation Graph）
- 手动实现反向传播（Backpropagation）
- 理解 PyTorch/TensorFlow 等框架的底层原理

---

#### [karpathy/build-nanogpt](https://github.com/karpathy/build-nanogpt)

| 属性 | 内容 |
|------|------|
| **Stars** | 5,000+ |
| **作者** | Andrej Karpathy |
| **语言** | Python |
| **难度** | ⭐⭐ 初级 |

Karpathy 著名的 **4 小时 YouTube 视频课程**「Let's Build GPT from Scratch」的配套代码。从零开始，逐行编写一个 GPT 模型，最终可以生成类似莎士比亚风格的文本。

**为什么推荐**：这是目前互联网上最受欢迎的「从零写 GPT」教程。Karpathy 的讲解风格深入浅出，他会解释每一步的设计动机，而不是简单地让你抄代码。配合视频食用效果最佳。

**核心收获**：
- 理解 Tokenization（分词）
- 理解 Self-Attention（自注意力机制）
- 理解 Multi-Head Attention（多头注意力）
- 理解 Transformer Block 的完整结构
- 理解生成式模型的采样策略（Temperature、Top-K、Top-P）

---

#### [karpathy/nanoGPT](https://github.com/karpathy/nanoGPT)

| 属性 | 内容 |
|------|------|
| **Stars** | 57,800+ |
| **作者** | Andrej Karpathy |
| **语言** | Python |
| **难度** | ⭐⭐ 初级 |

「最简单、最快速的 GPT 训练/微调仓库」。nanoGPT 是 build-nanogpt 的「工程化版本」，代码结构清晰，支持完整的训练和推理流程。你可以在自己的 GPU 上训练一个能生成合理文本的小型 GPT。

**为什么推荐**：nanoGPT 是学习 LLM 训练的黄金标准入口。代码量极简（核心约 300 行），但完整覆盖了数据加载、模型定义、训练循环、评估、推理的全流程。很多后续项目（如 minimind）都受其启发。

**核心收获**：
- 完整的 LLM 训练流程
- 理解训练参数（batch size、learning rate、gradient accumulation）
- 理解 GPU 内存管理和混合精度训练
- 使用 GPT-2 的 BPE Tokenizer

---

#### [jingyaogong/minimind](https://github.com/jingyaogong/minimind)

| 属性 | 内容 |
|------|------|
| **Stars** | 49,400+ |
| **作者** | jingyaogong |
| **语言** | Python |
| **难度** | ⭐⭐ 初级（中文友好） |

**「2 小时从 0 训练 64M 参数的小 LLM」**——这是目前中文社区最受欢迎的 LLM 入门项目。minimind 以极简的方式实现了从 Pretraining（预训练）→ SFT（监督微调）→ DPO/RLHF（人类对齐）的完整流程。

**为什么推荐**：对于中文用户来说，这是最好的 LLM 入门项目。文档全部是中文，代码注释详尽，数据处理流程针对中文语料优化。你可以在消费级 GPU（甚至 Colab 免费版）上跑完整个流程，真正建立起「训练一个大模型」的体感。

**核心收获**：
- 预训练（Pretraining）的完整流程
- 监督微调（SFT）的数据准备和训练
- 人类反馈强化学习（RLHF/DPO）的基本原理
- 中文语料的处理和 Tokenization

---

#### [KellerJordan/modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt)

| 属性 | 内容 |
|------|------|
| **Stars** | 5,200+ |
| **作者** | KellerJordan |
| **语言** | Python |
| **难度** | ⭐⭐⭐ 中级 |

nanoGPT 的「魔改加速版」——**124M 参数的 GPT 模型只需 90 秒就能完成训练**（在 8×H100 上）。这个项目展示了现代 LLM 训练中各种加速技巧的极致应用。

**为什么推荐**：当你理解了基础版本后，这个项目会告诉你「如何让训练快 100 倍」。它引入了混合精度训练（Mixed Precision）、Flash Attention、Fused AdamW、torch.compile 等现代训练技巧。是「从玩具到工业级」的关键桥梁。

**核心收获**：
- 混合精度训练（bfloat16 / float16）
- Flash Attention 加速原理
- 现代优化器技巧（Fused AdamW）
- torch.compile 的使用
- 分布式训练的初步概念

---

### 1.2 进阶级：动手实践

当你理解了核心原理后，需要更系统、更深入地学习 LLM 的每一个组件。

#### [rasbt/LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch)

| 属性 | 内容 |
|------|------|
| **Stars** | 92,300+ |
| **作者** | Sebastian Raschka（Lightning AI 研究科学家） |
| **语言** | Jupyter Notebook |
| **难度** | ⭐⭐⭐ 中级 |

**当前 GitHub 上最受欢迎的 LLM 学习项目**，配套 O'Reilly 畅销书《Build a Large Language Model (From Scratch)》。通过一系列精心设计的 Jupyter Notebook，逐步实现 GPT 类模型的每一个组件，包含详细的理论解释和代码实现。

**为什么推荐**：这是目前最系统、最完整的「从零学 LLM」资源。Raschka 是顶级 AI 教育者，他的讲解风格严谨而不失可读性。本书覆盖了 LLM 的完整生命周期：数据处理 → 架构设计 → 预训练 → 微调 → 对齐 → 部署。每一步都有对应的 Notebook。

**核心内容（7 章）**：
1. Understanding Large Language Models（LLM 概述）
2. Working with Text Data（文本数据处理与 Tokenization）
3. Coding Attention Mechanisms（自注意力机制实现）
4. Implementing a GPT Model from Scratch（从零实现 GPT）
5. Pretraining on Unlabeled Data（在无标注数据上预训练）
6. Fine-Tuning for Classification（分类任务微调）
7. Fine-Tuning with Human Feedback（指令微调与 RLHF）

**特别推荐**：本书有中文翻译版，见下面的 datawhalechina 项目。

---

#### [datawhalechina/llms-from-scratch-cn](https://github.com/datawhalechina/llms-from-scratch-cn)

| 属性 | 内容 |
|------|------|
| **Stars** | 4,100+ |
| **组织** | Datawhale（国内知名开源学习社区） |
| **语言** | Jupyter Notebook |
| **难度** | ⭐⭐⭐ 中级 |

Raschka《Build an LLM from Scratch》的**中文社区翻译版**，由 Datawhale 社区维护。不仅翻译了原书内容，还补充了大量中文语境下的注释和扩展材料。

**为什么推荐**：如果你更喜欢阅读中文资料，这是不二之选。Datawhale 是国内最好的 AI 开源学习社区之一，翻译质量有保障，社群活跃，遇到问题可以及时交流。

---

#### [Lightning-AI/litgpt](https://github.com/Lightning-AI/litgpt)

| 属性 | 内容 |
|------|------|
| **Stars** | 13,300+ |
| **组织** | Lightning AI（PyTorch Lightning 团队） |
| **语言** | Python |
| **难度** | ⭐⭐⭐⭐ 中高级 |

**「20+ 高性能 LLM 实现 + 预训练/微调/部署的完整配方」**。litgpt 不只是「又一个 LLM 实现」，它是一个工业级的 LLM 训练框架，支持从 Llama 2/3、Mistral、Gemma 到 Falcon、Phi 等几乎所有主流开源模型的训练和微调。

**为什么推荐**：当你完成了 minimind 和 nanoGPT 的「玩具级别」实践后，litgpt 是你进入「实战级别」的最佳选择。它让你能在真实世界的模型架构上进行实验，同时保持了代码的可读性。

**核心功能**：
- 支持 20+ 主流模型架构
- 完整的预训练流程（Pretraining）
- 多种微调策略（LoRA、QLoRA、全参数微调）
- 模型量化和部署
- 分布式训练支持
- 丰富的评估基准

---

#### [tinygrad/tinygrad](https://github.com/tinygrad/tinygrad)

| 属性 | 内容 |
|------|------|
| **Stars** | 32,600+ |
| **作者** | George Hotz（geohot，知名黑客） |
| **语言** | Python |
| **难度** | ⭐⭐⭐⭐ 中高级 |

「你喜欢 PyTorch？你喜欢 micrograd？那你一定会爱上 tinygrad！」——这是一个从零实现的深度学习框架，目标是在极简的代码量下实现完整的神经网络训练和推理。tinygrad 介于 PyTorch 和 micrograd 之间：比 PyTorch 简单得多，但比 micrograd 强大得多。

**为什么推荐**：tinygrad 让你理解「PyTorch 底层到底在做什么」。通过阅读它的源码，你会深入理解：
- 张量运算的底层实现
- 计算图的构建和优化
- 算子融合（Operator Fusion）
- 多后端支持（GPU、CPU、Metal、CUDA）
- JIT 编译和代码生成

**适合人群**：对框架底层感兴趣、想要深入理解「训练框架」本身的学习者。

---

#### [hyunwoongko/transformer](https://github.com/hyunwoongko/transformer)

| 属性 | 内容 |
|------|------|
| **Stars** | 4,500+ |
| **作者** | hyunwoongko（韩国 NLP 研究者） |
| **语言** | Python |
| **难度** | ⭐⭐⭐ 中级 |

**纯 PyTorch 实现的 Transformer**——「Attention Is All You Need」论文的最简洁复现。代码极其干净，注释详尽，是学习 Transformer 原始架构的最佳参考。

**为什么推荐**：在深入 GPT 类 Decoder-only 架构之前，理解完整的 Encoder-Decoder Transformer 非常重要。这个项目帮你建立对 Transformer 的完整认知，包括 Encoder、Decoder、Cross-Attention 等概念。

**核心收获**：
- Encoder-Decoder 架构
- Self-Attention vs Cross-Attention
- Positional Encoding（位置编码）
- Layer Normalization
- Residual Connection（残差连接）

---

### 1.3 高级/生产级：训练与微调

掌握原理和基础实践后，你需要接触工业级的训练和微调工具。

#### [hiyouga/LlamaFactory](https://github.com/hiyouga/LlamaFactory)

| 属性 | 内容 |
|------|------|
| **Stars** | 71,100+ |
| **作者** | hiyouga（国内知名 LLM 开源贡献者） |
| **语言** | Python |
| **难度** | ⭐⭐⭐ 中级 |
| **论文** | ACL 2024 |

**「LLM 微调的终极框架」**——支持 100+ 种模型的统一高效微调，提供 Web UI 操作界面。是当前最流行的 LLM 微调工具，已被大量学术论文和企业项目采用。

**为什么推荐**：LlamaFactory 将 LLM 微调的门槛降到了最低。你不需要写复杂的训练代码，只需要在 Web UI 中配置参数、上传数据，即可完成微调。但它同时支持高级用户通过命令行进行精细化控制。

**核心功能**：
- 100+ 模型支持（Llama、Qwen、ChatGLM、DeepSeek、Mistral 等）
- 多种微调方法（Full Fine-tuning、Freeze、LoRA、QLoRA）
- Web UI 操作界面
- 增量预训练 + 指令微调 + RLHF/DPO 全流程
- 数据集处理和格式转换
- 模型评估和推理
- 导出为 Ollama / llama.cpp 格式

---

#### [unslothai/unsloth](https://github.com/unslothai/unsloth)

| 属性 | 内容 |
|------|------|
| **Stars** | 63,900+ |
| **组织** | Unsloth AI |
| **语言** | Python |
| **难度** | ⭐⭐⭐ 中级 |

**「微调加速 2-5 倍，显存减半」**——Unsloth 是当前性能最强的 LLM 微调加速库。通过手写 CUDA 内核和 Triton 算子，大幅优化了 LoRA/QLoRA 微调的速度和显存占用。

**为什么推荐**：如果你只有一张消费级显卡（如 RTX 3090/4090），Unsloth 能让你微调原本跑不动的模型。它与 HuggingFace 生态完全兼容，只需修改 2 行代码即可将现有训练脚本加速。

**核心特性**：
- 2-5× 微调加速
- 50-80% 显存节省
- 手写优化 CUDA 内核
- 支持所有主流开源模型
- 与 LlamaFactory、HuggingFace Trainer 兼容
- 内置 250+ 微调 Notebook 示例

---

### 1.4 推理与部署

训练好的模型需要部署和推理，以下两个项目是该领域的绝对王者。

#### [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp)

| 属性 | 内容 |
|------|------|
| **Stars** | 109,300+ |
| **组织** | GGML Org（ggerganov 领导） |
| **语言** | C/C++ |
| **难度** | ⭐⭐⭐⭐ 中高级 |

**纯 C/C++ 实现的 LLM 推理引擎**，无需任何 Python 依赖，支持 CPU 和 GPU 混合推理。llama.cpp 是当前最流行的本地 LLM 推理方案，Ollama、LM Studio 等热门工具都基于它构建。

**为什么推荐**：阅读 llama.cpp 的源码是理解「LLM 推理底层到底在发生什么」的最佳方式。它包含了模型量化（从 2-bit 到 8-bit）、KV Cache 管理、内存优化、多 GPU 推理等核心工程实践。

**核心收获**：
- 模型量化的原理和实现（GGUF 格式）
- KV Cache 的核心概念
- 自回归推理的底层流程
- CPU 上的高性能矩阵运算
- 内存映射（mmap）在推理中的应用

---

#### [ollama/ollama](https://github.com/ollama/ollama)

| 属性 | 内容 |
|------|------|
| **Stars** | 171,100+ |
| **组织** | Ollama |
| **语言** | Go |
| **难度** | ⭐⭐ 初级 |

**「Docker for LLMs」**——一条命令即可在本地运行各种开源大模型。Ollama 封装了 llama.cpp 的复杂性，提供了极其友好的 CLI 和 REST API。

**为什么推荐**：作为学习者，你需要一个方便的方式来实验不同的模型。Ollama 让你可以轻松地在本地试玩 Llama、Qwen、DeepSeek、Mistral 等各种模型，快速建立对模型能力和差异的认知。

**核心功能**：
- 一键拉取和运行模型（`ollama run qwen3`）
- 模型管理和版本控制
- REST API（兼容 OpenAI 格式）
- Modelfile（类似 Dockerfile 的模型定制）
- 支持多模态模型

---

### 1.5 推荐学习路径

```
Week 1-2: micrograd → build-nanogpt（视频+代码）
    理解反向传播 + GPT 架构核心原理

Week 3-4: nanoGPT → minimind
    完整训练流程实操，建立手感

Week 5-6: LLMs-from-scratch（书籍+Notebook）
    系统化深入学习每个组件

Week 7-8: litgpt → LlamaFactory
    工业级实践，微调自己的模型

持续学习: tinygrad（框架底层）、llama.cpp（推理底层）
    深入理解工程实现
```

---

## 第二部分：学习搭建 AI Agent

### 2.1 入门级：理解 Agent 概念

Agent 的本质是「LLM + 工具调用 + 记忆 + 规划」。在动手写代码之前，先理解这四件事分别是什么。

#### [huggingface/agents-course](https://github.com/huggingface/agents-course)

| 属性 | 内容 |
|------|------|
| **Stars** | 28,500+ |
| **组织** | HuggingFace |
| **语言** | Python |
| **难度** | ⭐⭐ 初级 |

**HuggingFace 官方出品的免费 AI Agent 课程**。从 Agent 的基本概念讲起，逐步深入到 Tool Use（工具调用）、Memory（记忆）、Planning（规划）、Multi-Agent（多智能体协作）等核心主题。

**为什么推荐**：这是学习 Agent 的最佳起点。HuggingFace 的课程质量一贯极高，理论讲解清晰，代码示例可直接运行。而且免费。

**课程大纲**：
1. Introduction to Agents（Agent 概述）
2. Tools and Actions（工具与动作）
3. Memory Systems（记忆系统）
4. Planning and Reasoning（规划与推理）
5. Multi-Agent Systems（多智能体系统）
6. Agent Evaluation（Agent 评测）

---

#### [huggingface/smolagents](https://github.com/huggingface/smolagents)

| 属性 | 内容 |
|------|------|
| **Stars** | 27,100+ |
| **组织** | HuggingFace |
| **语言** | Python |
| **难度** | ⭐⭐ 初级 |

**「极简 Agent 库——agents that think in code」**。smolagents 是一个极轻量级的 Agent 框架，核心理念是让 Agent 通过**写代码**来执行动作，而不是通过 JSON 格式的 function call。

**为什么推荐**：smolagents 的代码量极低，但功能完整。它是学习 Agent 原理的最佳代码库——你可以在一个下午通读全部源码，彻底理解 Agent 内部是如何工作的。

**核心概念**：
- Code Agent（用代码表达动作，而非 JSON）
- Tool Use（工具定义和调用）
- Memory（短期和长期记忆）
- Multi-Agent Orchestration（多 Agent 编排）

---

#### [NirDiamant/GenAI_Agents](https://github.com/NirDiamant/GenAI_Agents)

| 属性 | 内容 |
|------|------|
| **Stars** | 21,900+ |
| **作者** | Nir Diamant |
| **语言** | Python |
| **难度** | ⭐⭐ 初级 |

**「50+ 生成式 AI Agent 教程和完整实现」**——从最简单的对话机器人到复杂的多 Agent 协作系统，每个案例都有完整的代码实现和详细的教程。

**为什么推荐**：这是练习 Agent 开发的「最佳习题集」。通过逐个实现不同类型的 Agent，你会建立起对各种 Agent 模式的全面理解。每个教程都是独立的，可以按需学习。

**涵盖主题**：
- 基础聊天 Agent
- RAG Agent（检索增强生成）
- Tool Use Agent（工具调用）
- Planning Agent（规划型）
- Reflection Agent（反思型）
- Multi-Agent Collaboration（多 Agent 协作）
- Agent with Memory（带记忆的 Agent）

---

### 2.2 进阶级：主流框架

#### [langchain-ai/langchain](https://github.com/langchain-ai/langchain)

| 属性 | 内容 |
|------|------|
| **Stars** | 136,300+ |
| **组织** | LangChain AI |
| **语言** | TypeScript / Python |
| **难度** | ⭐⭐⭐ 中级 |

**Agent 开发的事实标准**——LangChain 是当前最流行的 LLM 应用开发框架，拥有最丰富的生态：200+ 集成、海量的教程和模板、活跃的社区。

**为什么推荐**：虽然 LangChain 因过度抽象而受到一些批评，但它仍然是 Agent 开发者「必须了解」的框架。市场上大量的 Agent 应用都是用 LangChain 构建的，学会它意味着你能理解和修改大量现有项目。

**核心模块**：
- Model I/O（模型输入输出）
- Retrieval（检索，RAG 的核心）
- Chains（链式调用）
- Agents（Agent 循环）
- Memory（记忆管理）
- Callbacks（回调系统）

**学习建议**：建议先学 LangChain 的 Agent 和 Tools 部分，理解核心概念后再学其他模块。不要试图一次性掌握所有功能。

---

#### [langchain-ai/langgraph](https://github.com/langchain-ai/langgraph)

| 属性 | 内容 |
|------|------|
| **Stars** | 31,600+ |
| **组织** | LangChain AI |
| **语言** | TypeScript / Python |
| **难度** | ⭐⭐⭐⭐ 中高级 |

**「用图（Graph）来构建可控的 Agent」**——LangGraph 将 Agent 的决策流程建模为状态图（State Graph），节点代表动作，边代表状态转移。这种方式比传统的「ReAct Loop」更灵活、更可控。

**为什么推荐**：这是目前最值得深入学习的 Agent 框架。图结构天然适合表达复杂的多步骤 Agent 逻辑，并且提供了分支、循环、条件路由、人工审批等高级控制流。许多生产级 Agent 应用都在从 LangChain 迁移到 LangGraph。

**核心概念**：
- StateGraph（状态图）
- Node（节点，执行具体动作）
- Edge（边，控制流程转移）
- Conditional Edge（条件边，实现分支逻辑）
- Checkpointing（检查点，支持暂停和恢复）
- Human-in-the-Loop（人工审批节点）
- Subgraphs（子图，实现 Agent 层级结构）

---

#### [openai/openai-agents-python](https://github.com/openai/openai-agents-python)

| 属性 | 内容 |
|------|------|
| **Stars** | 26,100+ |
| **组织** | OpenAI |
| **语言** | Python |
| **难度** | ⭐⭐⭐ 中级 |

**OpenAI 官方出品的 Agent SDK**——一个轻量级但功能强大的多 Agent 工作流框架。支持 Agent 之间的 Handoff（交接）、Guardrails（护栏）、Tracing（追踪）等生产级特性。

**为什么推荐**：这是最「官方」的 Agent 实现方式，代码质量极高。如果你的应用主要使用 OpenAI 模型，这是最好的选择。它的设计理念非常清晰——Agent 就是「instructions + tools + handoffs」的组合。

**核心概念**：
- Agent（指令 + 工具 + 可选的交接目标）
- Handoff（将控制权交给另一个 Agent）
- Guardrails（输入/输出安全检查）
- Tracing（完整的执行链路追踪）
- Runner（Agent 的执行器）

---

#### [crewAIInc/crewAI](https://github.com/crewAIInc/crewAI)

| 属性 | 内容 |
|------|------|
| **Stars** | 51,000+ |
| **组织** | CrewAI |
| **语言** | Python |
| **难度** | ⭐⭐⭐ 中级 |

**「角色扮演式多 Agent 协作框架」**——定义 Agent 的角色（Role）、目标（Goal）、背景故事（Backstory），然后让多个 Agent 像团队一样协作完成任务。

**为什么推荐**：CrewAI 的理念非常直观——像组建一个人类团队一样组建 Agent 团队。你定义每个 Agent 的角色和职责，CrewAI 负责编排它们的协作流程。特别适合构建需要多视角、多步骤的复杂任务。

**核心概念**：
- Agent（定义角色、目标、背景故事）
- Task（分配给 Agent 的具体任务）
- Crew（Agent 团队，定义协作流程）
- Process（执行策略：顺序 sequential 或层级 hierarchical）
- Tools（Agent 可用的工具）

**示例场景**：一个「内容创作 Crew」可能包含：
- Researcher Agent：搜索和整理资料
- Writer Agent：根据资料撰写文章
- Reviewer Agent：审核和修改文章

---

#### [Significant-Gravitas/AutoGPT](https://github.com/Significant-Gravitas/AutoGPT)

| 属性 | 内容 |
|------|------|
| **Stars** | 184,100+ |
| **组织** | Significant Gravitas |
| **语言** | Python |
| **难度** | ⭐⭐⭐⭐ 中高级 |

**「自主 Agent 的鼻祖」**——AutoGPT 是 2023 年引爆 AI Agent 热潮的项目，GitHub 历史上增长最快的开源项目之一。它让 LLM 能够在「设定目标 → 制定计划 → 执行动作 → 评估结果 → 调整计划」的循环中自主运作。

**为什么推荐**：虽然 AutoGPT 作为产品有过热之嫌，但作为学习 Agent 架构设计的项目，它非常有价值。它完整实现了自主 Agent 的所有核心组件：规划器、执行器、记忆系统、工具管理、以及反馈循环。

**核心架构**：
- Prompt Strategy（提示策略）
- Command System（命令系统）
- Memory Management（记忆管理）
- File System（文件系统操作）
- Web Search（网络搜索能力）
- Code Execution（代码执行）

---

### 2.3 高级/生产级：企业级应用

#### [langgenius/dify](https://github.com/langgenius/dify)

| 属性 | 内容 |
|------|------|
| **Stars** | 140,800+ |
| **组织** | LangGenius |
| **语言** | TypeScript / Python |
| **难度** | ⭐⭐ 初级（使用）/ ⭐⭐⭐⭐ 高级（二次开发） |

**当前最火的 AI Agent 工作流平台**——通过可视化的拖拽操作，编排 LLM、知识库、工具、API，构建复杂的 Agent 应用。Dify 已经成为了非技术用户构建 AI 应用的首选工具，同时也是开发者快速搭建原型的最佳选择。

**为什么推荐**：Dify 让你在没有深入理解代码的情况下也能搭建出功能完整的 Agent 应用。对于学习者来说，它是理解「一个生产级 Agent 系统由哪些组件构成」的最佳案例。

**核心功能**：
- **可视化工作流编排**：拖拽式构建 Agent 流程
- **知识库（RAG）**：文档上传 → 自动向量化 → 检索增强生成
- **工具集成**：内置 Google Search、DALL-E、代码执行器等
- **Agent 模式**：ReAct、Function Calling 等多种策略
- **API 发布**：一键将工作流发布为 REST API
- **多模型支持**：OpenAI、Claude、DeepSeek、Qwen 等 100+ 模型
- **日志与监控**：完整的调用日志和成本分析

---

#### [bytedance/deer-flow](https://github.com/bytedance/deer-flow)

| 属性 | 内容 |
|------|------|
| **Stars** | 66,300+ |
| **组织** | ByteDance（字节跳动） |
| **语言** | TypeScript |
| **难度** | ⭐⭐⭐⭐⭐ 高级 |

**字节跳动开源的「长周期 SuperAgent」框架**——能够处理需要数分钟到数小时的复杂任务。它配备了规划工具、文件系统后端、沙箱执行环境、记忆系统、子 Agent 生成等完整的生产级能力。

**为什么推荐**：这是目前「最接近真实生产级 Agent 系统」的开源项目。它的设计理念和工程实践代表了大型科技公司对 Agent 的技术理解。特别适合有一定经验、想要了解「真正的 SuperAgent 是如何设计的」的开发者。

**核心架构**：
- Planning Tool（规划工具，将大任务分解为子任务）
- Filesystem Backend（文件系统，支持长期上下文管理）
- Sandbox（沙箱，安全执行代码）
- Memory System（记忆系统，跨会话记忆）
- Subagent Spawning（子 Agent 生成）
- Message Gateway（消息网关）

---

#### [pydantic/pydantic-ai](https://github.com/pydantic/pydantic-ai)

| 属性 | 内容 |
|------|------|
| **Stars** | 16,900+ |
| **组织** | Pydantic Team |
| **语言** | Python |
| **难度** | ⭐⭐⭐ 中级 |

**「Pydantic 风格的 Agent 框架」**——以类型安全为核心设计理念，利用 Pydantic 强大的数据验证和序列化能力，构建结构化、可测试、可维护的 Agent 应用。

**为什么推荐**：如果你来自后端开发背景，你会立刻爱上 pydantic-ai。它用类型系统约束 Agent 的输入输出，让 Agent 的行为更加可预测和可测试。代码质量非常高，是学习「如何优雅地构建 Agent 框架」的绝佳案例。

**核心特性**：
- 类型安全的 Tool 定义和调用
- 结构化输出（Structure Output）
- 依赖注入系统（Dependency Injection）
- 流式响应（Streaming）
- 完整的类型提示

---

### 2.4 综合资源合集

#### [e2b-dev/awesome-ai-agents](https://github.com/e2b-dev/awesome-ai-agents)

| 属性 | 内容 |
|------|------|
| **Stars** | 27,700+ |
| **组织** | E2B |
| **类型** | 资源合集 |

AI Agent 领域最大的资源合集，涵盖了框架、工具、平台、论文、教程等各类资源。持续更新，是跟踪 Agent 领域前沿的最佳入口。

---

#### [caramaschiHG/awesome-ai-agents-2026](https://github.com/caramaschiHG/awesome-ai-agents-2026)

| 属性 | 内容 |
|------|------|
| **Stars** | 600+ |
| **作者** | caramaschiHG |
| **类型** | 资源合集 |

**2026 年最新的 AI Agent 资源合集**——300+ 资源、20+ 类别、每月更新。如果 awesome-ai-agents 太庞大，这个更新的合集可能更适合快速浏览。

---

#### [martimfasantos/ai-agents-frameworks](https://github.com/martimfasantos/ai-agents-frameworks)

| 属性 | 内容 |
|------|------|
| **Stars** | 500+ |
| **作者** | martimfasantos |
| **类型** | 对比实验 |

**「主流 Agent 框架的实战对比」**——从基础到生产级，对各个 Agent 框架进行横向对比实验。如果你想了解「到底选哪个框架」，这个项目会给你基于实践的答案。

---

#### [adongwanai/AgentGuide](https://github.com/adongwanai/AgentGuide)

| 属性 | 内容 |
|------|------|
| **Stars** | 4,600+ |
| **作者** | adongwanai |
| **类型** | 中文学习指南 |

**中文 AI Agent 开发完全指南**——涵盖 LangGraph 实战、高级 RAG、大模型面试题库、强化学习、数据合成等主题。是目前最全面的中文 Agent 学习资源。

---

### 2.5 推荐学习路径

```
Week 1-2: HuggingFace Agents Course
    建立 Agent 理论基础

Week 3-4: smolagents 源码阅读 + GenAI_Agents 习题练习
    从源码理解 Agent 内部机制，动手实现各种 Agent 模式

Week 5-6: LangGraph 深入学习
    掌握图状态机式的 Agent 设计方法

Week 7-8: crewAI + openai-agents-python
    实践多 Agent 协作和服务化部署

Week 9-10: Dify 实战
    用可视化工作流搭建完整的 Agent 应用

持续学习: deer-flow（SuperAgent 架构）、pydantic-ai（类型安全设计）
    理解生产级 Agent 的工程实践
```

---

## 第三部分：综合建议

### 两条路同时走的推荐方案

如果你想同时学习 LLM 和 Agent，以下是经过精心编排的综合学习计划：

#### Phase 1：快速建立全局认知（2 周）

| 周次 | LLM 方向 | Agent 方向 |
|------|----------|------------|
| 第 1 周 | micrograd → build-nanogpt 视频 | HuggingFace Agents Course（第 1-3 章） |
| 第 2 周 | nanoGPT 代码精读 + 本地训练 | HuggingFace Agents Course（第 4-6 章） |

**目标**：理解 LLM 的核心原理（Attention + Transformer），同时建立 Agent 的全局认知。

#### Phase 2：动手实践加深理解（3 周）

| 周次 | LLM 方向 | Agent 方向 |
|------|----------|------------|
| 第 3 周 | minimind 完整流程（预训练→SFT→DPO） | smolagents 源码精读 |
| 第 4 周 | LLMs-from-scratch（第 1-4 章） | GenAI_Agents（选 5-10 个案例实践） |
| 第 5 周 | LLMs-from-scratch（第 5-7 章） | LangGraph 入门（构建第一个 Graph Agent） |

**目标**：真正动手跑通 LLM 训练全流程，同时能独立构建简单的 Agent 系统。

#### Phase 3：工业级进阶（3 周）

| 周次 | LLM 方向 | Agent 方向 |
|------|----------|------------|
| 第 6 周 | litgpt 深入研究多模型架构 | LangGraph 进阶（Subgraphs + Checkpointing） |
| 第 7 周 | LlamaFactory + Unsloth 微调实战 | crewAI 多 Agent 协作 |
| 第 8 周 | 用微调好的模型 + Ollama 部署 | Dify 搭建完整 Agent 应用（接入自己的模型） |

**目标**：拥有一个自己微调过的模型，并搭建一个接入自己模型的 Agent 应用。

#### Phase 4：持续深造

- **LLM 方向**：阅读 llama.cpp 源码理解推理底层，尝试 tinygrad 理解框架设计
- **Agent 方向**：研究 deer-flow 理解 SuperAgent 架构，学习 pydantic-ai 提升代码质量

---

### 硬件建议

| 学习阶段 | 最低配置 | 推荐配置 |
|----------|----------|----------|
| micrograd / nanoGPT | CPU 即可 | 任意 GPU |
| minimind（64M） | Google Colab 免费版（T4） | RTX 3060+ |
| LLMs-from-scratch | Google Colab 免费版 | RTX 3060+ |
| LlamaFactory 微调（7B+LoRA） | RTX 3090/4090 24GB | A100 40GB |
| Agent 框架学习 | CPU 即可（调用 API） | 任意配置 |

> **省钱技巧**：LLM 训练可以使用 Google Colab（免费 T4 GPU）或 AutoDL（国内便宜租 GPU），Agent 框架学习完全不需要 GPU（使用 API 调用云端模型）。

---

### 核心原则

1. **先理解原理，再追求规模**：用 nanoGPT/minimind 理解 100M 参数模型的每一个细节，比直接跑 7B 模型收益大得多
2. **先调 API，再训模型**：Agent 学习用 API 即可，不要上来就想微调模型做 Agent（那是两个独立的复杂问题）
3. **读源码比读文档更重要**：这些精选项目都以代码简洁著称，每个都值得花时间精读源码
4. **记录学习笔记**：建议 fork 这些项目并在上面写注释，把理解沉淀下来

---

> **本文档最后更新时间**：2026-05-10
>
> **Star 数据来源**：GitHub API（实时数据可能有小幅波动）
