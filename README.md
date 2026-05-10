# 🧠 从零学习大模型 & AI Agent：GitHub 高质量开源项目完全指南

[![License](https://img.shields.io/badge/license-CC--BY--4.0-blue.svg)](LICENSE)
[![HTML Preview](https://img.shields.io/badge/HTML-在线预览-brightgreen)](https://zshyc.github.io/learn-llm-agent/)
[![Stars](https://img.shields.io/badge/涵盖项目%20Stars-130万+-orange)](#-项目列表)

一份系统整理的 GitHub 开源项目指南，帮助你从零开始学习**搭建大语言模型（LLM）** 和**构建 AI Agent**。

> 所有项目按难度分级（入门 → 中级 → 高级），附带推荐理由、核心收获和学习路径。

## 📖 快速开始

| 格式 | 文件 | 用途 |
|------|------|------|
| **Markdown** | [`learn-llm-and-agent.md`](./learn-llm-and-agent.md) | GitHub 阅读、笔记软件导入（Obsidian / Notion / 语雀） |
| **HTML** | [`index.html`](./index.html) | 浏览器直接打开，精美暗色主题，带导航和项目卡片 |

在线预览 HTML 版本：**[https://zshyc.github.io/learn-llm-agent/](https://zshyc.github.io/learn-llm-agent/)**

## 🎯 这个项目解决什么问题？

如果你有以下困惑：

- "想学大模型，但不知道从哪里开始"
- "GitHub 上项目太多，不知道哪些值得看"
- "想从零搭建一个自己的 LLM，需要学什么？"
- "AI Agent 到底怎么做？有哪些主流框架？"
- "学习路径应该怎么安排？先学什么后学什么？"

这个指南就是为你准备的。

## 📚 内容概览

### 第一部分：从零学习搭建大模型

| 阶段 | 代表项目 | Stars |
|------|----------|-------|
| 入门 | micrograd, build-nanogpt, nanoGPT, minimind | 128k+ |
| 进阶 | LLMs-from-scratch, litgpt, tinygrad, transformer | 142k+ |
| 生产 | LlamaFactory, Unsloth, llama.cpp, Ollama | 415k+ |

### 第二部分：学习搭建 AI Agent

| 阶段 | 代表项目 | Stars |
|------|----------|-------|
| 入门 | HuggingFace Agents Course, smolagents, GenAI_Agents | 77k+ |
| 进阶 | LangChain, LangGraph, OpenAI Agents SDK, CrewAI, AutoGPT | 429k+ |
| 生产 | Dify, deer-flow (字节跳动), pydantic-ai | 223k+ |

### 第三部分：综合建议

- 🗓️ 8 周 LLM + Agent 双线学习计划表
- 💻 硬件配置建议（从 Colab 免费版到 A100）
- 🎓 核心学习原则

## 🌟 涵盖项目一览

| 项目 | Stars | 一句话 |
|------|-------|--------|
| [Significant-Gravitas/AutoGPT](https://github.com/Significant-Gravitas/AutoGPT) | 184k | 自主 Agent 鼻祖 |
| [ollama/ollama](https://github.com/ollama/ollama) | 171k | Docker for LLMs |
| [langgenius/dify](https://github.com/langgenius/dify) | 140k | 最火 Agent 工作流平台 |
| [langchain-ai/langchain](https://github.com/langchain-ai/langchain) | 136k | Agent 开发事实标准 |
| [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) | 109k | 纯 C/C++ LLM 推理引擎 |
| [rasbt/LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch) | 92k | 最系统的 LLM 学习项目 |
| [hiyouga/LlamaFactory](https://github.com/hiyouga/LlamaFactory) | 71k | LLM 微调终极框架 |
| [bytedance/deer-flow](https://github.com/bytedance/deer-flow) | 66k | 字节跳动 SuperAgent |
| [unslothai/unsloth](https://github.com/unslothai/unsloth) | 63k | 微调加速 2-5 倍 |
| [karpathy/nanoGPT](https://github.com/karpathy/nanoGPT) | 57k | 最简 GPT 训练 |
| [crewAIInc/crewAI](https://github.com/crewAIInc/crewAI) | 51k | 角色扮演式多 Agent |
| [jingyaogong/minimind](https://github.com/jingyaogong/minimind) | 49k | 2h 从 0 训练 64M LLM |
| [tinygrad/tinygrad](https://github.com/tinygrad/tinygrad) | 32k | 从零实现深度学习框架 |
| [langchain-ai/langgraph](https://github.com/langchain-ai/langgraph) | 31k | 图状态机 Agent |
| [huggingface/agents-course](https://github.com/huggingface/agents-course) | 28k | 官方免费 Agent 课程 |
| [huggingface/smolagents](https://github.com/huggingface/smolagents) | 27k | 极简 Agent 库 |
| [openai/openai-agents-python](https://github.com/openai/openai-agents-python) | 26k | OpenAI 官方 Agent SDK |
| [NirDiamant/GenAI_Agents](https://github.com/NirDiamant/GenAI_Agents) | 21k | 50+ Agent 教程合集 |
| [pydantic/pydantic-ai](https://github.com/pydantic/pydantic-ai) | 16k | 类型安全 Agent 框架 |
| [karpathy/micrograd](https://github.com/karpathy/micrograd) | 15k | 100 行理解反向传播 |
| [Lightning-AI/litgpt](https://github.com/Lightning-AI/litgpt) | 13k | 20+ 高性能 LLM 实现 |

## 🗺️ 推荐学习路径

```
LLM 方向:  micrograd → nanoGPT → minimind → LLMs-from-scratch → litgpt → LlamaFactory
Agent 方向: agents-course → smolagents → GenAI_Agents → langgraph → crewAI → dify
           ───────────────────────── 两条线可同步进行 ─────────────────────────
```

## 🤝 贡献

欢迎提交 Issue 或 PR 补充更多优质项目！贡献前请确保：

- 项目是开源的，且在积极维护
- 有清晰的学习价值（不单纯是 Star 多）
- 注明难度等级和适合人群

## 📄 许可

[CC-BY-4.0](LICENSE) — 欢迎自由使用、分享、修改，只需注明出处。

---

<p align="center">
  <sub>Made with ❤️ · Last updated 2026-05-10 · Stars data from GitHub API</sub>
</p>
