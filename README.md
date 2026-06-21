# RAG-system · 小区安防智能监控系统

基于 **RAG（检索增强生成）+ YOLO 目标检测 + VLM 视觉语言模型 + Agent 智能决策** 的小区安防监控自动化分析系统。系统可自动分析监控画面、识别违规行为、检索匹配安防规则，并提供自然语言违规记录查询与智能巡检决策。

---

## ✨ 核心功能

- **实时监控图像分析**：YOLO 目标检测 + VLM 场景理解，自动提取画面中的时间 / 地点 / 场景信息。
- **规则语义检索（RAG）**：基于 ChromaDB 向量库 + Qwen Embedding，实现安防规则的语义检索与匹配。
- **智能违规判定**：结合 VLM 与大语言模型，判断监控画面是否存在违规行为并生成结构化结论。
- **违规记录查询**：支持自然语言查询历史违规记录（时间范围 / 规则 / 场景 等条件）。
- **智能 Agent 巡检**：感知 → 决策 → 工具执行 → 记忆 的 Agent 框架，实现自适应巡检与告警。

## 🧱 技术栈

| 层级 | 技术 |
|---|---|
| 目标检测 | [Ultralytics YOLO](https://github.com/ultralytics/ultralytics)（自训练权重 `best.pt`） |
| 视觉语言模型 / LLM | ModelScope（OpenAI 兼容接口） |
| Embedding | Qwen Embedding + SQLite 缓存 |
| 向量检索 | ChromaDB |
| 记忆存储 | SQLite |
| Agent 框架 | 自研（感知 / 决策 / 工具 / 记忆 / 告警） |

## 📂 项目结构

```
RAG-system/
├── Agent.py / Monitor.py / Querier.py   # 顶层入口：智能巡检 / 监控分析 / 违规查询
├── RAG.py / Emb.py                      # 规则检索与 Embedding
├── YOLO.py / VLM.py / Analyzer.py       # 目标检测 / 视觉理解 / 结果分析
├── QueryOptimizer.py / api_loader.py    # 查询优化 / API 配置加载
├── agent/                               # Agent 框架（config/perception/decision/tools/memory/...）
├── class_file/                          # 类别中英文对照
├── database/                            # 规则库 + 向量库 + 缓存 + 记忆库
├── picture/                             # 示例输入图像
├── results/                             # 检测结果输出（gitignored）
└── weights/                             # 模型权重（gitignored）
```

## 🚀 快速开始

### 1. 环境要求

- Python 3.10+
- 依赖（核心）：
  ```bash
  pip install ultralytics>=8.0.0 openai chromadb python-dotenv Pillow
  ```
  > 注：本仓库**不内置** ultralytics 源码，请通过 pip 安装。

### 2. 配置环境变量

在项目根目录创建 `.env`（已 gitignore，不会上传）：

```env
MODELSCOPE_API_KEY=你的_key
MODELSCOPE_BASE_URL=https://api-inference.modelscope.cn/v1/
```

### 3. 准备模型权重

将自训练 YOLO 权重放入 `weights/`：

```
weights/
└── best.pt
```

### 4. 运行

```bash
# 单次图像分析
python Monitor.py

# 违规记录查询
python Querier.py

# 智能巡检 Agent
python Agent.py
```

## 🔒 说明

- `.env`、`weights/`、`results/`、各类 `.db` 均已在 `.gitignore` 中排除，不会进入版本库。
- 原始 YOLO/Ultralytics 仓库文件已归档至 `YOLO/`（同样 gitignored），不参与本项目跟踪。

## 📄 许可

本项目为个人/实习项目，未开源授权。如需使用请联系作者。
