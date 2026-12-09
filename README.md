# Autellix

这是对 Autellix 论文的独立代码复现尝试。仓库实现了 PLAS/ATLAS 程序感知调度、
多步调度窗口和 KV 缓存换入换出，并接入 vLLM 与 SGLang。[Autellix 论文（arXiv:2502.13965v1）](https://arxiv.org/abs/2502.13965v1)

## 目录结构

```text
Autellix/
├── autellix/            Python 包
│   ├── runtime/         真实推理、HTTP 服务、客户端和性能回放
│   ├── core/            CPU 调度模拟器
│   ├── frontend/        模拟器接口
│   └── experiments/    模拟数据、负载和实验工具
├── integrations/        vLLM 与 SGLang 的执行器适配
├── scripts/             环境安装、回放、分析和验证入口
├── requirements/        两套后端的依赖锁文件
├── examples/            Python 调用、工作负载和回放计划示例
├── tests/               CPU、HTTP、GPU 回归测试及夹具
├── cuda/                KV 传输微基准
├── docs/                使用指南、配置、架构和运维说明
│   ├── experiments/    论文复现实验和历史部署记录
│   └── results/        实验文档引用的结果、计划和图
├── outputs/             本机运行产物和实验归档，按需生成
└── pyproject.toml       包定义和命令行入口
```

## 使用方法

在仓库根目录执行下列命令。

### 运行 CPU 模拟

使用 Python 3.10 或更新版本运行论文图 2 的工作负载，对比三种模拟调度策略。

```bash
python -m autellix.cli compare --workload figure2 --policies fcfs,mlfq,plas
```

### 启动真实推理

在具有 NVIDIA GPU 的 Linux 或 Ubuntu WSL 环境中安装 `uv` 后执行。下面以 vLLM 和
一个小型聊天模型验证服务。SGLang 的安装参数和启动命令见安装文档。[安装与首次使用](docs/getting-started.md)

```bash
bash scripts/setup_backend.sh vllm
source ~/autellix-envs/vllm/bin/activate

autellix-serve --backend vllm --model HuggingFaceTB/SmolLM2-135M-Instruct \
  --policy atlas --devices 0 --state-dir outputs/serve/vllm \
  --engine-args '{"max_model_len":512,"max_num_seqs":4,"gpu_memory_utilization":0.35,"swap_space":0.25}'
```

服务启动后，在另一个终端发出一次聊天请求。

```bash
curl -fsS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Explain program-aware scheduling."}],"max_tokens":32}'
```

### 回放实验

`autellix-benchmark` 回放 JSON 或 JSONL 工作负载，`scripts/run_sglang_matrix.py`
按计划对比原生 vLLM 或 SGLang 与接入 Autellix 后的表现。了解数据准备、续跑和指标计算可从工作负载指南开始。
[工作负载与指标](docs/workloads.md) · [H20 实验](docs/experiments/h20-reproduction.md)

接口、参数、开发验证和运行文件清理见文档导航。[文档导航](docs/README.md)
