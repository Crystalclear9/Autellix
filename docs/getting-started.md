# 安装与首次使用

[文档导航](README.md) · [项目首页](../README.md)

从仓库根目录执行命令。先用 CPU 跑通模拟器，再按所用后端安装真实推理环境。

## CPU 模拟与开发环境

Python 3.10 或更新版本可直接从源码运行调度模拟。

```bash
python -m autellix.cli compare --workload figure2 --policies fcfs,mlfq,plas
```

开发模拟器、调度策略或 HTTP 协议时，可在独立环境里安装开发用的依赖。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[server]' httpx matplotlib
python -B -m unittest discover -s tests -v
```

Windows PowerShell 的激活命令为 `.\.venv\Scripts\Activate.ps1`。真实推理测试通过环境变量显式启用。
[开发与验证](development.md#验证)

## 安装 GPU 后端

准备 Linux 或 Ubuntu WSL、可用的 NVIDIA GPU 和 `uv`。安装脚本按下表为每个后端
创建独立的 Python 3.10 环境，并使用 `requirements/` 中的锁文件安装依赖。

| 后端 | 固定版本 | 说明 |
| --- | --- | --- |
| vLLM | 0.6.1 | [执行器与原生对照](../integrations/vllm/README.md) |
| SGLang | 0.4.9.post6 | [调度与 KV 缓存](../integrations/sglang/README.md) |

```bash
nvidia-smi
command -v uv
bash scripts/setup_backend.sh vllm
bash scripts/setup_backend.sh sglang
```

只需执行所用后端的安装命令。脚本会以可编辑方式安装本项目，并输出 Python 路径和
Torch CUDA 状态。缺少编译工具时，可在 Ubuntu 安装 `build-essential` 和
`python3-dev`。环境默认位于 `~/autellix-envs/<backend>/`，可用
`AUTELLIX_ENV_DIR` 指定安装位置。

源码修改会在下次启动时生效。修改 `pyproject.toml`、入口点或依赖后重新安装环境。
[后端迁移清单](development.md#后端迁移清单)

## 启动真实推理服务

以下配置用于小模型功能验证。`--model` 可以是模型名称或本地模型目录，显存和上下文参数需按模型调整。聊天请求要求模型 tokenizer 提供 chat template。

### vLLM

```bash
source ~/autellix-envs/vllm/bin/activate
autellix-serve --backend vllm --model HuggingFaceTB/SmolLM2-135M-Instruct \
  --policy atlas --devices 0 --state-dir outputs/serve/vllm \
  --engine-args '{"max_model_len":512,"max_num_seqs":4,"gpu_memory_utilization":0.35,"swap_space":0.25}'
```

### SGLang

```bash
source ~/autellix-envs/sglang/bin/activate
autellix-serve --backend sglang --model HuggingFaceTB/SmolLM2-135M-Instruct \
  --policy atlas --devices 0 --state-dir outputs/serve/sglang \
  --engine-args '{"context_length":512,"max_running_requests":4,"mem_fraction_static":0.35}'
```

`--devices 0,1` 表示两个独立单 GPU 副本。SGLang 使用 `--device-groups '0,1,2'`、`pp_size=3` 运行三卡流水线；P40 的 Qwen3-32B 启动入口为 `bash scripts/serve_p40_three_gpu.sh`。将共享 SQLite 状态放在 Linux 本地文件系统。vLLM 的张量并行分组见配置参考。[设备分组](configuration.md#设备分组)

## 客户端

真实推理使用 `autellix.runtime`。同一客户端的自动会话可供多个线程共享；上下文退出时结束会话，已接纳的调用完成或取消后释放程序状态。

```python
from autellix.runtime import InferenceClient

with InferenceClient("http://127.0.0.1:8000") as client:
    answer = client.chat(
        [{"role": "user", "content": "What is the capital of France?"}],
        temperature=0, max_tokens=32,
    )
    print(answer["choices"][0]["message"]["content"])
```

流式响应返回迭代器。提前停止时应关闭迭代器，让服务端能够取消未完成生成：

```python
from contextlib import closing
from autellix.runtime import InferenceClient

with InferenceClient("http://127.0.0.1:8000") as client:
    with closing(client.chat(
        [{"role": "user", "content": "Explain program-aware scheduling."}],
        stream=True, max_tokens=64,
    )) as chunks:
        for chunk in chunks:
            print(chunk["choices"][0]["delta"].get("content", ""), end="", flush=True)
```

`client.session()` 可显式创建独立会话作用域；自定义程序 ID 支持中文和 `/`。fork 后需创建新客户端，已关闭的客户端不能继续发请求。流式错误或缺少 `[DONE]` 会抛出异常；清理失败不会掩盖已有的应用异常。解释器退出清理是尽力执行，建议使用上下文管理器。

直接调用时，`InferenceEngine.submit()` 返回由工作进程结果完成的 Future。将创建引擎的入口放在 `if __name__ == "__main__":` 中。[直接推理示例](../examples/real_inference.py) · [Python 与 HTTP 接口](api.md)

| HTTP 接口 | 用途 |
| --- | --- |
| `POST /v1/chat/completions` | 普通或 SSE 流式聊天 |
| `GET /v1/models` | 已加载模型 |
| `POST /sessions`、`GET /sessions` | 创建会话、查看程序状态 |
| `DELETE /sessions/{id}` | 结束会话 |
| `DELETE /requests/{id}` | 取消活动请求 |
| `GET /health` | 副本健康状态和负载 |

原始 HTTP 请求若不携带 `session_id`，每个请求会成为独立程序，无法继承此前调用的服务历史。
