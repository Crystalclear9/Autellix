# 文档导航

首次使用从安装文档开始。命令从仓库根目录执行，模型和数据路径按本机实际位置填写。
[项目首页](../README.md)

## 安装与使用

| 主题 | 内容 |
| --- | --- |
| [安装与首次使用](getting-started.md) | CPU 模拟、后端安装、GPU 服务和客户端 |
| [Python 与 HTTP 接口](api.md) | 直接调用、会话、流式输出和取消 |
| [配置参考](configuration.md) | 调度参数、显存、设备分组及环境变量 |
| [工作负载与指标](workloads.md) | 准备输入、运行配对、续跑和查看结果 |
| [运行维护与排错](operations.md) | 启停、日志、状态目录和归档清理 |

## 实现与验证

| 主题 | 内容 |
| --- | --- |
| [架构与论文方法](architecture.md) | 程序表、调度窗口、KV 所有权及模拟器 |
| [开发与验证](development.md) | 修改流程、回归验证和后端迁移 |
| [vLLM 后端](../integrations/vllm/README.md) | 张量并行、KV 分配器与原生对照 |
| [SGLang 后端](../integrations/sglang/README.md) | 流水线并行、radix 缓存和解码 overlap |
| [KV 传输微基准](../cuda/README.md) | 逐块传输与跨层打包对照 |

## 复现实验

- **H20 配对**包含 8B、14B、70B 和四种工作负载的计划、指标和检查点位置。[H20 复现尝试](experiments/h20-reproduction.md)
- **方法与输入**记录从完整 ShareGPT 对话、BFCL、LATS 构建回放的步骤，以及源码和负载消融。[工作负载复现](experiments/paper-workload-experiment.md) · [方法核对](experiments/autellix-paper-audit.md) · [负载与消融](experiments/experiment-design-review.md)
- **P40 历史部署**记录单卡验收、三卡流水线和服务器迁移。[单卡验收](experiments/p40-validation-20261115.md) · [三卡实验](experiments/three-gpu-experiment.md) · [存储布局](experiments/server-layout.md) · [迁移验收](experiments/server-migration-20261117.md)

`docs/results/` 保存文档或回放脚本引用的结果、计划和图。原始检查点及本机归档说明见
H20 记录，日常运行日志和缓存按运维说明处理。[本地实验归档](experiments/h20-reproduction.md#本地实验归档) · [本地目录管理](operations.md#本地目录管理)
