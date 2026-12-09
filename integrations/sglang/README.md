# SGLang 后端

本项目在论文 vLLM 方案之外增加的独立适配，固定使用 **SGLang 0.4.9.post6**。安装、服务、客户端和验证入口见 [安装与首次使用](../../docs/getting-started.md)。

## 支持范围

- 单 GPU 副本或 PP 多 GPU 副本，文本生成，每次调用一个输出序列。
- MHA KV token pool、radix 前缀缓存、page size 1。
- 支持同步执行、现代单卡的稳定解码 overlap 和分块 prefill。协调器可管理多个独立副本。
- Autellix 的模型并行使用 PP；TP、DP attention、推测解码、LoRA 和 HiCache 尚未接入。

`backend.py` 启动真实 Engine，`scheduler.py` 在生成进程内安装钩子，不修改已安装的 SGLang 文件。程序和调用信息随请求传递，用户无需提供执行时间估计或 DAG。

## 调度

默认 `paper` 模式在窗口边界按 PLAS/ATLAS 等策略选择请求集合，混合执行已接纳的 prefill 和 decode。纯解码窗口内跳过原生 prefill 接纳；显存压力下按窗口中的优先级选择抢占对象，不采用原生按长度排序的回退规则。

N=8、K=1 是项目默认参数。预备请求的已计算前缀通过 radix 锁保留，活动请求结束后可补位。`--implementation compat` 保留旧的原生调度钩子路径。
单卡分块 prefill 用完当步预算后，窗口保留待接纳请求与已入选的 decode。GPU KV 或请求槽位达到上限时，接纳仍在第一个无法容纳的请求处停止。

### 三卡流水线

`--device-groups '0,1,2'` 与 `pp_size=3` 将一个模型按层拆到三张 GPU。
`--devices 0,1,2` 则启动三个完整模型副本，用于程序路由实验。

`pipeline.py` 在原生 PP 微批次循环中传递首阶段的程序表读取结果与策略时钟。
取消会覆盖全部在途微批次，包括尚未合并到 running batch 的 prefill。
检查接纳容量时也计入这些 prefill，后续微批次回收槽位后即可继续接纳。
首阶段维护全局程序历史，其余阶段复用同一策略输入，各自管理本阶段的 KV。
每个微批次有独立的 N 步窗口和 K 个预备请求，B 在微批次间均分。
模型执行时间由各阶段的 CUDA 计时累加，随采样结果返回首阶段并统一记账。
纯时钟控制帧默认使用固定长度的单条 GPU 消息。可用
`autellix_compact_pipeline_control=false` 对照完整序列化路径。
同节点流水线可设置 `autellix_pipeline_host_control=true`，让相邻阶段通过进程间管道传递
请求与调度输入。模型激活、采样结果与 CUDA 计时继续沿原生流水线路径传递。
跨阶段的 `batch`、`execute`、`swap_out`、`swap_in` 与完成事件可逐条核对。

P40 路径同时修复了固定版本 Llama 模型在 PP 下的 tied embedding 加载：
首阶段加载输入 embedding，末阶段从同一权重加载输出 head。

运行 `bash scripts/serve_p40_three_gpu.sh` 启动 Qwen3-32B FP16、PP=3。
服务的 64 层按 `20,23,21` 分配，同时考虑 GPU 0 少 1.5 GiB 和末阶段输出 head 的占用。
服务使用 KV=8192、prefill 上限 4096 和 `autellix_attention_score_elements=16777216`，
控制接近上下文上限的输入所需的 attention 临时空间。
完整配置与对照结果见[三卡实验](../../docs/experiments/three-gpu-experiment.md)。

## KV 所有权与恢复

抢占保留输出 token，将已计算 KV 打包到锁页 CPU 内存后释放 GPU 槽位。`--engine-args` 中的 `autellix_swap_space` 控制主机 KV 预算，单位 GiB，默认 1。预算不足会明确报错。

启用 `autellix_fused_swap` 时，将各层的 KV 按 token 打包到同一块 GPU 缓冲区。
长段传输按 16 MiB 分块，在同一个 CUDA stream 排队复用缓冲区，整次换入或换出只同步一次。
主机侧使用锁页内存。`scripts/check_host_swap_gpu.py --fused --output CHECKPOINT` 验证大于
2 GiB 的 KV 往返及临时显存峰值。

恢复时锁住已有共享前缀，仅分配和传输缺失后缀。恢复成功的前缀会保持锁定到原生接纳取得自己的锁，避免后续恢复逐出前面的请求。接纳失败时释放临时锁，并保留 CPU 副本供重试。

新调用的已有缓存也在恢复低优先级请求之前锁定。若低优先级恢复项挤占了高优先级
新 prefill 的空间，按队列后缀释放临时锁并重试接纳；已晋升的低优先级预备项同样
可以换出。`scripts/check_prefill_priority_gpu.py` 在实际 GPU 上验证此路径与生成一致性。

启用 `autellix_cache_paused_kv` 时，轮换出窗口的预备请求解锁后继续留在 radix 缓存，跟随普通暂停请求的回收规则。因显存压力释放预备请求时先保存 CPU 副本再解锁。关闭 radix 暂停缓存时，普通轮换也保存 CPU 副本。备份失败保留原有 GPU 锁；成功接纳或取消后回收主机副本。

单卡可用 `autellix_host_kv_recompute=true` 处理主机 KV 预算耗尽。达到预算时暂缓保存
这次换出，保留请求和已生成 token，重新接纳时使用 radix 前缀并补算缺失 KV。
调度记录用 `recompute_retract` 计数，成功保存的换出仍记为 `swap_out`。

显存不足时先释放预备请求，再按冻结的队列顺序换出低优先级后缀；若单个请求仍无法容纳则报错。实现继续依赖原生 token pool 和 radix cache 的所有权规则。

## 验证

### P40 实验性兼容模式

`--engine-args` 中设置 `"autellix_legacy_gpu": true`，可显式启用 Pascal
兼容路径：默认 FP32（可指定 `dtype=float16`）、`torch_native` attention、PyTorch sampling，关闭 CUDA
Graph、自定义 all-reduce 和 Dynamo 编译。调度子进程内将标准 RMSNorm、激活和
旋转位置编码切换到原生 PyTorch 实现，并仅移除固定版本模型加载器中的 sm75
限制及其强制 FP16 逻辑。补丁在调度进程启动时安装。

环境固定为包含 Pascal 内核的 Torch 2.7.1/CUDA 12.6。支持标准稠密文本模型。
缓存前缀 attention 只计算新增 Query，原生 SGLang 对照和 Autellix 共用这条路径。
长 prefill 按 Query 分块，每块使用绝对前缀位置构造因果遮罩，控制临时 attention
矩阵大小。FP16/FP32 CUDA 数值回归覆盖此路径。
`autellix_prefix_attention=false` 可复测原来的完整 Query 填充实现。
`autellix_attention_score_elements` 调整前缀 attention 的分块预算，默认 `67108864`；
原生基线和 Autellix 使用同一实现及参数传递路径。
`autellix_mlp_chunk_size=512` 对长 prefill 的稠密 Llama/Qwen2 MLP 按 token 分块，
降低 gate/up/activation 的临时显存；默认 0 保留整批计算。配对组使用同一参数。

持久盘部署示例：`bash scripts/serve_p40.sh`。通过 `AUTELLIX_PYTHON`、
`AUTELLIX_MODEL`、`AUTELLIX_DEVICES`、`AUTELLIX_PORT`、`AUTELLIX_ENGINE_ARGS` 覆盖配置；SQLite
状态默认保存在统一入口 `/mnt/masfiles/autellix/tmp/` 下的新建目录，可通过
`AUTELLIX_STATE_DIR` 显式指定；每个服务使用独立的本地状态目录。
GPU 回归使用 `AUTELLIX_TEST_LEGACY_GPU=1`；仍需设置后端和模型环境变量。

模型、精度、上下文与 GPU 数值测试的最新结果见
[三卡论文复现实验报告](../../docs/experiments/three-gpu-experiment.md)。

### 原生调度对照

`autellix_native_baseline=true` 仅用于对照：跳过 Autellix scheduler 钩子、
程序服务历史调度和主机 KV 换出实现，沿用 SGLang 的调度与 KV 管理。
要求 `PolicyConfig.overprovision=0`；返回 metrics 中的 `native_sglang=true`
用于标记这条路径，不包含 Autellix 的执行/继承统计。外层 IPC 与会话封装仍在。
若同时启用 `autellix_legacy_gpu`，只安装相同的硬件兼容算子，不安装调度钩子。
单独开启 `autellix_native_baseline` 时沿用适配器的同步调度及分块设置。
再开启 `autellix_native_defaults=true` 时使用上游默认值，可单独设置
`disable_overlap_schedule=true` 测量原生 overlap 的影响。
单阶段 Autellix 默认在原生输出读回后结算 CUDA event 时间，并在程序完成前写入服务时间。
`autellix_fused_decode_metadata=true` 可把稳定解码的序列长度和 KV 槽位更新合并为一次
Triton 调用。使用 overlap 时保留在途结果引用的长度张量。调度 trace 用
`fused_decode_metadata` 记录实际执行的合并批次。
`autellix_stable_decode_overlap=true` 用原生 overlap worker 执行稳定窗口内的解码。调度 trace
记录 `overlap_continue_decode`、`overlap_drain` 和带批次编号的 `overlap_result`。
`autellix_overlap_lazy_resolve=true` 把提前解析限制在独立预填充导致驻留解码等待的分支。
`overlap_drain` 记录等待在途结果的首个原因，`overlap_resolve` 记录提前解析的策略。
`autellix_overlap_prefill_decode=true` 让已确定的窗口接续预填充后的首步解码。
调度 trace 用 `overlap_prefill_decode` 记录实际接续批次。
`autellix_overlap_retire_decode=true` 在原窗口中的请求自然结束后继续解码其余请求。
`overlap_retire_decode` 记录继续和退出的请求 ID。
`autellix_overlap_window_decode=true` 在全部请求都已驻留、没有候选请求需要接纳时，让
首个新窗口解码提前提交，并在旧批次结算后刷新 PLAS。trace 用 `overlap_window_decode` 记录。
`autellix_overlap_prefill_refill=true` 允许在已选请求保留原次序时，给当前窗口的空位提交独立
prefill，调度 trace 用 `overlap_refill_prefill` 记录。需同时开启稳定解码 overlap 和空位补齐，
并使用分离的 prefill 与 decode。
配对结果和检查点见 [H20 解码补位和流水线计时复测](../../docs/experiments/h20-reproduction.md#解码补位和流水线计时复测)。
`autellix_defer_model_timing=false` 可用于对照，恢复读回前的独立同步。
流水线首段在采样结果返回时结算自己的 CUDA event 时间，其余阶段在原生消息中传递累计耗时。
`autellix_cache_paused_kv=true` 也适用于流水线阶段的暂停 KV 和解码容量回收。
`autellix_pipeline_timing_metadata=false` 可用来对照独立的 GPU 标量传输。
仅当之后有需要保护的 KV 恢复时，调度器才提前锁住新的高优先级预填充前缀。
单阶段在接纳普通等待请求时，只用排在选中运行请求前面的预填充判断是否需要抢占。
后面的候选继续由原生接纳检查 KV 容量。涉及 host KV 恢复和候补槽时，容量检查覆盖整组选中请求。
`autellix_partial_retention=true` 允许从放不下的低优先级运行批次中保留最长可共存前缀。
调度 trace 用 `retain_decode_prefix` 记录保留的请求。
`autellix_prefill_frontier=true` 可把保留判断限制到当前预填充可达的优先级前缀。
分离 prefill 的流水线同样可开启此选项。每一轮按照原生可接纳的微批槽位与预填充预算，
保留仍可驻留的解码。达到本轮计算预算的高优先级后续请求继续留在调度窗口内。
适用于现代单阶段的分离分块和自适应合批，默认关闭。
`autellix_mix_prefill_max_tokens` 为正数时按已接纳的未缓存预填充 token 数动态决定合批。
启用分段预填充后，短预填充可与现有解码同批，长预填充单独运行。实际合批记录为
`mix_short_prefill`，阈值 `0` 沿用 `autellix_mix_prefill_decode`。
`autellix_fill_chunk_tail=true` 可让最后一个 prefill 分块接纳当前窗口内排在前面的普通等待请求，
默认值为 `false`。
`autellix_decode_cached_resumes=true` 试验单卡完全缓存前缀的一 token 解码恢复。
单阶段 `paper` 调度支持 `autellix_min_decode_steps`，默认 `0`。指定正整数后，
时间片耗尽的请求要执行至少这么多次解码才会降级。预填充仍计入 GPU 服务时间。
通过 `autellix_measure_timing=true` 和调度 trace 可检查该策略对抢占与重新预填充的影响。
`policy=fcfs` 走 Autellix 的调度窗口和 KV 管理，可与同配置的 PLAS/ATLAS 配对。

准备输入和续跑可从工作负载指南开始，H20 记录包含三种模型、四种负载的原生配对及检查点。
[工作负载与指标](../../docs/workloads.md) · [H20 三种模型与四种工作负载](../../docs/experiments/h20-reproduction.md#h20-三种模型与四种工作负载)

[开发与验证](../../docs/development.md)中的 GPU 测试覆盖真实生成、抢占恢复、程序服务继承和预备请求补位。`AUTELLIX_TEST_REPLICAS=1` 额外测试两个独立副本的路由、取消及清理；设置 `AUTELLIX_TEST_DEVICES=0,1` 可覆盖两张 GPU。HTTP 验证包含客户端流式输出和会话释放。
