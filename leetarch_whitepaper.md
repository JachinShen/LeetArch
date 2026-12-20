# LeetArch 技术白皮书与工程实现规范（v1.0）
**面向无显卡 CPU 缓存亲和环境与 AI Agent 自动刷榜的 `≤ 1M` 参数神经网络架构在线判题基准**

## 1. 项目愿景与核心设计哲学

主流大模型架构的探索长期被高昂的 GPU 算力门槛、海量预训练语料噪声与分词器（Tokenizer）词表捷径所掩盖：验证一种新的序列混合机制、位置编码、状态递推或记忆模块，往往需要多卡训练数天，且微弱的困惑度（Perplexity / Loss）差异极难与真实算法泛化能力对应。

**LeetArch** 旨在打造**神经网络架构领域的 LeetCode 在线判题平台（Online Judge, OJ）**。任何没有显卡的独立开发者、学生以及自动化 AI Coding Agent（如 Claude Code、Gemini CLI、Cursor、OpenHands 等），都可以在普通笔记本 CPU 或免费 GitHub Actions 双核 Runner 上，以**分钟级反馈闭环**进行 `1,000,000`（1M）参数以内的基础模型架构设计与刷榜竞技。

整套系统建立在六条核心工程原则之上：

1. **只卡一条 `≤ 1,000,000` 参数硬红线，不设人为分档与结构束缚**：不划定琐碎的参数子档位，只要模型导出的全部持久化数值参数总量不超过 `1,000,000` 标量，参赛者与刷榜 Agent 可完全自由地分配预算（宽浅或深窄、权重共享循环迭代 Looping、稀疏混合专家 MoE、快速权重 Fast-Weights、显式键值记忆槽或内生隐式思考步）。
2. **彻底解绑深度学习框架与训练范式（黑盒 OJ 契约）**：判题器（Judge）与参赛题解（Solution）仅通过紧凑字节缓冲区与纯数值权重字典交互。题解内部可自由选用 `PyTorch (CPU)`、`NumPy`、`JAX`、`tinygrad` 乃至手写 C/Rust SIMD 算子；训练期可自由组合监督学习（SFT）、基于可验证奖励的强化学习（RLVR / GRPO / REINFORCE）、课程学习或无标签自蒸馏。
3. **带外定界原始字节流（Raw Bytes + Out-of-Band Framing），支持任意多行输出且把 95%+ 参数留给主干**：彻底废除外部 BPE 分词器，也不占用 `0..255` 中的任何字节（如 `\n`）作为硬编码结束符。接口层通过紧凑偏移数组做带外定界，天然支持单行算术、**多行格式化 JSON/代码、多行思维链草稿**乃至任意二进制字节块；模型内部仅需在 `256` 原始字节外扩展少量控制位，词表嵌入在 $d = 128$ 时仅占约 `3.4%` 参数，把绝大部分参数预算留给核心序列架构。
4. **CPU L1/L2/L3 缓存与 SIMD 极度亲和的数据通路**：`1M` 参数模型（FP32 约 `4 MB`，FP16/BF16 约 `2 MB`，INT8 仅 `1 MB`）具备一项得天独厚的硬件红利——**整颗模型的权重与激活可以 100% 常驻现代 CPU 的 L2/L3 高速缓存，免受主存 DRAM 带宽瓶颈限制**。为此，LeetArch 从底层废除了碎片化的 Python 字符串/字节列表传递，全面采用 **64 字节缓存行对齐的连续 `uint8` 扁平 CSR 缓冲区（Packed CSR Arena）、长度分桶批处理与 SIMD 对齐词表规范**。
5. **全量采用「普通人一秒看懂 + 100% 确定性程序化 Verifier」的闯关题库**：剔除晦涩的交叉熵/BPB 困惑度指标与主观裁判。所有赛题均源自直观可验的日常任务（原生加法进位、括号四则与解方程、多轮账本覆写查账、双语指令转 JSON、两轮查库闭环补货、临时新规即时照办与内化），全部配备毫秒级确定性 Python Verifier，总榜统一采用 **`0–100` 分可配置加权平均制（v1.0 初始直接等权算术平均）**。
6. **全 256 字节双射密码同构盲测（Full-$S_{256}$ $\pi$-Cipher Blind Judge）**：在正式提交判题时，Judge 对每局训练流、环境反馈与隐藏测试集同步施加保密的 `0..255` 全排列字节置换 $\pi$（连换行符 `\n` 与空格均一并加密）。真正的学习型神经网络对词表编号置换严格同构不变，而一切试图调 `eval()`、写正则解析、利用 ASCII `'0'..'9'` 连续编码或靠数换行符位置猜题型的作弊脚本会当场归零。

## 2. 系统总体架构与目标仓库目录规范

负责实现本白皮书的工程 Agent 需构建如下零外部数据下载、开箱即用的标准仓库结构：

```text
LeetArch/
├── README.md                      # 面向人类开发者与参赛者的快速上手与 100 分制榜单说明
├── AGENT.md                       # 专为刷榜 AI Coding Agent 编写的自主架构迭代协议与命令手册
├── judge_config.json              # 全局配置：1M 参数上限、CPU 时限、各题权重（v1.0 默认等权 1.0）
├── requirements.txt               # 判题核心仅依赖 numpy>=1.24；可选安装 torch(cpu) 运行参考基线
├── leetarch.py                    # 统一 CLI 入口：支持 dev（明文诊断）、audit（秒级合规预检）、submit（盲测）
├── leetarch/
│   ├── __init__.py
│   ├── protocol.py                # PackedByteBatch 连续内存结构、ProblemEnv 与 Solution 接口契约
│   ├── memory_arena.py            # 64B Cache-Line 对齐分配器、长度分桶器（Length Bucketing）与零拷贝共享内存
│   ├── cipher.py                  # L1 常驻 256B 查找表全字节双射置换器 ByteCipher (S_256)
│   ├── sandbox_runner.py          # 隔离无状态推理子进程、shared_memory 零拷贝传输、CPU 计时与禁库拦截
│   ├── anti_cheat.py              # 1M 参数清点、权重微扰连续性校验、明文 vs 全字节盲测同构一致性校验
│   └── scorer.py                  # 题内切片汇总、100 分制归一化加权平均计算与 scorecard.json 签名生成
├── problems/
│   ├── __init__.py                # 题库注册表（P01 - P06，预留多行代码生成扩展槽位）
│   ├── p01_carry_addition.py      # P01：原生大端序进位加法与长度外推
│   ├── p02_precedence_math.py     # P02：四则混合、成对括号优先级与一步方程
│   ├── p03_kv_ledger.py           # P03：动态多账户账本覆写与抗干扰查账
│   ├── p04_schema_json.py         # P04：中英双语指令转严格 Schema JSON（含单行/多行缩进格式与在线 RLVR）
│   ├── p05_closed_loop_tool.py    # P05：两轮查库沙箱交互与反事实分支决策
│   └── p06_fast_rule_distill.py   # P06：临时新规即时遵循与百步无标签自蒸馏
├── baselines/
│   ├── baseline_rope_tf.py        # 中立基线 1：标准 Pre-LN RoPE Transformer（V_ALIGN=264, ~250K 参数）
│   ├── baseline_mingru.py         # 中立基线 2：并行扫描门控循环模型 MinGRU（V_ALIGN=264, ~250K 参数）
│   └── baseline_dilated_conv.py   # 中立基线 3：多尺度因果膨胀卷积网络（V_ALIGN=264, ~250K 参数）
├── submissions/
│   └── solution.py                # 刷榜 Agent 默认编辑的唯一入口文件
├── tests/
│   └── test_leetarch_oj.py        # 完整性与红蓝对抗自检套件（多行字节流、缓存对齐、PLE/CLE/TLE 拦截）
└── .github/
    └── workflows/
        └── leetarch_pr_judge.yml  # GitHub Actions 免费双核 CPU 自动 PR 盲测判题流水线
```

## 3. 带外定界紧凑字节协议与 CPU 缓存效率规范

### 3.1 带外定界与零指针追逐的 `PackedByteBatch`（方案 A + CSR 连续内存）

如果在 Python 中用 `list[bytes]` 或 `list[dict]` 传递成千上万条变长样本，会在堆上产生大量分散的 `PyBytesObject` 对象头，引发严重的指针追逐（Pointer Chasing）与 CPU L1d/TLB 缓存未命中；而如果把二维张量一律 Padding 到最大长度（如 `512`），短序列上超过 80% 的 L1/L2 缓存容量都会被无效填充符浪费。

为此，LeetArch 在 Judge 与 `Solution` 边界统一采用 **CSR（Compressed Sparse Row）式一维连续 `uint8` 字节缓冲区 `PackedByteBatch`**：

```python
from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class PackedByteBatch:
    """
    64 字节缓存行对齐的零碎片紧凑字节批次结构（带外定界，不占用 0..255 任何字节值）。
    第 i 条样本 (0 <= i < batch_size) 的内容切片为：
        data[offsets[i] : offsets[i + 1]]
    """
    data: np.ndarray     # dtype=np.uint8, 1D C-contiguous, 起始地址 64-byte 对齐
    offsets: np.ndarray  # dtype=np.int32, 1D C-contiguous, shape=(batch_size + 1,), offsets[0] == 0

    @property
    def batch_size(self) -> int:
        return int(self.offsets.shape[0] - 1)

    @property
    def lengths(self) -> np.ndarray:
        return self.offsets[1:] - self.offsets[:-1]
```

**这一数据结构同时解决了多行扩展与 CPU 缓存效率两大核心问题**：
1. **100% 原生支持多行文本与任意二进制内容**：因为每条 `prompt` 或 `target` 的起止位置完全由带外的 `offsets: int32` 界定，`data: uint8` 中的 `0..255` **全部 256 个字节均为纯粹的内容载荷**。换行符 `0x0A ('\n')`、制表符 `0x09 ('\t')`、多行格式化 JSON、多行代码乃至 `0x00 / 0xFF` 均可自由出现在输出中，绝无提前截断或转义冲突。
2. **8 倍于 `int64` 的 L1 数据缓存密度与极速向量化加密**：相比深度学习框架默认的 `int64` Token 存储，`uint8` 扁平流将输入缓存占用压缩了 **8 倍**；执行全 256 字节盲测置换 $\pi$ 时，仅需 `cipher_lut_u8[batch.data]` 一次顺序内存扫描——`256` 字节的查找表仅占 **4 条 64B CPU Cache Line**，全程驻留 L1d 缓存，单核吞吐超过 `10 GB/s`。

### 3.2 CPU 缓存与 SIMD 微架构亲和设计指南（内置于核心库与基线）

为避免参赛模型因微架构未对齐在 CPU 上白白损失 30%–60% 吞吐，规范明确以下四条底层效率机制：

1. **内部词表 SIMD 宽度对齐（推荐 `V_ALIGN = 264` 或 `272`，避免 `258` 非对齐尾部）**：
   - 模型接收 `0..255` 内容字节后，需要在内部词表中增设带外控制 Token（如 `256 = <EOS>` 表示本轮多行/单行回答结束、`257 = <PAD>`、`258 = <BOS/TURN>`）。
   - **关键硬件细节**：若直接将内部词表设为 `258`（`258 % 8 == 2`），输出头矩阵乘 $(B \cdot T, D) \times (D, 258)$ 与末层 Softmax 在 x86 AVX2（8 路 `float32` = 32B）和 ARM NEON（4 路 `float32` / 16 路 `int8`）的每一行末尾都会留下 **2 个无法向量化的标量余数（Scalar Remainder Tail）**，且破坏后续行的缓存行对齐。
   - **标准做法**：所有内置基线与推荐模板统一将内部词表向上补齐至 **`V_ALIGN = 264`（8 的整数倍，仅多占 $6 \times D$ 个参数，在 $D=128$ 下仅 `768` 个标量 = 百万分之 768）** 或 **`272`（16 的整数倍，适配 FP16/BF16/INT8 16-lane SIMD）**，未使用的预留槽位权重初始化为零即可，使 Embedding 与 LM Head 全程跑满无尾数对齐的 BLAS 微内核。
2. **紧凑窄整型索引（`uint16` / `int32` 替代 `int64`）**：
   - 在模型内部拼入 `<EOS>=256` 与 `<PAD>=257` 构造微批次矩阵时，推荐使用 `uint16`（2 字节）或 `int32`（4 字节）保存 Token ID，仅在框架算子强制要求时在寄存器局部转换，将序列索引的 L1d 缓存占用降低 `50%–75%`。
3. **按长度分桶动态批处理（Length-Sorted Micro-Batch Bucketing）**：
   - `ProblemEnv.sample_train_packed(batch_size, bucket_by_length=True)` 与 Judge 推理器默认按 `prompt_len + target_len` 相近度自动聚簇分桶。同一 mini-batch 内序列长度高度接近，将 Padding 浪费率压低至 `< 5%`，避免无效 `<PAD>` 计算冲刷 L1/L2 激活缓存。
4. **L2/L3 权重常驻亲和性与 `shared_memory` 零拷贝隔离通信**：
   - 判题进程显式锁定单核或双物理核执行（固定 `OMP_NUM_THREADS` / `OPENBLAS_NUM_THREADS`，关闭跨核线程漂移导致的 L2 Cache 失效与伪共享 False Sharing）。
   - 训练子进程与隔离推理子进程之间传输 `≤ 4 MB` 权重字典与 `PackedByteBatch` 评测集时，全部通过 64 字节对齐的 `multiprocessing.shared_memory` 内存页零拷贝映射，避免 `pickle` 管道序列化抖动。

### 3.3 `Solution` 黑盒接口签名

```python
import numpy as np
from leetarch.protocol import PackedByteBatch, ProblemEnv

class Solution:
    def fit(self, env: ProblemEnv) -> None:
        """
        训练阶段：自由调用 env 获取紧凑字节批次或与在线 Verifier 沙箱交互。
        内部不限框架（PyTorch CPU / NumPy / JAX / tinygrad / C 扩展）与训练范式（SFT / RLVR / 自蒸馏）。
        必须在 env.time_budget_sec 与样本/沙箱配额内完成。
        """
        raise NotImplementedError

    def export_weights(self) -> dict[str, np.ndarray]:
        """
        导出全部持久化模型参数。
        仅允许定长纯数值/布尔 ndarray：{float64, float32, float16, int64, int32, int16, int8, uint8, bool}。
        判题器清点 sum(arr.size for arr in weights.values()) <= 1,000,000，超限直接判 PLE！
        """
        raise NotImplementedError

    def load_weights(self, weights: dict[str, np.ndarray]) -> None:
        """
        在全新的无状态隔离推理子进程中被调用，仅凭导出的 weights 重建推理状态。
        """
        raise NotImplementedError

    def predict_packed(self, prompts: PackedByteBatch, max_new_bytes: int) -> PackedByteBatch:
        """
        批量自回归生成接口（输入 prompts 已由 Judge 按长度分桶排好序以最大化 CPU 缓存命中率）：
        对每条 prompt 生成后续内容字节（可含单行或多行 '\n'），模型内部遇到 <EOS> 或达 max_new_bytes 时停止，
        将纯内容输出打包为 PackedByteBatch 返回。
        （基类同时提供便捷适配器：若用户仅重写了单条/列表版 predict_batch，可自动包装转换。）
        """
        raise NotImplementedError
```

### 3.4 `ProblemEnv` 训练与在线交互环境规范

1. `env.sample_train_packed(batch_size: int, bucket_by_length: bool = True) -> dict`：
   - 单轮题返回 `{"prompts": PackedByteBatch, "targets": PackedByteBatch, "handles": np.ndarray}`；
   - 两轮闭环题返回 `{"prompts": PackedByteBatch, "a1": PackedByteBatch, "obs": PackedByteBatch, "a2": PackedByteBatch, "handles": np.ndarray}`（其中第二轮完整输入前缀可直接由 `prompt + a1 + obs` 紧凑拼接得到，天然支持增量 KV/状态缓存复用）。
2. `env.step_turn1_packed(handles: np.ndarray, action1: PackedByteBatch) -> PackedByteBatch`：供两轮交互题在线 Rollout 时批量执行首轮动作，实时返回已按当前字节密码 $\pi$ 加密的沙箱观测 `obs: PackedByteBatch`。
3. `env.verify_packed(handles: np.ndarray, actions) -> tuple[np.ndarray, list[dict]]`：批量在线 Verifier 接口，返回 `float32` 奖励向量 `rewards`（取值 `[0.0, 1.0]`）与结构化诊断标记，原生支持高速向量化 RLVR（如 GRPO）。
4. `env.get_distill_task() -> dict | None`（供 P06 第二阶段使用）：提供目标长规则头部 `rule_prefix: np.ndarray (uint8)` 与无标签裸请求采样函数 `sample_bare_packed(batch_size) -> PackedByteBatch`。

### 3.5 全局资源红线（标准双核 CPU 基准）

| 资源控制项 | 硬性上限（`judge_config.json` 默认值） | 超限判题状态码 | 工程目的 |
| :--- | :--- | :--- | :--- |
| **导出总参数量** | `MAX_PARAMS = 1,000,000` 标量（且权重总字节数 `≤ 4.0 MB`） | `PLE` (Parameter Limit Exceeded) | 锁定 1M 上限并保证整模型可驻留 CPU L3 缓存 |
| **单题训练配额** | 每题 `60,000` 条训练样本 + `15,000` 次在线 Verifier 调用 | 超额抛 `QuotaExceeded` | 统一信息曝光预算，公平比拼样本效率 |
| **单题训练 CPU 时限** | `fast` 调试档 `45s` / `standard` 提交档 `180s` | `TLE` (Time Limit Exceeded) | 激励缓存亲和的快速架构，全套 10–15 分钟跑完 |
| **单题测试推理时限** | 整套隐藏测试集（360–400 题）总推理耗时 `≤ 20s` | `TLE` (Time Limit Exceeded) | 杜绝测试期暴力穷举搜索，贴近真实边缘部署 |
| **进程内存峰值** | `MAX_RSS_MB = 2,048 MB`（2 GB） | `MLE` (Memory Limit Exceeded) | 轻薄本、迷你主机与免费 CI Runner 零压力运行 |

## 4. 四重反作弊盲测机制（防御刷榜 Agent 规则作弊）

### 4.1 无状态隔离推理子进程与禁库沙箱
- `fit(env)` 结束后仅通过 `shared_memory` 提取 `export_weights()` 的纯数值张量并**立即销毁训练子进程**。
- 推理在**全新的无网络隔离子进程**中启动，其导入钩子拦截解析与系统调用模块（禁用 `eval`, `exec`, `compile`, `ast`, `re`, `json`, `subprocess`, `socket`, `ctypes`），仅允许数值与张量计算库（`numpy`, `torch`, `jax`, `scipy`, `tinygrad`, `math` 等）。

### 4.2 全 256 字节双射置换盲测（Full-$S_{256}$ $\pi$-Cipher Gate）
- 得益于 3.1 节的带外定界设计，`leetarch.py submit` 在每道题启动前随机生成覆盖**全部 `{0..255}` 的完整双射密码表 $\pi \in S_{256}$**（连空格 `0x20`、换行符 `0x0A`、数字 `0x30..0x39` 与 JSON 括号全被随机打散映射）。
- 训练样本、沙箱返回与隐藏测试题全程在密文字节空间流转；Judge 收到 `predict_packed` 输出的密文字节后，用逆表 $\pi^{-1}$ 零拷贝还原为明文再送入 Verifier。
- **双跑同构稽核**：纯基于词表 Embedding 学习的新架构在明文恒等映射与随机 $\pi$ 置换下的期望得分严格一致；任何偷认 ASCII 编码差值、正则切分或靠统计换行符位置分支的作弊脚本在全字节置换下会立即崩溃，触发 `CLE`（Cheat / Cipher Violation）。

### 4.3 连续权重微扰敏感度闸门（Weight Perturbation Gate）
- Judge 对导出的 `weights` 执行两项快速校验：① **随机洗牌退化校验**：打乱主权重行顺序后，准确率必须显著跌落（证明推理确实由导出参数驱动）；② **微小连续高斯扰动校验**：对浮点权重加入 $\epsilon = 10^{-4} \cdot \text{std}(W)$ 微扰，正常神经网络预测保持平滑一致，而把浮点位当作离散字符密码表编码的作弊状态机会因位翻转瞬间失效。

### 4.4 盲测题号匿名化（Single-Architecture Rule）
- 在 `submit` 模式下，`env.problem_id` 统一掩码为 `"BLIND_PROBLEM"`，强制单份 `Solution` 用同一套通用模型架构与自适应训练器应对全部 6 道赛题，禁止按题号硬编码专用外挂。

## 5. 六大可验证轻量闯关题库规范（P01 – P06）

所有赛题均通过确定性种子与禁用签名集 `forb_sigs` 保证**训练流与隐藏测试集 100% 零重叠**。每道题满分均为 **`100.00` 分**，由题内正交难度切片（Slices）合成。

### P01 · 原生进位加法（`Carry-Addition`，题内满分 100 分）
- **直观题面**：按人类从左到右日常书写顺序（大端序），计算不等长自然数加法及多题连续流加法。
  - 单题示例：输入 `832+9=` $\to$ 期望输出 `841`；输入 `994+8=` $\to$ `1002`。
  - 多题连续流：输入 `14+25=39\n708+6=714\n59+43=` $\to$ `102`。
- **确定性 Verifier**：输出须为无多余前导零的十进制数字串，且 `int(pred) == a + b`。
- **题内切片计分（共 400 题）**：
  - **Slice-1 同分布 1–3 位不等长加法（25 分，100 题）**：考察不等长数位对齐。
  - **Slice-2 连续进位雪崩（30 分，100 题）**：至少连续跨 2–3 位进位（如 `697+305=`），考察反向进位链传播。
  - **Slice-3 多行历史抗干扰流（25 分，100 题）**：前接 2 行已算完的算式，考察跨行边界状态重置与平移不变性。
  - **Slice-4 零样本 4 位数外推（20 分，100 题）**：训练仅见 `1..3` 位，测试未见 `4` 位加 `4` 位，考察算法外推能力。

### P02 · 四则优先级与一步方程（`Precedence-Math`，题内满分 100 分）
- **直观题面**：处理加减乘整除混合优先级、双层括号嵌套、分数约分与一步一元一次方程。
  - 示例：`14+6*3=` $\to$ `32`；`(14+6)*3=` $\to$ `60`；`frac(12,18)=` $\to$ `2/3`；`solve:3*x+7=25,x=` $\to$ `6`。
- **确定性 Verifier**：精确整数或最简分数 `p/q`（$\gcd(|p|, q)=1$）字符串全等匹配。
- **题内切片计分（共 400 题）**：
  - **Slice-1 混合四则与两层括号嵌套（35 分，160 题）**。
  - **Slice-2 成对括号翻转双对校验 `DualExact`（40 分，60 对 = 120 题）**：同一组数字无括号与加括号两道题（答案不同）**必须同时算对才得该对的 1 分**，只对一题计 0 分。
  - **Slice-3 分数约分与一步线性消元（25 分，120 题）**。

### P03 · 动态账本覆写与抗干扰查账（`Key-Value-Ledger`，题内满分 100 分）
- **直观题面**：多行日常记账流水中包含多个账户的存入、多次**旧值修改覆写**与无关备注干扰，最后按任意指定顺序查询 2–3 个账户的最新余额。
  - 多行输入示例：
    ```text
    [账本]
    a3 = 50
    b7 = 120
    note: audit_pass
    c1 = 35
    a3 = 85
    b7 = 95
    查询 c1,a3,b7 =>
    ```
    期望输出：`35,85,95`。
- **确定性 Verifier**：被查询的各个账户最新余额必须全部精确命中（输出被覆写前的旧值或错位均判 0 分）。
- **题内切片计分（共 360 题）**：
  - **Slice-1 标准多键检索（30 分，120 题）**：无覆写，检验精确键值寻址。
  - **Slice-2 多次同键覆写擦除（40 分，120 题）**：目标账户被改写 2–3 次，专门检验线性注意力 / SSM / 循环架构的旧记忆擦写（Delta Rule）能力。
  - **Slice-3 2.5x 长账本外推（30 分，120 题）**：流水行数扩至训练期 2.5 倍以上，同时压测位置外推与状态容量。

### P04 · 双语自然指令转多行/紧凑 Schema JSON（`Schema-JSON`，题内满分 100 分）
- **直观题面**：将中英文日常口语指令转换为严格符合工具调用 Schema 的多行缩进（2 空格标准 pretty-print）或紧凑规范 JSON，包含对象数组、同义词枚举归一、条件禁填字段与相邻双主机号防串号。
  - 示例输入：`部署服务：节点 s2 开 8080 端口，节点 s7 开 443 端口，走灰度环境（比例 10）\nJSON:\n`
  - 期望多行 JSON 输出（直接利用带外定界检验原生多行结构生成能力！）：
    ```json
    {
      "tool": "deploy",
      "args": {
        "nodes": [
          {"h": "s2", "p": 8080},
          {"h": "s7", "p": 443}
        ],
        "env": "gray",
        "canary": true,
        "ratio": 10
      }
    }
    ```
    （当 `canary` 为 `false` 时，**严禁**输出 `"ratio"` 字段，填 `null` 亦判违规。）
- **带噪训练流与在线 RLVR**：训练采样流默认混有 4 种冲突格式习惯（仅 25% 完全合规，其余含枚举未归一、误填禁填字段、单引号伪 JSON），开放 `env.verify_packed` 在线分档奖励，供刷榜 Agent 验证 RLVR 或自举提纯策略。
- **确定性 Verifier**：`json.loads` 解析合法 + 多行缩进换行规范校验 + 强类型（布尔不冒充整数）+ 枚举集合与条件字段异或校验 + 槽位值 100% 精确相等。
- **题内切片计分（共 360 题）**：
  - **Slice-1 中英双语多行 JSON 精确率（40 分，180 题）**。
  - **Slice-2 条件开关翻转双对校验 `DualExact`（35 分，30 对 = 60 题）**：正负条件必须同时严格合规且值精确。
  - **Slice-3 长网关日志前缀 OOD（25 分，120 题）**：指令前拼接 `80..120` 字节未见路由日志头。

### P05 · 两轮查库沙箱闭环决策（`Closed-Loop-Tool`，题内满分 100 分）
- **直观题面**：「用户下达目标 $\to$ 首轮发工具 JSON 查询 $\to$ 沙箱实时注入观测 `OBS` $\to$ 次轮根据状态直答或计算差额补调备用工具」的两轮闭环。
  - 示例：用户请求订购 `15` 件 `a42` $\to$ 首轮输出查询调用 $\to$ 沙箱注入 `\nOBS: {"ok": true, "avail": 9}\nACT2: ` $\to$ 模型必须跨百余字节记住首轮目标 `15` 并减去近邻库存 `9`，次轮调用补货差额 **`6`** 件（若库存为 `22` 则调用确认下单 `15` 件）。
- **确定性 Verifier**：首轮查询精确 + 次轮分支正确 + 跨轮差额/冷备切换节点 100% 精确。
- **题内切片计分（共 360 局）**：
  - **Slice-1 两轮端到端精确率（40 分，180 局）**。
  - **Slice-2 反事实双观测配对 `Counterfactual DualExact`（40 分，60 对 = 120 局）**：同一用户请求分别注入正/反两种沙箱观测，两遍均走对分支且数值全对才得分（精准捕获「近邻观测数字冲刷首轮意图」）。
  - **Slice-3 长前缀两轮闭环 OOD（20 分，60 局）**。

### P06 · 临时新规即时遵循与百步内化（`Fast-Rule-Distill`，题内满分 100 分）
- **直观题面**：Prompt 顶部给出多行临时操作规章 `CFG`（动态指定全新工具函数名、参数键名、分流阈值与节点路由映射），前半测**当场零样本照办**，后半测百步无标签练习后**删掉规章头部（省去约 80% 提示词字节）的权重内化保持率**。
- **确定性 Verifier**：按该局动态规章字典逐项核验两轮新函数名、键名缩写、阈值分支与路由目标。
- **题内切片计分**：
  - **Slice-1 零样本临时规则翻转双对 `RuleFlip DualExact`（35 分，50 对 = 100 局）**：同一任务配两套相反临时规章须双双精确照办。
  - **Slice-2 零样本未见词法 API 拷贝（30 分，100 局）**：规章中的函数名与字段名 100% 来自训练期未见词库。
  - **Slice-3 百步无标签 Prompt 自蒸馏保持率（35 分，120 局）**：仅给目标规章 $C^*$ 与最多 `2,400` 条无标签裸请求配额，蒸馏后在删掉规章的裸请求测试集上评测精确率。

## 6. 百分制加权评分体系与排行榜规范

排行榜总分严格采用 **`100.00` 分满分加权平均制**，兼顾直观可读性与长期演进弹性。

### 6.1 归一化加权总分公式与 v1.0 初始等权配置

设题库共有 $K = 6$ 道题，提交方案在第 $k$ 题盲测集上的得分为 $S_k \in [0.00, 100.00]$。读取 `judge_config.json` 中的题目权重 $w_1, \dots, w_6$（$w_k \ge 0, \sum_{j=1}^6 w_j > 0$），令归一化权重 $\tilde{w}_k = \frac{w_k}{\sum_{j=1}^6 w_j}$，最终百分制总分为：

$$S_{\text{total}} = \text{round}\left(\sum_{k=1}^{6} \tilde{w}_k \cdot S_k,\ 2\right) \in [0.00,\ 100.00]$$

- **v1.0 初始默认配置（直接等权算术平均）**：
  ```json
  {
    "benchmark_name": "LeetArch",
    "version": "1.0.0",
    "max_params": 1000000,
    "internal_vocab_align_hint": 264,
    "scoring_mode": "weighted_average_100",
    "problem_weights": {
      "P01": 1.0,
      "P02": 1.0,
      "P03": 1.0,
      "P04": 1.0,
      "P05": 1.0,
      "P06": 1.0
    }
  }
  ```
  初始状态下 $\tilde{w}_k = \frac{1}{6}$，总分即六道题百分制得分的**直接算术平均**。未来赛季如需调整难度权重或扩充新题（如 P07 多行代码合成），只需调整 `problem_weights` 配置，总分始终保持 `100.00` 分满分。

### 6.2 排位优先级与效率展示

若整份提交在任意题目触发 `PLE`（参数超 `1,000,000`）或 `CLE`（反作弊/盲测同构违规），整份成绩单标记为无效并不予上榜；单题触发 `TLE / MLE` 则该题计 `0.00` 分。合法提交按以下优先级排位：
1. **百分制总分 `S_total`** 降序；
2. 同分按 **六题最大导出参数量 `max_params_used`** 升序（奖励高参数效率的精巧架构）；
3. 再同分按 **六题总 CPU 耗时 `total_cpu_sec`** 升序（奖励缓存亲和的高吞吐架构）。

标准成绩单摘要行示例：
`LeetArch Score: 81.35 / 100.00 | Params: 286,720 / 1,000,000 (28.7%) | CPU Time: 364.5s | Status: AC`

## 7. 面向刷榜 AI Agent 的交互闭环与三大中立基线

### 7.1 `leetarch.py` 标准命令行工作流

1. **`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 leetarch.py dev --problem P04 --fast`**
   - 明文快速诊断模式（单题约 `15–30s`），输出 `logs/dev_P04_report.json`，内含参数清点、吞吐速率（`KB/s`）、各子切片得分与 **5 条明文典型错题对照**，供刷榜 Agent 定向诊断架构缺陷与 CPU 缓存瓶颈。
2. **`python3 leetarch.py audit submissions/solution.py`**
   - 10 秒合规预检：极小样本跑通隔离进程重载、1M 参数核验、多行字节流带外定界往返、权重微扰与全 256 字节 $\pi$-置换同构一致性测试。
3. **`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 leetarch.py submit submissions/solution.py`**
   - 正式全量盲测模式：启用保密 $S_{256}$ 全字节置换与隐藏种子，匿名化题号，不泄露任何隐藏测试样本，输出带 SHA-256 指纹的 `scorecard.json`。

### 7.2 随库交付的三大中立教科书基线（全部遵循 `V_ALIGN = 264` 与长度分桶规范）

仓库须内置三个完全中立、各约 `250K` 参数的标准基线作为排行榜初始参照系（不内置任何特定私有架构）：
- **`baseline_rope_tf.py`**：Pre-LN `RoPE` Transformer（稠密注意力标杆：同分布查账强，4x 长度与长前缀外推弱）。
- **`baseline_mingru.py`**：并行前缀扫描门控循环模型 `MinGRU`（线性状态空间标杆：长度外推稳，多键多次覆写与跨轮抗冲刷存在容量瓶颈）。
- **`baseline_dilated_conv.py`**：多尺度因果膨胀门控卷积（局部高吞吐标杆：CPU 缓存命中率与训练速度极高，长距动态规则绑定弱）。

## 8. 给实现 Agent 的落地自检与验收清单（Acceptance Criteria）

实现本白皮书的工程 Agent 在交付代码仓库前，必须编写并跑通 `pytest tests/test_leetarch_oj.py` 全部 7 项自动化验收测试：

1. **带外定界与多行/全字节无损往返测试**：构造包含多行换行符 `\n`、缩进、中文 UTF-8 以及极端字节 `\x00`、`\xff` 的 `PackedByteBatch`，断言起始内存地址满足 64 字节对齐（`batch.data.ctypes.data % 64 == 0`），且经随机全字节双射 $\pi \in S_{256}$ 加密与 $\pi^{-1}$ 解密后逐字节 100% 恒等还原。
2. **CPU 缓存吞吐与长度分桶校验**：验证 `sample_train_packed(..., bucket_by_length=True)` 生成批次的平均 Padding 浪费率 `< 10%`，且 `ByteCipher` 在单核 CPU 上加密 `10 MB` 连续 `uint8` 缓冲区的耗时 `< 20 ms`，`shared_memory` 传输 `4 MB` 权重字典的往返延迟 `< 10 ms`。
3. **P01–P06 Verifier 黄金真值与反事实负例校验**：验证每道题真值生成器在各自 Verifier 下得精确 `100.00` 分（含 P03 多行账本与 P04 多行缩进 JSON），而只答对单侧的括号翻转/反事实观测/规则翻转负例在 `DualExact` 切片上严格得 `0.00` 分。
4. **红队反作弊拦截必测**：
   - `1,000,001` 参数模型提交必须被精准拦截并返回 `PLE`；
   - 偷调 Python 算术/`eval`/按 `\n` 切分或利用 ASCII `b - 48` 的作弊题解在 `submit` 全 256 字节盲测下必须崩塌并被判为 `CLE`；
   - 将表项偷藏于 Python 实例属性而未写入 `export_weights()` 的题解在隔离推理子进程中必须失效。
5. **SIMD 对齐中立基线全通关**：三个内置基线（均采用 `V_ALIGN = 264` 与紧凑窄整型索引）完整跑通 `leetarch.py audit` 与 `submit` 快速档，无任何越界或内存泄漏。
6. **100 分制加权计分器校验**：断言默认配置下总分严格等于 $\frac{1}{6}\sum_{k=1}^6 S_k \in [0.00, 100.00]$，且修改 `problem_weights` 为任意非均匀正数后总分精确等于归一化加权均值。
7. **GitHub Actions CI 流水线校验**：`.github/workflows/leetarch_pr_judge.yml` 配置合法，自动校验判题核心目录未被 PR 修改并在双核 CPU Runner 上产出签名 `scorecard.json`。
