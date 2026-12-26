# RTH-GAN 区域双曲层次重构

## 源码审计与设计动机

论文训练入口是 `train_rthgan.py`，模型标识为 `rthgan_manuscript`，由
`models/manuscript_ablation.py` 按配置构建。工作区内的 `train.py` 及
Pix2Pix/Pix2Pix-PINN 运行历史属于另一条路线。论文的既有 JPEG
损失与骨干对照由 `scripts/run_manuscript_ablation.py` 启动。
层次结构对照接受相同的定量 Landsat 或 JPEG 数据配置，通过论文训练入口切换。

`models/rghsg.py` 中，RGB、照明和反射率各经过四级 ConvNeXtV2 金字塔，
尺度依次为输入的 1/4、1/8、1/16 和 1/32。IG-SAGN 融合各尺度后，
在前景响应通道上做 softmax。三个 RPA 与 Mask Decoder 模块逐级恢复
分辨率，单个转置卷积 Mask Head 输出 N 个前景响应和一个背景响应，
再用 Tanh 限制响应为 [-1,1]。首层 RGB 特征经 1×1 投影和双线性插值
得到 `F_vis`。前景和背景保留原始定义：

```text
F_fg(p) = F_vis(p) · sum_n A_n(p) M_fg,n(p)
F_bg(p) = F_vis(p) · M_bg(p)
```

这两个向量在同一个像素处均是 `F_vis(p)` 的标量倍数。旧 TAFF 对两向量
限幅后作原点指数映射，以点间距离和两条原点距离预测 α，在两点之间
作测地插值并映回切空间。在理想算术下，共线时该支路沿同一径向轴退化
为有界切空间插值。新模型借助独立投影、跨位置区域池化与节点身份，
使树上的多个节点能表达不同方向和不同区域内容。

| 模式 | 数据流 |
|---|---|
| Legacy | RGB → Retinex、IG-SAGN、RPA、Mask Decoder → F_fg/F_bg → TAFF 局部及径向插值 → Decoder |
| HHRM | 相同前端 → RG-SMGN 的 F_fg/F_bg 与区域池化 → HHRM 树 → 空间恢复 F_hyp → TAFF → 同一 Decoder |

## 输入与输出

记 C 为融合通道数，D 为区域嵌入维度，N 为前景响应数，K_bg 为背景
节点数，K=N+K_bg。下表的形状中 H_s=H/2、W_s=W/2。

| 张量 | 形状 | 含义 |
|---|---|---|
| RGB | [B,3,H,W] | [0,1]，H/W 为至少 32 的 32 的倍数 |
| 照明、反射率 prior | [B,1,H,W]、[B,3,H,W] | 生成器内部计算的冻结 PINN-Retinex priors |
| Attention、前景 Mask | 各 [B,N,H_s,W_s] | 前景通道 softmax 与独立 Tanh 响应 |
| 背景 Mask | [B,1,H_s,W_s] | Tanh 响应 |
| F_vis、F_fg、F_bg | 各 [B,C,H_s,W_s] | RGB 投影和两种原始空间调制 |
| 池化权重、空间分配 β | 各 [B,K,H_s,W_s] | 前者按区域池化，后者沿 K 归一 |
| 池化质量、输入和更新节点 | [B,K,1]、各 [B,K,D] | 学习节点身份和树消息 |
| 分组节点与根 | 各 [B,1,D] | 前景组、背景组以及由两组聚合得出的 Scene Root |
| F_hyp、F_loc、Γ、F_fuse | 各 [B,C,H_s,W_s] | 层次空间图、局部图、门控与融合图 |
| IR | [B,1,H,W] | PixelShuffle 解码及 Tanh 输出，范围 [-1,1] |

`G(visible)` 返回单个 IR 张量。`return_details=True` 返回 `(IR, details)`，
还可查看 `F_fg`、`F_bg`、`F_hyp`、`F_loc`、`F_fuse`、`fusion_gate`、
`node_embeddings`、`updated_node_embeddings`、`spatial_weights`、各树节点
和 Fréchet 残差。诊断随所选模式返回。节点与 TAFF 子模块支持奇数
特征图尺寸，整网沿用既有 RGB 尺寸约束。

## Mask-Guided Region Embeddings

每个前景响应通道对应一个潜在节点。背景按 K_bg 个连续空间格分区。
默认 2×2。任意 K_bg 使用 floor(sqrt(K_bg)) 个等高行，然后在各行
均分剩余格数。连续格与像素的面积交叠定义各像素的 Q_k。所有 Q_k
之和为 1，且即便在 1×1 图上每个格仍具有正面积。

```text
w_fg,n(p) = A_n(p) · sigmoid(τ M_fg,n(p))
w_bg,k(p) = Q_k(p) · sigmoid(τ M_bg(p))
z_i = P_type(i)(sum_p w_i(p) F_vis(p) / (sum_p w_i(p) + 1e-6)) + e_i
```

`P_fg` 和 `P_bg` 是独立的无偏置线性投影，`e_i` 是可学习节点身份。
池化与线性投影可交换，代码先池化以降低计算量。零质量节点保留
其身份向量，低质量的图像贡献由分母平滑。Tanh 响应用于潜在区域发现，
无需任何像素级语义标注。

## Poincaré 层次关系与空间恢复

在曲率 -c 的球内，记 ρ=√c，⊕ 为 Möbius 加法。代码的原点映射与
距离在同一度量下：

```text
Exp0(v) = v · tanh(ρ||v||)/(ρ||v||)
Log0(x) = x · atanh(ρ||x||)/(ρ||x||)
d_c(x,y) = 2||Log0((-x) ⊕ y)||
s_b(v) = v · tanh(ρ||v||/b)/(ρ||v||/b)
h_i = Exp0(s_b(z_i)) ⊕ Exp0(s_(b/4)(δ))
```

δ 是小幅初始化的共享可学习位移。各组及根的权重 π 由切空间
节点上的线性打分经 sibling softmax 得到。三个父节点分别用带阻尼
的 Karcher 迭代近似最小化 Σπⱼ d_c(x,hⱼ)²：

```text
x_0 = Exp0(sum_j π_j Log0(h_j))
r_j = Log0((-x) ⊕ h_j)
m   = sum_j π_j r_j
t_j = 2ρ (||r_j|| + ||m||)
η   = 1 / sum_j π_j (t_j coth(t_j))
x_next = x ⊕ Exp0(η m)
```

步长的分母使用平方测地距离 Hessian 的路径上界。固定迭代次数
可微分展开。输出可选残差为 2||m||，按前景组、背景组和根排列，
用于检查迭代前后的驻点误差。根由当前样本的两个分组节点聚合。
自顶向下先更新组，再用更新后的组更新叶。每条边的更新为：

```text
γ = sigmoid(Linear([Log0(x), Log0(parent)]))
Update(x,parent,γ) = x ⊕ Exp0(γ · Log0((-x) ⊕ parent))
z′_i = Log0(updated_h_i)
```

组更新与叶更新各有一套可学习门控。空间恢复独立地使用节点维度
softmax 和 1×1 输出投影：

```text
ℓ_fg,n(p) = log A_n(p) + log sigmoid(τ M_fg,n(p))
ℓ_bg,k(p) = log Q_k(p) + log sigmoid(τ M_bg(p))
β_i(p) = softmax_i(ℓ_i(p))
F_hyp(p) = P_out(sum_i β_i(p) z′_i)
```

零支持分区在 logits 中保留为负无穷。log-sigmoid 使极端负响应下的
分配仍可计算。各像素使用自己的 β，梯度可经池化和空间分配传至
Mask Head、IG-SAGN 和区域投影。

范数比在零点附近用泰勒展开。球内投影保留开球裕量，atanh 的
自变量上界与同一裕量一致。初始平滑限幅使节点远离球边界。双曲
几何采用 FP64，计算只涉及 [B,K,D] 级别节点。特征图池化和空间恢复
的矩阵乘法采用 FP32，显式 double 输入则使用 FP64。打分与门控的仿射
层使用权重的 dtype，输出转回几何 dtype 后再做 softmax 或 sigmoid。
更新后的切空间节点转回输入 dtype。训练器发现非有限损失或参数梯度会报错。

## TAFF 与解码器

```text
F_loc = GELU(Conv3×3([F_fg,F_bg]))
Γ = sigmoid(Conv1×1([F_loc,F_hyp]))
F_fuse = Γ · F_loc + (1−Γ) · F_hyp
```

TAFF 使用欧氏特征图。现有解码器为 ConvNeXtV2、1×1 投影、
PixelShuffle(2)、GELU、3×3 卷积和 Tanh。无融合门控对照取两分支的
等权平均。Table 7 的 `w/o TAFF` 对照省去整个 TAFF，直接以 `F_hyp`
为解码器输入。其检查点与评估来源记录 `decoder_feature_source: F_hyp`。

## 配置与消融

模型字段位于 `model.generator`。论文原模型和 512 profiling 配置
显式选用 `legacy_radial`。加载省略架构字段的旧检查点时，按其保存的
架构元数据恢复，早期无元数据的版本使用 `legacy_radial`。
`configs/model/rthgan_hyperbolic_hierarchy.yaml` 显式选择完整模型。

| 字段 | 默认或约束 |
|---|---|
| architecture_mode | hyperbolic_hierarchy |
| feature_channels / hyperbolic_embedding_dim | C=64，D 未指定时等于 C |
| masks / num_fg_nodes | N=4，两个名字同时指定时数值应相等 |
| num_bg_nodes | 4 |
| hyperbolic_curvature | 未配置时沿用 curvature，默认 1.0 |
| tangent_bound | 0.5，切空间平滑限幅 b/√c |
| hierarchy_depth | 3，固定为场景、组、区域 |
| frechet_iterations | 4，每个父节点的迭代次数 |
| node_pool_temperature | 4.0 |
| hierarchical_gate_enabled | 由模式决定，默认启用新 TAFF 自适应门控，等权融合和直接解码模式关闭 |

| 模式 | 区域输入 | 树与融合 |
|---|---|---|
| legacy_radial | 原始 F_fg / F_bg | 像素级两点径向插值与旧 TAFF，支持现有 `fusion_variant` |
| euclidean_hierarchy | F_vis | 同树、打分、门控和限幅，聚合为加权欧氏 Fréchet 均值，消息为线性插值 |
| hyperbolic_no_hierarchy | F_vis | 每个叶单独执行 Poincaré 映射与 Möbius 位移，跳过父节点及树消息 |
| hyperbolic_hierarchy_no_gate | F_vis | 完整双曲树，TAFF 等权融合 |
| hyperbolic_hierarchy | F_vis | 完整双曲树与自适应 TAFF |
| hyperbolic_hierarchy_late | F_loc | TAFF 先构造局部图，再由同一关系模块池化并融合，因而同时改变池化来源与位置 |
| hyperbolic_hierarchy_only | F_vis | 完整双曲树，解码器直接接收 F_hyp，省去局部卷积与融合门控 |
| flat_region_readout | F_vis | 每个叶使用投影后的原始 z_i 直接恢复空间场，随后做自适应融合 |
| local_branch_only | 原始 F_fg / F_bg | 以新 TAFF 的局部卷积及 GELU 生成 F_loc，直接送入解码器 |

欧氏树、完整双曲树和晚置树的模块参数量一致。关闭 TAFF 门控或
跳过树消息时省去对应参数。对比时使用同一 manifest、归一化、种子、
训练预算、辅助损失与评估配置。优先用 `--architecture-mode` 切换同一
份模型和训练配置，并为每个试验指定独立输出目录。新模式从头训练。
训练保存解析后的
架构、参数量、Adam 超参数、种子、数据配置、归一化和源码指纹。

## 实际运行方式

以下定量示例使用已填入真实波段、响应和上下文的热配置，以及指向
既有 manifest 和训练集归一化统计的 dataset 配置。JPEG 实验对应使用
`configs/dataset/landsat_jpeg.yaml` 与
`configs/rtd/intensity_control_hcw.yaml`。

```bash
python train_rthgan.py --dataset-config configs/dataset/landsat8_template.yaml --model-config configs/model/rthgan_hyperbolic_hierarchy.yaml --train-config configs/train/rthgan_manuscript_formal_seed42.yaml --thermal-config configs/rtd/thermal_template.yaml --architecture-mode hyperbolic_hierarchy --output-dir runs/hhrm_seed42
python infer_rthgan.py --checkpoint runs/hhrm_seed42/checkpoints/best.pth --manifest datasets/manifests/landsat8.csv --evaluation-config configs/evaluation/default.yaml --output-dir results/hhrm_seed42 --device cuda:0
python -m pytest -q
python scripts/smoke_rthgan_manuscript.py --architecture-mode hyperbolic_hierarchy --device cpu --output-dir results/synthetic_hhrm_cpu
python scripts/smoke_rthgan_manuscript.py --architecture-mode hyperbolic_hierarchy_only --device cpu --output-dir results/synthetic_hhrm_only_cpu
python scripts/compute_model_complexity.py --model-config configs/model/rthgan_hyperbolic_hierarchy.yaml --input-size 256 --device cuda:0 --output-root results/hhrm_profiles
python scripts/benchmark_inference.py --untrained --model-config configs/model/rthgan_hyperbolic_hierarchy.yaml --input-size 256 --device cuda:0 --warmup 5 --iterations 20 --output-root results/hhrm_profiles
```

如果本地工作区混有依赖旧源码的历史测试，可在 PowerShell 运行
版本控制中的完整测试套件：

```powershell
$trackedTests = git ls-files 'tests/test_*.py'
python -m pytest -o addopts='' -q @trackedTests
```

配置模板中的路径、传感器和谱响应需要先填写。定量训练的 RTD 将生成
和参考图映射到辐射表示，HCW 由参考温度构造，HAC 为加权辐射差异。
JPEG 走独立强度代理。PINN 先预训练并在两个 GAN 阶段冻结。
Stage I 优化 λ₁L1+λ₂HAC。Stage II 先按配置更新视觉 PatchGAN，再优化
L_adv+λ₁L1+λ₂HAC。最佳检查点仍按验证集 L1 选择。推理按检查点保存的
模型配置构建生成器，评估使用既有范围与指标协议。

旧径向模型的权重键保持原样。新架构权重携带模式及门控标记，
加载不兼容权重时会报错。训练续跑还验证配置、数据统计和源码
指纹，历史运行的续跑应使用生成原检查点的源码版本。

## 论文同步位置

论文启动器默认使用 `configs/experiment/manuscript_hhrm.yaml`。正式运行
要求原生 256×256 图像，使用论文对应的固定清单与种子 42、123、2026。
给定已有 JPEG 清单后，Table 7 和 Table 8 共用以下训练入口。

```bash
python scripts/run_manuscript_ablation.py --dataset-config configs/dataset/landsat_jpeg.yaml --variant without_hhrm --seed 42 --output-dir runs/landsat7_without_hhrm_seed42 --dry-run
```

| 论文行 | `--variant` | 特征路径 |
|---|---|---|
| Full RTH-GAN | `full` | 完整 HHRM 与自适应 TAFF |
| Table 7 w/o IG-SAGN | `without_ig_sagn` | 前景注意力固定为 1/N |
| Table 7 w/o RPA | `without_rpa` | 以普通跳接融合替代 RPA |
| Table 7 plain mask head | `plain_mask_head` | RPA 后用 1×1 卷积、双线性上采样和 Tanh 预测掩码 |
| Table 7 w/o HHRM | `without_hhrm` | 将 z_i 直接用于空间读出并保留 TAFF |
| Table 7 w/o TAFF | `without_taff` | F_hyp 直接进入解码器 |
| Table 8 Local branch only | `local_only` | F_loc 直接进入解码器 |
| Table 8 Euclidean hierarchy | `euclidean_hierarchy` | 欧氏层次与自适应 TAFF |
| Table 8 w/o adaptive fusion | `without_adaptive_fusion` | (F_loc + F_hyp)/2 进入解码器 |

把示例中的数据配置指向论文的 Landsat-7 清单，逐行检查 dry-run，
再去掉该标志开始正式训练。JPEG 评估统一使用已保存 PNG 解码为灰度
后除以 255 的输入口径。已有 PNG 可以通过 `scripts/evaluate_manuscript_png.py`
直接重算，结果记录 `evaluation_input: decoded_8bit_grayscale_png`。

- 第 17 页 Section 4.5 (2) 与 Table 7 说明 `w/o TAFF` 的解码器输入
  为 `F_hyp`，模式为 `hyperbolic_hierarchy_only`。按论文宽度实例化后，
  生成器有 15,698,935 个参数，比完整模型少 82,048 个 TAFF 参数。
  表中质量指标须与该模式的正式运行和检查点对应。
- 第 17 页 Section 4.5 (3) 与 Table 8 补充欧氏对照的 softmax 加权
  算术均值和自顶向下门控线性插值。欧氏版与完整双曲版各有
  15,780,983 个生成器参数。该表的无自适应融合对照仍采用
  `hyperbolic_hierarchy_no_gate` 的等权平均。
- 第 8 页 Section 3.3.2 将 TAFF 局部分支的拼接顺序写成
  `[F_fg, F_bg]`。公式（14）–（19）对应现有 HHRM 实现。
  第 13 页 Section 4.2 的精度说明可明确仿射层输出在 softmax 或 sigmoid
  前转回几何 dtype。

## 图示与验证范围

Fig.3 可画出输入、Retinex 前端、IG-SAGN 与 RG-SMGN、TAFF 及解码器的
整体路径，明确 `F_hyp` 从 RG-SMGN 进入 TAFF。Fig.6 可展开 `F_vis` 与
有符号 Mask/Attention 产生区域节点的过程，标出上行的三次父节点聚合、
下行的两级测地门控以及节点到空间的 β 加权投影。

固定迭代对 Fréchet 均值提供近似。在一组含全零与 \(10^6\) 幅值输入
的合成测试中，c=9 时四步迭代将三个父节点的最大驻点残差从 0.352119
降至 0.000068739，梯度均有限。CPU 与 CUDA 的合成数据验证覆盖
PINN 预训练、两个 GAN 阶段、同配置续跑、严格加载及评估。改造前
源码生成的径向模型可以用当前推理入口读取。在相同 CPU 线程数下，
合成预测逐字节一致。本地历史测试中有 12 项在收集阶段依赖工作区
缺失的 `stage2_training` 或 `stage4b3_protocol`，验证使用全部
Git 跟踪测试和可独立运行的 Pix2Pix 回归测试。

### 推理开销

以下为 Windows、PyTorch 2.4.0、GTX 1660 Ti、随机权重种子 42、
相同 [1,3,256,256] 输入、5 次预热和 20 次计时的诊断。两组使用同一
不分块 RPA。时延为同步后的全生成器前向均值。

| 指标 | Legacy radial | Hyperbolic hierarchy |
|---|---:|---:|
| 生成器参数 | 15,767,750 | 15,780,983 |
| 已统计 FLOPs | 18,604,130,304 | 18,769,874,688 |
| GPU 延迟（ms，均值 ± 标准差） | 93.996 ± 7.044 | 114.378 ± 8.388 |
| FPS | 10.639 | 8.743 |
| 峰值已分配 GPU 显存（MiB） | 594.737 | 594.788 |
| 区域叶、双曲父节点 | 0、0 | 8、3 |
| 每个父节点的 Karcher 迭代次数 | 0 | 4 |

区域池化、关系与空间投影新增 13,314 个参数，TAFF 减少 81 个，
净增 13,233 个。复杂度脚本统计主要张量收缩，几何映射、
Karcher 更新、逐元素操作与数据搬运的成本体现在端到端推理时间中。
比较真实测试集质量时，复杂度与时间应使用相同的训练检查点和输入
尺寸。两套性能脚本已用评估环节的同一 CUDA 合成检查点验证。
这次改造提供拟议架构及消融接口，真实数据上的质量、训练
稳定性与跨种子效果需要独立实验。

## 文件改动索引

| 文件 | 改动 |
|---|---|
| `models/modules/manuscript_hierarchy.py` | 区域池化、Poincaré 算子、分组和根聚合、层次回传、空间恢复 |
| `models/rghsg.py` | 架构切换、RG-SMGN 和 TAFF 接线、节点诊断及权重模式校验 |
| `models/modules/manuscript_fusion.py` | 新 TAFF 局部分支、门控与等权对照，保留旧径向类 |
| `models/manuscript_ablation.py` | 拒绝把 RGG 层次模式用于 U-Net 对照 |
| `configs/model/rthgan_manuscript.yaml` | 显式启用旧径向模式 |
| `configs/model/rthgan_manuscript_profile_512.yaml` | 显式启用旧径向模式及既有 RPA 分块设置 |
| `configs/model/rthgan_hyperbolic_hierarchy.yaml` | 完整新架构的可训练配置 |
| `train_rthgan.py` | 架构选择和训练来源、参数与优化器记录 |
| `manuscript_protocol.py` | 为架构消融分配独立实验标识 |
| `infer_rthgan.py` | 依检查点解析并校验架构，写入评估来源 |
| `scripts/smoke_rthgan_manuscript.py` | CPU / CUDA 与架构可选的合成训练、续跑和评估 |
| `scripts/model_profiling.py` | 共用生成器工厂、节点参数和两项空间收缩计数 |
| `scripts/compute_model_complexity.py` | 输出架构、节点和有覆盖范围的 FLOPs 报告 |
| `scripts/benchmark_inference.py` | 同输入计时、架构标识、FPS 与设备峰值显存 |
| `tests/test_manuscript_hierarchy.py` | 区域、几何、空间投影、低精度与边界数值测试 |
| `tests/test_manuscript_hierarchy_generator.py` | TAFF、六模式、端到端梯度和权重兼容 |
| `tests/test_manuscript_training.py` | 两模式训练、冻结先验、续跑、评估和新模块梯度 |
| `tests/test_model_profiling.py` | 架构恢复、统计项和参数量对照 |
| `README.md` | 新模型、运行方式与文档入口 |
| `.gitignore` | 仅开放本次新增的源码、配置、测试及技术文档 |
