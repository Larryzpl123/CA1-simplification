# CA1 follow-up runs：pre-registration（2026-12-11 冻结）

状态：**已冻结，2026-12-11（Pittsburgh 时间晚上）**，Larry 在 chat 里回复"1 - ok"，没有改动任何 [Claude 选]。冻结时任何 pre-registered job 都还没跑过（当晚计划只跑不需要 pre-reg 的 C2 描述性检查）。冻结后任何改动都要写进文末的 change log，并说明是在看到哪些结果之前还是之后改的。

来源：Larry 12-11 在 chat 里定的规则，Claude 按 review 意见补全。凡是 Claude 替 Larry 做的选择，都标了 **[Claude 选]**，可以推翻。

代码：`followup/followup_runs.py`。它 import 存档 v4.0 的 `ca1_v2.py` 和 `spectral_null.py`，不做任何改动，hash 对不上就不跑。本文件里的统计规则还要另外实现进去，代码改完要对照本文件逐条核一遍。

---

## A. 固定的设置

| 项目 | 值 | 理由 |
|---|---|---|
| 网络 | 320+80，`normalize=True`，LIF interneurons | 和存档的 Scaled 4x 一致 |
| τ_GABA | 2, 3, 4, 6, 8, 12, 16, 24 ms | 和存档一致 |
| seeds | 200–204 | 和存档 PING test 一致；knockout 和 intact 在同一批网络上做 paired 比较 |
| N_surr | 1000，jitter surrogate | 和存档一致 |
| 统计量 | comb-notched prominence（4 bins）+ surrogate p | 不用 mean band power：它会被 firing rate 的变化混淆 |
| aperiodic fit | 1–100 Hz（`FIT_HI = 100` 不动） | 改了就改了存档的统计量，hash gate 过不了，30–80 也复现不了存档 |
| 分析 band | 20–90 Hz | 下沿给 τ = 24 留余量（存档拟合预测 28.5 Hz）；上沿离 fit 边界 10 Hz，存档每个 seed 的最高 peak 是 78.5 Hz |
| jitter 宽度 | 25 ms（代码规则 w = 1/(2 × band 下沿)，自动算出） | 20–90 的 null 和存档 30–80 的 null 不同，所以 20–90 的 p 只和 20–90 的 p 比 |
| edge | 不手动切；用现有的 band_edge 检查（离边界 1.5 × df ≈ 0.18 Hz 以内） | 截断靠 band 够宽来解决，不靠切掉边缘 |
| knockout 做法 | 把那条通路的 weight 设成 0，synapse 保留 | `p_ii = 0` 会触发 zero-synapse assertion；weight 设 0 能保证 connectivity 和 intact 完全一样 |

## B. 跑的顺序（全部都跑，不看结果决定跑不跑） **[Claude 选]**

0. 环境检查：原样运行存档的 `github_upload/v2/ping_scaling_test.py`（不经过 `followup_runs.py`）。Scaled 4x 必须和存档逐行一致（slope +0.760 ± 0.113，R² 0.884，p 0.0005）。**不一致就停。**（12-11 修订，见 change log）
1. `ping --knockout none --band 20 90`：paired intact reference。每个 seed 的数值**不会**和存档相同（见 change log），只作为 knockout 的配对对照。
2. `ping --knockout ii --band 20 90`
3. `ping --knockout ei --band 20 90`
4. `table2`（见 F 节）

为什么 `ei` 不再是"看结果再决定"：机制归因需要两个 knockout 的 2×2 组合（E 节）。看 `ii` 的结果再决定跑不跑 `ei`，本身就是一个 forking path。多跑一次最多 28 分钟（按存档 log 估）。

## C. 每个 τ 的统计

对每个条件（intact / ii / ei）、每个 τ：

1. 每个 seed 的 permutation p 先 clip：p → min(p, N_surr/(N_surr + 1)) = min(p, 1000/1001)。原因：p = 1 时 Stouffer 的 z = −∞，一个 seed 就能把合并后的 p 拉到 1。
2. 用 **Stouffer** 合并 5 个 seed：p_τ。用 Stouffer 是因为要证明效应在不同 seed 之间一致。
3. 对 8 个 τ 做 **Holm** 校正（family = 8 个 τ，每个条件单独一个 family）：p_τ^Holm。
4. **present(τ)** ⇔ p_τ^Holm < 0.05。

alpha = 0.05，和存档 pre-registration 一致。不用 0.001：这里"rhythm 消失"的证据是拒绝不了 H0，alpha 越严越容易判"消失"，会偏向"这条通路是必需的"。

## D. "Rhythm 消失"的正面判定

每个 seed 的 margin = obs_db − null_mean，即高出自己 null 多少 dB。

只在 reference 集合里判定：**R = {τ : intact 的 present(τ) 成立}**（intact 用同样的 20–90 band 和 C 节的规则）。

对 R 里的每个 τ，用同一个 seed 做 paired 比较：
- drop_s = margin_intact,s − margin_knockout,s
- big_drop(τ) ⇔ median_s(drop_s) ≥ 0.5 × median_s(margin_intact,s) **[Claude 选]**

| | present(τ) | 不 present(τ) |
|---|---|---|
| big_drop | **weakened** | **gone** |
| 不是 big_drop | **survives** | **inconclusive** |

为什么改掉原来的"下降超过 3.0 dB"：固定的 dB 阈值在小 τ 根本达不到。存档里 τ = 2 时 prominence 只比 null 高 0.59 dB（7.39 vs 6.80），τ ≥ 6 时高 2.7–4.2 dB（30–80 band，五个 seed 的平均）。按 intact margin 的比例来定，在每个 τ 上都可行。

**整条 sweep 的结论 [Claude 选]：**
- |R| < 3：intact 在 20–90 band 里本身就不够稳定，knockout 没法判，停在这里，如实报告。
- R 里**超过一半**的 τ 是 gone → 这次 knockout 的结论是 **gone**
- R 里**超过一半**的 τ 是 survives → **survives**
- 其他情况（包括 weakened 占多数）→ **inconclusive**

## E. Slope（第二个 H0）和结论表

**Slope 的标准和存档一样：** 回归 period（= 1000 / 每个 τ 的 median peak）对 τ_GABA，接受 ⇔ slope > 0 且 p < 0.05。slope 只有一个检验，不放进 Holm 的 family。"slope 不显著"不等于"slope = 0"。

**回归里放哪些点 [Claude 选，和你的版本不同]：**
- **Primary：所有 seed、所有 τ 都放进去**，和存档的 pre-registration 一致，和存档的 intact 回归可以比。
- **Secondary（sensitivity）：** 只保留 `is_rhythm = True` 的 seed（单个 seed p < 0.05、不在 band 边、不是 harmonic），每个 τ 取剩下 seed 的 median；剩下的 τ 少于 3 个就不回归。**intact 和 knockout 用同一条规则。**
- 为什么 primary 不排除：这条规则是在已经知道存档数据之后定的（C14：去掉边缘的点 slope 从 0.760 涨到 1.056），会把结果推向 PING。两种回归都报告；两者不一致时，以 primary 为准，并且明确写出两者的差别。

**单个 knockout 的解读：**

| knockout | rhythm（D 节） | slope（primary） | 解读 |
|---|---|---|---|
| ii | survives | 显著 > 0 | 没有 I→I，E-I loop 也足以产生 rhythm，period 随 τ_GABA 变（C13 的 operating-point 解释仍然存在） |
| ii | survives | 不显著 | E-I loop 足以产生 rhythm，但没显示 period 跟着 τ_GABA 走；指向 C13 或截断，不是 ING（I→I 已经去掉了） |
| ii | gone | 不解释 | I→I 是必需的 |
| ei | survives | 不论 | 只靠 I-I 就能产生 rhythm（ING 足够） |
| ei | gone | 不解释 | E→I 是必需的 |
| 任一 | weakened / inconclusive | 不论 | 照实报告，不归因 |

rhythm 判为 gone 的时候 slope 照样算出来、照样报告，但不解释：rate 本身随 τ 变（C13），没有 rhythm 的频谱，最大的 bin 也可能跟着 rate 走，所以 gone 加上 slope > 0 不一定是代码 bug。

**机制归因（两个 knockout 的 2×2）：**

| | ei survives | ei gone |
|---|---|---|
| **ii survives** | 两条路各自都够（冗余），摘要不能写"generator is the E-I-E loop" | **PING** |
| **ii gone** | **ING** | 两条都必需（混合 / 相互作用） |

任一格出现 inconclusive 或 weakened → 不归因，摘要按最弱的说法写。

## F. Table 2（C9/C12）

- seeds 100–104，和存档 Table 2 一样（C9 是统计量的问题，不是 seed 的问题；seed 100–102 在 §2.6 声明 burned 这件事在文中另外说明）。
- 每个 seed 的 p 先 clip（同 C.1），再用 Stouffer 合并成每个条件一个 p，然后对 5 个条件做 Holm 校正（family = 5，和 knockout 的 family 无关）。
- 显著 ⇔ Holm 校正后 < 0.05。摘要的 "N of five" 用这个数。
- 这是 Table 2 的一个新的 noise realization（见 change log），median 不会和存档 log 第 454–458 行相同。环境是否一致另外用原样运行存档的 `ca1_v2.py` 来检查：Table 2 必须和存档逐行一致，不一致就停。

## G. Peak 被压在 band 边

- 每个条件、每个 τ 都报告 band_edge 被标记的 seed 数。
- 某个 τ 超过一半的 seed 被标在边上：在结果里写明"这个 τ 在 20–90 band 被截断"。**不拿更宽的 band 重跑**（重跑就是一个 forking path）；这个 τ 照样留在 primary 回归里，并写进 limitation。 **[Claude 选]**

---

## 和 Larry 12-11 版本的差别（一览）

| 项目 | Larry 版 | 本版 | 原因 |
|---|---|---|---|
| 消失的阈值 | 下降 > 3.0 dB | 下降 ≥ intact margin 的 50% | 3.0 dB 在小 τ 达不到 |
| 状态数 | present / gone | survives / weakened / gone / inconclusive | 原来的规则有两种组合哪一类都进不去 |
| "rhythm 成立"的整体规则 | 没定义 | 在 R 里过半 | Holm 是按 τ 做的，需要一条整体规则 |
| 回归排除 | 排除不显著 seed | primary 全保留，排除版作为 sensitivity | 防止在知道结果之后定规则；和存档可比 |
| 结论表 | 一张表 | 按 knockout 分开，再加 2×2 | `ii` 下不可能是 ING；归因需要两个 knockout |
| `ei` | 看情况跑 | 一定跑 | 去掉 forking path |
| clip | `1 - 1//(N+1)`（typo，等于没 clip） | N/(N+1) | |
| "slope 为零" | | "slope 不显著" | 拒绝不了 H0 ≠ 等于零 |
| gone + slope > 0 | 检查代码 | 不解释，照实报告 | rate 跟着 τ 变也能产生 slope（C13） |

---

冻结：Larry，2026-12-11（chat 里回复 "1 - ok"）

## Change log（冻结后）

- **2026-12-11，冻结后、任何 pre-registered job 运行之前。** 看过的结果只有：C2 描述性检查里 intact、τ = 24、5 个 seed 的 notched peak。
  - 发现：同一个 seed 在同一个进程里，跑出来的结果取决于它之前跑过什么。Brian2 按名字排序同一时间步里的对象；名字（neurongroup、neurongroup_1……）要等旧对象被 garbage collector 回收后才能重用，所以 E 和 I 两组 state updater 抽 membrane noise 的顺序会随运行历史变化。已验证：τ = 24 时 seed 202 跟在 [200] 后面是 31.0 Hz，跟在 [200, 201] 后面是 34.9 Hz；Linux 容器按 Mac 的顺序跑能逐位复现 Mac 的结果。connectivity 不受影响（在 connect 时按创建顺序抽）。
  - 后果：存档的每个 seed 数值只能靠原样重跑存档脚本（同样的运行顺序）来复现；换一种调用顺序，同一个 seed 就是另一个 noise realization。
  - 修订：`followup_runs.py` 在每次建网络前执行 `gc.collect()`，让名字、从而让结果只取决于 seed；intact 和 knockout 因此能真正配对。B 节第 1 步不再要求和存档逐位一致，改为新增第 0 步，用原样重跑存档脚本检查环境；F 节同样处理。判定规则（C–E、G 节）不变。

- **2026-12-12，任何 pre-registered job 运行之前。** 写代码时补上的实现细节，原文没覆盖：
  - knockout 后网络安静（`build_and_run` 报 "never fired"）的 seed：在 C 节当作 p = 1（clip 后 1000/1001）参与 Stouffer；在 D 节不进 paired margin；在 E 节不进回归。某个 τ 的 knockout seed 全部安静 → 该 τ 判 gone。
  - `ping` 只保存每个 seed 的数据（`ping_<knockout>.json`），所有判定规则只在 `analyze` 里执行。
  - Table 2（F 节）的 Stouffer + Holm 写死在代码里，不再有 `--combine` / `--correct` 参数。
