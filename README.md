# RL 游戏实验室 · RL Game Lab

一个**完全本地运行、零外部依赖**的强化学习可视化练习平台：把强化学习的核心算法拆成 9 个由浅入深的章节，左侧看题、右侧写 **Python** 代码、中间用动画把智能体在游戏里的决策与更新过程“跑给你看”。

- **9 个章节**：多臂老虎机 → 价值迭代寻宝 → Q-learning → SARSA → MC/TD 预测 → REINFORCE → GAE → PPO → **贪吃蛇完整项目**
- **既有示例，也可自己写**：每关提供带 TODO 的起步模板，点「载入示例」可载入可拿满分 3★ 的参考实现，编辑器随时可以改写、运行、提交
- **LeetCode 式反馈**：运行 / 提交 / 隐藏测试 / 星数评分 / 最佳成绩
- **只保留 Python**：模板、示例与判题统一为 Python，由本地 Node 服务执行并带超时保护；老虎机、贪吃蛇支持逐 tick 交互
- **零依赖**：不需要 `npm install`，不需要 GPU

## 截图

| 01 多臂老虎机 | 02 价值迭代寻宝 |
|---|---|
| ![老虎机](docs/screenshots/bandit.png) | ![价值迭代](docs/screenshots/value-iter.png) |

| 03 Q-learning 冰湖 | 04 SARSA 悬崖行走 |
|---|---|
| ![Q-learning](docs/screenshots/q-learning.png) | ![SARSA](docs/screenshots/sarsa.png) |

| 05 MC / TD 预测 | 06 REINFORCE 倒立摆 |
|---|---|
| ![MC/TD](docs/screenshots/mc-td.png) | ![REINFORCE](docs/screenshots/reinforce.png) |

| 07 GAE 优势估计 | 08 PPO 裁剪目标 |
|---|---|
| ![GAE](docs/screenshots/gae.png) | ![PPO](docs/screenshots/ppo.png) |

| 09 贪吃蛇 | 首页 |
|---|---|
| ![贪吃蛇](docs/screenshots/snake.png) | ![首页](docs/screenshots/home.png) |

## 快速开始

### 环境要求

| 用途 | 要求 |
|---|---|
| 运行站点与判题服务 | Node.js 18+（开发 & 测试环境：Node 24.18） |
| 运行 Python 代码 | Python 3.10+（测试环境：Python 3.14） |

### 启动

```bash
cd rl-lab
node server.js
```

打开 **http://127.0.0.1:8767/**。

修改端口：

```powershell
# PowerShell
$env:PORT=9000; node server.js
```

```bash
# bash
PORT=9000 node server.js
```

如果 `python` 不在默认命令名下，可用环境变量指定：

```bash
PYTHON=python3 node server.js
```

服务启动时会打印 `python: ...`，页面会自动检测判题服务是否可用。

## 使用方式

1. 顶部选择章节和关卡；
2. 左侧看题目、Python 接口、规则、评分标准和可折叠的数据说明（还有「学习路径」面板显示各章星数）；
3. 右侧写代码，`Ctrl+Enter` 运行，`Ctrl+Shift+Enter` 提交；
   - 「还原模板」：恢复带 TODO 的起步代码；
   - 「载入示例」：载入本关的完整参考实现（可直接 3★ 通过），你可以在此基础上修改或对照学习；
4. 中间实时动画回放：暂停、单步、重置、调速；
5. 提交会额外运行 2 组隐藏测试（改变数据、顺序、参数、模型/概率分布等），星数和最佳成绩保存在浏览器 `localStorage`。

## 章节、接口与评分

| 章节 | 接口 | 可视化 | 3★ 条件 |
|---|---|---|---|
| 01 多臂老虎机 | `policy(state)` → 臂编号 | 4 台老虎机、估计均值、累计奖励与遗憾曲线 | 总奖励 ≥ 参考策略（ε-greedy / UCB） |
| 02 价值迭代 | `solve(grid, gamma, step_reward, goal_reward, trap_reward)` → `{"values", "policy"}` | 寻宝迷宫价值热力图、策略箭头、智能体路径动画 | 与最优 V 最大误差 ≤ 1e-3 |
| 03 Q-learning | `solve(Q0, transitions, alpha, gamma)` → Q 表 | 冰湖 Q 值热力图、状态转移与 Bellman 更新回放 | 最大误差 ≤ 1e-6 |
| 04 SARSA | `solve(Q0, transitions, alpha, gamma)` → Q 表 | 悬崖行走网格、Q 值热力图与更新回放 | 最大误差 ≤ 1e-6 |
| 05 MC / TD 预测 | `solve(episodes, n_states, gamma, alpha, passes, method)` → V | 冰湖 V 热力图与回合轨迹动画 | 最大误差 ≤ 1e-6 |
| 06 REINFORCE | `solve(episodes, gamma, baseline, n_actions)` → `{"returns", "grad"}` | 倒立摆动画、策略概率条、折扣回报曲线与梯度柱 | 最大误差 ≤ 1e-6 |
| 07 GAE | `solve(episodes, gamma, lam)` → `{"advantages", "returns"}` | 倒立摆动画、优势柱状图、value / return 曲线 | 最大误差 ≤ 1e-6 |
| 08 PPO | `solve(batch, clip_eps, ent_coef)` → `{"ratios", "surrogates", "clipped", "entropies", "loss"}` | 新旧策略概率对比、ratio 裁剪带、surrogate / loss | 数值误差 ≤ 1e-6 且裁剪标记一致 |
| 09 贪吃蛇 | `policy(state)` → 动作 0..3 | 棋盘、蛇身、食物、障碍与逐步动画 | 两局累计食物 ≥ 参考策略（BFS + 空间评估） |

每章页面的「接口」小节会显示准确的 Python 函数签名；返回值使用 `dict` / `list`。

### 交互模式说明

**01 老虎机**：每轮引擎发送 `state = {t, rounds, k, strategy, epsilon, ucb_c, counts, sums, means, u1, u2}`，`policy(state)` 返回要拉的臂编号 `0..k-1`。`u1/u2` 是引擎给的固定随机数，让探索结果可复现；引擎隐藏真实的中奖概率，只通过奖励反馈。

**09 贪吃蛇**：每一步引擎发送 `state = {rows, cols, grid, snake, head, direction, food, obstacles, step, max_steps, foods}`，`policy(state)` 返回动作 `0=上 1=右 2=下 3=左`。不能直接掉头，撞墙 / 撞障碍 / 撞自己本局结束；吃到食物 +1 并变长。评测会连续玩多局并累计食物数。

## 目录结构

```text
rl-lab/
├── index.html          # 页面骨架
├── styles.css          # 霓虹主题与响应式布局
├── app.js              # 编辑器、Python 模板与示例、评测调用、动画与 9 个 Canvas 场景
├── engine.js           # 纯逻辑引擎：参考算法、评测、隐藏测试生成、老虎机 / 贪吃蛇 / 倒立摆仿真
├── levels.js           # 9 个章节的关卡数据（迷宫、经验轨迹、回合、PPO 批次、棋局种子等）
├── server.js           # 零依赖本地判题服务：静态托管 + Python 执行 + 逐 tick 交互
├── judge/
│   ├── harness_once.py     # 一次性函数调用判题入口
│   └── harness_step.py     # 老虎机 / 贪吃蛇逐 tick stdin/stdout 交互
└── docs/screenshots/   # README 截图
```

## 本地判题与安全说明

- `server.js` 只监听 `127.0.0.1`，默认端口 `8767`；
- Python 代码会**在本机以当前用户权限执行，没有沙箱隔离**；
- 单次函数执行约 8 秒超时，交互模式每步约 4–8 秒超时、总运行 30 秒超时，超时会终止子进程；
- 仅适合本地学习使用，**不要直接暴露到公网**；如需公网部署，请加容器/沙箱、资源限制和鉴权。

## 说明

- 各关卡的「最佳成绩」与编辑器草稿保存在浏览器 `localStorage`，换浏览器或清缓存会重置；
- 隐藏测试基于可见关卡变形（镜像/旋转地图、反转经验顺序、缩放奖励、扰动概率、更换随机种子等），所以请写通用实现，别针对可见关卡写死；
- 所有环境都是用于教学的玩具环境，不需要安装 numpy 等第三方库；
- 第 09 章的参考策略与示例都基于 BFS 寻路 + flood fill 空间评估，重点是理解状态表示、动作约束与策略评估方式。
