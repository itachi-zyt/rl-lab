/* RL 游戏实验室 · 界面、编辑器、评测与可视化 */
(function () {
  "use strict";

  const DL = window.DL;
  const LEVELS = window.LEVELS;
  const $ = (sel) => document.querySelector(sel);

  const canvas = $("#mapCanvas");
  const ctx = canvas.getContext("2d");
  const editor = $("#editor");
  const lineNumbers = $("#lineNumbers");
  const problemBody = $("#problemBody");
  const levelPill = $("#levelPill");
  const stageTitle = $("#stageTitle");
  const stageSub = $("#stageSub");
  const legend = $("#legend");
  const metricsEl = $("#metrics");
  const consoleEl = $("#console");
  const resultsEl = $("#results");
  const runState = $("#runState");
  const levelSelect = $("#levelSelect");
  const starTotal = $("#starTotal");
  const playBtn = $("#playBtn");
  const speedInput = $("#speed");
  const toastEl = $("#toast");
  const runBtn = $("#runBtn");
  const submitBtn = $("#submitBtn");

  const MODE_ORDER = ["bandit", "value_iter", "q_update", "sarsa", "mc_td", "reinforce", "gae", "ppo", "snake"];
  const COLORS = ["#45f3ff", "#ffd166", "#5dffb0", "#ff5c8a", "#a78bfa", "#ff4fd8", "#7c5cff", "#4f9dff"];

  const state = {
    mode: "bandit",
    levels: [],
    index: 0,
    best: loadBest(),
    anim: null,
    busy: false,
    lastResult: null,
    remoteAvailable: false,
  };

  function loadBest() {
    try {
      return JSON.parse(localStorage.getItem("rlLab.best") || "{}");
    } catch (e) {
      return {};
    }
  }
  function saveBest(mode, id, stars) {
    const k = mode + ":" + id;
    if ((state.best[k] || 0) >= stars) return;
    state.best[k] = stars;
    try {
      localStorage.setItem("rlLab.best", JSON.stringify(state.best));
    } catch (e) {
      /* ignore */
    }
  }
  function bestFor(mode, id) {
    return state.best[mode + ":" + id] || 0;
  }
  function modeStars(mode) {
    return (LEVELS[mode] || []).reduce((a, l) => a + bestFor(mode, l.id), 0);
  }
  function currentLevel() {
    return state.levels[state.index];
  }
  function esc(v) {
    return String(v).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
  }
  function starsHtml(n) {
    const f = Math.max(0, Math.min(3, n | 0));
    return `<span class="stars">${"★".repeat(f)}<span class="off">${"☆".repeat(3 - f)}</span></span>`;
  }
  function fmtMs(ms) {
    if (ms == null || !isFinite(ms)) return "--";
    return ms < 1 ? "<1ms" : Math.round(ms) + "ms";
  }
  function fmtErr(e) {
    if (e == null || !isFinite(e)) return e === Infinity ? "裁剪不一致" : "--";
    return e < 0.001 ? e.toExponential(1) : e.toFixed(4);
  }
  function fmtNum(v) {
    if (v == null || !isFinite(v)) return "--";
    if (Math.abs(v) >= 1000) return (v / 1000).toFixed(2) + "k";
    return Math.abs(v) < 1 ? v.toFixed(3) : v.toFixed(2);
  }
  function sleep(ms) {
    return new Promise((r) => setTimeout(r, ms));
  }
  let toastTimer = 0;
  function toast(msg) {
    toastEl.textContent = msg;
    toastEl.classList.add("show");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => toastEl.classList.remove("show"), 2200);
  }

  /* ---------------- 模板与示例（Python） ---------------- */

  const TEMPLATES = {
    bandit: `import math

# state 字段：t, rounds, k, strategy, epsilon, ucb_c, counts, sums, means, u1, u2
# 返回要拉动的老虎机编号 0..k-1
def policy(state):
    # TODO: 实现 ε-greedy（及 strategy == "ucb" 时的 UCB）
    return 0
`,
    value_iter: `# grid: 字符串二维列表（S起点 G宝箱 T陷阱 #墙 .空地）
# 返回 {"values": R×C 的 V, "policy": R×C 的动作 0..3（上右下左）}
def solve(grid, gamma, step_reward, goal_reward, trap_reward):
    R, C = len(grid), len(grid[0])
    # TODO: 价值迭代直到收敛，再导出贪心策略
    values = [[0.0] * C for _ in range(R)]
    policy = [[0] * C for _ in range(R)]
    return {"values": values, "policy": policy}
`,
    q_update: `# Q0: n_states×n_actions；transitions: [{s, a, r, s2, done}, ...]
# 返回按顺序做完 Q-learning 更新后的 Q 表
def solve(Q0, transitions, alpha, gamma):
    Q = [row[:] for row in Q0]
    # TODO: 逐条更新 Q[s][a]
    return Q
`,
    sarsa: `# Q0: n_states×n_actions；transitions: [{s, a, r, s2, a2, done}, ...]
# 返回按顺序做完 SARSA 更新后的 Q 表
def solve(Q0, transitions, alpha, gamma):
    Q = [row[:] for row in Q0]
    # TODO: 逐条更新 Q[s][a]
    return Q
`,
    mc_td: `# episodes: [{states: [s0..sT], rewards: [r1..rT]}, ...]
# method: "mc" 或 "td"；返回长度 n_states 的 V
def solve(episodes, n_states, gamma, alpha, passes, method):
    # TODO: 首次访问 MC 预测 / TD(0) 预测
    return [0.0] * n_states
`,
    reinforce: `# episodes: [{states, actions, probs, rewards}, ...]
# 返回 {"returns": 每条回合的 G 列表, "grad": 长度 n_actions 的梯度}
def solve(episodes, gamma, baseline, n_actions):
    # TODO: 折扣回报 + REINFORCE 梯度（baseline 时减回合均值）
    returns = [[0.0] * len(ep["rewards"]) for ep in episodes]
    grad = [0.0] * n_actions
    return {"returns": returns, "grad": grad}
`,
    gae: `# episodes: [{states, rewards, values}, ...]
# 返回 {"advantages": 每条回合的 A 列表, "returns": 每条回合的 A+V 列表}
def solve(episodes, gamma, lam):
    # TODO: TD 误差 δ + GAE 递推 A_t = δ_t + gamma*lam*A_{t+1}
    advantages = [[0.0] * len(ep["rewards"]) for ep in episodes]
    returns = [[0.0] * len(ep["rewards"]) for ep in episodes]
    return {"advantages": advantages, "returns": returns}
`,
    ppo: `# batch: [{old_probs, new_probs, action, advantage}, ...]
# 返回 {"ratios", "surrogates", "clipped", "entropies", "loss"}
def solve(batch, clip_eps, ent_coef):
    n = len(batch)
    # TODO: 计算 ratio、裁剪后的 surrogate、熵与总 loss
    return {"ratios": [1.0] * n, "surrogates": [0.0] * n, "clipped": [0] * n, "entropies": [0.0] * n, "loss": 0.0}
`,
    snake: `# state: rows, cols, grid, snake, head, direction, food, obstacles, step, max_steps, foods
# 返回动作 0=上 1=右 2=下 3=左（不能直接掉头）
def policy(state):
    # TODO: 用 BFS / 空间评估等策略帮小蛇吃到食物并活下去
    return state["direction"]
`,
  };

  const EXAMPLES = {
    bandit: `import math

def policy(state):
    k = state["k"]
    counts = state["counts"]
    means = state["means"]
    # 没拉过的臂优先各试一次
    for i in range(k):
        if counts[i] == 0:
            return i
    if state["strategy"] == "ucb":
        c = state["ucb_c"]
        t = state["t"] + 1
        scores = [means[i] + c * math.sqrt(math.log(t) / counts[i]) for i in range(k)]
        return max(range(k), key=lambda i: scores[i])
    # ε-greedy：用引擎给的固定随机数保证结果可复现
    if state["u1"] < state["epsilon"]:
        return min(k - 1, int(state["u2"] * k))
    return max(range(k), key=lambda i: means[i])
`,
    value_iter: `def solve(grid, gamma, step_reward, goal_reward, trap_reward):
    R, C = len(grid), len(grid[0])
    dirs = [(-1, 0), (0, 1), (1, 0), (0, -1)]

    def step(r, c, a):
        nr = r + dirs[a][0]
        nc = c + dirs[a][1]
        if nr < 0 or nr >= R or nc < 0 or nc >= C or grid[nr][nc] == "#":
            nr, nc = r, c
        ch = grid[nr][nc]
        if ch == "G":
            return nr, nc, goal_reward, True
        if ch == "T":
            return nr, nc, trap_reward, True
        return nr, nc, step_reward, False

    V = [[0.0] * C for _ in range(R)]
    while True:
        diff = 0.0
        newV = [row[:] for row in V]
        for r in range(R):
            for c in range(C):
                if grid[r][c] in "#GT":
                    continue
                best = float("-inf")
                for a in range(4):
                    nr, nc, rew, term = step(r, c, a)
                    q = rew + (0.0 if term else gamma * V[nr][nc])
                    if q > best:
                        best = q
                newV[r][c] = best
                diff = max(diff, abs(best - V[r][c]))
        V = newV
        if diff < 1e-8:
            break

    policy = [[-1] * C for _ in range(R)]
    for r in range(R):
        for c in range(C):
            if grid[r][c] in "#GT":
                continue
            best = float("-inf")
            best_a = 0
            for a in range(4):
                nr, nc, rew, term = step(r, c, a)
                q = rew + (0.0 if term else gamma * V[nr][nc])
                if q > best:
                    best = q
                    best_a = a
            policy[r][c] = best_a
    return {"values": V, "policy": policy}
`,
    q_update: `def solve(Q0, transitions, alpha, gamma):
    Q = [row[:] for row in Q0]
    for tr in transitions:
        s, a, r, s2 = tr["s"], tr["a"], tr["r"], tr["s2"]
        done = tr["done"]
        max_next = 0.0 if done else max(Q[s2])
        target = r + gamma * max_next
        Q[s][a] = Q[s][a] + alpha * (target - Q[s][a])
    return Q
`,
    sarsa: `def solve(Q0, transitions, alpha, gamma):
    Q = [row[:] for row in Q0]
    for tr in transitions:
        s, a, r, s2 = tr["s"], tr["a"], tr["r"], tr["s2"]
        a2, done = tr["a2"], tr["done"]
        next_q = 0.0 if done else Q[s2][a2]
        target = r + gamma * next_q
        Q[s][a] = Q[s][a] + alpha * (target - Q[s][a])
    return Q
`,
    mc_td: `def solve(episodes, n_states, gamma, alpha, passes, method):
    V = [0.0] * n_states
    if method == "mc":
        sums = [0.0] * n_states
        counts = [0] * n_states
        for ep in episodes:
            states = ep["states"]
            rewards = ep["rewards"]
            T = len(rewards)
            G = [0.0] * T
            g = 0.0
            for t in range(T - 1, -1, -1):
                g = rewards[t] + gamma * g
                G[t] = g
            seen = set()
            for t in range(T):
                s = states[t]
                if s in seen:
                    continue
                seen.add(s)
                sums[s] += G[t]
                counts[s] += 1
        for s in range(n_states):
            V[s] = sums[s] / counts[s] if counts[s] else 0.0
    else:
        for _ in range(passes):
            for ep in episodes:
                states = ep["states"]
                rewards = ep["rewards"]
                T = len(rewards)
                for t in range(T):
                    s = states[t]
                    r = rewards[t]
                    target = r if t == T - 1 else r + gamma * V[states[t + 1]]
                    V[s] += alpha * (target - V[s])
    return V
`,
    reinforce: `def solve(episodes, gamma, baseline, n_actions):
    all_returns = []
    grad = [0.0] * n_actions
    for ep in episodes:
        rewards = ep["rewards"]
        actions = ep["actions"]
        probs = ep["probs"]
        T = len(rewards)
        G = [0.0] * T
        g = 0.0
        for t in range(T - 1, -1, -1):
            g = rewards[t] + gamma * g
            G[t] = g
        all_returns.append(G)
        mean = 0.0
        for v in G:
            mean += v
        mean = mean / T if baseline else 0.0
        for t in range(T):
            adv = G[t] - mean
            a = actions[t]
            for j in range(n_actions):
                one = 1.0 if j == a else 0.0
                grad[j] += adv * (one - probs[t][j])
    return {"returns": all_returns, "grad": grad}
`,
    gae: `def solve(episodes, gamma, lam):
    all_adv = []
    all_ret = []
    for ep in episodes:
        rewards = ep["rewards"]
        values = ep["values"]
        T = len(rewards)
        adv = [0.0] * T
        next_adv = 0.0
        for t in range(T - 1, -1, -1):
            v_next = 0.0 if t == T - 1 else values[t + 1]
            delta = rewards[t] + gamma * v_next - values[t]
            next_adv = delta + gamma * lam * next_adv
            adv[t] = next_adv
        all_adv.append(adv)
        all_ret.append([adv[i] + values[i] for i in range(T)])
    return {"advantages": all_adv, "returns": all_ret}
`,
    ppo: `import math

def solve(batch, clip_eps, ent_coef):
    ratios = []
    surrogates = []
    clipped = []
    entropies = []
    sum_surr = 0.0
    sum_ent = 0.0
    for item in batch:
        p_old = item["old_probs"]
        p_new = item["new_probs"]
        a = item["action"]
        adv = item["advantage"]
        ratio = p_new[a] / p_old[a]
        unclipped = ratio * adv
        lo = 1.0 - clip_eps
        hi = 1.0 + clip_eps
        rc = lo if ratio < lo else hi if ratio > hi else ratio
        clipped_term = rc * adv
        surr = unclipped if unclipped < clipped_term else clipped_term
        flag = 1 if clipped_term < unclipped else 0
        ent = 0.0
        for p in p_new:
            if p > 0:
                ent -= p * math.log(p)
        ratios.append(ratio)
        surrogates.append(surr)
        clipped.append(flag)
        entropies.append(ent)
        sum_surr += surr
        sum_ent += ent
    n = len(batch)
    loss = -(sum_surr / n) - ent_coef * (sum_ent / n)
    return {"ratios": ratios, "surrogates": surrogates, "clipped": clipped, "entropies": entropies, "loss": loss}
`,
    snake: `from collections import deque

DIRS = [(-1, 0), (0, 1), (1, 0), (0, -1)]

def bfs_first_dir(state, start, goal, allow_tail):
    R, C = state["rows"], state["cols"]
    blocked = set((o[0], o[1]) for o in state["obstacles"])
    snake = state["snake"]
    for i, (r, c) in enumerate(snake):
        if i == len(snake) - 1 and allow_tail and len(snake) > 1:
            continue
        blocked.add((r, c))
    start = (start[0], start[1])
    goal = (goal[0], goal[1])
    if start == goal:
        return -1
    prev = {start: (None, -1)}
    q = deque([start])
    while q:
        cur = q.popleft()
        if cur == goal:
            node = cur
            while prev[node][0] != start:
                node = prev[node][0]
            return prev[node][1]
        for a in range(4):
            nr = cur[0] + DIRS[a][0]
            nc = cur[1] + DIRS[a][1]
            if nr < 0 or nr >= R or nc < 0 or nc >= C:
                continue
            nxt = (nr, nc)
            if nxt in blocked or nxt in prev:
                continue
            prev[nxt] = (cur, a)
            q.append(nxt)
    return -1

def flood_space(state, nr, nc, ate_food):
    R, C = state["rows"], state["cols"]
    blocked = set((o[0], o[1]) for o in state["obstacles"])
    snake = state["snake"]
    if ate_food:
        body = snake + [[nr, nc]]
    else:
        body = snake[:-1] + [[nr, nc]]
    for r, c in body:
        blocked.add((r, c))
    seen = {(nr, nc)}
    q = deque([(nr, nc)])
    while q:
        r, c = q.popleft()
        for dr, dc in DIRS:
            ar, ac = r + dr, c + dc
            if ar < 0 or ar >= R or ac < 0 or ac >= C:
                continue
            if (ar, ac) in blocked or (ar, ac) in seen:
                continue
            seen.add((ar, ac))
            q.append((ar, ac))
    return len(seen)

def policy(state):
    snake = state["snake"]
    head = snake[0]
    food = state["food"]
    direction = state["direction"]
    if not food:
        return direction
    reverse = (direction + 2) % 4
    R, C = state["rows"], state["cols"]
    obstacles = set((o[0], o[1]) for o in state["obstacles"])
    valid = []
    for a in range(4):
        if a == reverse:
            continue
        nr = head[0] + DIRS[a][0]
        nc = head[1] + DIRS[a][1]
        if nr < 0 or nr >= R or nc < 0 or nc >= C:
            continue
        if (nr, nc) in obstacles:
            continue
        is_food = nr == food[0] and nc == food[1]
        hit = False
        for i, (r, c) in enumerate(snake):
            if i == len(snake) - 1 and not is_food and len(snake) > 1:
                continue
            if r == nr and c == nc:
                hit = True
                break
        if hit:
            continue
        valid.append((a, nr, nc, is_food))
    if not valid:
        return (direction + 1) % 4
    eat_dir = bfs_first_dir(state, head, food, True)
    if eat_dir >= 0 and any(v[0] == eat_dir for v in valid):
        mv = next(v for v in valid if v[0] == eat_dir)
        if flood_space(state, mv[1], mv[2], True) >= len(snake) + 1:
            return eat_dir
    best_a = valid[0][0]
    best_space = -1
    for a, nr, nc, is_food in valid:
        sp = flood_space(state, nr, nc, is_food)
        if sp > best_space:
            best_space = sp
            best_a = a
    return best_a
`,
  };

  /* ---------------- 题目与元数据 ---------------- */

  const API = {
    bandit: "def policy(state):\n    # state: {t, rounds, k, strategy, epsilon, ucb_c, counts, sums, means, u1, u2}\n    return arm  # 0..k-1",
    value_iter: "def solve(grid, gamma, step_reward, goal_reward, trap_reward):\n    return {\"values\": V, \"policy\": policy}",
    q_update: "def solve(Q0, transitions, alpha, gamma):\n    return Q  # 更新后的 n_states × n_actions 表",
    sarsa: "def solve(Q0, transitions, alpha, gamma):\n    return Q  # 更新后的 n_states × n_actions 表",
    mc_td: "def solve(episodes, n_states, gamma, alpha, passes, method):\n    return V  # 长度 n_states 的列表",
    reinforce: "def solve(episodes, gamma, baseline, n_actions):\n    return {\"returns\": returns, \"grad\": grad}",
    gae: "def solve(episodes, gamma, lam):\n    return {\"advantages\": advantages, \"returns\": returns}",
    ppo: "def solve(batch, clip_eps, ent_coef):\n    return {\"ratios\": ratios, \"surrogates\": surrogates, \"clipped\": clipped, \"entropies\": entropies, \"loss\": loss}",
    snake: "def policy(state):\n    # state: {rows, cols, grid, snake, head, direction, food, obstacles, step, max_steps, foods}\n    return action  # 0上 1右 2下 3左",
  };

  function dataDetails(level, mode) {
    if (mode === "bandit") {
      return `<details><summary>老虎机参数</summary><p>k=${level.k} · rounds=${level.rounds} · strategy=${level.strategy}</p>
        <pre>epsilon = ${level.epsilon}, eps_decay = ${level.eps_decay}, eps_min = ${level.eps_min}
ucb_c = ${level.ucb_c}, seed = ${level.seed}
（每台老虎机的真实中奖概率对学习者隐藏，只能通过 pulls 估计）</pre></details>`;
    }
    if (mode === "value_iter") {
      return `<details><summary>迷宫与参数</summary><pre>${esc(level.grid.join("\n"))}
gamma = ${level.gamma}
step_reward = ${level.step_reward}
goal_reward = ${level.goal_reward}
trap_reward = ${level.trap_reward}</pre></details>`;
    }
    if (mode === "q_update" || mode === "sarsa") {
      const sample = level.transitions.slice(0, 6).map((t) => JSON.stringify(t)).join("\n");
      return `<details><summary>经验数据（共 ${level.transitions.length} 条，展示前 6 条）</summary>
        <p>alpha=${level.alpha} · gamma=${level.gamma} · states=${level.n_states} · actions=${level.n_actions}</p>
        <pre>${esc(sample)}\n...</pre></details>`;
    }
    if (mode === "mc_td") {
      return `<details><summary>回合概览（共 ${level.episodes.length} 条）</summary>
        <p>method=${level.method} · n_states=${level.n_states} · gamma=${level.gamma} · alpha=${level.alpha} · passes=${level.passes}</p>
        <pre>每条回合长度（rewards 个数）：${esc(level.episodes.map((e) => e.rewards.length).join(", "))}</pre></details>`;
    }
    if (mode === "reinforce") {
      return `<details><summary>回合概览</summary>
        <p>gamma=${level.gamma} · baseline=${level.baseline} · n_actions=${level.n_actions} · episodes=${level.episodes.length}</p>
        <pre>每条回合步数：${esc(level.episodes.map((e) => e.rewards.length).join(", "))}
每条回合 rewards：${esc(level.episodes.map((e) => JSON.stringify(e.rewards)).join(" | "))}</pre></details>`;
    }
    if (mode === "gae") {
      return `<details><summary>回合概览</summary>
        <p>gamma=${level.gamma} · lam=${level.lam} · episodes=${level.episodes.length}</p>
        <pre>每条回合步数：${esc(level.episodes.map((e) => e.rewards.length).join(", "))}
第一条回合 values：${esc(JSON.stringify(level.episodes[0].values))}</pre></details>`;
    }
    if (mode === "ppo") {
      const sample = level.batch.slice(0, 2).map((b) => JSON.stringify(b)).join("\n");
      return `<details><summary>批次样本（共 ${level.batch.length} 条，展示前 2 条）</summary>
        <p>clip_eps=${level.clip_eps} · ent_coef=${level.ent_coef}</p>
        <pre>${esc(sample)}\n...</pre></details>`;
    }
    if (mode === "snake") {
      return `<details><summary>棋盘与规则</summary>
        <p>${level.rows}×${level.cols} · 障碍 ${(level.obstacles || []).length} 个 · max_steps=${level.max_steps} · 评测局数=${level.seeds.length}</p>
        <pre>obstacles = ${esc(JSON.stringify(level.obstacles || []))}</pre></details>`;
    }
    return "";
  }

  const MODE_META = {
    bandit: {
      label: "老虎机",
      stage: "多臂老虎机",
      entry: "policy",
      tags: (l) => [`k=${l.k}`, `${l.rounds} 轮`, l.strategy],
      rules: () => [
        "每轮引擎发送 state：t、rounds、k、strategy、epsilon、ucb_c、counts、sums、means、u1、u2。",
        "counts[i]==0 的臂优先各试一次；strategy=='ucb' 时返回 means[i] + ucb_c*sqrt(ln(t+1)/counts[i]) 最大的臂。",
        "否则实现 ε-greedy：u1 < epsilon 时返回 int(u2 * k)（min(k-1, ...)），否则返回 means 最大的臂。",
        "policy(state) 返回 0..k-1 的整数；两局使用相同的固定随机数序列，结果可复现。",
      ],
      scoring: ["3★ 总奖励 ≥ 参考策略", "2★ ≥ 参考 × 0.8", "1★ 完成合法交互", "0★ 异常/非法动作"],
      note: "参考策略就是题面描述的 ε-greedy / UCB；隐藏测试会改变臂的概率顺序、数值与随机种子。",
      stageInfo: (l) => `${l.k} 臂 · ${l.rounds} 轮 · ${l.strategy === "ucb" ? "UCB" : "ε-greedy"}`,
      legend: () => `<span><i style="background:#45f3ff"></i>当前选择</span><span><i style="background:#ffd166"></i>奖励 / 曲线</span><span><i style="background:#5dffb0"></i>估计均值</span>`,
      defaultMetrics: (l) => [
        { label: "臂数 k", value: String(l.k) },
        { label: "轮数", value: String(l.rounds) },
        { label: "策略", value: l.strategy },
        { label: "ε / ucb_c", value: l.strategy === "ucb" ? String(l.ucb_c) : `${l.epsilon}→${l.eps_min}` },
        { label: "最佳成绩", value: `${bestFor("bandit", l.id)}★` },
      ],
      resultMetrics: (l, r) => [
        { label: "总奖励", value: String(r.totalReward ?? 0) },
        { label: "参考奖励", value: String(r.refReward ?? "--") },
        { label: "遗憾", value: fmtNum(r.regret ?? 0) },
        { label: "平均奖励", value: fmtNum(r.avgReward ?? 0) },
        { label: "星级", value: `${r.stars || 0}★`, cls: r.stars === 3 ? "good" : r.stars ? "warn" : "bad" },
        { label: "耗时", value: fmtMs(r.ms) },
      ],
      summary: (l, r) => (r.ok ? `总奖励 ${r.totalReward}（参考 ${r.refReward}），遗憾 ${fmtNum(r.regret)}，${r.stars}★` : `无效：${r.error}`),
    },
    value_iter: {
      label: "价值迭代",
      stage: "寻宝迷宫价值迭代",
      entry: "solve",
      tags: (l) => [`${l.grid.length}×${l.grid[0].length}`, `γ=${l.gamma}`, `步惩罚 ${l.step_reward}`],
      rules: () => [
        "格子：# 墙、S 起点、G 宝箱、T 陷阱、. 空地；动作 0上 1右 2下 3左，撞墙/越界留在原地。",
        "V(G)=V(T)=V(#)=0；从非终止格 s 执行动作 a：进入 G 得 goal_reward、进入 T 得 trap_reward，否则得 step_reward；进入终止格后不 bootstrap。",
        "价值迭代：V(s) = max_a [ r + lambda_term * gamma * V(s') ]，反复同步更新直到变化很小。",
        "policy 对每个非终止格返回使 r + gamma*V(s') 最大的动作（0..3）；values 与 policy 都是 R×C 嵌套列表。",
      ],
      scoring: ["3★ 最大误差 ≤ 1e-3", "2★ ≤ 1e-1", "1★ 格式与动作合法", "0★ 无效"],
      note: "返回 {values, policy}；隐藏测试会把迷宫左右镜像或旋转 180°。",
      stageInfo: (l) => `${l.grid.length}×${l.grid[0].length} · γ=${l.gamma} · 宝箱 +${l.goal_reward} / 陷阱 ${l.trap_reward}`,
      legend: () => `<span><i style="background:#45f3ff"></i>起点</span><span><i style="background:#ffd166"></i>宝箱</span><span><i style="background:#ff5c8a"></i>陷阱</span><span><i style="background:#5dffb0"></i>路径</span>`,
      defaultMetrics: (l) => [
        { label: "迷宫", value: `${l.grid.length}×${l.grid[0].length}` },
        { label: "gamma", value: String(l.gamma) },
        { label: "步惩罚", value: String(l.step_reward) },
        { label: "宝箱 / 陷阱", value: `${l.goal_reward} / ${l.trap_reward}` },
        { label: "最佳成绩", value: `${bestFor("value_iter", l.id)}★` },
      ],
      resultMetrics: (l, r) => [
        { label: "起点价值", value: fmtNum(r.expected ? r.expected.startValue : null) },
        { label: "最大误差", value: fmtErr(r.maxError), cls: r.maxError != null && r.maxError <= 1e-3 ? "good" : "warn" },
        { label: "到达宝箱", value: r.reachedGoal ? "是" : "否", cls: r.reachedGoal ? "good" : "bad" },
        { label: "路径格数", value: String(r.path ? r.path.length : "--") },
        { label: "星级", value: `${r.stars || 0}★`, cls: r.stars === 3 ? "good" : r.stars ? "warn" : "bad" },
        { label: "耗时", value: fmtMs(r.ms) },
      ],
      summary: (l, r) => (r.ok ? `起点最优价值 ${fmtNum(r.expected.startValue)}，最大误差 ${fmtErr(r.maxError)}，${r.stars}★` : `无效：${r.error}`),
    },
    q_update: {
      label: "Q-learning",
      stage: "Q-learning 更新 · 冰湖",
      entry: "solve",
      tags: (l) => [`${l.n_states}×${l.n_actions}`, `α=${l.alpha}`, `γ=${l.gamma}`, `${l.transitions.length} 条经验`],
      rules: () => [
        "冰湖 4×4：0 起点、15 终点、5/7/11/12 是洞；transitions 是按时间顺序收集的经验。",
        "Q-learning（off-policy）逐条更新：target = r + (0 if done else gamma * max(Q[s2]))。",
        "Q[s][a] ← Q[s][a] + alpha * (target - Q[s][a])；每条更新都使用当前（已包含前面更新）的 Q。",
        "不要修改输入 Q0；返回更新后的 Q 表（n_states × n_actions 嵌套列表）。",
      ],
      scoring: ["3★ 最大误差 ≤ 1e-6", "2★ ≤ 1e-3", "1★ 形状合法", "0★ 无效"],
      note: "隐藏测试会反转经验顺序或追加经验/调整 alpha。",
      stageInfo: (l) => `α=${l.alpha} · γ=${l.gamma} · ${l.transitions.length} 条经验`,
      legend: () => `<span><i style="background:#45f3ff"></i>Q 值高</span><span><i style="background:#ffd166"></i>当前更新</span><span><i style="background:#ff5c8a"></i>洞 / 悬崖</span><span><i style="background:#5dffb0"></i>起点</span>`,
      defaultMetrics: (l) => [
        { label: "状态 × 动作", value: `${l.n_states}×${l.n_actions}` },
        { label: "alpha", value: String(l.alpha) },
        { label: "gamma", value: String(l.gamma) },
        { label: "经验条数", value: String(l.transitions.length) },
        { label: "最佳成绩", value: `${bestFor("q_update", l.id)}★` },
      ],
      resultMetrics: (l, r) => [
        { label: "最大误差", value: fmtErr(r.maxError), cls: r.maxError != null && r.maxError <= 1e-6 ? "good" : "warn" },
        { label: "经验条数", value: String(l.transitions.length) },
        { label: "最大 Q", value: r.expectedQ && r.expectedQ.length ? fmtNum(Math.max(...r.expectedQ.flat())) : "--" },
        { label: "星级", value: `${r.stars || 0}★`, cls: r.stars === 3 ? "good" : r.stars ? "warn" : "bad" },
        { label: "耗时", value: fmtMs(r.ms) },
      ],
      summary: (l, r) => (r.ok ? `Q 表最大误差 ${fmtErr(r.maxError)}，${r.stars}★` : `无效：${r.error}`),
    },
    sarsa: {
      label: "SARSA",
      stage: "SARSA 更新 · 悬崖行走",
      entry: "solve",
      tags: (l) => [`${l.n_states}×${l.n_actions}`, `α=${l.alpha}`, `γ=${l.gamma}`, `${l.transitions.length} 条经验`],
      rules: () => [
        "悬崖行走 4×12：起点 36、终点 47，底行 37~46 是悬崖（r=-100 并回到起点），其他每步 r=-1。",
        "每条经验带下一步动作 a2：{s, a, r, s2, a2, done}；SARSA（on-policy）逐条更新。",
        "target = r + (0 if done else gamma * Q[s2][a2])（用实际 a2，而不是 max）；Q[s][a] += alpha * (target - Q[s][a])。",
        "不要修改输入 Q0；返回更新后的 Q 表（48×4 嵌套列表）。",
      ],
      scoring: ["3★ 最大误差 ≤ 1e-6", "2★ ≤ 1e-3", "1★ 形状合法", "0★ 无效"],
      note: "隐藏测试会反转经验顺序、追加经验或调整 gamma。",
      stageInfo: (l) => `α=${l.alpha} · γ=${l.gamma} · ${l.transitions.length} 条经验`,
      legend: () => `<span><i style="background:#45f3ff"></i>Q 值</span><span><i style="background:#ffd166"></i>当前更新</span><span><i style="background:#ff5c8a"></i>悬崖</span><span><i style="background:#5dffb0"></i>起点</span>`,
      defaultMetrics: (l) => [
        { label: "状态 × 动作", value: `${l.n_states}×${l.n_actions}` },
        { label: "alpha", value: String(l.alpha) },
        { label: "gamma", value: String(l.gamma) },
        { label: "经验条数", value: String(l.transitions.length) },
        { label: "最佳成绩", value: `${bestFor("sarsa", l.id)}★` },
      ],
      resultMetrics: (l, r) => [
        { label: "最大误差", value: fmtErr(r.maxError), cls: r.maxError != null && r.maxError <= 1e-6 ? "good" : "warn" },
        { label: "经验条数", value: String(l.transitions.length) },
        { label: "最小 Q", value: r.expectedQ && r.expectedQ.length ? fmtNum(Math.min(...r.expectedQ.flat())) : "--" },
        { label: "星级", value: `${r.stars || 0}★`, cls: r.stars === 3 ? "good" : r.stars ? "warn" : "bad" },
        { label: "耗时", value: fmtMs(r.ms) },
      ],
      summary: (l, r) => (r.ok ? `Q 表最大误差 ${fmtErr(r.maxError)}，${r.stars}★` : `无效：${r.error}`),
    },
    mc_td: {
      label: "MC/TD",
      stage: "MC / TD 预测 · 冰湖价值",
      entry: "solve",
      tags: (l) => [l.method.toUpperCase(), `${l.episodes.length} 回合`, `γ=${l.gamma}`, l.method === "td" ? `α=${l.alpha} × ${l.passes}` : "first-visit"],
      rules: () => [
        "episodes 每条含 states（长度 T+1）和 rewards（长度 T）；最后一步到达终止状态。",
        "method='mc'：首次访问蒙特卡洛。倒序算 G_t = r_t + gamma*G_{t+1}；每条回合每个状态只统计第一次出现；跨回合平均，未访问状态为 0。",
        "method='td'：V 初始 0；按 passes 轮依次扫描所有回合，逐步更新：target = r_t + gamma*V[s_{t+1}]（最后一步 t=T-1 不 bootstrap，target=r_T）；V[s] += alpha*(target - V[s])。",
        "返回长度 n_states 的 V 列表；method='mc' 时忽略 alpha/passes。",
      ],
      scoring: ["3★ 最大误差 ≤ 1e-6", "2★ ≤ 1e-3", "1★ 长度合法", "0★ 无效"],
      note: "隐藏测试会反转回合顺序、缩放奖励或调整 gamma/alpha。",
      stageInfo: (l) => `${l.method.toUpperCase()} · ${l.episodes.length} 回合 · γ=${l.gamma}${l.method === "td" ? ` · α=${l.alpha} ×${l.passes}` : ""}`,
      legend: () => `<span><i style="background:#45f3ff"></i>V 高</span><span><i style="background:#ffd166"></i>当前回合轨迹</span><span><i style="background:#ff5c8a"></i>洞</span>`,
      defaultMetrics: (l) => [
        { label: "方法", value: l.method.toUpperCase() },
        { label: "状态数", value: String(l.n_states) },
        { label: "回合数", value: String(l.episodes.length) },
        { label: "gamma", value: String(l.gamma) },
        { label: "最佳成绩", value: `${bestFor("mc_td", l.id)}★` },
      ],
      resultMetrics: (l, r) => [
        { label: "V 最大值", value: r.values && r.values.length ? fmtNum(Math.max(...r.values)) : "--" },
        { label: "最大误差", value: fmtErr(r.maxError), cls: r.maxError != null && r.maxError <= 1e-6 ? "good" : "warn" },
        { label: "非零状态", value: r.values ? String(r.values.filter((v) => Math.abs(v) > 1e-9).length) : "--" },
        { label: "星级", value: `${r.stars || 0}★`, cls: r.stars === 3 ? "good" : r.stars ? "warn" : "bad" },
        { label: "耗时", value: fmtMs(r.ms) },
      ],
      summary: (l, r) => (r.ok ? `V 最大误差 ${fmtErr(r.maxError)}，${r.stars}★` : `无效：${r.error}`),
    },
    reinforce: {
      label: "REINFORCE",
      stage: "策略梯度 · 倒立摆",
      entry: "solve",
      tags: (l) => [`γ=${l.gamma}`, l.baseline ? "带基线" : "无基线", `${l.episodes.length} 回合`],
      rules: () => [
        "每条回合有 states、actions、probs（当时策略的 [p0,p1]）、rewards。",
        "折扣回报：G_t = r_t + gamma*r_{t+1} + ...，从后往前递推 g = r + gamma*g。",
        "每条回合内：baseline=True 时减该回合所有 G 的算术平均，否则不减。",
        "梯度：对每条回合每一步 t，grad[j] += adv_t * (onehot(a_t)[j] - probs[t][j])，最后跨所有回合累加。",
        "返回 {'returns': [每条回合的 G 列表], 'grad': 长度 n_actions 的列表}。",
      ],
      scoring: ["3★ 最大误差 ≤ 1e-6", "2★ ≤ 1e-3", "1★ 形状合法", "0★ 无效"],
      note: "隐藏测试会反转回合顺序、缩放奖励、扰动 probs 或调整 gamma。",
      stageInfo: (l) => `γ=${l.gamma} · ${l.baseline ? "带基线" : "无基线"} · ${l.episodes.length} 回合`,
      legend: () => `<span><i style="background:#45f3ff"></i>动作 0</span><span><i style="background:#ffd166"></i>动作 1</span><span><i style="background:#5dffb0"></i>回报 G</span>`,
      defaultMetrics: (l) => [
        { label: "回合数", value: String(l.episodes.length) },
        { label: "总步数", value: String(l.episodes.reduce((a, e) => a + e.rewards.length, 0)) },
        { label: "gamma", value: String(l.gamma) },
        { label: "基线", value: l.baseline ? "是" : "否" },
        { label: "最佳成绩", value: `${bestFor("reinforce", l.id)}★` },
      ],
      resultMetrics: (l, r) => [
        { label: "最大误差", value: fmtErr(r.maxError), cls: r.maxError != null && r.maxError <= 1e-6 ? "good" : "warn" },
        { label: "grad", value: r.grad && r.grad.length ? r.grad.map((x) => x.toFixed(2)).join(", ") : "--" },
        { label: "最大回报", value: r.expected && r.expected.returns.length ? fmtNum(Math.max(...r.expected.returns[0])) : "--" },
        { label: "星级", value: `${r.stars || 0}★`, cls: r.stars === 3 ? "good" : r.stars ? "warn" : "bad" },
        { label: "耗时", value: fmtMs(r.ms) },
      ],
      summary: (l, r) => (r.ok ? `最大误差 ${fmtErr(r.maxError)}，grad = [${r.grad.map((x) => x.toFixed(2)).join(", ")}]，${r.stars}★` : `无效：${r.error}`),
    },
    gae: {
      label: "GAE",
      stage: "GAE 优势估计 · 倒立摆",
      entry: "solve",
      tags: (l) => [`γ=${l.gamma}`, `λ=${l.lam}`, `${l.episodes.length} 回合`],
      rules: () => [
        "每条回合有 states、rewards、values（critic 预测的 V(s_t)）；最后一步之后的 V 视为 0。",
        "TD 误差：δ_t = r_t + gamma * V_{t+1} - V_t。",
        "GAE 从后往前：A_T = 0；A_t = δ_t + gamma * lam * A_{t+1}。",
        "returns_t = A_t + V_t；返回 {'advantages': [[...]], 'returns': [[...]]}（每条回合一个列表）。",
      ],
      scoring: ["3★ 最大误差 ≤ 1e-6", "2★ ≤ 1e-3", "1★ 形状合法", "0★ 无效"],
      note: "隐藏测试会反转回合顺序、扰动 values 或调整 gamma/lambda。",
      stageInfo: (l) => `γ=${l.gamma} · λ=${l.lam} · ${l.episodes.length} 回合`,
      legend: () => `<span><i style="background:#5dffb0"></i>正优势</span><span><i style="background:#ff5c8a"></i>负优势</span><span><i style="background:#45f3ff"></i>value 曲线</span>`,
      defaultMetrics: (l) => [
        { label: "回合数", value: String(l.episodes.length) },
        { label: "总步数", value: String(l.episodes.reduce((a, e) => a + e.rewards.length, 0)) },
        { label: "gamma", value: String(l.gamma) },
        { label: "lambda", value: String(l.lam) },
        { label: "最佳成绩", value: `${bestFor("gae", l.id)}★` },
      ],
      resultMetrics: (l, r) => [
        { label: "最大误差", value: fmtErr(r.maxError), cls: r.maxError != null && r.maxError <= 1e-6 ? "good" : "warn" },
        { label: "A[0][0]", value: r.expected && r.expected.advantages[0] ? r.expected.advantages[0][0].toFixed(3) : "--" },
        { label: "回合数", value: String(l.episodes.length) },
        { label: "星级", value: `${r.stars || 0}★`, cls: r.stars === 3 ? "good" : r.stars ? "warn" : "bad" },
        { label: "耗时", value: fmtMs(r.ms) },
      ],
      summary: (l, r) => (r.ok ? `最大误差 ${fmtErr(r.maxError)}，${r.stars}★` : `无效：${r.error}`),
    },
    ppo: {
      label: "PPO",
      stage: "PPO 裁剪目标",
      entry: "solve",
      tags: (l) => [`${l.batch.length} 样本`, `clip=${l.clip_eps}`, `ent=${l.ent_coef}`],
      rules: () => [
        "每条样本：old_probs、new_probs、action、advantage。",
        "ratio = new_probs[action] / old_probs[action]；unclipped = ratio * A；clipped_term = clip(ratio, 1-eps, 1+eps) * A。",
        "surrogate = min(unclipped, clipped_term)；若 clipped_term < unclipped 则 clipped=1，否则 0。",
        "entropy = -Σ p*ln(p)（用 new_probs，p>0 才计入）。",
        "loss = -mean(surrogate) - ent_coef * mean(entropy)；返回 {'ratios', 'surrogates', 'clipped', 'entropies', 'loss'}。",
      ],
      scoring: ["3★ 所有数值误差 ≤ 1e-6 且裁剪标记一致", "2★ ≤ 1e-3 且标记一致", "1★ 格式合法", "0★ 无效/标记不一致"],
      note: "隐藏测试会反转样本顺序、调整 clip_eps 或扰动新旧概率与优势。",
      stageInfo: (l) => `${l.batch.length} 样本 · clip_eps=${l.clip_eps} · ent_coef=${l.ent_coef}`,
      legend: () => `<span><i style="background:#45f3ff"></i>旧策略</span><span><i style="background:#ffd166"></i>新策略 / ratio</span><span><i style="background:#5dffb0"></i>裁剪带</span><span><i style="background:#ff5c8a"></i>被裁剪</span>`,
      defaultMetrics: (l) => [
        { label: "样本数", value: String(l.batch.length) },
        { label: "动作数", value: String(l.batch[0].old_probs.length) },
        { label: "clip_eps", value: String(l.clip_eps) },
        { label: "ent_coef", value: String(l.ent_coef) },
        { label: "最佳成绩", value: `${bestFor("ppo", l.id)}★` },
      ],
      resultMetrics: (l, r) => [
        { label: "loss", value: r.loss == null ? "--" : fmtNum(r.loss) },
        { label: "裁剪样本", value: r.clipped ? String(r.clipped.filter((x) => x).length) + "/" + r.clipped.length : "--" },
        { label: "最大误差", value: fmtErr(r.maxError), cls: r.maxError != null && r.maxError <= 1e-6 ? "good" : "warn" },
        { label: "星级", value: `${r.stars || 0}★`, cls: r.stars === 3 ? "good" : r.stars ? "warn" : "bad" },
        { label: "耗时", value: fmtMs(r.ms) },
      ],
      summary: (l, r) => (r.ok ? `loss ${fmtNum(r.loss)}，最大误差 ${fmtErr(r.maxError)}，${r.stars}★` : `无效：${r.error}`),
    },
    snake: {
      label: "贪吃蛇",
      stage: "贪吃蛇智能体",
      entry: "policy",
      tags: (l) => [`${l.rows}×${l.cols}`, `障碍 ${(l.obstacles || []).length}`, `${l.seeds.length} 局`],
      rules: () => [
        "每步引擎发送 state：rows、cols、grid、snake（头到尾 [r,c]）、head、direction、food、obstacles、step、max_steps、foods。",
        "policy(state) 返回动作 0上 1右 2下 3左；不能直接反向（会撞死）；出界/撞障碍/撞自己本局结束。",
        "吃到食物 foods+1 并变长，食物会重新随机出现在空格；每局最多 max_steps 步。",
        "评测会连续玩 seeds 指定的多局并累加食物数；返回合法整数动作即可。",
      ],
      scoring: ["3★ 累计食物 ≥ 参考策略", "2★ ≥ 参考 × 0.5（至少 1 个）", "1★ 合法完成游戏", "0★ 异常/非法动作"],
      note: "参考策略是内置的 BFS 寻路 + 空间安全评估；隐藏测试会更换随机种子或镜像障碍物。",
      stageInfo: (l) => `${l.rows}×${l.cols} · max ${l.max_steps} 步 · ${l.seeds.length} 局`,
      legend: () => `<span><i style="background:#45f3ff"></i>蛇身</span><span><i style="background:#ffd166"></i>蛇头 / 食物</span><span><i style="background:#ff5c8a"></i>障碍</span>`,
      defaultMetrics: (l) => [
        { label: "棋盘", value: `${l.rows}×${l.cols}` },
        { label: "障碍物", value: String((l.obstacles || []).length) },
        { label: "步数上限", value: String(l.max_steps) },
        { label: "评测局数", value: String(l.seeds.length) },
        { label: "最佳成绩", value: `${bestFor("snake", l.id)}★` },
      ],
      resultMetrics: (l, r) => [
        { label: "累计食物", value: String(r.totalFoods ?? 0), cls: r.stars === 3 ? "good" : "warn" },
        { label: "参考食物", value: String(r.expectedFoods ?? "--") },
        { label: "存活步数", value: String(r.totalSteps ?? 0) },
        { label: "星级", value: `${r.stars || 0}★`, cls: r.stars === 3 ? "good" : r.stars ? "warn" : "bad" },
        { label: "耗时", value: fmtMs(r.ms) },
      ],
      summary: (l, r) => (r.ok ? `吃到 ${r.totalFoods} 个食物（参考 ${r.expectedFoods}），存活 ${r.totalSteps} 步，${r.stars}★` : `无效：${r.error}`),
    },
  };

  /* ---------------- 课程路径 ---------------- */

  function curriculumHtml() {
    const idx = MODE_ORDER.indexOf(state.mode);
    const items = MODE_ORDER.map((m, i) => {
      const meta = MODE_META[m];
      const got = modeStars(m);
      const max = LEVELS[m].length * 3;
      const active = m === state.mode ? " active" : "";
      return `<li><button data-goto="${m}" class="${active}"><span>${String(i + 1).padStart(2, "0")} ${esc(meta.label)}</span><span class="cstars">${got}/${max}★</span></button></li>`;
    }).join("");
    return `<details class="curriculum" open><summary>学习路径 · 9 章 · 由浅入深（当前 ${idx + 1}/9）</summary><ol>${items}</ol></details>`;
  }

  function renderProblem(level) {
    const meta = MODE_META[state.mode];
    const api = API[state.mode];
    problemBody.innerHTML =
      curriculumHtml() +
      `
      <h2>${esc(level.name)}</h2>
      <div class="meta-row">
        <span class="tag">${esc(level.difficulty)}</span>
        ${meta.tags(level).map((t) => `<span class="tag">${esc(t)}</span>`).join("")}
      </div>
      <p>${esc(level.desc)}</p>
      <h3>接口 · Python</h3>
      <pre><code>${esc(api)}</code></pre>
      <h3>规则</h3>
      <ul>${meta.rules(level).map((r) => `<li>${r}</li>`).join("")}</ul>
      <h3>评分</h3>
      <div class="score-line">${meta.scoring.map((s) => `<span class="tag">${esc(s)}</span>`).join("")}</div>
      <p class="run-note">${esc(meta.note)}</p>
      <p class="run-note">提交会额外跑 2 组隐藏测试；代码由本地 <code>node server.js</code> 用 Python 判题。</p>
      ${dataDetails(level, state.mode)}
      <details><summary>提示</summary><p>${esc(level.hint)}</p></details>
    `;
    problemBody.scrollTop = 0;
  }

  /* ---------------- 编辑器 ---------------- */

  function refreshLineNumbers() {
    const count = editor.value.split("\n").length;
    let html = "";
    for (let i = 1; i <= count; i++) html += `<div>${i}</div>`;
    lineNumbers.innerHTML = html;
    lineNumbers.scrollTop = editor.scrollTop;
  }
  function codeKey() {
    return "rlLab.code." + state.mode;
  }
  function saveEditor() {
    try {
      localStorage.setItem(codeKey(), editor.value);
    } catch (e) {
      /* ignore */
    }
  }
  function getSavedCode() {
    try {
      return localStorage.getItem(codeKey());
    } catch (e) {
      return null;
    }
  }
  function loadEditorForMode() {
    const saved = getSavedCode();
    editor.value = saved == null ? TEMPLATES[state.mode] : saved;
    refreshLineNumbers();
  }
  function resetTemplate() {
    editor.value = TEMPLATES[state.mode];
    refreshLineNumbers();
    saveEditor();
    toast("已还原模板");
  }
  function loadExample() {
    if (!EXAMPLES[state.mode]) return;
    editor.value = EXAMPLES[state.mode];
    refreshLineNumbers();
    saveEditor();
    toast("已载入示例代码：可直接运行 / 提交，也可以在编辑器里修改");
  }
  function handleTab(event) {
    if (event.key !== "Tab") return;
    event.preventDefault();
    const start = editor.selectionStart;
    const end = editor.selectionEnd;
    const unit = "    ";
    editor.value = editor.value.slice(0, start) + unit + editor.value.slice(end);
    editor.selectionStart = editor.selectionEnd = start + unit.length;
    refreshLineNumbers();
    saveEditor();
  }
  function handleEnter(event) {
    if (event.key !== "Enter" || event.shiftKey) return;
    const start = editor.selectionStart;
    const end = editor.selectionEnd;
    if (start !== end) return;
    const value = editor.value;
    const before = value.slice(0, start);
    const lineStart = before.lastIndexOf("\n") + 1;
    const indent = (before.slice(lineStart).match(/^\s*/) || [""])[0];
    const ch = before.replace(/\s+$/, "").slice(-1);
    event.preventDefault();
    const extra = ch === ":" ? "    " : "";
    const insert = "\n" + indent + extra;
    editor.value = value.slice(0, start) + insert + value.slice(end);
    editor.selectionStart = editor.selectionEnd = start + insert.length;
    refreshLineNumbers();
    saveEditor();
  }

  /* ---------------- 判题请求与输出 ---------------- */

  async function postJson(url, payload) {
    let res;
    try {
      res = await fetch(url, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
    } catch (e) {
      throw new Error("无法连接本地判题服务，请先运行 node server.js");
    }
    let data;
    try {
      data = await res.json();
    } catch (e) {
      throw new Error("判题服务返回非 JSON 响应（HTTP " + res.status + "）");
    }
    if (!res.ok) throw new Error(data.error || "判题服务错误 HTTP " + res.status);
    return data;
  }

  function setBusy(busy) {
    runBtn.disabled = busy;
    submitBtn.disabled = busy;
    levelSelect.disabled = busy;
  }
  function clearConsole() {
    consoleEl.innerHTML = "";
  }
  function logLine(text, cls) {
    const div = document.createElement("div");
    div.className = "line" + (cls ? " " + cls : "");
    div.textContent = text;
    consoleEl.appendChild(div);
    consoleEl.scrollTop = consoleEl.scrollHeight;
  }
  function printLogs(logs) {
    for (const line of logs || []) logLine("› " + line, "user");
  }
  function printError(msg) {
    logLine("✕ " + msg, "err");
  }
  function printOk(msg) {
    logLine("✓ " + msg, "ok");
  }
  function printInfo(msg) {
    logLine("· " + msg, "info");
  }
  function setRunState(text) {
    runState.textContent = text || "";
  }
  function clearResults() {
    resultsEl.innerHTML = "";
  }

  function updateStarMeter() {
    const got = modeStars(state.mode);
    const max = state.levels.length * 3;
    starTotal.textContent = got + "/" + max;
  }
  function refreshLevelSelect() {
    const cur = state.index;
    levelSelect.innerHTML = state.levels
      .map((lv, i) => {
        const b = bestFor(state.mode, lv.id);
        return `<option value="${i}">${String(i + 1).padStart(2, "0")} · ${esc(lv.name)}${b ? " · " + "★".repeat(b) : ""}</option>`;
      })
      .join("");
    levelSelect.value = String(cur);
  }
  function updateMetrics(level, result) {
    const cards = result
      ? MODE_META[state.mode].resultMetrics(level, result)
      : MODE_META[state.mode].defaultMetrics(level);
    metricsEl.innerHTML = cards
      .map((c) => `<div class="metric ${c.cls || ""}"><b title="${esc(c.value)}">${esc(c.value)}</b><span>${esc(c.label)}</span></div>`)
      .join("");
  }

  function statusClass(result) {
    if (!result || !result.ok) return "fail";
    if ((result.stars || 0) < 2) return "warn";
    return "pass";
  }
  function renderRunCard(level, result) {
    const cls = statusClass(result);
    const stateText = !result.ok ? "未通过" : (result.stars || 0) >= 2 ? "通过" : "完成";
    const cards = MODE_META[state.mode].resultMetrics(level, result).slice(0, 5);
    const grid = cards.map((c) => `<div>${esc(c.label)} <b>${esc(c.value)}</b></div>`).join("");
    const err = result.error ? `<div class="result-error">${esc(result.error)}</div>` : "";
    resultsEl.innerHTML = `
      <div class="result-card ${cls}">
        <div class="result-head"><strong>${esc(level.name)} · 本次运行</strong><span class="status">${stateText}</span></div>
        <div class="result-grid">${grid}</div>
        <div style="margin-top:7px">${starsHtml(result.stars || 0)}</div>
        ${err}
      </div>`;
  }
  function submitMetric(level, result) {
    const m = state.mode;
    if (!result.ok) return result.error || "无效";
    if (m === "bandit") return `奖励 ${result.totalReward}/${result.refReward} · 遗憾 ${fmtNum(result.regret)}`;
    if (m === "snake") return `${result.totalFoods} 食物 / 参考 ${result.expectedFoods}`;
    if (m === "ppo") return `loss ${fmtNum(result.loss)} · err ${fmtErr(result.maxError)}`;
    if (m === "value_iter") return `err ${fmtErr(result.maxError)}${result.reachedGoal ? " · 到达宝箱" : " · 未到达"}`;
    return `err ${fmtErr(result.maxError)}`;
  }
  function renderSubmit(rows, finished) {
    const passed = rows.filter((r) => r.result.ok).length;
    const stars = rows.reduce((s, r) => s + (r.result.stars || 0), 0);
    let html = `<div class="submit-summary"><span>通过 <b>${passed}</b>/<b>${rows.length}</b></span><span>星数 <b>${stars}</b></span>${finished ? "<span>已保存最佳成绩</span>" : "<span>运行中…</span>"}</div>`;
    html += `<table class="submit"><thead><tr><th>关卡</th><th>测试</th><th>结果</th><th>指标</th><th>星</th></tr></thead><tbody>`;
    for (const row of rows) {
      const r = row.result;
      html += `<tr>
        <td>${esc(row.level.name)}</td>
        <td>${esc(row.testName)}</td>
        <td class="${r.ok ? "ok" : "bad"}">${r.ok ? "通过" : "失败"}</td>
        <td>${esc(submitMetric(row.level, r))}</td>
        <td>${r.stars || 0}★</td>
      </tr>`;
    }
    html += `</tbody></table>`;
    if (finished && passed < rows.length) {
      html += `<div class="run-note">提示：隐藏测试会改变数据、顺序或参数，别只针对可见关卡写死。</div>`;
    }
    resultsEl.innerHTML = html;
    resultsEl.scrollTop = resultsEl.scrollHeight;
  }

  function applyRunResult(level, result, logs) {
    state.lastResult = result;
    if (logs && logs.length) printLogs(logs);
    if (result.error) printError(result.error);
    else printOk(MODE_META[state.mode].summary(level, result));
    renderRunCard(level, result);
    updateMetrics(level, result);
    saveBest(state.mode, level.id, result.stars || 0);
    updateStarMeter();
    refreshLevelSelect();
    if (currentLevel()) renderProblem(currentLevel());
    animateResult(level, result);
  }

  async function run() {
    if (state.busy) return;
    if (!currentLevel()) return;
    state.busy = true;
    setBusy(true);
    clearConsole();
    clearResults();
    const level = currentLevel();
    setRunState("Python 运行中…");
    try {
      if (!state.remoteAvailable) throw new Error("需要本地判题服务：请先运行 node server.js");
      const data = await postJson("/api/run", { lang: "python", mode: state.mode, code: editor.value, level });
      const logs = String(data.logs || (data.result && data.result.logs) || "").split("\n").filter(Boolean);
      applyRunResult(level, data.result, logs);
    } catch (e) {
      printError(e && e.message ? e.message : String(e));
    } finally {
      setRunState("");
      state.busy = false;
      setBusy(false);
    }
  }

  async function submit() {
    if (state.busy) return;
    state.busy = true;
    setBusy(true);
    clearConsole();
    clearResults();
    const levels = state.levels;
    const mode = state.mode;
    try {
      if (!state.remoteAvailable) throw new Error("需要本地判题服务：请先运行 node server.js");
      const tests = [];
      for (const lv of levels) {
        tests.push({ name: "可见", level: lv });
        DL.makeVariants(lv).forEach((v, i) => tests.push({ name: "隐藏 " + (i + 1), level: v }));
      }
      setRunState("Python 提交中…");
      const data = await postJson("/api/submit", { lang: "python", mode, code: editor.value, tests });
      const rows = data.rows.map((row) => {
        const actual = levels.find((l) => l.id === row.levelId);
        return { level: actual || { id: row.levelId, name: row.levelName }, testName: row.name, result: row.result };
      });
      printLogs(String(data.logs || "").split("\n").filter(Boolean));
      const passed = rows.filter((r) => r.result.ok).length;
      const totalStars = rows.reduce((s, r) => s + (r.result.stars || 0), 0);
      renderSubmit(rows, true);
      const bestByLevel = new Map();
      for (const row of rows) {
        bestByLevel.set(row.level.id, Math.max(bestByLevel.get(row.level.id) || 0, row.result.stars || 0));
      }
      for (const [id, stars] of bestByLevel) saveBest(mode, id, stars);
      printInfo(`提交完成：${passed}/${rows.length} 个测试通过，本次累计 ${totalStars}★`);
      updateStarMeter();
      refreshLevelSelect();
      if (currentLevel()) renderProblem(currentLevel());
      const cur = rows.find((r) => r.level.id === levels[state.index].id && r.testName === "可见");
      if (cur) {
        state.lastResult = cur.result;
        updateMetrics(cur.level, cur.result);
        animateResult(cur.level, cur.result);
      }
    } catch (e) {
      printError(e && e.message ? e.message : String(e));
    } finally {
      setRunState("");
      state.busy = false;
      setBusy(false);
    }
  }

  /* ---------------- 关卡切换 ---------------- */

  function setMode(mode) {
    if (state.mode === mode && state.levels.length) {
      loadLevel(state.index);
      return;
    }
    stopAnimation();
    state.mode = mode;
    state.levels = LEVELS[mode];
    state.index = 0;
    document.querySelectorAll(".mode-tabs button").forEach((b) => b.classList.toggle("active", b.dataset.mode === mode));
    loadEditorForMode();
    refreshLevelSelect();
    loadLevel(0);
  }
  function loadLevel(index) {
    state.index = index;
    const level = currentLevel();
    if (!level) return;
    stopAnimation();
    state.lastResult = null;
    refreshLevelSelect();
    levelSelect.value = String(index);
    levelPill.textContent = level.difficulty;
    renderProblem(level);
    stageTitle.textContent = MODE_META[state.mode].stage;
    stageSub.textContent = MODE_META[state.mode].stageInfo(level);
    legend.innerHTML = MODE_META[state.mode].legend();
    loadEditorForMode();
    updateMetrics(level, null);
    updateStarMeter();
    clearResults();
    clearConsole();
    printConsoleHint();
    setRunState("");
    playBtn.textContent = "播放";
    drawInitialScene();
  }
  function printConsoleHint() {
    printInfo("Python · Ctrl+Enter 运行 · Ctrl+Shift+Enter 提交 · 由本地 node server.js 判题");
  }

  /* ---------------- 动画控制 ---------------- */

  function stopAnimation() {
    if (state.anim && state.anim.raf) cancelAnimationFrame(state.anim.raf);
    state.anim = null;
    playBtn.textContent = "播放";
  }
  function frameCount(len, cap) {
    return Math.max(1, Math.min(len, cap));
  }
  function frameIndex(frame, len, cap) {
    const mf = frameCount(len, cap);
    if (len <= mf) return Math.max(0, Math.min(len - 1, Math.floor(frame)));
    return Math.max(0, Math.min(len - 1, Math.floor((frame / mf) * len)));
  }
  function animTrace(level, result, mode) {
    if (mode === "bandit") return result && result.trace && result.trace.length ? result.trace : DL.banditReference(level).trace;
    if (mode === "q_update") return result && result.trace && result.trace.length ? result.trace : DL.qUpdateReference(level).trace;
    if (mode === "sarsa") return result && result.trace && result.trace.length ? result.trace : DL.sarsaReference(level).trace;
    if (mode === "snake") return result && result.trace && result.trace.length ? result.trace : DL.snakeReference(level).trace;
    return [];
  }
  function maxFrameFor(level, result) {
    const mode = state.mode;
    if (mode === "bandit" || mode === "q_update" || mode === "sarsa" || mode === "snake") {
      const tr = animTrace(level, result, mode);
      return frameCount(tr.length, mode === "snake" ? 60 : 50);
    }
    if (mode === "value_iter") {
      const path = result && result.path && result.path.length ? result.path : DL.valueIterReference(level).path;
      return Math.max(1, path.length);
    }
    if (mode === "mc_td") return Math.max(1, level.episodes.length);
    if (mode === "reinforce" || mode === "gae") {
      const total = level.episodes.reduce((a, e) => a + e.rewards.length, 0);
      return frameCount(total, 40);
    }
    if (mode === "ppo") return Math.max(1, level.batch.length);
    return 10;
  }
  function animateResult(level, result) {
    stopAnimation();
    const maxFrame = maxFrameFor(level, result);
    state.anim = {
      kind: state.mode,
      level,
      result,
      frame: 0,
      maxFrame,
      playing: true,
      speed: Number(speedInput.value) || 10,
      lastTs: 0,
      raf: 0,
    };
    playBtn.textContent = "暂停";
    drawFrame();
    updateTickLabel();
    state.anim.raf = requestAnimationFrame(animLoop);
  }
  function animLoop(ts) {
    const a = state.anim;
    if (!a) return;
    if (!a.lastTs) a.lastTs = ts;
    const dt = Math.min(0.1, (ts - a.lastTs) / 1000);
    a.lastTs = ts;
    if (a.playing) {
      a.frame = Math.min(a.maxFrame, a.frame + dt * a.speed);
      if (a.frame >= a.maxFrame) {
        a.frame = a.maxFrame;
        a.playing = false;
        playBtn.textContent = "播放";
      }
    }
    drawFrame();
    updateTickLabel();
    if (a.playing) a.raf = requestAnimationFrame(animLoop);
    else a.raf = 0;
  }
  function togglePlay() {
    if (!state.anim) {
      if (state.lastResult) animateResult(currentLevel(), state.lastResult);
      return;
    }
    const a = state.anim;
    if (a.playing) {
      a.playing = false;
      playBtn.textContent = "播放";
      if (a.raf) cancelAnimationFrame(a.raf);
      a.raf = 0;
      drawFrame();
      return;
    }
    if (a.frame >= a.maxFrame) a.frame = 0;
    a.playing = true;
    a.lastTs = 0;
    playBtn.textContent = "暂停";
    a.raf = requestAnimationFrame(animLoop);
  }
  function stepFrame() {
    if (!state.anim) {
      if (state.lastResult) animateResult(currentLevel(), state.lastResult);
      return;
    }
    const a = state.anim;
    a.playing = false;
    playBtn.textContent = "播放";
    if (a.raf) cancelAnimationFrame(a.raf);
    a.raf = 0;
    a.frame = Math.min(a.maxFrame, Math.floor(a.frame + 1e-6) + 1);
    drawFrame();
    updateTickLabel();
  }
  function resetFrame() {
    const a = state.anim;
    if (!a) return;
    a.playing = false;
    playBtn.textContent = "播放";
    if (a.raf) cancelAnimationFrame(a.raf);
    a.raf = 0;
    a.frame = 0;
    drawFrame();
    updateTickLabel();
  }
  function updateTickLabel() {
    const a = state.anim;
    if (!a) {
      $("#tickLabel").textContent = "step 0";
      return;
    }
    const mode = a.kind;
    if (mode === "bandit") {
      const len = animTrace(a.level, a.result, mode).length;
      const idx = frameIndex(a.frame, len, 50);
      $("#tickLabel").textContent = `第 ${idx + 1}/${len} 轮`;
    } else if (mode === "q_update" || mode === "sarsa") {
      const len = animTrace(a.level, a.result, mode).length;
      const idx = frameIndex(a.frame, len, 50);
      $("#tickLabel").textContent = `经验 ${idx + 1}/${len}`;
    } else if (mode === "snake") {
      const len = animTrace(a.level, a.result, mode).length;
      const idx = frameIndex(a.frame, len, 60);
      $("#tickLabel").textContent = `step ${idx + 1}/${len}`;
    } else if (mode === "value_iter") {
      const path = a.result && a.result.path && a.result.path.length ? a.result.path : DL.valueIterReference(a.level).path;
      $("#tickLabel").textContent = `位置 ${Math.min(path.length - 1, Math.floor(a.frame)) + 1}/${path.length}`;
    } else if (mode === "mc_td") {
      $("#tickLabel").textContent = `回合 ${Math.min(a.level.episodes.length, Math.floor(a.frame) + 1)}/${a.level.episodes.length}`;
    } else if (mode === "reinforce" || mode === "gae") {
      const total = a.level.episodes.reduce((acc, e) => acc + e.rewards.length, 0);
      const idx = frameIndex(a.frame, total, 40);
      $("#tickLabel").textContent = `step ${idx + 1}/${total}`;
    } else if (mode === "ppo") {
      $("#tickLabel").textContent = `样本 ${Math.min(a.level.batch.length, Math.floor(a.frame) + 1)}/${a.level.batch.length}`;
    } else $("#tickLabel").textContent = `step ${Math.min(a.maxFrame, Math.floor(a.frame))}/${a.maxFrame}`;
  }

  /* ---------------- Canvas 基础 ---------------- */

  function paintCanvasBg(W, H) {
    const bg = ctx.createRadialGradient(W * 0.5, H * 0.35, 40, W * 0.5, H * 0.5, Math.max(W, H) * 0.8);
    bg.addColorStop(0, "#091129");
    bg.addColorStop(1, "#03050d");
    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, W, H);
  }
  function roundRect(c, x, y, w, h, r) {
    if (w < 2 || h < 2) return;
    const radius = Math.min(r, w / 2, h / 2);
    c.beginPath();
    c.moveTo(x + radius, y);
    c.arcTo(x + w, y, x + w, y + h, radius);
    c.arcTo(x + w, y + h, x, y + h, radius);
    c.arcTo(x, y + h, x, y, radius);
    c.arcTo(x, y, x + w, y, radius);
    c.closePath();
  }
  function hexA(hex, alpha) {
    let h = String(hex).replace("#", "");
    if (h.length === 3) h = h.split("").map((c) => c + c).join("");
    const n = parseInt(h, 16);
    return `rgba(${(n >> 16) & 255}, ${(n >> 8) & 255}, ${n & 255}, ${alpha})`;
  }
  function font() {
    return getComputedStyle(document.body).getPropertyValue("--mono") || "monospace";
  }
  function nowSec() {
    return performance.now() / 1000;
  }
  function heatFill(t) {
    const v = Math.max(0, Math.min(1, t));
    const hue = 215 - v * 165;
    return `hsl(${hue}, 78%, ${12 + v * 40}%)`;
  }
  function drawLineChart(series, x, y, w, h, title) {
    const f = font();
    let lo = Infinity, hi = -Infinity;
    for (const s of series) for (const v of s.vals) {
      if (v < lo) lo = v;
      if (v > hi) hi = v;
    }
    if (!isFinite(lo)) {
      lo = 0;
      hi = 1;
    }
    if (hi - lo < 1e-9) {
      hi = lo + 1;
    }
    ctx.strokeStyle = "rgba(120,150,220,.18)";
    ctx.lineWidth = 1;
    for (let g = 0; g <= 3; g++) {
      const gy = y + (h * g) / 3;
      ctx.beginPath();
      ctx.moveTo(x, gy);
      ctx.lineTo(x + w, gy);
      ctx.stroke();
    }
    ctx.fillStyle = "#8b9cc4";
    ctx.font = `700 10px ${f}`;
    ctx.textAlign = "left";
    ctx.textBaseline = "top";
    ctx.fillText(title, x, y - 14);
    for (const s of series) {
      if (!s.vals.length) continue;
      ctx.save();
      ctx.strokeStyle = s.color;
      ctx.lineWidth = 2;
      ctx.shadowColor = s.color;
      ctx.shadowBlur = 6;
      ctx.beginPath();
      s.vals.forEach((v, i) => {
        const px = x + (s.vals.length === 1 ? w : (w * i) / (s.vals.length - 1));
        const py = y + h - ((v - lo) / (hi - lo)) * h;
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.stroke();
      ctx.restore();
      const last = s.vals[s.vals.length - 1];
      const lx = x + w;
      const ly = y + h - ((last - lo) / (hi - lo)) * h;
      ctx.beginPath();
      ctx.arc(lx, ly, 3.2, 0, Math.PI * 2);
      ctx.fillStyle = s.color;
      ctx.fill();
    }
    ctx.fillStyle = "#5b6c95";
    ctx.font = `9px ${f}`;
    ctx.textAlign = "right";
    ctx.textBaseline = "bottom";
    ctx.fillText(fmtNum(hi), x + w, y + h + 2);
    ctx.textBaseline = "top";
    ctx.fillText(fmtNum(lo), x + w, y + 2);
  }

  function drawGridCells(frameFn) {
    // frameFn(r, c) -> {fill, stroke, lw, fg, text, arrow, arrowColor, dim}
    const R = frameFn.rows, C = frameFn.cols;
    for (let r = 0; r < R; r++) {
      for (let c = 0; c < C; c++) {
        const info = frameFn.cell(r, c);
        const x = frameFn.ox + c * frameFn.size;
        const y = frameFn.oy + r * frameFn.size;
        ctx.save();
        if (info.glow) {
          ctx.shadowColor = info.glow;
          ctx.shadowBlur = 12;
        }
        ctx.fillStyle = info.fill;
        roundRect(ctx, x + 2, y + 2, frameFn.size - 4, frameFn.size - 4, 7);
        ctx.fill();
        ctx.restore();
        ctx.strokeStyle = info.stroke || "rgba(120,150,220,.25)";
        ctx.lineWidth = info.lw || 1;
        roundRect(ctx, x + 2, y + 2, frameFn.size - 4, frameFn.size - 4, 7);
        ctx.stroke();
        if (info.text) {
          ctx.fillStyle = info.fg || "#e6f2ff";
          ctx.font = `700 ${Math.min(13, Math.max(9, frameFn.size * 0.24))}px ${font()}`;
          ctx.textAlign = "center";
          ctx.textBaseline = "middle";
          ctx.fillText(info.text, x + frameFn.size / 2, y + frameFn.size / 2 + (info.sub ? -5 : 0));
          if (info.sub) {
            ctx.fillStyle = "#b7c8e8";
            ctx.font = `9px ${font()}`;
            ctx.fillText(info.sub, x + frameFn.size / 2, y + frameFn.size / 2 + 9);
          }
        }
        if (info.arrow != null && info.arrow >= 0) {
          const d = DL.DIRS[info.arrow];
          const mx = x + frameFn.size / 2;
          const my = y + frameFn.size / 2;
          const len = frameFn.size * 0.26;
          ctx.strokeStyle = info.arrowColor || "rgba(237,243,255,.85)";
          ctx.fillStyle = info.arrowColor || "rgba(237,243,255,.85)";
          ctx.lineWidth = 2;
          ctx.beginPath();
          ctx.moveTo(mx - d[1] * len, my - d[0] * len);
          ctx.lineTo(mx + d[1] * len, my + d[0] * len);
          ctx.stroke();
          ctx.beginPath();
          ctx.moveTo(mx + d[1] * len, my + d[0] * len);
          ctx.lineTo(mx + d[1] * (len - 6) - d[0] * 4, my + d[0] * (len - 6) - d[1] * 4);
          ctx.lineTo(mx + d[1] * (len - 6) + d[0] * 4, my + d[0] * (len - 6) + d[1] * 4);
          ctx.closePath();
          ctx.fill();
        }
      }
    }
  }

  function drawCartpoleScene(x, y, w, h, st, action, active) {
    const sc = Math.min(1.1, Math.max(0.7, h / 170));
    const floorY = y + h * 0.78;
    const cx = x + w / 2 + Math.max(-1, Math.min(1, st[0] / 1.2)) * (w * 0.3);
    ctx.strokeStyle = "rgba(120,150,220,.35)";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(x + 16, floorY);
    ctx.lineTo(x + w - 16, floorY);
    ctx.stroke();
    // ticks
    ctx.strokeStyle = "rgba(120,150,220,.16)";
    ctx.lineWidth = 1;
    for (let i = 0; i <= 8; i++) {
      const tx = x + 16 + ((w - 32) * i) / 8;
      ctx.beginPath();
      ctx.moveTo(tx, floorY - 4);
      ctx.lineTo(tx, floorY + 4);
      ctx.stroke();
    }
    const cw = 58 * sc, ch = 26 * sc;
    ctx.save();
    if (active) {
      ctx.shadowColor = "#45f3ff";
      ctx.shadowBlur = 14;
    }
    const g = ctx.createLinearGradient(cx - cw / 2, floorY - ch, cx + cw / 2, floorY);
    g.addColorStop(0, "#7cf9ff");
    g.addColorStop(0.4, "#3a8cff");
    g.addColorStop(1, "#172c66");
    ctx.fillStyle = g;
    roundRect(ctx, cx - cw / 2, floorY - ch, cw, ch, 6);
    ctx.fill();
    ctx.restore();
    ctx.strokeStyle = "rgba(255,255,255,.45)";
    ctx.lineWidth = 1;
    roundRect(ctx, cx - cw / 2, floorY - ch, cw, ch, 6);
    ctx.stroke();
    // wheels
    for (const dx of [-cw * 0.28, cw * 0.28]) {
      ctx.beginPath();
      ctx.arc(cx + dx, floorY, 6 * sc, 0, Math.PI * 2);
      ctx.fillStyle = "#0a1024";
      ctx.fill();
      ctx.strokeStyle = "#5b6c95";
      ctx.stroke();
    }
    // pole
    const theta = st[2];
    const L = 78 * sc;
    const px = cx + Math.sin(theta) * L;
    const py = floorY - ch - Math.cos(theta) * L;
    ctx.save();
    ctx.shadowColor = Math.abs(theta) > 0.5 ? "#ff5c8a" : "#ffd166";
    ctx.shadowBlur = 10;
    ctx.strokeStyle = Math.abs(theta) > 0.5 ? "#ff8aa8" : "#ffd166";
    ctx.lineWidth = 6;
    ctx.lineCap = "round";
    ctx.beginPath();
    ctx.moveTo(cx, floorY - ch);
    ctx.lineTo(px, py);
    ctx.stroke();
    ctx.restore();
    ctx.beginPath();
    ctx.arc(px, py, 6.5 * sc, 0, Math.PI * 2);
    ctx.fillStyle = "#ffd166";
    ctx.fill();
    ctx.strokeStyle = "#fff4cf";
    ctx.lineWidth = 1.5;
    ctx.stroke();
    // action arrow
    if (action != null) {
      const dir = action === 1 ? 1 : -1;
      const ax = dir > 0 ? cx + cw / 2 + 10 : cx - cw / 2 - 10;
      const ay = floorY - ch * 0.5;
      ctx.save();
      ctx.strokeStyle = action === 1 ? "#ffd166" : "#45f3ff";
      ctx.fillStyle = ctx.strokeStyle;
      ctx.lineWidth = 3;
      ctx.shadowColor = ctx.strokeStyle;
      ctx.shadowBlur = 10;
      ctx.beginPath();
      ctx.moveTo(ax - dir * 10, ay);
      ctx.lineTo(ax + dir * 12, ay);
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(ax + dir * 18, ay);
      ctx.lineTo(ax + dir * 6, ay - 6);
      ctx.lineTo(ax + dir * 6, ay + 6);
      ctx.closePath();
      ctx.fill();
      ctx.restore();
      ctx.fillStyle = action === 1 ? "#ffe3a1" : "#8ff7ff";
      ctx.font = `700 10px ${font()}`;
      ctx.textAlign = "center";
      ctx.textBaseline = "bottom";
      ctx.fillText(action === 1 ? "→ 右推" : "← 左推", ax, ay - 12);
    }
  }

  function resizeCanvas() {
    const rect = canvas.parentElement.getBoundingClientRect();
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const w = Math.max(1, Math.round(rect.width));
    const h = Math.max(1, Math.round(rect.height));
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
    canvas.style.width = w + "px";
    canvas.style.height = h + "px";
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    drawCurrent();
  }
  function drawCurrent() {
    if (state.anim) drawFrame();
    else drawInitialScene();
  }
  function drawInitialScene() {
    const level = currentLevel();
    if (!level) return;
    drawMode(level, null, 0);
  }
  function drawFrame() {
    const a = state.anim;
    if (!a) return;
    drawMode(a.level, a.result, a.frame);
  }
  function drawMode(level, result, frame) {
    if (state.mode === "bandit") drawBandit(level, result, frame);
    else if (state.mode === "value_iter") drawValueIter(level, result, frame);
    else if (state.mode === "q_update") drawQTableMode(level, result, frame, "q_update");
    else if (state.mode === "sarsa") drawQTableMode(level, result, frame, "sarsa");
    else if (state.mode === "mc_td") drawMcTd(level, result, frame);
    else if (state.mode === "reinforce") drawReinforce(level, result, frame);
    else if (state.mode === "gae") drawGae(level, result, frame);
    else if (state.mode === "ppo") drawPpo(level, result, frame);
    else if (state.mode === "snake") drawSnake(level, result, frame);
  }

  /* ---------------- 01 老虎机可视化 ---------------- */

  function drawBandit(level, result, frame) {
    const W = canvas.clientWidth;
    const H = canvas.clientHeight;
    paintCanvasBg(W, H);
    const f = font();
    const trace = animTrace(level, result, "bandit");
    const idx = frameIndex(frame, trace.length, 50);
    const snap = trace[idx];
    if (!snap) return;
    const ref = DL.banditReference(level);
    ctx.fillStyle = "#d2dff5";
    ctx.font = `700 12px ${f}`;
    ctx.textAlign = "left";
    ctx.textBaseline = "top";
    ctx.fillText(`第 ${snap.t + 1}/${level.rounds} 轮 · 累计奖励 ${snap.total} · 遗憾 ${fmtNum(snap.regret)} · ε=${snap.epsilon.toFixed(3)}`, 16, 12);
    ctx.fillStyle = "#6476a0";
    ctx.font = `10px ${f}`;
    ctx.fillText(`参考策略总奖励 ${ref.total} / 理论最优 ${ref.expectedBest.toFixed(0)} · ${level.strategy === "ucb" ? "UCB c=" + level.ucb_c : "ε-greedy"}`, 16, 30);

    const k = level.k;
    const cardH = Math.min(150, Math.max(96, H * 0.34));
    const gap = 10;
    const cardW = Math.min(130, (W - 32 - gap * (k - 1)) / k);
    const totalW = k * cardW + (k - 1) * gap;
    const ox = (W - totalW) / 2;
    const oy = 54;
    for (let i = 0; i < k; i++) {
      const x = ox + i * (cardW + gap);
      const cur = snap.arm === i;
      ctx.save();
      if (cur) {
        ctx.shadowColor = "#45f3ff";
        ctx.shadowBlur = 18;
      }
      const g = ctx.createLinearGradient(x, oy, x, oy + cardH);
      if (cur) {
        g.addColorStop(0, "rgba(69,243,255,.26)");
        g.addColorStop(1, "rgba(12,20,48,.85)");
      } else {
        g.addColorStop(0, "rgba(14,24,54,.85)");
        g.addColorStop(1, "rgba(8,13,32,.85)");
      }
      ctx.fillStyle = g;
      roundRect(ctx, x, oy, cardW, cardH, 10);
      ctx.fill();
      ctx.restore();
      ctx.strokeStyle = cur ? "#45f3ff" : "#1f2f5c";
      ctx.lineWidth = cur ? 1.8 : 1;
      roundRect(ctx, x, oy, cardW, cardH, 10);
      ctx.stroke();
      // machine reels
      const reelW = (cardW - 26) / 3;
      const ry = oy + 12;
      for (let r = 0; r < 3; r++) {
        const rx = x + 10 + r * (reelW + 3);
        ctx.fillStyle = "#050a18";
        roundRect(ctx, rx, ry, reelW, 24, 4);
        ctx.fill();
        ctx.strokeStyle = "rgba(120,150,220,.25)";
        ctx.stroke();
        ctx.fillStyle = cur ? "#ffd166" : "#3a466b";
        ctx.font = `700 11px ${f}`;
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(cur ? ["7", "★", "7"][r] : "•", rx + reelW / 2, ry + 12);
      }
      // estimated mean bar
      const m = snap.means[i];
      const barY = oy + 46;
      const barW = cardW - 20;
      ctx.fillStyle = "#0a1024";
      roundRect(ctx, x + 10, barY, barW, 9, 4);
      ctx.fill();
      if (m > 0) {
        const gb = ctx.createLinearGradient(x + 10, 0, x + 10 + barW, 0);
        gb.addColorStop(0, "#45f3ff");
        gb.addColorStop(1, "#5dffb0");
        ctx.fillStyle = gb;
        roundRect(ctx, x + 10, barY, Math.max(2, barW * Math.min(1, m)), 9, 4);
        ctx.fill();
      }
      ctx.fillStyle = "#d2dff5";
      ctx.font = `700 10.5px ${f}`;
      ctx.textAlign = "left";
      ctx.textBaseline = "top";
      ctx.fillText(`臂 ${i}${cur ? " · 本次拉动" : ""}`, x + 10, oy + 62);
      ctx.fillStyle = "#8b9cc4";
      ctx.font = `9.5px ${f}`;
      ctx.fillText(`拉动 ${snap.counts[i]} 次 · 均值 ${m.toFixed(2)}`, x + 10, oy + 78);
      ctx.fillText(`累计 ${snap.sums[i]} 次奖励`, x + 10, oy + 92);
      if (cur) {
        const pop = 1 + 0.25 * Math.sin(nowSec() * 8);
        ctx.fillStyle = snap.reward ? "#5dffb0" : "#6476a0";
        ctx.font = `800 ${Math.round(14 * pop)}px ${f}`;
        ctx.textAlign = "center";
        ctx.fillText(snap.reward ? "+1" : "+0", x + cardW / 2, oy + cardH - 24);
      }
      if (idx < trace.length - 1 && snap.counts[i] > 0) {
        ctx.fillStyle = "#6476a0";
      }
    }
    // charts
    const chartTop = oy + cardH + 34;
    const chartH = Math.max(60, H - chartTop - 22);
    const chartW = (W - 48) / 2;
    const series = trace.slice(0, idx + 1);
    drawLineChart(
      [{ vals: series.map((s) => s.total), color: "#5dffb0" }],
      ox, chartTop, totalW * 0.48, chartH, "累计奖励"
    );
    drawLineChart(
      [{ vals: series.map((s) => s.regret), color: "#ffd166" }],
      ox + totalW * 0.52, chartTop, totalW * 0.48, chartH, "累计遗憾"
    );
  }

  /* ---------------- 02 价值迭代可视化 ---------------- */

  function drawValueIter(level, result, frame) {
    const W = canvas.clientWidth;
    const H = canvas.clientHeight;
    paintCanvasBg(W, H);
    const f = font();
    const ref = DL.valueIterReference(level);
    const useRes = result && result.ok ? result : null;
    const values = useRes ? result.values : ref.values;
    const policy = useRes ? result.policy : ref.policy;
    const path = result && result.path && result.path.length ? result.path : ref.path;
    const R = level.grid.length, C = level.grid[0].length;
    ctx.fillStyle = "#d2dff5";
    ctx.font = `700 12px ${f}`;
    ctx.textAlign = "left";
    ctx.textBaseline = "top";
    ctx.fillText(`γ=${level.gamma} · 步奖励 ${level.step_reward} · 宝箱 +${level.goal_reward} · 陷阱 ${level.trap_reward} · 起点最优价值 ${fmtNum(ref.startValue)}`, 16, 12);
    let lo = Infinity, hi = -Infinity;
    for (let r = 0; r < R; r++) for (let c = 0; c < C; c++) {
      const ch = level.grid[r][c];
      if (ch === "#" || ch === "G" || ch === "T") continue;
      const v = values[r][c];
      if (v < lo) lo = v;
      if (v > hi) hi = v;
    }
    if (!isFinite(lo)) { lo = 0; hi = 1; }
    if (hi - lo < 1e-9) hi = lo + 1;
    const top = 46;
    const bottom = 26;
    const cell = Math.min((W - 40) / C, (H - top - bottom) / R, 86);
    const ox = (W - cell * C) / 2;
    const oy = top + Math.max(0, (H - top - bottom - cell * R) / 2);
    const pathLen = path.length;
    const pIdx = Math.min(pathLen - 1, Math.max(0, Math.floor(frame)));
    const pathSet = new Map();
    path.forEach((p, i) => pathSet.set(p[0] + "," + p[1], i));
    const gridObj = {
      rows: R,
      cols: C,
      size: cell,
      ox,
      oy,
      cell(r, c) {
        const ch = level.grid[r][c];
        const x = ox + c * cell;
        const y = oy + r * cell;
        const v = values[r][c];
        let fill = heatFill((v - lo) / (hi - lo));
        let stroke = "rgba(120,150,220,.25)";
        let lw = 1;
        let fg = "#e6f2ff";
        let text = "", sub = "", glow = null, arrowColor = null;
        if (ch === "#") {
          fill = "#080d1c";
          text = "";
        } else if (ch === "G") {
          fill = "rgba(255,209,102,.35)";
          stroke = "#ffd166";
          text = "G";
          fg = "#ffe3a1";
        } else if (ch === "T") {
          fill = "rgba(255,92,138,.32)";
          stroke = "#ff5c8a";
          text = "T";
          fg = "#ffc2d2";
        } else {
          if (cell > 36) text = v.toFixed(2);
          if (ch === "S") {
            stroke = "#45f3ff";
            lw = 1.8;
            sub = "起点";
          }
          if (pathSet.has(r + "," + c) && pathSet.get(r + "," + c) <= pIdx) {
            glow = "#5dffb0";
            stroke = "#5dffb0";
            lw = 1.5;
          }
        }
        return { fill, stroke, lw, fg, text, sub, glow, arrow: -1, arrowColor };
      },
    };
    drawGridCells(gridObj);
    // policy arrows on top
    for (let r = 0; r < R; r++) {
      for (let c = 0; c < C; c++) {
        const ch = level.grid[r][c];
        if (ch === "#" || ch === "G" || ch === "T") continue;
        const a = policy[r] && policy[r][c];
        if (!Number.isInteger(a) || a < 0 || a > 3) continue;
        const d = DL.DIRS[a];
        const mx = ox + (c + 0.5) * cell;
        const my = oy + (r + (cell > 36 ? 0.62 : 0.5)) * cell;
        const len = cell * 0.17;
        ctx.strokeStyle = "rgba(237,243,255,.8)";
        ctx.fillStyle = "rgba(237,243,255,.8)";
        ctx.lineWidth = 1.8;
        ctx.beginPath();
        ctx.moveTo(mx - d[1] * len, my - d[0] * len);
        ctx.lineTo(mx + d[1] * len, my + d[0] * len);
        ctx.stroke();
        ctx.beginPath();
        ctx.moveTo(mx + d[1] * (len + 4), my + d[0] * (len + 4));
        ctx.lineTo(mx + d[1] * len - d[0] * 4, my + d[0] * len - d[1] * 4);
        ctx.lineTo(mx + d[1] * len + d[0] * 4, my + d[0] * len + d[1] * 4);
        ctx.closePath();
        ctx.fill();
      }
    }
    // animated path trail + agent
    ctx.save();
    ctx.strokeStyle = "#5dffb0";
    ctx.lineWidth = 3;
    ctx.lineCap = "round";
    ctx.shadowColor = "#5dffb0";
    ctx.shadowBlur = 10;
    ctx.beginPath();
    for (let i = 0; i <= pIdx; i++) {
      const px = ox + (path[i][1] + 0.5) * cell;
      const py = oy + (path[i][0] + 0.5) * cell;
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.stroke();
    ctx.restore();
    const ap = path[pIdx];
    const ax = ox + (ap[1] + 0.5) * cell;
    const ay = oy + (ap[0] + 0.5) * cell;
    const pulse = 1 + 0.18 * Math.sin(nowSec() * 7);
    ctx.save();
    ctx.shadowColor = "#45f3ff";
    ctx.shadowBlur = 18;
    const rg = ctx.createRadialGradient(ax, ay, 1, ax, ay, 12 * pulse);
    rg.addColorStop(0, "#ffffff");
    rg.addColorStop(0.5, "#45f3ff");
    rg.addColorStop(1, "rgba(69,243,255,0)");
    ctx.fillStyle = rg;
    ctx.beginPath();
    ctx.arc(ax, ay, 12 * pulse, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();
    ctx.fillStyle = "#6476a0";
    ctx.font = `10px ${f}`;
    ctx.textAlign = "left";
    ctx.textBaseline = "bottom";
    ctx.fillText(useRes ? (result.reachedGoal ? "你的策略：到达宝箱 ✓" : "你的策略：没有到达宝箱") : "示例/参考：价值热力图 + 最优策略箭头 + 智能体路径", 16, H - 8);
  }

  /* ---------------- 03/04 Q-learning / SARSA 可视化 ---------------- */

  function qTableLayout(level, kind) {
    const rows = level.rows, cols = level.cols;
    const stateOf = (r, c) => r * cols + c;
    const special = new Map();
    if (kind === "q_update") {
      special.set(level.goal, { text: "G", fill: "rgba(255,209,102,.32)", stroke: "#ffd166", fg: "#ffe3a1" });
      for (const h of level.holes || []) special.set(h, { text: "洞", fill: "rgba(255,92,138,.3)", stroke: "#ff5c8a", fg: "#ffc2d2" });
      special.set(0, Object.assign({ text: "S" }, special.get(0) || {}, { fill: "rgba(69,243,255,.2)", stroke: "#45f3ff", fg: "#8ff7ff" }));
    } else {
      special.set(level.goal, { text: "G", fill: "rgba(255,209,102,.32)", stroke: "#ffd166", fg: "#ffe3a1" });
      special.set(level.start, { text: "S", fill: "rgba(69,243,255,.2)", stroke: "#45f3ff", fg: "#8ff7ff" });
      for (const c of level.cliff || []) special.set(c, { text: "崖", fill: "rgba(255,92,138,.32)", stroke: "#ff5c8a", fg: "#ffc2d2" });
    }
    return { rows, cols, stateOf, special };
  }

  function drawQTableMode(level, result, frame, kind) {
    const W = canvas.clientWidth;
    const H = canvas.clientHeight;
    paintCanvasBg(W, H);
    const f = font();
    const trace = animTrace(level, result, kind);
    const idx = frameIndex(frame, trace.length, 50);
    const snap = trace[idx];
    if (!snap) return;
    const ref = kind === "q_update" ? DL.qUpdateReference(level) : DL.sarsaReference(level);
    const finalQ = result && result.ok ? result.Q : result && result.expectedQ ? result.expectedQ : ref.Q;
    const { rows, cols, stateOf, special } = qTableLayout(level, kind);
    let lo = Infinity, hi = -Infinity;
    for (const v of snap.qMax) {
      if (v < lo) lo = v;
      if (v > hi) hi = v;
    }
    if (hi - lo < 1e-9) {
      lo = Math.min(0, lo - 1);
      hi = Math.max(0.01, hi + 1);
    }
    ctx.fillStyle = "#d2dff5";
    ctx.font = `700 12px ${f}`;
    ctx.textAlign = "left";
    ctx.textBaseline = "top";
    const kindLabel = kind === "q_update" ? "Q-learning（off-policy）" : "SARSA（on-policy）";
    ctx.fillText(`${kindLabel} · 经验 ${idx + 1}/${trace.length} · 当前更新状态 s=${snap.s} 动作 ${DL.ACTION_NAMES[snap.a]}`, 16, 12);
    const top = 48;
    const bottomArea = 86;
    const cell = Math.min((W - 32) / cols, (H - top - bottomArea) / rows, 64);
    const ox = (W - cols * cell) / 2;
    const oy = top + Math.max(0, (H - top - bottomArea - rows * cell) / 3);
    const shake = snap.new !== snap.old ? 0.5 + 0.5 * Math.sin(nowSec() * 9) : 0;
    const gridObj = {
      rows, cols, size: cell, ox, oy,
      cell(r, c) {
        const s = stateOf(r, c);
        const sp = special.get(s);
        const v = snap.qMax[s];
        const t = (v - lo) / (hi - lo);
        let fill = sp ? sp.fill : heatFill(t);
        let stroke = sp ? sp.stroke : "rgba(120,150,220,.25)";
        let lw = 1, fg = sp ? sp.fg : "#e6f2ff", text = "", sub = "", glow = null;
        if (sp) text = sp.text;
        else if (cell > 24) text = v.toFixed(2);
        if (s === snap.s) {
          stroke = "#ffd166";
          lw = 2;
          glow = "#ffd166";
        }
        if (s === snap.s2 && snap.s2 !== snap.s) {
          stroke = "#5dffb0";
          lw = 1.8;
        }
        return { fill, stroke, lw, fg, text, sub, glow, arrow: -1 };
      },
    };
    drawGridCells(gridObj);
    // draw transition arrow s -> s2
    const sr = Math.floor(snap.s / cols), sc = snap.s % cols;
    const tr = Math.floor(snap.s2 / cols), tc = snap.s2 % cols;
    const x1 = ox + (sc + 0.5) * cell, y1 = oy + (sr + 0.5) * cell;
    const x2 = ox + (tc + 0.5) * cell, y2 = oy + (tr + 0.5) * cell;
    if (snap.s !== snap.s2) {
      ctx.save();
      ctx.strokeStyle = "rgba(93,255,176,.9)";
      ctx.fillStyle = "#5dffb0";
      ctx.lineWidth = 2;
      ctx.setLineDash([5, 4]);
      ctx.beginPath();
      ctx.moveTo(x1, y1);
      ctx.lineTo(x2, y2);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.restore();
    }
    // info panel
    const py = oy + rows * cell + 12;
    ctx.fillStyle = "#0a1024";
    roundRect(ctx, 16, py, W - 32, Math.min(72, H - py - 10), 8);
    ctx.fill();
    ctx.strokeStyle = "#1f2f5c";
    ctx.lineWidth = 1;
    roundRect(ctx, 16, py, W - 32, Math.min(72, H - py - 10), 8);
    ctx.stroke();
    ctx.fillStyle = "#d2dff5";
    ctx.font = `700 10.5px ${f}`;
    ctx.textAlign = "left";
    ctx.textBaseline = "top";
    const a2txt = kind === "sarsa" ? ` → a2=${snap.a2 >= 0 ? DL.ACTION_NAMES[snap.a2] : "终"}` : "";
    ctx.fillText(`${snap.s} --${DL.ACTION_NAMES[snap.a]}(${snap.r})--> ${snap.s2}${a2txt}${snap.done ? " · done" : ""}`, 26, py + 8);
    ctx.fillStyle = "#8b9cc4";
    ctx.font = `10px ${f}`;
    ctx.fillText(`target = ${snap.target.toFixed(3)}   Q[${snap.s}][${snap.a}]: ${snap.old.toFixed(3)} → ${snap.new.toFixed(3)}${shake > 0.5 ? "  ★ 更新" : ""}`, 26, py + 24);
    ctx.fillStyle = "#5b6c95";
    ctx.fillText(kind === "q_update" ? "target = r + γ·max Q[s2]（off-policy）" : "target = r + γ·Q[s2][a2]（on-policy）", 26, py + 40);
    if (result && !result.ok && result.error) {
      ctx.fillStyle = "#ff8aa8";
      ctx.fillText(result.error.slice(0, 80), 26, py + 54);
    }
  }

  /* ---------------- 05 MC / TD 可视化 ---------------- */

  function drawMcTd(level, result, frame) {
    const W = canvas.clientWidth;
    const H = canvas.clientHeight;
    paintCanvasBg(W, H);
    const f = font();
    const ref = DL.mcTdReference(level);
    const V = result && result.ok ? result.values : ref.values;
    const R = 4, C = 4;
    const holes = new Set(level.holes || [5, 7, 11, 12]);
    let lo = 0, hi = 0;
    for (const v of V) {
      lo = Math.min(lo, v);
      hi = Math.max(hi, v);
    }
    if (hi - lo < 1e-9) hi = lo + 1;
    const epIdx = Math.min(level.episodes.length - 1, Math.max(0, Math.floor(frame)));
    const ep = level.episodes[epIdx];
    ctx.fillStyle = "#d2dff5";
    ctx.font = `700 12px ${f}`;
    ctx.textAlign = "left";
    ctx.textBaseline = "top";
    ctx.fillText(`${level.method.toUpperCase()} 预测 · γ=${level.gamma}${level.method === "td" ? ` · α=${level.alpha} · passes=${level.passes}` : "（首次访问）"} · 回合 ${epIdx + 1}/${level.episodes.length}`, 16, 12);
    const top = 48;
    const bottomArea = 104;
    const cell = Math.min((W - 200) / C, (H - top - bottomArea) / R, 86);
    const ox = Math.max(20, (W - 170 - cell * C) / 2);
    const oy = top + Math.max(0, (H - top - bottomArea - cell * R) / 2);
    const epStates = new Set(ep.states.slice(0, -1));
    const gridObj = {
      rows: R, cols: C, size: cell, ox, oy,
      cell(r, c) {
        const s = r * C + c;
        let fill, stroke = "rgba(120,150,220,.25)", lw = 1, fg = "#e6f2ff", text = "", glow = null;
        if (s === 15) {
          fill = "rgba(255,209,102,.35)";
          stroke = "#ffd166";
          text = "G";
          fg = "#ffe3a1";
        } else if (holes.has(s)) {
          fill = "rgba(255,92,138,.28)";
          stroke = "#ff5c8a";
          text = "洞";
          fg = "#ffc2d2";
        } else {
          fill = heatFill((V[s] - lo) / (hi - lo));
          if (cell > 36) text = V[s].toFixed(2);
          if (epStates.has(s)) {
            stroke = "#ffd166";
            lw = 2;
            glow = "#ffd166";
          }
          if (s === 0) stroke = "#45f3ff";
        }
        return { fill, stroke, lw, fg, text, sub: "", glow, arrow: -1 };
      },
    };
    drawGridCells(gridObj);
    // episode trajectory
    if (ep.states.length > 1) {
      ctx.save();
      ctx.strokeStyle = "#ffd166";
      ctx.lineWidth = 2.5;
      ctx.shadowColor = "#ffd166";
      ctx.shadowBlur = 8;
      ctx.beginPath();
      ep.states.forEach((s, i) => {
        const r = Math.floor(s / C), c = s % C;
        const px = ox + (c + 0.5) * cell;
        const py = oy + (r + 0.5) * cell;
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.stroke();
      ctx.restore();
      const first = ep.states[0], last = ep.states[ep.states.length - 1];
      ctx.fillStyle = "#45f3ff";
      ctx.beginPath();
      ctx.arc(ox + ((first % C) + 0.5) * cell, oy + (Math.floor(first / C) + 0.5) * cell, 5, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = "#ffd166";
      ctx.beginPath();
      ctx.arc(ox + ((last % C) + 0.5) * cell, oy + (Math.floor(last / C) + 0.5) * cell, 5, 0, Math.PI * 2);
      ctx.fill();
    }
    // right panel
    const px = ox + C * cell + 14;
    const pw = W - px - 14;
    if (pw > 80) {
      ctx.fillStyle = "#0a1024";
      roundRect(ctx, px, top, pw, Math.min(150, H - top - bottomArea - 4), 8);
      ctx.fill();
      ctx.strokeStyle = "#1f2f5c";
      ctx.stroke();
      ctx.fillStyle = "#8b9cc4";
      ctx.font = `700 10px ${f}`;
      ctx.textAlign = "left";
      ctx.textBaseline = "top";
      ctx.fillText("当前回合", px + 10, top + 10);
      ctx.fillStyle = "#d2dff5";
      ctx.fillText(`长度 ${ep.rewards.length} 步`, px + 10, top + 26);
      ctx.fillText(`终点报酬 ${ep.rewards[ep.rewards.length - 1]}`, px + 10, top + 42);
      ctx.fillText(`轨迹 ${ep.states.join("→").slice(0, 22)}`, px + 10, top + 58);
      ctx.fillStyle = "#6476a0";
      ctx.fillText(level.method === "mc" ? "MC：用整条回合的 G_t 平均" : "TD：每步用下一步 V 自举", px + 10, top + 80);
    }
    ctx.fillStyle = "#6476a0";
    ctx.font = `10px ${f}`;
    ctx.textAlign = "left";
    ctx.textBaseline = "bottom";
    ctx.fillText(result && result.ok ? `最大误差 ${fmtErr(result.maxError)}` : "示例/参考：冰湖状态价值热力图与回合轨迹", 16, H - 8);
  }

  /* ---------------- 06/07 REINFORCE & GAE 可视化 ---------------- */

  function flattenEpisodes(level) {
    const steps = [];
    level.episodes.forEach((ep, ei) => {
      for (let t = 0; t < ep.rewards.length; t++) {
        steps.push({ ep: ei, t, state: ep.states[t], action: ep.actions ? ep.actions[t] : null, probs: ep.probs ? ep.probs[t] : null, reward: ep.rewards[t], value: ep.values ? ep.values[t] : null, len: ep.rewards.length });
      }
    });
    return steps;
  }

  function drawReinforce(level, result, frame) {
    const W = canvas.clientWidth;
    const H = canvas.clientHeight;
    paintCanvasBg(W, H);
    const f = font();
    const ref = DL.reinforceReference(level);
    const res = result && result.ok ? result : null;
    const returns = res ? result.returns : ref.returns;
    const grad = res ? result.grad : ref.grad;
    const steps = flattenEpisodes(level);
    const idx = frameIndex(frame, steps.length, 40);
    const st = steps[idx];
    if (!st) return;
    const ep = level.episodes[st.ep];
    ctx.fillStyle = "#d2dff5";
    ctx.font = `700 12px ${f}`;
    ctx.textAlign = "left";
    ctx.textBaseline = "top";
    ctx.fillText(`REINFORCE · 回合 ${st.ep + 1}/${level.episodes.length} · step ${st.t + 1}/${st.len} · γ=${level.gamma}${level.baseline ? " · 带基线" : ""}`, 16, 12);
    const sceneW = W * 0.58;
    const sceneH = Math.min(190, H * 0.42);
    drawCartpoleScene(16, 44, sceneW - 16, sceneH, st.state, st.action, true);
    // policy probs panel
    const px = sceneW + 10;
    const pw = W - px - 16;
    if (pw > 60) {
      ctx.fillStyle = "#8b9cc4";
      ctx.font = `700 10px ${f}`;
      ctx.textAlign = "left";
      ctx.fillText("策略概率 π(a|s)", px, 48);
      const probs = st.probs || [0.5, 0.5];
      const barH = 14;
      for (let j = 0; j < probs.length; j++) {
        const y = 68 + j * 34;
        ctx.fillStyle = "#0a1024";
        roundRect(ctx, px, y, pw, barH, 5);
        ctx.fill();
        const col = j === st.action ? "#ffd166" : "#45f3ff";
        ctx.fillStyle = col;
        roundRect(ctx, px, y, Math.max(2, pw * probs[j]), barH, 5);
        ctx.fill();
        ctx.fillStyle = "#d2dff5";
        ctx.font = `9.5px ${f}`;
        ctx.fillText(`a=${j} · ${(probs[j] * 100).toFixed(0)}%${j === st.action ? " ★" : ""}`, px + 2, y + barH + 4);
      }
      ctx.fillStyle = "#5dffb0";
      ctx.font = `700 11px ${f}`;
      ctx.fillText(`G_t = ${returns[st.ep][st.t].toFixed(2)}`, px, 68 + probs.length * 34 + 14);
    }
    // gradient bars
    const gy0 = 44 + sceneH + 26;
    const gh = Math.max(50, Math.min(140, H - gy0 - 48));
    ctx.fillStyle = "#8b9cc4";
    ctx.font = `700 10px ${f}`;
    ctx.textAlign = "left";
    ctx.textBaseline = "top";
    ctx.fillText("策略梯度 grad（所有回合累加）", 16, gy0 - 16);
    const maxAbs = Math.max(0.1, ...grad.map((g) => Math.abs(g)));
    const gw = Math.min(74, (W - 60) / grad.length - 12);
    for (let j = 0; j < grad.length; j++) {
      const gx = 24 + j * (gw + 28);
      const midY = gy0 + gh / 2;
      const bh = Math.max(3, (Math.abs(grad[j]) / maxAbs) * (gh / 2 - 6));
      ctx.save();
      ctx.shadowColor = grad[j] >= 0 ? "#5dffb0" : "#ff5c8a";
      ctx.shadowBlur = 12;
      const gr = ctx.createLinearGradient(0, grad[j] >= 0 ? midY - bh : midY, 0, grad[j] >= 0 ? midY : midY + bh);
      gr.addColorStop(0, grad[j] >= 0 ? "#d8fff0" : "#ffd0dc");
      gr.addColorStop(1, grad[j] >= 0 ? "#5dffb0" : "#ff5c8a");
      ctx.fillStyle = gr;
      if (grad[j] >= 0) roundRect(ctx, gx, midY - bh, gw, bh, 5);
      else roundRect(ctx, gx, midY, gw, bh, 5);
      ctx.fill();
      ctx.restore();
      ctx.fillStyle = "#8b9cc4";
      ctx.font = `9.5px ${f}`;
      ctx.textAlign = "center";
      ctx.textBaseline = "top";
      ctx.fillText(`a=${j}`, gx + gw / 2, gy0 + gh + 4);
      ctx.fillStyle = grad[j] >= 0 ? "#8dffc8" : "#ff9ab4";
      ctx.textBaseline = "bottom";
      ctx.fillText(grad[j].toFixed(2), gx + gw / 2, grad[j] >= 0 ? midY - bh - 2 : midY + bh + 12);
    }
    ctx.textAlign = "left";
    ctx.fillStyle = "#5b6c95";
    ctx.font = `9px ${f}`;
    ctx.fillText(`最大绝对值 ${maxAbs.toFixed(2)}`, 16, gy0 + gh + 6);
    // return curve for current episode
    const cx0 = 24 + grad.length * (gw + 26) + 16;
    const cw = W - cx0 - 18;
    if (cw > 100) {
      const gVals = returns[st.ep];
      drawLineChart([{ vals: gVals.slice(0, st.t + 1), color: "#5dffb0" }], cx0, gy0, cw, gh - 6, "当前回合折扣回报 G_t");
    }
    ctx.fillStyle = "#6476a0";
    ctx.font = `10px ${f}`;
    ctx.textAlign = "left";
    ctx.textBaseline = "bottom";
    ctx.fillText(result && result.ok ? `最大误差 ${fmtErr(result.maxError)}` : "示例/参考：倒立摆轨迹 + 策略概率 + 梯度", 16, H - 8);
  }

  function drawGae(level, result, frame) {
    const W = canvas.clientWidth;
    const H = canvas.clientHeight;
    paintCanvasBg(W, H);
    const f = font();
    const ref = DL.gaeReference(level);
    const res = result && result.ok ? result : null;
    const advs = res ? result.advantages : ref.advantages;
    const rets = res ? result.returns : ref.returns;
    const steps = flattenEpisodes(level);
    const idx = frameIndex(frame, steps.length, 40);
    const st = steps[idx];
    if (!st) return;
    const ep = level.episodes[st.ep];
    ctx.fillStyle = "#d2dff5";
    ctx.font = `700 12px ${f}`;
    ctx.textAlign = "left";
    ctx.textBaseline = "top";
    ctx.fillText(`GAE 优势估计 · 回合 ${st.ep + 1}/${level.episodes.length} · step ${st.t + 1}/${st.len} · γ=${level.gamma} · λ=${level.lam}`, 16, 12);
    const sceneW = W * 0.55;
    const sceneH = Math.min(180, H * 0.4);
    drawCartpoleScene(16, 44, sceneW - 16, sceneH, st.state, null, true);
    // advantages chart for current episode
    const tx0 = sceneW + 10;
    const tw = W - tx0 - 16;
    const adv = advs[st.ep];
    if (tw > 60) {
      ctx.fillStyle = "#8b9cc4";
      ctx.font = `700 10px ${f}`;
      ctx.fillText("当前回合优势 A_t", tx0, 48);
      const maxAbs = Math.max(0.1, ...adv.map((a) => Math.abs(a)));
      const barW = Math.min(22, (tw - 8) / adv.length - 3);
      const mid = 44 + sceneH * 0.52;
      const hMax = sceneH * 0.36;
      for (let t = 0; t < adv.length; t++) {
        const bx = tx0 + t * (barW + 3);
        const bh = Math.max(2, (Math.abs(adv[t]) / maxAbs) * hMax);
        ctx.fillStyle = t === st.t ? "#ffd166" : adv[t] >= 0 ? "#5dffb0" : "#ff5c8a";
        if (adv[t] >= 0) roundRect(ctx, bx, mid - bh, barW, bh, 3);
        else roundRect(ctx, bx, mid, barW, bh, 3);
        ctx.fill();
      }
      ctx.fillStyle = "#8b9cc4";
      ctx.font = `9px ${f}`;
      ctx.textAlign = "center";
      ctx.fillText(`A_${st.t} = ${adv[st.t].toFixed(2)}`, tx0 + tw / 2, 44 + sceneH + 2);
    }
    // curves: value & return for current episode
    const cy0 = 44 + sceneH + 40;
    const ch = Math.max(50, H - cy0 - 44);
    const half = (W - 48) / 2;
    drawLineChart(
      [{ vals: ep.values.slice(0, st.t + 1), color: "#45f3ff" }, { vals: rets[st.ep].slice(0, st.t + 1), color: "#ffd166" }],
      24, cy0, half, ch - 8, "V(s) 蓝 / return 金"
    );
    const deltaTxt = `δ_t = r + γ·V_{t+1} - V_t`;
    ctx.fillStyle = "#8b9cc4";
    ctx.font = `10px ${f}`;
    ctx.textAlign = "left";
    ctx.textBaseline = "top";
    ctx.fillText(deltaTxt, 40 + half, cy0 + 4);
    ctx.fillText(`A_t = ${adv[st.t].toFixed(3)}`, 40 + half, cy0 + 22);
    ctx.fillText(`return_t = ${rets[st.ep][st.t].toFixed(3)}`, 40 + half, cy0 + 40);
    ctx.fillStyle = "#6476a0";
    ctx.textAlign = "left";
    ctx.textBaseline = "bottom";
    ctx.fillText(result && result.ok ? `最大误差 ${fmtErr(result.maxError)}` : "示例/参考：优势柱状图 + value / return 曲线", 16, H - 8);
  }

  /* ---------------- 08 PPO 可视化 ---------------- */

  function drawPpo(level, result, frame) {
    const W = canvas.clientWidth;
    const H = canvas.clientHeight;
    paintCanvasBg(W, H);
    const f = font();
    const ref = DL.ppoReference(level);
    const res = result && result.ok ? result : null;
    const ratios = res ? result.ratios : ref.ratios;
    const surrogates = res ? result.surrogates : ref.surrogates;
    const clipped = res ? result.clipped : ref.clipped;
    const entropies = res ? result.entropies : ref.entropies;
    const loss = res ? result.loss : ref.loss;
    const n = level.batch.length;
    const idx = Math.min(n - 1, Math.max(0, Math.floor(frame)));
    const item = level.batch[idx];
    ctx.fillStyle = "#d2dff5";
    ctx.font = `700 12px ${f}`;
    ctx.textAlign = "left";
    ctx.textBaseline = "top";
    ctx.fillText(`PPO 裁剪目标 · 样本 ${idx + 1}/${n} · clip_eps=${level.clip_eps} · ent_coef=${level.ent_coef} · loss=${fmtNum(loss)}`, 16, 12);
    // left: probability comparison
    const leftW = Math.min(W * 0.48, 250);
    const top = 52;
    ctx.fillStyle = "#8b9cc4";
    ctx.font = `700 10px ${f}`;
    ctx.fillText("旧策略（蓝） vs 新策略（金）概率", 20, top);
    const nA = item.old_probs.length;
    const rowH = Math.min(46, (H * 0.42) / nA);
    for (let j = 0; j < nA; j++) {
      const y = top + 16 + j * rowH;
      const maxP = Math.max(...item.old_probs, ...item.new_probs, 0.01);
      const bw = leftW - 50;
      ctx.fillStyle = j === item.action ? "#ffd166" : "#6476a0";
      ctx.font = `700 10px ${f}`;
      ctx.fillText(`a=${j}${j === item.action ? " ★" : ""}`, 20, y + 4);
      ctx.fillStyle = "#0a1024";
      roundRect(ctx, 52, y, bw, 8, 4);
      ctx.fill();
      ctx.fillStyle = "#45f3ff";
      roundRect(ctx, 52, y, Math.max(2, bw * (item.old_probs[j] / maxP)), 8, 4);
      ctx.fill();
      ctx.fillStyle = "#0a1024";
      roundRect(ctx, 52, y + 13, bw, 8, 4);
      ctx.fill();
      ctx.fillStyle = "#ffd166";
      roundRect(ctx, 52, y + 13, Math.max(2, bw * (item.new_probs[j] / maxP)), 8, 4);
      ctx.fill();
      ctx.fillStyle = "#8b9cc4";
      ctx.font = `9px ${f}`;
      ctx.fillText(`${item.old_probs[j].toFixed(3)} → ${item.new_probs[j].toFixed(3)}`, 52, y + 24);
    }
    // right: ratio gauge
    const gx = leftW + 24;
    const gw = W - gx - 22;
    if (gw > 80) {
      const gy = top + 26;
      const eps = level.clip_eps;
      let lo = Math.min(0.6, 1 - eps - 0.2, ...ratios.map((r) => r - 0.15));
      let hi = Math.max(1.4, 1 + eps + 0.2, ...ratios.map((r) => r + 0.15));
      const mapX = (v) => gx + ((v - lo) / (hi - lo)) * gw;
      ctx.fillStyle = "rgba(93,255,176,.16)";
      ctx.fillRect(mapX(1 - eps), gy - 8, mapX(1 + eps) - mapX(1 - eps), 26);
      ctx.strokeStyle = "rgba(93,255,176,.7)";
      ctx.strokeRect(mapX(1 - eps), gy - 8, mapX(1 + eps) - mapX(1 - eps), 26);
      ctx.strokeStyle = "#5b6c95";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(gx, gy + 5);
      ctx.lineTo(gx + gw, gy + 5);
      ctx.stroke();
      ctx.fillStyle = "#8b9cc4";
      ctx.font = `9px ${f}`;
      ctx.textAlign = "center";
      ctx.fillText(`1-ε=${(1 - eps).toFixed(2)}`, mapX(1 - eps), gy + 22);
      ctx.fillText(`1+ε=${(1 + eps).toFixed(2)}`, mapX(1 + eps), gy + 22);
      ctx.textAlign = "left";
      ctx.fillStyle = "#8b9cc4";
      ctx.font = `700 10px ${f}`;
      ctx.fillText("裁剪带与 ratio", gx, top);
      // all sample dots
      for (let i = 0; i < n; i++) {
        const rx = mapX(ratios[i]);
        ctx.fillStyle = clipped[i] ? "#ff5c8a" : "#45f3ff";
        ctx.globalAlpha = i === idx ? 1 : 0.35;
        ctx.beginPath();
        ctx.arc(rx, gy + 5, i === idx ? 6 : 3.5, 0, Math.PI * 2);
        ctx.fill();
        ctx.globalAlpha = 1;
      }
      ctx.fillStyle = clipped[idx] ? "#ff5c8a" : "#45f3ff";
      ctx.font = `700 11px ${f}`;
      ctx.fillText(`ratio = ${ratios[idx].toFixed(3)}${clipped[idx] ? " · 裁剪生效" : " · 未裁剪"}`, gx, gy + 36);
    }
    // bottom: surrogate bars for all samples + details
    const by = top + 16 + nA * rowH + 28;
    const bh0 = Math.max(60, H - by - 66);
    ctx.fillStyle = "#8b9cc4";
    ctx.font = `700 10px ${f}`;
    ctx.fillText("各样本 surrogate = min(r·A, clip(r)·A)（金 = 当前）", 20, by - 16);
    const maxAbs = Math.max(0.05, ...surrogates.map((s) => Math.abs(s)));
    const bw = Math.min(46, (W - 60) / n - 6);
    const midY = by + bh0 / 2;
    for (let i = 0; i < n; i++) {
      const bx = 24 + i * ((W - 60) / n);
      const h = Math.max(2, (Math.abs(surrogates[i]) / maxAbs) * (bh0 / 2 - 4));
      ctx.fillStyle = i === idx ? "#ffd166" : surrogates[i] >= 0 ? "#5dffb0" : "#ff5c8a";
      if (surrogates[i] >= 0) roundRect(ctx, bx, midY - h, bw, h, 4);
      else roundRect(ctx, bx, midY, bw, h, 4);
      ctx.fill();
      if (clipped[i]) {
        ctx.strokeStyle = "#ff5c8a";
        ctx.lineWidth = 1.5;
        ctx.strokeRect(bx - 2, i === idx ? midY - h - 2 : midY + h + 2, bw + 4, 1);
      }
    }
    ctx.fillStyle = "#8b9cc4";
    ctx.font = `10px ${f}`;
    ctx.textAlign = "left";
    ctx.textBaseline = "bottom";
    ctx.fillText(`A=${item.advantage.toFixed(3)} · surrogate=${surrogates[idx].toFixed(3)} · entropy=${entropies[idx].toFixed(3)}${clipped[idx] ? " · 被裁剪" : ""}`, 16, H - 30);
    ctx.fillStyle = "#6476a0";
    ctx.fillText(`loss = -mean(surrogate) - ent_coef·mean(entropy) = ${loss.toFixed(4)}`, 16, H - 12);
  }

  /* ---------------- 09 贪吃蛇可视化 ---------------- */

  function drawSnake(level, result, frame) {
    const W = canvas.clientWidth;
    const H = canvas.clientHeight;
    paintCanvasBg(W, H);
    const f = font();
    const trace = animTrace(level, result, "snake");
    const idx = frameIndex(frame, trace.length, 60);
    const snap = trace[idx];
    if (!snap) return;
    ctx.fillStyle = "#d2dff5";
    ctx.font = `700 12px ${f}`;
    ctx.textAlign = "left";
    ctx.textBaseline = "top";
    const actTxt = snap.action != null ? ` · 动作 ${DL.ACTION_NAMES[snap.action]}` : "";
    ctx.fillText(`第 ${snap.game + 1}/${level.seeds.length} 局 · step ${snap.step}/${snap.max_steps} · 食物 ${snap.foods}${actTxt}${snap.ate ? " · 吃到!" : ""}${snap.dead ? " · 撞了" : ""}`, 16, 12);
    if (result && result.ok) {
      ctx.fillStyle = "#8b9cc4";
      ctx.font = `10px ${f}`;
      ctx.fillText(`累计食物 ${result.totalFoods} / 参考 ${result.expectedFoods}`, 16, 30);
    }
    const top = 46;
    const bottom = 30;
    const cell = Math.min((W - 32) / snap.cols, (H - top - bottom) / snap.rows, 52);
    const ox = (W - cell * snap.cols) / 2;
    const oy = top + Math.max(0, (H - top - bottom - cell * snap.rows) / 2);
    // board background
    ctx.fillStyle = "#070c1d";
    roundRect(ctx, ox - 6, oy - 6, cell * snap.cols + 12, cell * snap.rows + 12, 10);
    ctx.fill();
    ctx.strokeStyle = "#1f2f5c";
    ctx.lineWidth = 1;
    roundRect(ctx, ox - 6, oy - 6, cell * snap.cols + 12, cell * snap.rows + 12, 10);
    ctx.stroke();
    for (let r = 0; r < snap.rows; r++) {
      for (let c = 0; c < snap.cols; c++) {
        ctx.fillStyle = (r + c) % 2 === 0 ? "rgba(16,26,58,.65)" : "rgba(10,16,38,.65)";
        ctx.fillRect(ox + c * cell + 1, oy + r * cell + 1, cell - 2, cell - 2);
      }
    }
    // obstacles
    for (const o of snap.obstacles || []) {
      const x = ox + o[1] * cell, y = oy + o[0] * cell;
      ctx.fillStyle = "rgba(255,92,138,.28)";
      roundRect(ctx, x + 3, y + 3, cell - 6, cell - 6, 5);
      ctx.fill();
      ctx.strokeStyle = "rgba(255,92,138,.65)";
      ctx.stroke();
    }
    // food
    if (snap.food) {
      const fx = ox + (snap.food[1] + 0.5) * cell;
      const fy = oy + (snap.food[0] + 0.5) * cell;
      const pulse = 1 + 0.12 * Math.sin(nowSec() * 6);
      ctx.save();
      ctx.shadowColor = "#ffd166";
      ctx.shadowBlur = 14;
      const g = ctx.createRadialGradient(fx - 3, fy - 3, 1, fx, fy, cell * 0.34 * pulse);
      g.addColorStop(0, "#fff6d6");
      g.addColorStop(0.5, "#ffd166");
      g.addColorStop(1, "#ff8a3d");
      ctx.fillStyle = g;
      ctx.beginPath();
      ctx.arc(fx, fy, cell * 0.3 * pulse, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
    }
    // snake body
    const snake = snap.snake;
    for (let i = snake.length - 1; i >= 0; i--) {
      const [r, c] = snake[i];
      const x = ox + c * cell, y = oy + r * cell;
      const t = snake.length <= 1 ? 0 : i / (snake.length - 1);
      const col = i === 0 ? "#ffd166" : `hsl(${190 + t * 110}, 82%, ${62 - t * 18}%)`;
      ctx.save();
      if (i === 0 || i === snake.length - 1) {
        ctx.shadowColor = i === 0 ? "#ffd166" : "#a78bfa";
        ctx.shadowBlur = 10;
      }
      ctx.fillStyle = col;
      const pad = i === 0 ? 3 : 4;
      roundRect(ctx, x + pad, y + pad, cell - pad * 2, cell - pad * 2, i === 0 ? 8 : 6);
      ctx.fill();
      ctx.restore();
    }
    // head eyes
    const [hr, hc] = snake[0];
    const hx = ox + (hc + 0.5) * cell, hy = oy + (hr + 0.5) * cell;
    const d = DL.DIRS[snap.direction];
    const eyeOff = cell * 0.16;
    const perp = [-d[0], d[1]];
    for (const sgn of [-1, 1]) {
      ctx.beginPath();
      ctx.arc(hx + d[1] * eyeOff + perp[1] * sgn * eyeOff * 0.7, hy + d[0] * eyeOff + perp[0] * sgn * eyeOff * 0.7, Math.max(1.8, cell * 0.07), 0, Math.PI * 2);
      ctx.fillStyle = "#07111d";
      ctx.fill();
    }
    if (snap.dead) {
      ctx.fillStyle = "rgba(255,92,138,.28)";
      roundRect(ctx, ox - 6, oy - 6, cell * snap.cols + 12, cell * snap.rows + 12, 10);
      ctx.fill();
      ctx.fillStyle = "#ff8aa8";
      ctx.font = `800 16px ${f}`;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText("撞 了", ox + (cell * snap.cols) / 2, oy + (cell * snap.rows) / 2);
    }
    ctx.fillStyle = "#6476a0";
    ctx.font = `10px ${f}`;
    ctx.textAlign = "left";
    ctx.textBaseline = "bottom";
    ctx.fillText(result && result.ok ? `累计吃到 ${result.totalFoods} 个食物` : "示例/参考：BFS 找食物 + flood fill 安全评估", 16, H - 8);
  }

  /* ---------------- 事件绑定与启动 ---------------- */

  async function checkHealth() {
    try {
      const r = await fetch("/api/health", { cache: "no-store" });
      if (!r.ok) throw new Error();
      const h = await r.json();
      state.remoteAvailable = !!h.python;
      if (!h.python) printError("未检测到 Python：请确认 python 可用后重启 node server.js");
      else printInfo("判题服务就绪：Python");
    } catch (e) {
      state.remoteAvailable = false;
      printError("未检测到本地判题服务：请先运行 node server.js");
    }
  }

  function bindEvents() {
    document.querySelectorAll(".mode-tabs button").forEach((btn) => {
      btn.addEventListener("click", () => setMode(btn.dataset.mode));
    });
    problemBody.addEventListener("click", (e) => {
      const btn = e.target.closest("[data-goto]");
      if (btn) setMode(btn.dataset.goto);
    });
    levelSelect.addEventListener("change", () => loadLevel(Number(levelSelect.value)));
    runBtn.addEventListener("click", run);
    submitBtn.addEventListener("click", submit);
    $("#resetCodeBtn").addEventListener("click", resetTemplate);
    $("#exampleBtn").addEventListener("click", loadExample);
    playBtn.addEventListener("click", togglePlay);
    $("#stepBtn").addEventListener("click", stepFrame);
    $("#resetBtn").addEventListener("click", resetFrame);
    speedInput.addEventListener("input", () => {
      if (state.anim) state.anim.speed = Number(speedInput.value) || 10;
    });
    editor.addEventListener("input", () => {
      refreshLineNumbers();
      saveEditor();
    });
    editor.addEventListener("scroll", () => {
      lineNumbers.scrollTop = editor.scrollTop;
    });
    editor.addEventListener("keydown", (event) => {
      if (event.key === "Tab") handleTab(event);
      else if (event.key === "Enter") handleEnter(event);
      if ((event.ctrlKey || event.metaKey) && event.key === "Enter") {
        event.preventDefault();
        if (event.shiftKey) submit();
        else run();
      }
    });
    window.addEventListener("keydown", (event) => {
      if ((event.ctrlKey || event.metaKey) && event.key === "Enter") {
        if (document.activeElement === editor) return;
        event.preventDefault();
        if (event.shiftKey) submit();
        else run();
      }
    });
    const ro = new ResizeObserver(() => resizeCanvas());
    ro.observe(canvas.parentElement);
    window.addEventListener("resize", resizeCanvas);
  }

  function boot() {
    bindEvents();
    state.levels = LEVELS.bandit;
    loadEditorForMode();
    refreshLevelSelect();
    loadLevel(0);
    resizeCanvas();
    checkHealth();
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", boot);
  else boot();
})();
