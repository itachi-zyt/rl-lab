/* RL 游戏实验室 · 关卡定义 */
(function (root) {
  "use strict";

  const DIRS = [[-1, 0], [0, 1], [1, 0], [0, -1]];

  function mulberry32(seed) {
    let a = seed >>> 0;
    return function () {
      a |= 0;
      a = (a + 0x6d2b79f5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function softmax(arr) {
    const m = Math.max(...arr);
    const exps = arr.map((v) => Math.exp(v - m));
    const s = exps.reduce((a, b) => a + b, 0);
    return exps.map((e) => e / s);
  }

  /* ---------------- 01 多臂老虎机 ---------------- */

  const banditLevels = [
    {
      id: "bandit-1", mode: "bandit", name: "ε-greedy 入门", difficulty: "入门",
      k: 4, probs: [0.25, 0.5, 0.65, 0.4], rounds: 120,
      strategy: "eps_greedy", epsilon: 0.1, eps_decay: 1, eps_min: 0, ucb_c: 0, seed: 11,
      desc: "右侧 4 台老虎机有未知的中奖概率。每一轮引擎把当前统计（每个臂被拉次数 counts、累计奖励 sums、平均奖励 means、当前 epsilon、两个固定随机数 u1/u2）交给你的 policy(state)，你返回要拉动的臂编号 0..k-1。用 ε-greedy：u1 < epsilon 时按 u2 随机探索（int(u2 * k)），否则选当前平均奖励最高的臂；没拉过的臂优先试一次。",
      hint: "先把所有 counts[i]==0 的臂依次拉一遍；之后 means[i] = sums[i]/counts[i]。",
    },
    {
      id: "bandit-2", mode: "bandit", name: "衰减 ε", difficulty: "简单",
      k: 4, probs: [0.2, 0.45, 0.7, 0.35], rounds: 180,
      strategy: "eps_greedy", epsilon: 0.5, eps_decay: 0.97, eps_min: 0.02, ucb_c: 0, seed: 22,
      desc: "epsilon 会随轮数按 decay 指数衰减（state['epsilon'] 已经算好）。前期多探索、后期多利用。",
      hint: "直接使用 state['epsilon']，不用自己算衰减。",
    },
    {
      id: "bandit-3", mode: "bandit", name: "UCB 上置信界", difficulty: "中等",
      k: 5, probs: [0.3, 0.55, 0.4, 0.25, 0.6], rounds: 200,
      strategy: "ucb", epsilon: 0.1, eps_decay: 1, eps_min: 0, ucb_c: 1.5, seed: 33,
      desc: "策略字段 strategy='ucb'。每个臂的置信上界 = means[i] + ucb_c * sqrt(ln(t+1) / counts[i])（t 为 state['t']）。返回上界最大的臂；counts[i]==0 的臂优先。",
      hint: "UCB 不依赖 u1/u2 随机数；再确认 log 用的是 t+1。",
    },
    {
      id: "bandit-4", mode: "bandit", name: "微弱差异", difficulty: "困难",
      k: 4, probs: [0.48, 0.52, 0.5, 0.45], rounds: 400,
      strategy: "ucb", epsilon: 0.1, eps_decay: 1, eps_min: 0, ucb_c: 1.0, seed: 44,
      desc: "四个臂的中奖率非常接近（0.45~0.52），需要靠 UCB 持续平衡探索与利用，400 轮内尽量多拿奖励。",
      hint: "按公式实现 UCB 即可；隐藏测试会改变臂的概率顺序和数值。",
    },
  ];

  /* ---------------- 02 价值迭代 ---------------- */

  const valueIterLevels = [
    {
      id: "value_iter-1", mode: "value_iter", name: "寻宝迷宫入门", difficulty: "入门",
      grid: ["S....", ".##..", "....#", "#....", "T...G"],
      gamma: 0.9, step_reward: -0.04, goal_reward: 1.0, trap_reward: -1.0,
      desc: "格子中 S 是起点、G 是宝箱（奖励 goal_reward）、T 是陷阱（奖励 trap_reward）、# 是墙、. 是空地。动作 0=上、1=右、2=下、3=左；撞墙或越界会留在原地。终点/陷阱是终止状态，其 V 记为 0；进入终点获得 goal_reward，进入陷阱获得 trap_reward，其他移动获得 step_reward。用价值迭代求最优 V，并给出每个非终止格子的最优动作，返回 {values, policy}。",
      hint: "先令 V 全 0；反复做同步 Bellman 更新 V(s)=max_a [ r + gamma * V(s') ]（s' 为终止格时 V=0），直到变化很小。",
    },
    {
      id: "value_iter-2", mode: "value_iter", name: "绕开陷阱", difficulty: "简单",
      grid: ["S..#..", ".#..#.", "..#...", "....#.", "#.#...", "T....G"],
      gamma: 0.95, step_reward: -0.05, goal_reward: 2.0, trap_reward: -1.0,
      desc: "6×6 迷宫，宝箱奖励 2。用同样的价值迭代公式求解。",
      hint: "policy 可以复用收敛后的 V：对每个格子取使 r + gamma*V(s') 最大的动作。",
    },
    {
      id: "value_iter-3", mode: "value_iter", name: "双陷阱走廊", difficulty: "中等",
      grid: ["S...T..", ".##.#..", "..#....", "#...#.#", "....#..", ".#.....", "T....#G"],
      gamma: 0.9, step_reward: -0.08, goal_reward: 3.0, trap_reward: -2.0,
      desc: "7×7 迷宫有多个陷阱。步数惩罚更大，最优策略会尽量走短路径。",
      hint: "同步或异步迭代收敛到的都是同一个最优 V，误差在 1e-3 内即可拿 3★。",
    },
    {
      id: "value_iter-4", mode: "value_iter", name: "八乘八大迷宫", difficulty: "困难",
      grid: ["S...#...", ".#..#.#.", ".#....#.", "...#....", "#....#..", "..#..#..", "T...#...", "T......G"],
      gamma: 0.97, step_reward: -0.06, goal_reward: 4.0, trap_reward: -2.0,
      desc: "8×8、gamma=0.97。注意可读性和收敛阈值：值函数需要迭代更多轮才能稳定到 1e-3 以内。",
      hint: "如果循环次数不够，长路径格子的误差会偏大；阈值设到 1e-6 或直接迭代固定 1000 轮以上。",
    },
  ];

  /* ---------------- 03 Q-learning / 04 SARSA ---------------- */

  const FROZEN_HOLES = new Set([5, 7, 11, 12]);
  const FROZEN_DIST = (function () {
    const dist = new Array(16).fill(Infinity);
    dist[15] = 0;
    const q = [15];
    let qi = 0;
    while (qi < q.length) {
      const cur = q[qi++];
      const r = Math.floor(cur / 4), c = cur % 4;
      for (let a = 0; a < 4; a++) {
        const nr = r + DIRS[a][0], nc = c + DIRS[a][1];
        if (nr < 0 || nr >= 4 || nc < 0 || nc >= 4) continue;
        const s2 = nr * 4 + nc;
        if (FROZEN_HOLES.has(s2)) continue;
        if (dist[s2] > dist[cur] + 1) {
          dist[s2] = dist[cur] + 1;
          q.push(s2);
        }
      }
    }
    return dist;
  })();

  function frozenIntendedDir(rng, s) {
    const r = Math.floor(s / 4), c = s % 4;
    const closer = [], other = [];
    for (let a = 0; a < 4; a++) {
      const nr = r + DIRS[a][0], nc = c + DIRS[a][1];
      if (nr < 0 || nr >= 4 || nc < 0 || nc >= 4) continue;
      const s2 = nr * 4 + nc;
      if (FROZEN_HOLES.has(s2)) continue;
      if (FROZEN_DIST[s2] === FROZEN_DIST[s] - 1) closer.push(a);
      else if (isFinite(FROZEN_DIST[s2])) other.push(a);
    }
    const pool = rng() < 0.7 && closer.length ? closer : other.length ? other : closer;
    if (!pool.length) return Math.floor(rng() * 4);
    return pool[Math.floor(rng() * pool.length)];
  }

  function makeFrozenTransitions(seed, count) {
    const rng = mulberry32(seed);
    const holes = new Set([5, 7, 11, 12]);
    const transitions = [];
    let s = 0;
    while (transitions.length < count) {
      const r = Math.floor(s / 4), c = s % 4;
      const a = frozenIntendedDir(rng, s);
      const dir = rng() < 0.72 ? a : Math.floor(rng() * 4);
      let nr = r + DIRS[dir][0], nc = c + DIRS[dir][1];
      if (nr < 0 || nr >= 4 || nc < 0 || nc >= 4) {
        nr = r;
        nc = c;
      }
      const s2 = nr * 4 + nc;
      let reward = 0, done = false;
      if (s2 === 15) {
        reward = 1;
        done = true;
      } else if (holes.has(s2)) {
        done = true;
      }
      transitions.push({ s, a, r: reward, s2, done });
      s = done ? 0 : s2;
    }
    return transitions;
  }

  function makeCliffTransitions(seed, count) {
    const rng = mulberry32(seed);
    const rows = 4, cols = 12;
    const START = 36, GOAL = 47;
    const isCliff = (s) => s >= 37 && s <= 46;
    const raw = [];
    let s = START;
    while (raw.length < count + 1) {
      const r = Math.floor(s / cols), c = s % cols;
      let intended;
      if (c === cols - 1) intended = 2;
      else if (r === rows - 1) intended = 0;
      else intended = 1;
      const a = rng() < 0.82 ? intended : Math.floor(rng() * 4);
      let nr = r + DIRS[a][0], nc = c + DIRS[a][1];
      if (nr < 0 || nr >= rows || nc < 0 || nc >= cols) {
        nr = r;
        nc = c;
      }
      let s2 = nr * cols + nc;
      let reward = -1, done = false;
      if (isCliff(s2)) {
        reward = -100;
        s2 = START;
      } else if (s2 === GOAL) {
        done = true;
      }
      raw.push({ s, a, r: reward, s2, done });
      s = done ? START : s2;
    }
    const out = [];
    for (let i = 0; i < count; i++) {
      const tr = raw[i];
      out.push({
        s: tr.s, a: tr.a, r: tr.r, s2: tr.s2, done: tr.done,
        a2: tr.done ? -1 : raw[i + 1].a,
      });
    }
    return out;
  }

  function zerosMat(rows, cols) {
    return Array.from({ length: rows }, () => new Array(cols).fill(0));
  }

  const qUpdateLevels = [
    {
      id: "q_update-1", mode: "q_update", name: "Q-learning 第一步", difficulty: "入门",
      n_states: 16, n_actions: 4, alpha: 0.5, gamma: 0.9,
      Q0: zerosMat(16, 4), transitions: makeFrozenTransitions(803, 12),
      rows: 4, cols: 4, holes: [5, 7, 11, 12], goal: 15,
      desc: "冰湖 FrozenLake：4×4 格子，0 是起点，15 是终点，5/7/11/12 是洞。下面给你一段按时间顺序排列的经验 transitions = [{s, a, r, s2, done}, ...]。按顺序对每条经验做 Q-learning（off-policy）更新：target = r + (0 if done else gamma * max(Q[s2]))，Q[s][a] += alpha * (target - Q[s][a])。返回更新后的 Q 表（16×4 的嵌套列表）。",
      hint: "注意 target 里的 max(Q[s2]) 用当前（已更新过前面经验的）Q 表计算。",
    },
    {
      id: "q_update-2", mode: "q_update", name: "更多经验", difficulty: "简单",
      n_states: 16, n_actions: 4, alpha: 0.2, gamma: 0.9,
      Q0: zerosMat(16, 4), transitions: makeFrozenTransitions(801, 30),
      rows: 4, cols: 4, holes: [5, 7, 11, 12], goal: 15,
      desc: "30 条经验、alpha=0.2。按同样的 Q-learning 更新规则依次处理。",
      hint: "不要不小心把 Q-learning 写成 SARSA——这里 target 用的是 max(Q[s2])。",
    },
    {
      id: "q_update-3", mode: "q_update", name: "折扣与终止", difficulty: "中等",
      n_states: 16, n_actions: 4, alpha: 0.1, gamma: 0.95,
      Q0: zerosMat(16, 4), transitions: makeFrozenTransitions(802, 50),
      rows: 4, cols: 4, holes: [5, 7, 11, 12], goal: 15,
      desc: "50 条经验、gamma=0.95、alpha=0.1。注意 done=True 的经验不做 bootstrap。",
      hint: "done 为 True 时 target 就是 r。",
    },
    {
      id: "q_update-4", mode: "q_update", name: "长轨迹", difficulty: "困难",
      n_states: 16, n_actions: 4, alpha: 0.15, gamma: 0.98,
      Q0: zerosMat(16, 4), transitions: makeFrozenTransitions(804, 80),
      rows: 4, cols: 4, holes: [5, 7, 11, 12], goal: 15,
      desc: "80 条经验、gamma=0.98。仔细按顺序更新，隐藏测试会改变经验顺序或 alpha。",
      hint: "先复制 Q0（不要改输入），再逐条更新。",
    },
  ];

  const sarsaLevels = [
    {
      id: "sarsa-1", mode: "sarsa", name: "悬崖边的一步", difficulty: "入门",
      n_states: 48, n_actions: 4, alpha: 0.5, gamma: 0.9,
      Q0: zerosMat(48, 4), transitions: makeCliffTransitions(811, 12),
      rows: 4, cols: 12, start: 36, goal: 47, cliff: Array.from({ length: 10 }, (_, i) => 37 + i),
      desc: "悬崖行走 Cliff Walking：4×12 格子，起点在左下角(36)，终点在右下角(47)，底行中间的 10 格(37~46)是悬崖，掉下去奖励 -100 并回到起点；其他每步奖励 -1。下面经验里每条包含下一步动作 a2：{s, a, r, s2, a2, done}。按顺序做 SARSA（on-policy）更新：target = r + (0 if done else gamma * Q[s2][a2])，Q[s][a] += alpha * (target - Q[s][a])。返回更新后的 Q 表（48×4）。",
      hint: "SARSA 用实际会采取的 a2 的 Q 值，而不是 max；注意 done=True 时 a2=-1，不要使用。",
    },
    {
      id: "sarsa-2", mode: "sarsa", name: "多步经验", difficulty: "简单",
      n_states: 48, n_actions: 4, alpha: 0.2, gamma: 0.9,
      Q0: zerosMat(48, 4), transitions: makeCliffTransitions(812, 30),
      rows: 4, cols: 12, start: 36, goal: 47, cliff: Array.from({ length: 10 }, (_, i) => 37 + i),
      desc: "30 条带 a2 的经验。按 SARSA 规则依次更新。",
      hint: "对比第 3 章：把 max(Q[s2]) 换成 Q[s2][a2]。",
    },
    {
      id: "sarsa-3", mode: "sarsa", name: "悬崖惩罚", difficulty: "中等",
      n_states: 48, n_actions: 4, alpha: 0.1, gamma: 0.95,
      Q0: zerosMat(48, 4), transitions: makeCliffTransitions(813, 50),
      rows: 4, cols: 12, start: 36, goal: 47, cliff: Array.from({ length: 10 }, (_, i) => 37 + i),
      desc: "50 条经验、alpha=0.1、gamma=0.95。悬崖经验里 r=-100、s2 回到起点。",
      hint: "每条更新都依赖上一条之后的 Q 值，不要并行或批量更新。",
    },
    {
      id: "sarsa-4", mode: "sarsa", name: "长程信用", difficulty: "困难",
      n_states: 48, n_actions: 4, alpha: 0.15, gamma: 0.98,
      Q0: zerosMat(48, 4), transitions: makeCliffTransitions(814, 80),
      rows: 4, cols: 12, start: 36, goal: 47, cliff: Array.from({ length: 10 }, (_, i) => 37 + i),
      desc: "80 条经验、gamma=0.98。隐藏测试会反转经验顺序或调整 gamma。",
      hint: "Q = [row[:] for row in Q0] 先复制一份再原地更新。",
    },
  ];

  /* ---------------- 05 MC / TD 预测 ---------------- */

  function makeFrozenEpisodes(seed, count, maxLen) {
    const rng = mulberry32(seed);
    const holes = new Set([5, 7, 11, 12]);
    const episodes = [];
    for (let e = 0; e < count; e++) {
      let s = 0;
      const states = [0];
      const rewards = [];
      for (let t = 0; t < maxLen; t++) {
        const r = Math.floor(s / 4), c = s % 4;
        const a = frozenIntendedDir(rng, s);
        const dir = rng() < 0.72 ? a : Math.floor(rng() * 4);
        let nr = r + DIRS[dir][0], nc = c + DIRS[dir][1];
        if (nr < 0 || nr >= 4 || nc < 0 || nc >= 4) {
          nr = r;
          nc = c;
        }
        const s2 = nr * 4 + nc;
        let reward = 0, end = false;
        if (s2 === 15) {
          reward = 1;
          end = true;
        } else if (holes.has(s2)) {
          end = true;
        }
        states.push(s2);
        rewards.push(reward);
        s = s2;
        if (end) break;
      }
      episodes.push({ states, rewards });
    }
    return episodes;
  }

  const mcTdLevels = [
    {
      id: "mc_td-1", mode: "mc_td", name: "蒙特卡洛初体验", difficulty: "入门",
      method: "mc", n_states: 16, gamma: 0.9, alpha: 0, passes: 1,
      episodes: makeFrozenEpisodes(501, 6, 12),
      rows: 4, cols: 4, holes: [5, 7, 11, 12], goal: 15,
      desc: "冰湖 4×4 上有 6 条完整回合 episodes = [{states, rewards}, ...]：states 长度 T+1，rewards[t] 是从 states[t] 走到 states[t+1] 的奖励，最后一步到达终止状态。用首次访问蒙特卡洛预测每个状态的 V：对每条回合从后往前算回报 G_t = r_t + gamma*G_{t+1}，同一回合里每个状态只记第一次出现的 G_t，跨回合取平均；没访问过的状态 V=0。返回长度 16 的 V 列表。method='mc' 时忽略 alpha/passes。",
      hint: "先倒序算出所有 G；再用 seen 集合保证每条回合每个状态只统计第一次访问。",
    },
    {
      id: "mc_td-2", mode: "mc_td", name: "多次访问平均", difficulty: "简单",
      method: "mc", n_states: 16, gamma: 0.95, alpha: 0, passes: 1,
      episodes: makeFrozenEpisodes(502, 10, 16),
      rows: 4, cols: 4, holes: [5, 7, 11, 12], goal: 15,
      desc: "10 条回合、gamma=0.95。同样是首次访问 MC 预测。",
      hint: "跨回合累加 sum[s] 和 count[s]，最后 V[s] = sum[s]/count[s]。",
    },
    {
      id: "mc_td-3", mode: "mc_td", name: "TD(0) 预测", difficulty: "中等",
      method: "td", n_states: 16, gamma: 0.9, alpha: 0.1, passes: 1,
      episodes: makeFrozenEpisodes(503, 8, 12),
      rows: 4, cols: 4, holes: [5, 7, 11, 12], goal: 15,
      desc: "method='td'：V 初始全 0；按 passes 轮依次扫描每条回合，对每一步 t 做 TD(0) 更新：target = r_t + gamma * V[states[t+1]]（最后一步不 bootstrap，target = r_T），V[s] += alpha * (target - V[s])。原地在线更新，返回最终的 V。",
      hint: "注意最后一步：t == T-1 时 target 只有 r；其余步才加 gamma*V[s']。",
    },
    {
      id: "mc_td-4", mode: "mc_td", name: "多轮扫描", difficulty: "困难",
      method: "td", n_states: 16, gamma: 0.95, alpha: 0.05, passes: 3,
      episodes: makeFrozenEpisodes(504, 10, 16),
      rows: 4, cols: 4, holes: [5, 7, 11, 12], goal: 15,
      desc: "TD(0)、alpha=0.05、passes=3：完整地按顺序重复扫描所有回合 3 遍。",
      hint: "外层 passes，内层 episodes（保持给定顺序），再内层步骤；V 跨轮保留。",
    },
  ];

  /* ---------------- 06 REINFORCE ---------------- */

  function makeCartpoleEpisode(seed, steps) {
    const rng = mulberry32(seed);
    const g = 9.8, mc = 1.0, mp = 0.1, l = 0.5, forceMag = 10, dt = 0.02;
    let x = (rng() - 0.5) * 0.1;
    let xd = (rng() - 0.5) * 0.1;
    let theta = (rng() - 0.5) * 0.1;
    let thetad = (rng() - 0.5) * 0.1;
    const states = [], actions = [], probs = [], rewards = [];
    for (let t = 0; t < steps; t++) {
      const logit = Math.max(-1.5, Math.min(1.5, theta * 2.0));
      const p1 = 1 / (1 + Math.exp(-logit));
      const [p0, p1n] = [Math.round((1 - p1) * 1000) / 1000, Math.round(p1 * 1000) / 1000];
      const action = rng() < p1n ? 1 : 0;
      states.push([Math.round(x * 1000) / 1000, Math.round(xd * 1000) / 1000, Math.round(theta * 1000) / 1000, Math.round(thetad * 1000) / 1000]);
      actions.push(action);
      probs.push([p0, p1n]);
      rewards.push(1);
      const total = mc + mp;
      const costheta = Math.cos(theta), sintheta = Math.sin(theta);
      const force = action === 1 ? forceMag : -forceMag;
      const temp = (force + mp * l * thetad * thetad * sintheta) / total;
      const thetaacc = (g * sintheta - costheta * temp) / (l * (4 / 3 - (mp * costheta * costheta) / total));
      const xacc = temp - (mp * l * thetaacc * costheta) / total;
      xd += dt * xacc;
      x += dt * xd;
      thetad += dt * thetaacc;
      theta += dt * thetad;
      theta = Math.max(-1.2, Math.min(1.2, theta));
    }
    return { states, actions, probs, rewards };
  }

  const reinforceLevels = [
    {
      id: "reinforce-1", mode: "reinforce", name: "单回合回报", difficulty: "入门",
      gamma: 0.9, baseline: false, n_actions: 2, episodes: [makeCartpoleEpisode(601, 6)],
      desc: "倒立摆 CartPole：每存活一步奖励 1，2 个动作（0 向左推、1 向右推）。给定回合数据 episodes，每条包含 states、actions、probs（当时策略给出的 [p0,p1]）、rewards。先算折扣回报 G_t = Σ_{k≥t} gamma^(k-t) * r_k；再算策略梯度 grad[j] += Σ (G_t - baseline?) * (onehot(a_t)[j] - probs[t][j])。baseline=False 时不减基线；把 grad 对所有回合所有步累加。返回 {'returns': 每条回合的 G 列表, 'grad': 长度 n_actions 的列表}。",
      hint: "G 从后往前递推：g = r + gamma*g；grad 里 onehot 就是 j==action 时 1，否则 0。",
    },
    {
      id: "reinforce-2", mode: "reinforce", name: "多回合策略梯度", difficulty: "简单",
      gamma: 0.95, baseline: false, n_actions: 2,
      episodes: [makeCartpoleEpisode(602, 8), makeCartpoleEpisode(603, 7)],
      desc: "两条回合、gamma=0.95。按同样公式分别算每条回合的 returns，并把梯度累加到一起。",
      hint: "每条回合的 returns 长度等于该回合步数。",
    },
    {
      id: "reinforce-3", mode: "reinforce", name: "带基线降方差", difficulty: "中等",
      gamma: 0.95, baseline: true, n_actions: 2,
      episodes: [makeCartpoleEpisode(604, 8), makeCartpoleEpisode(605, 10), makeCartpoleEpisode(606, 9)],
      desc: "baseline=True：每条回合内先算该回合所有 G_t 的平均值 mean，优势 A_t = G_t - mean，再乘 (onehot - probs)。returns 仍然返回原始 G，不要返回优势。",
      hint: "均值是该回合 T 个 G 的算术平均；返回的 returns 保持未减基线的 G。",
    },
    {
      id: "reinforce-4", mode: "reinforce", name: "长回合折扣", difficulty: "困难",
      gamma: 0.99, baseline: true, n_actions: 2,
      episodes: [makeCartpoleEpisode(607, 12), makeCartpoleEpisode(608, 12), makeCartpoleEpisode(609, 11)],
      desc: "gamma=0.99、带基线、三条长回合。隐藏测试会改变回合顺序、奖励幅度或 gamma。",
      hint: "probs 来自不同时刻的策略，直接使用数据里的值，不用重新 softmax。",
    },
  ];

  /* ---------------- 07 Actor-Critic / GAE ---------------- */

  function makeGaeEpisode(seed, steps, vSeed) {
    const ep = makeCartpoleEpisode(seed, steps);
    const rng = mulberry32(vSeed);
    const values = Array.from({ length: steps }, () => Math.round((0.35 + rng() * 0.55) * 1000) / 1000);
    return { states: ep.states, rewards: ep.rewards, values };
  }

  const gaeLevels = [
    {
      id: "gae-1", mode: "gae", name: "一步 TD 优势", difficulty: "入门",
      gamma: 0.9, lam: 0.0, episodes: [makeGaeEpisode(611, 6, 641)],
      desc: "Actor-Critic 的 GAE 优势估计。每条回合给 states、rewards、values（critic 预测的 V(s_t)，最后一步之后的 V=0）。TD 误差 δ_t = r_t + gamma * V_{t+1} - V_t（t 为最后一步时 V_{t+1}=0）；GAE 从后往前递推 A_t = δ_t + gamma * lam * A_{t+1}（A_T=0）；returns_t = A_t + V_t。lam=0 时就是一步 TD 优势。返回 {'advantages': [[...]], 'returns': [[...]]}（每条回合一个列表）。",
      hint: "从最后一步往前算；每一步都先算 δ，再用下一步的 A 递推。",
    },
    {
      id: "gae-2", mode: "gae", name: "指数加权优势", difficulty: "简单",
      gamma: 0.95, lam: 0.9,
      episodes: [makeGaeEpisode(612, 8, 642), makeGaeEpisode(613, 7, 643)],
      desc: "两条回合、lambda=0.9。按 GAE 递推计算 advantages 与 returns。",
      hint: "递推顺序：A_T=0；t 从 T-1 到 0：δ = r + gamma*V_{t+1} - V_t；A_t = δ + gamma*lam*A_{t+1}。",
    },
    {
      id: "gae-3", mode: "gae", name: "多回合 GAE", difficulty: "中等",
      gamma: 0.99, lam: 0.95,
      episodes: [makeGaeEpisode(614, 10, 644), makeGaeEpisode(615, 9, 645)],
      desc: "gamma=0.99、lambda=0.95、两条回合。",
      hint: "每个回合独立递推，最后一步的 V_{t+1} 总是 0。",
    },
    {
      id: "gae-4", mode: "gae", name: "λ=1 蒙特卡洛", difficulty: "困难",
      gamma: 0.97, lam: 1.0,
      episodes: [makeGaeEpisode(616, 12, 646), makeGaeEpisode(617, 11, 647), makeGaeEpisode(618, 10, 648)],
      desc: "lambda=1 时 GAE 优势等价于 G_t - V_t（蒙特卡洛优势）。三条长回合。",
      hint: "照公式实现即可，不用特判 λ=1。",
    },
  ];

  /* ---------------- 08 PPO 裁剪目标 ---------------- */

  function makePpoBatch(seed, n, nActions, advScale) {
    const rng = mulberry32(seed);
    const batch = [];
    for (let i = 0; i < n; i++) {
      const oldL = Array.from({ length: nActions }, () => rng() * 2 - 1);
      const newL = oldL.map((v) => v + (rng() * 1.8 - 0.7));
      const oldP = softmax(oldL).map((p) => Math.round(p * 10000) / 10000);
      const newP = softmax(newL).map((p) => Math.round(p * 10000) / 10000);
      const action = Math.floor(rng() * nActions);
      const advantage = Math.round((rng() * 2 - 1) * advScale * 1000) / 1000;
      batch.push({ old_probs: oldP, new_probs: newP, action, advantage });
    }
    return batch;
  }

  const ppoLevels = [
    {
      id: "ppo-1", mode: "ppo", name: "比率与裁剪", difficulty: "入门",
      clip_eps: 0.2, ent_coef: 0.0, batch: makePpoBatch(701, 4, 2, 1.0),
      desc: "PPO 裁剪目标。batch 中每条有 old_probs、new_probs、action、advantage。对每条算：ratio = new_probs[action] / old_probs[action]；unclipped = ratio * A；clipped_term = clip(ratio, 1-clip_eps, 1+clip_eps) * A；surrogate = min(unclipped, clipped_term)；clipped 标记 = 1 当 clipped_term < unclipped，否则 0；entropy = -Σ p*ln(p)（用 new_probs，p>0 才计入）。最后 loss = -mean(surrogate) - ent_coef * mean(entropy)。返回 {'ratios', 'surrogates', 'clipped', 'entropies', 'loss'}。",
      hint: "clip 是先把 ratio 限制在 [1-eps, 1+eps] 再乘 advantage；min 决定最终 surrogate。",
    },
    {
      id: "ppo-2", mode: "ppo", name: "负优势", difficulty: "简单",
      clip_eps: 0.2, ent_coef: 0.0, batch: makePpoBatch(702, 6, 2, 1.5),
      desc: "6 条样本，优势有正有负。注意优势为负时被裁剪的方向与正优势相反。",
      hint: "clipped=1 的判断直接比较 clipped_term 与 unclipped 的大小即可。",
    },
    {
      id: "ppo-3", mode: "ppo", name: "熵奖励", difficulty: "中等",
      clip_eps: 0.2, ent_coef: 0.01, batch: makePpoBatch(703, 6, 3, 1.2),
      desc: "3 个动作、ent_coef=0.01，loss 里要减去熵奖励项。",
      hint: "逐个样本算 entropy 再取平均；loss = -mean(surrogate) - ent_coef * mean(entropy)。",
    },
    {
      id: "ppo-4", mode: "ppo", name: "紧裁剪多动作", difficulty: "困难",
      clip_eps: 0.1, ent_coef: 0.02, batch: makePpoBatch(704, 8, 4, 2.0),
      desc: "4 个动作、clip_eps=0.1、ent_coef=0.02、8 条样本。隐藏测试会调换样本顺序或扰动新旧概率。",
      hint: "entropy 用新策略的概率；old_probs 只用来算 ratio。",
    },
  ];

  /* ---------------- 09 贪吃蛇 snake ---------------- */

  const snakeLevels = [
    {
      id: "snake-1", mode: "snake", name: "贪吃蛇入门", difficulty: "入门",
      rows: 6, cols: 6, obstacles: [], max_steps: 60, seeds: [11, 12],
      desc: "6×6 无遮挡棋盘。每步引擎发送 state：grid、snake（头到尾的 [行,列] 列表）、head、direction（0上/1右/2下/3左）、food、obstacles、step、max_steps、foods。你的 policy(state) 返回动作 0..3，不能直接掉头（反向会撞死）；撞墙/撞障碍/撞自己本局结束。吃到一个食物 +1，每局最多走 max_steps 步。评测会连续玩 2 局并累加吃到的食物数；返回合法动作即可。",
      hint: "可以用 BFS 找从蛇头到食物的最短路（避开障碍和蛇身）；没路时选一个能走且周围空地最多的方向。",
    },
    {
      id: "snake-2", mode: "snake", name: "八乘八棋盘", difficulty: "简单",
      rows: 8, cols: 8, obstacles: [], max_steps: 90, seeds: [21, 22],
      desc: "8×8 无遮挡棋盘，地图变大、食物更分散。",
      hint: "BFS 时别忘了排除蛇身；尾巴在没吃到食物时会移动，可作为最后的兜底。",
    },
    {
      id: "snake-3", mode: "snake", name: "障碍物", difficulty: "中等",
      rows: 8, cols: 8, obstacles: [[1, 1], [1, 2], [2, 6], [5, 2], [6, 5], [6, 6]], max_steps: 110, seeds: [31, 32],
      desc: "8×8 棋盘上有 6 个障碍物（obstacles 与 grid 中的 #）。注意 BFS 和避障逻辑都要考虑障碍。",
      hint: "把 obstacles 和蛇身一起当作不可通行格子；如果食物暂时不可达，优先选择能活得更久/空间更大的走法。",
    },
    {
      id: "snake-4", mode: "snake", name: "十乘十大冒险", difficulty: "困难",
      rows: 10, cols: 10,
      obstacles: [[1, 1], [1, 2], [2, 6], [3, 8], [7, 1], [7, 7], [8, 3], [8, 4]],
      max_steps: 140, seeds: [41, 42],
      desc: "10×10、8 个障碍物、两局累计。既要吃到食物，也要避免把自己困死。",
      hint: "找到一个安全方向后，可以再用 flood fill 数一数走完这一步后还能到达多少空格，选择更宽敞的走法。",
    },
  ];

  root.LEVELS = {
    bandit: banditLevels,
    value_iter: valueIterLevels,
    q_update: qUpdateLevels,
    sarsa: sarsaLevels,
    mc_td: mcTdLevels,
    reinforce: reinforceLevels,
    gae: gaeLevels,
    ppo: ppoLevels,
    snake: snakeLevels,
  };
  if (typeof module !== "undefined" && module.exports) module.exports = root.LEVELS;
})(typeof window !== "undefined" ? window : globalThis);
