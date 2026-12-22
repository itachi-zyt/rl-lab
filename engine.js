/* RL 游戏实验室 · 纯逻辑引擎（浏览器 + Node 通用） */
(function (root) {
  "use strict";

  const now = () => (typeof performance !== "undefined" ? performance.now() : Date.now());
  const clone = (x) => JSON.parse(JSON.stringify(x));
  const memo = new WeakMap();
  function memoGet(level, kind, build) {
    const hit = memo.get(level);
    if (hit && hit.kind === kind) return hit.value;
    const value = build();
    memo.set(level, { kind, value });
    return value;
  }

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

  function maxAbsErr(a, b) {
    if (Array.isArray(a) && Array.isArray(b)) {
      if (a.length !== b.length) return Infinity;
      let m = 0;
      for (let i = 0; i < a.length; i++) m = Math.max(m, maxAbsErr(a[i], b[i]));
      return m;
    }
    if (typeof a === "number" && typeof b === "number") return Math.abs(a - b);
    if (a == null && b == null) return 0;
    return Infinity;
  }

  function isNumMat(m, rows, cols) {
    if (!Array.isArray(m) || m.length !== rows) return false;
    for (const row of m) {
      if (!Array.isArray(row) || row.length !== cols) return false;
      for (const v of row) if (typeof v !== "number" || !isFinite(v)) return false;
    }
    return true;
  }

  function isNumVec(v, n) {
    return Array.isArray(v) && v.length === n && v.every((x) => typeof x === "number" && isFinite(x));
  }

  const DIRS = [[-1, 0], [0, 1], [1, 0], [0, -1]];
  const ACTION_NAMES = ["上", "右", "下", "左"];

  /* ---------------- 01 多臂老虎机 bandit ---------------- */

  function banditEps(level, t) {
    const start = level.epsilon != null ? level.epsilon : 0.1;
    const decay = level.eps_decay != null ? level.eps_decay : 1;
    const min = level.eps_min != null ? level.eps_min : 0;
    return Math.max(min, start * Math.pow(decay, t));
  }

  function prepareBandit(level) {
    const rng = mulberry32(level.seed);
    const uReward = [], u1 = [], u2 = [], eps = [];
    for (let t = 0; t < level.rounds; t++) {
      uReward.push(rng());
      u1.push(rng());
      u2.push(rng());
      eps.push(banditEps(level, t));
    }
    return { uReward, u1, u2, eps, bestP: Math.max(...level.probs) };
  }

  function banditMeans(stats) {
    return stats.sums.map((s, i) => (stats.counts[i] ? s / stats.counts[i] : 0));
  }

  function banditState(level, env, stats, t, lastArm, lastReward) {
    return {
      t,
      rounds: level.rounds,
      k: level.k,
      strategy: level.strategy,
      epsilon: env.eps[t],
      ucb_c: level.ucb_c != null ? level.ucb_c : 0,
      counts: stats.counts.slice(),
      sums: stats.sums.slice(),
      means: banditMeans(stats),
      last_arm: lastArm,
      last_reward: lastReward,
      u1: env.u1[t],
      u2: env.u2[t],
    };
  }

  function banditApply(level, env, stats, t, arm) {
    const reward = env.uReward[t] < level.probs[arm] ? 1 : 0;
    stats.counts[arm] += 1;
    stats.sums[arm] += reward;
    stats.total += reward;
    stats.regret += env.bestP - level.probs[arm];
    return {
      reward,
      snap: {
        t,
        arm,
        reward,
        counts: stats.counts.slice(),
        sums: stats.sums.slice(),
        means: banditMeans(stats),
        u1: env.u1[t],
        u2: env.u2[t],
        epsilon: env.eps[t],
        total: stats.total,
        regret: stats.regret,
        prob: level.probs[arm],
      },
    };
  }

  function banditRefPolicy(level, state) {
    const k = state.k;
    const counts = state.counts;
    const means = state.means;
    for (let i = 0; i < k; i++) if (counts[i] === 0) return i;
    if (state.strategy === "ucb") {
      const c = state.ucb_c;
      const t = state.t + 1;
      let best = 0;
      let bestScore = -Infinity;
      for (let i = 0; i < k; i++) {
        const sc = means[i] + c * Math.sqrt(Math.log(t) / counts[i]);
        if (sc > bestScore) {
          bestScore = sc;
          best = i;
        }
      }
      return best;
    }
    if (state.u1 < state.epsilon) return Math.min(k - 1, Math.floor(state.u2 * k));
    let best = 0;
    for (let i = 1; i < k; i++) if (means[i] > means[best]) best = i;
    return best;
  }

  function banditReference(level) {
    return memoGet(level, "bandit", () => {
      const env = prepareBandit(level);
      const stats = { counts: new Array(level.k).fill(0), sums: new Array(level.k).fill(0), total: 0, regret: 0 };
      let lastArm = -1, lastReward = 0;
      const trace = [];
      for (let t = 0; t < level.rounds; t++) {
        const state = banditState(level, env, stats, t, lastArm, lastReward);
        const arm = banditRefPolicy(level, state);
        const r = banditApply(level, env, stats, t, arm);
        lastArm = arm;
        lastReward = r.reward;
        trace.push(r.snap);
      }
      return { total: stats.total, regret: stats.regret, bestP: env.bestP, trace, expectedBest: level.rounds * env.bestP };
    });
  }

  function finalizeBandit(level, trace, error, ms) {
    const ref = banditReference(level);
    const total = trace.length ? trace[trace.length - 1].total : 0;
    const regret = trace.length ? trace[trace.length - 1].regret : 0;
    const counts = trace.length ? trace[trace.length - 1].counts : new Array(level.k).fill(0);
    let stars = 0;
    if (!error) {
      if (total >= ref.total - 1e-9) stars = 3;
      else if (total >= Math.ceil(ref.total * 0.8)) stars = 2;
      else if (trace.length > 0) stars = 1;
    }
    return {
      ok: !error,
      valid: !error,
      error: error || null,
      totalReward: total,
      regret,
      refReward: ref.total,
      expectedBest: ref.expectedBest,
      avgReward: trace.length ? total / trace.length : 0,
      pulls: counts,
      trace,
      stars,
      ms,
    };
  }

  /* ---------------- 02 价值迭代 value_iter ---------------- */

  function gridStart(grid) {
    for (let r = 0; r < grid.length; r++) for (let c = 0; c < grid[r].length; c++) if (grid[r][c] === "S") return [r, c];
    return [0, 0];
  }

  function gridStep(level, r, c, a) {
    const R = level.grid.length, C = level.grid[0].length;
    let nr = r + DIRS[a][0], nc = c + DIRS[a][1];
    if (nr < 0 || nr >= R || nc < 0 || nc >= C || level.grid[nr][nc] === "#") {
      nr = r;
      nc = c;
    }
    const ch = level.grid[nr][nc];
    let reward = level.step_reward;
    let terminal = false;
    if (ch === "G") {
      reward = level.goal_reward;
      terminal = true;
    } else if (ch === "T") {
      reward = level.trap_reward;
      terminal = true;
    }
    return { nr, nc, reward, terminal };
  }

  function valueIterSolve(level) {
    const R = level.grid.length, C = level.grid[0].length;
    const gamma = level.gamma;
    let V = Array.from({ length: R }, () => new Array(C).fill(0));
    for (let iter = 0; iter < 5000; iter++) {
      const newV = V.map((row) => row.slice());
      let diff = 0;
      for (let r = 0; r < R; r++) {
        for (let c = 0; c < C; c++) {
          const ch = level.grid[r][c];
          if (ch === "#" || ch === "G" || ch === "T") continue;
          let best = -Infinity;
          for (let a = 0; a < 4; a++) {
            const st = gridStep(level, r, c, a);
            const q = st.reward + (st.terminal ? 0 : gamma * V[st.nr][st.nc]);
            if (q > best) best = q;
          }
          newV[r][c] = best;
          diff = Math.max(diff, Math.abs(best - V[r][c]));
        }
      }
      V = newV;
      if (diff < 1e-10) break;
    }
    const policy = Array.from({ length: R }, () => new Array(C).fill(-1));
    for (let r = 0; r < R; r++) {
      for (let c = 0; c < C; c++) {
        const ch = level.grid[r][c];
        if (ch === "#" || ch === "G" || ch === "T") continue;
        let best = -Infinity, bestA = 0;
        for (let a = 0; a < 4; a++) {
          const st = gridStep(level, r, c, a);
          const q = st.reward + (st.terminal ? 0 : gamma * V[st.nr][st.nc]);
          if (q > best) {
            best = q;
            bestA = a;
          }
        }
        policy[r][c] = bestA;
      }
    }
    return { values: V, policy };
  }

  function valueIterPath(level, policy) {
    const R = level.grid.length, C = level.grid[0].length;
    const start = gridStart(level.grid);
    let r = start[0], c = start[1];
    const path = [[r, c]];
    let totalReward = 0;
    let reachedGoal = level.grid[r][c] === "G";
    let hitTrap = level.grid[r][c] === "T";
    let steps = 0;
    const cap = R * C * 6;
    while (!reachedGoal && !hitTrap && steps < cap) {
      const ch = level.grid[r][c];
      if (ch === "#" || ch === "G" || ch === "T") break;
      const a = policy[r] && Number.isInteger(policy[r][c]) ? policy[r][c] : -1;
      if (a < 0 || a > 3) break;
      const st = gridStep(level, r, c, a);
      totalReward += st.reward;
      r = st.nr;
      c = st.nc;
      path.push([r, c]);
      steps += 1;
      if (st.terminal) {
        reachedGoal = level.grid[r][c] === "G";
        hitTrap = level.grid[r][c] === "T";
        break;
      }
    }
    return { path, totalReward, reachedGoal, hitTrap, steps };
  }

  function valueIterReference(level) {
    return memoGet(level, "value_iter", () => {
      const sol = valueIterSolve(level);
      const start = gridStart(level.grid);
      const sim = valueIterPath(level, sol.policy);
      return {
        values: sol.values,
        policy: sol.policy,
        path: sim.path,
        startValue: sol.values[start[0]][start[1]],
        reachedGoal: sim.reachedGoal,
      };
    });
  }

  function evaluateValueIter(level, value) {
    const t0 = now();
    const ref = valueIterReference(level);
    const R = level.grid.length, C = level.grid[0].length;
    const fail = (msg) => ({
      ok: false, valid: false, error: msg, values: [], policy: [], expected: ref, path: [], reachedGoal: false, maxError: null, stars: 0, ms: now() - t0,
    });
    if (!value || typeof value !== "object") return fail("需要返回 {values, policy}");
    if (!isNumMat(value.values, R, C)) return fail(`values 必须是 ${R}×${C} 的数值矩阵`);
    const policy = value.policy;
    if (!Array.isArray(policy) || policy.length !== R) return fail(`policy 必须是 ${R}×${C} 的动作矩阵`);
    for (let r = 0; r < R; r++) {
      if (!Array.isArray(policy[r]) || policy[r].length !== C) return fail(`policy 必须是 ${R}×${C} 的动作矩阵`);
      for (let c = 0; c < C; c++) {
        const ch = level.grid[r][c];
        if (ch === "#" || ch === "G" || ch === "T") continue;
        const a = policy[r][c];
        if (!Number.isInteger(a) || a < 0 || a > 3) return fail(`policy[${r}][${c}] 必须是 0..3（上右下左）`);
      }
    }
    let maxError = 0;
    for (let r = 0; r < R; r++) {
      for (let c = 0; c < C; c++) {
        const ch = level.grid[r][c];
        if (ch === "#" || ch === "G" || ch === "T") continue;
        maxError = Math.max(maxError, Math.abs(value.values[r][c] - ref.values[r][c]));
      }
    }
    const sim = valueIterPath(level, policy);
    let stars = 1;
    if (maxError <= 1e-3) stars = 3;
    else if (maxError <= 1e-1) stars = 2;
    return {
      ok: true, valid: true, error: null,
      values: value.values, policy,
      expected: ref,
      path: sim.path, reachedGoal: sim.reachedGoal, hitTrap: sim.hitTrap,
      maxError, stars, ms: now() - t0,
    };
  }

  /* ---------------- 03/04 Q-learning & SARSA 表格更新 ---------------- */

  function qUpdateReference(level) {
    return memoGet(level, "q_update", () => {
      const Q = level.Q0.map((r) => r.slice());
      const trace = [];
      for (const tr of level.transitions) {
        const maxNext = tr.done ? 0 : Math.max(...Q[tr.s2]);
        const target = tr.r + level.gamma * maxNext;
        const old = Q[tr.s][tr.a];
        const next = old + level.alpha * (target - old);
        Q[tr.s][tr.a] = next;
        trace.push({
          s: tr.s, a: tr.a, r: tr.r, s2: tr.s2, done: tr.done,
          target, old, new: next,
          qMax: Q.map((row) => Math.max(...row)),
        });
      }
      return { Q, trace };
    });
  }

  function sarsaReference(level) {
    return memoGet(level, "sarsa", () => {
      const Q = level.Q0.map((r) => r.slice());
      const trace = [];
      for (const tr of level.transitions) {
        const nextQ = tr.done ? 0 : Q[tr.s2][tr.a2];
        const target = tr.r + level.gamma * nextQ;
        const old = Q[tr.s][tr.a];
        const next = old + level.alpha * (target - old);
        Q[tr.s][tr.a] = next;
        trace.push({
          s: tr.s, a: tr.a, r: tr.r, s2: tr.s2, a2: tr.a2, done: tr.done,
          target, old, new: next,
          qMax: Q.map((row) => Math.max(...row)),
        });
      }
      return { Q, trace };
    });
  }

  function evaluateQTable(level, Q, ref, trace, label) {
    const t0 = now();
    const n = level.n_states, m = level.n_actions;
    const fail = (msg) => ({
      ok: false, valid: false, error: msg, Q: [], expectedQ: ref.Q, trace, maxError: null, stars: 0, ms: now() - t0,
    });
    if (!isNumMat(Q, n, m)) return fail(`需要返回 ${n}×${m} 的 Q 表`);
    const err = maxAbsErr(Q, ref.Q);
    let stars = 1;
    if (err <= 1e-6) stars = 3;
    else if (err <= 1e-3) stars = 2;
    return {
      ok: true, valid: true, error: null, Q, expectedQ: ref.Q, trace,
      maxError: err, stars, ms: now() - t0,
    };
  }

  function evaluateQUpdate(level, Q) {
    const ref = qUpdateReference(level);
    return evaluateQTable(level, Q, ref, ref.trace, "q_update");
  }

  function evaluateSarsa(level, Q) {
    const ref = sarsaReference(level);
    return evaluateQTable(level, Q, ref, ref.trace, "sarsa");
  }

  /* ---------------- 05 蒙特卡洛 / TD 预测 mc_td ---------------- */

  function mcTdReference(level) {
    return memoGet(level, "mc_td", () => {
      const n = level.n_states;
      const V = new Array(n).fill(0);
      if (level.method === "mc") {
        const sums = new Array(n).fill(0);
        const counts = new Array(n).fill(0);
        for (const ep of level.episodes) {
          const T = ep.rewards.length;
          const G = new Array(T).fill(0);
          let g = 0;
          for (let t = T - 1; t >= 0; t--) {
            g = ep.rewards[t] + level.gamma * g;
            G[t] = g;
          }
          const seen = new Set();
          for (let t = 0; t < T; t++) {
            const s = ep.states[t];
            if (seen.has(s)) continue;
            seen.add(s);
            sums[s] += G[t];
            counts[s] += 1;
          }
        }
        for (let s = 0; s < n; s++) V[s] = counts[s] ? sums[s] / counts[s] : 0;
      } else {
        for (let pass = 0; pass < level.passes; pass++) {
          for (const ep of level.episodes) {
            const T = ep.rewards.length;
            for (let t = 0; t < T; t++) {
              const s = ep.states[t];
              const r = ep.rewards[t];
              const target = t === T - 1 ? r : r + level.gamma * V[ep.states[t + 1]];
              V[s] += level.alpha * (target - V[s]);
            }
          }
        }
      }
      return { values: V };
    });
  }

  function evaluateMcTd(level, values) {
    const t0 = now();
    const ref = mcTdReference(level);
    const fail = (msg) => ({
      ok: false, valid: false, error: msg, values: [], expected: ref.values, maxError: null, stars: 0, ms: now() - t0,
    });
    if (!isNumVec(values, level.n_states)) return fail(`需要返回长度为 ${level.n_states} 的数值列表 V`);
    const err = maxAbsErr(values, ref.values);
    let stars = 1;
    if (err <= 1e-6) stars = 3;
    else if (err <= 1e-3) stars = 2;
    return { ok: true, valid: true, error: null, values, expected: ref.values, maxError: err, stars, ms: now() - t0 };
  }

  /* ---------------- 06 策略梯度 REINFORCE ---------------- */

  function reinforceReference(level) {
    return memoGet(level, "reinforce", () => {
      const gamma = level.gamma;
      const baseline = !!level.baseline;
      const A = level.n_actions || 2;
      const allReturns = [];
      const grad = new Array(A).fill(0);
      for (const ep of level.episodes) {
        const T = ep.rewards.length;
        const G = new Array(T).fill(0);
        let g = 0;
        for (let t = T - 1; t >= 0; t--) {
          g = ep.rewards[t] + gamma * g;
          G[t] = g;
        }
        allReturns.push(G);
        let mean = 0;
        for (let t = 0; t < T; t++) mean += G[t];
        mean = baseline ? mean / T : 0;
        for (let t = 0; t < T; t++) {
          const adv = G[t] - mean;
          const a = ep.actions[t];
          const probs = ep.probs[t];
          for (let j = 0; j < A; j++) grad[j] += adv * ((j === a ? 1 : 0) - probs[j]);
        }
      }
      return { returns: allReturns, grad };
    });
  }

  function evaluateReinforce(level, value) {
    const t0 = now();
    const ref = reinforceReference(level);
    const A = level.n_actions || 2;
    const fail = (msg) => ({
      ok: false, valid: false, error: msg, returns: [], grad: [], expected: ref, maxError: null, stars: 0, ms: now() - t0,
    });
    if (!value || typeof value !== "object") return fail("需要返回 {returns, grad}");
    if (!Array.isArray(value.returns) || value.returns.length !== level.episodes.length) {
      return fail(`returns 需要包含 ${level.episodes.length} 个 episode 的回报列表`);
    }
    for (let i = 0; i < level.episodes.length; i++) {
      if (!isNumVec(value.returns[i], level.episodes[i].rewards.length)) {
        return fail(`returns[${i}] 长度应为 ${level.episodes[i].rewards.length}`);
      }
    }
    if (!isNumVec(value.grad, A)) return fail(`grad 必须是长度为 ${A} 的数值列表`);
    const err = Math.max(maxAbsErr(value.returns, ref.returns), maxAbsErr(value.grad, ref.grad));
    let stars = 1;
    if (err <= 1e-6) stars = 3;
    else if (err <= 1e-3) stars = 2;
    return {
      ok: true, valid: true, error: null,
      returns: value.returns, grad: value.grad, expected: ref, maxError: err, stars, ms: now() - t0,
    };
  }

  /* ---------------- 07 Actor-Critic / GAE ---------------- */

  function gaeReference(level) {
    return memoGet(level, "gae", () => {
      const gamma = level.gamma, lam = level.lam;
      const allAdv = [], allRet = [];
      for (const ep of level.episodes) {
        const T = ep.rewards.length;
        const V = ep.values;
        const adv = new Array(T).fill(0);
        let nextAdv = 0;
        for (let t = T - 1; t >= 0; t--) {
          const vNext = t === T - 1 ? 0 : V[t + 1];
          const delta = ep.rewards[t] + gamma * vNext - V[t];
          nextAdv = delta + gamma * lam * nextAdv;
          adv[t] = nextAdv;
        }
        allAdv.push(adv);
        allRet.push(adv.map((a, i) => a + V[i]));
      }
      return { advantages: allAdv, returns: allRet };
    });
  }

  function evaluateGae(level, value) {
    const t0 = now();
    const ref = gaeReference(level);
    const fail = (msg) => ({
      ok: false, valid: false, error: msg, advantages: [], returns: [], expected: ref, maxError: null, stars: 0, ms: now() - t0,
    });
    if (!value || typeof value !== "object") return fail("需要返回 {advantages, returns}");
    for (const key of ["advantages", "returns"]) {
      if (!Array.isArray(value[key]) || value[key].length !== level.episodes.length) {
        return fail(`${key} 需要包含 ${level.episodes.length} 个 episode 的列表`);
      }
      for (let i = 0; i < level.episodes.length; i++) {
        if (!isNumVec(value[key][i], level.episodes[i].rewards.length)) {
          return fail(`${key}[${i}] 长度应为 ${level.episodes[i].rewards.length}`);
        }
      }
    }
    const err = Math.max(
      maxAbsErr(value.advantages, ref.advantages),
      maxAbsErr(value.returns, ref.returns)
    );
    let stars = 1;
    if (err <= 1e-6) stars = 3;
    else if (err <= 1e-3) stars = 2;
    return {
      ok: true, valid: true, error: null,
      advantages: value.advantages, returns: value.returns, expected: ref, maxError: err, stars, ms: now() - t0,
    };
  }

  /* ---------------- 08 PPO 裁剪目标 ---------------- */

  function ppoReference(level) {
    return memoGet(level, "ppo", () => {
      const eps = level.clip_eps;
      const entCoef = level.ent_coef;
      const ratios = [], surrogates = [], clipped = [], entropies = [];
      let sumSurr = 0, sumEnt = 0;
      for (const item of level.batch) {
        const pOld = item.old_probs, pNew = item.new_probs;
        const adv = item.advantage;
        const a = item.action;
        const ratio = pNew[a] / pOld[a];
        const unclipped = ratio * adv;
        const lo = 1 - eps, hi = 1 + eps;
        const rc = ratio < lo ? lo : ratio > hi ? hi : ratio;
        const clippedTerm = rc * adv;
        const surr = unclipped < clippedTerm ? unclipped : clippedTerm;
        const flag = clippedTerm < unclipped ? 1 : 0;
        let ent = 0;
        for (const p of pNew) if (p > 0) ent -= p * Math.log(p);
        ratios.push(ratio);
        surrogates.push(surr);
        clipped.push(flag);
        entropies.push(ent);
        sumSurr += surr;
        sumEnt += ent;
      }
      const n = level.batch.length;
      const loss = -(sumSurr / n) - entCoef * (sumEnt / n);
      return { ratios, surrogates, clipped, entropies, loss };
    });
  }

  function evaluatePpo(level, value) {
    const t0 = now();
    const ref = ppoReference(level);
    const n = level.batch.length;
    const fail = (msg) => ({
      ok: false, valid: false, error: msg, ratios: [], surrogates: [], clipped: [], entropies: [], loss: null, expected: ref, maxError: null, stars: 0, ms: now() - t0,
    });
    if (!value || typeof value !== "object") return fail("需要返回 {ratios, surrogates, clipped, entropies, loss}");
    if (!isNumVec(value.ratios, n)) return fail(`ratios 必须是长度为 ${n} 的数值列表`);
    if (!isNumVec(value.surrogates, n)) return fail(`surrogates 必须是长度为 ${n} 的数值列表`);
    if (!isNumVec(value.entropies, n)) return fail(`entropies 必须是长度为 ${n} 的数值列表`);
    if (!Array.isArray(value.clipped) || value.clipped.length !== n) return fail(`clipped 必须是长度为 ${n} 的 0/1 列表`);
    for (const c of value.clipped) if (c !== 0 && c !== 1) return fail("clipped 中只能出现 0 或 1");
    if (typeof value.loss !== "number" || !isFinite(value.loss)) return fail("loss 必须是数值");
    for (let i = 0; i < n; i++) {
      if (value.clipped[i] !== ref.clipped[i]) {
        return {
          ok: true, valid: true, error: null,
          ratios: value.ratios, surrogates: value.surrogates, clipped: value.clipped, entropies: value.entropies, loss: value.loss,
          expected: ref, maxError: Infinity, clipMismatch: i, stars: 1, ms: now() - t0,
        };
      }
    }
    const err = Math.max(
      maxAbsErr(value.ratios, ref.ratios),
      maxAbsErr(value.surrogates, ref.surrogates),
      maxAbsErr(value.entropies, ref.entropies),
      Math.abs(value.loss - ref.loss)
    );
    let stars = 1;
    if (err <= 1e-6) stars = 3;
    else if (err <= 1e-3) stars = 2;
    return {
      ok: true, valid: true, error: null,
      ratios: value.ratios, surrogates: value.surrogates, clipped: value.clipped, entropies: value.entropies, loss: value.loss,
      expected: ref, maxError: err, stars, ms: now() - t0,
    };
  }

  /* ---------------- 09 贪吃蛇 snake ---------------- */

  function snakeKey(r, c) {
    return r + "," + c;
  }

  function snakeInit(level, seed) {
    const R = level.rows, C = level.cols;
    const obstacles = new Set((level.obstacles || []).map((o) => snakeKey(o[0], o[1])));
    const mid = Math.floor(R / 2);
    const hc = Math.max(2, Math.floor(C / 2));
    const snake = [[mid, hc], [mid, hc - 1], [mid, hc - 2]];
    return {
      level,
      rows: R,
      cols: C,
      rng: mulberry32(seed),
      snake,
      dir: 1,
      obstacles,
      food: null,
      foods: 0,
      steps: 0,
      done: false,
      dead: false,
      maxSteps: level.max_steps,
    };
  }

  function snakeFreeCells(env) {
    const occ = new Set();
    for (const [r, c] of env.snake) occ.add(snakeKey(r, c));
    for (const k of env.obstacles) occ.add(k);
    const cells = [];
    for (let r = 0; r < env.rows; r++) for (let c = 0; c < env.cols; c++) if (!occ.has(snakeKey(r, c))) cells.push([r, c]);
    return cells;
  }

  function snakePlaceFood(env) {
    const cells = snakeFreeCells(env);
    if (!cells.length) {
      env.food = null;
      return false;
    }
    const idx = Math.min(cells.length - 1, Math.floor(env.rng() * cells.length));
    env.food = cells[idx];
    return true;
  }

  function snakeView(env) {
    const grid = Array.from({ length: env.rows }, () => new Array(env.cols).fill("."));
    for (const k of env.obstacles) {
      const [r, c] = k.split(",").map(Number);
      grid[r][c] = "#";
    }
    for (const [r, c] of env.snake) grid[r][c] = "o";
    grid[env.snake[0][0]][env.snake[0][1]] = "H";
    if (env.food) grid[env.food[0]][env.food[1]] = "F";
    const obstacles = Array.from(env.obstacles)
      .map((k) => k.split(",").map(Number))
      .sort((a, b) => a[0] - b[0] || a[1] - b[1]);
    return {
      rows: env.rows,
      cols: env.cols,
      grid: grid.map((row) => row.join("")),
      snake: env.snake.map((p) => p.slice()),
      head: env.snake[0].slice(),
      direction: env.dir,
      food: env.food ? env.food.slice() : null,
      obstacles,
      step: env.steps,
      max_steps: env.maxSteps,
      foods: env.foods,
      done: env.done,
    };
  }

  function snakeStep(env, action) {
    const reverse = (env.dir + 2) % 4;
    const head = env.snake[0];
    const food = env.food;
    const before = snakeView(env);
    if (action === reverse) {
      env.dead = true;
      env.done = true;
      return Object.assign(before, { action, dead: true, ate: false, foods: env.foods, step: env.steps, done: true });
    }
    const nr = head[0] + DIRS[action][0];
    const nc = head[1] + DIRS[action][1];
    const eating = !!(food && nr === food[0] && nc === food[1]);
    let collide = nr < 0 || nr >= env.rows || nc < 0 || nc >= env.cols;
    if (!collide && env.obstacles.has(snakeKey(nr, nc))) collide = true;
    if (!collide) {
      for (let i = 0; i < env.snake.length; i++) {
        if (i === env.snake.length - 1 && !eating && env.snake.length > 1) continue;
        if (env.snake[i][0] === nr && env.snake[i][1] === nc) {
          collide = true;
          break;
        }
      }
    }
    if (collide) {
      env.dead = true;
      env.done = true;
      return Object.assign(before, { action, dead: true, ate: false, foods: env.foods, step: env.steps, done: true });
    }
    env.snake.unshift([nr, nc]);
    env.dir = action;
    if (eating) {
      env.foods += 1;
      env.steps += 1;
      if (!snakePlaceFood(env)) env.done = true;
    } else {
      env.snake.pop();
      env.steps += 1;
    }
    if (env.steps >= env.maxSteps) env.done = true;
    const view = snakeView(env);
    return Object.assign(view, { action, dead: env.dead, ate: eating });
  }

  function snakeBFSPath(state, start, goal, allowTail) {
    const R = state.rows, C = state.cols;
    const blocked = new Set();
    for (const o of state.obstacles) blocked.add(snakeKey(o[0], o[1]));
    const snake = state.snake;
    for (let i = 0; i < snake.length; i++) {
      if (i === snake.length - 1 && allowTail && snake.length > 1) continue;
      blocked.add(snakeKey(snake[i][0], snake[i][1]));
    }
    const startKey = snakeKey(start[0], start[1]);
    const prev = new Map();
    prev.set(startKey, { r: start[0], c: start[1], dir: -1, parentKey: null });
    const q = [start];
    let qi = 0;
    while (qi < q.length) {
      const cur = q[qi++];
      if (cur[0] === goal[0] && cur[1] === goal[1]) {
        let node = prev.get(snakeKey(cur[0], cur[1]));
        if (node.parentKey === startKey) return node.dir;
        while (node && node.parentKey !== startKey) node = prev.get(node.parentKey);
        return node ? node.dir : -1;
      }
      for (let a = 0; a < 4; a++) {
        const nr = cur[0] + DIRS[a][0], nc = cur[1] + DIRS[a][1];
        if (nr < 0 || nr >= R || nc < 0 || nc >= C) continue;
        const k = snakeKey(nr, nc);
        if (blocked.has(k) || prev.has(k)) continue;
        prev.set(k, { r: nr, c: nc, dir: a, parentKey: snakeKey(cur[0], cur[1]) });
        q.push([nr, nc]);
      }
    }
    return -1;
  }

  function snakeFloodSpace(state, nr, nc, ateFood) {
    const R = state.rows, C = state.cols;
    const blocked = new Set();
    for (const o of state.obstacles) blocked.add(snakeKey(o[0], o[1]));
    const snake = state.snake;
    const bodyAfter = ateFood ? snake.concat([[nr, nc]]) : snake.slice(0, snake.length - 1).concat([[nr, nc]]);
    for (const p of bodyAfter) blocked.add(snakeKey(p[0], p[1]));
    const seen = new Set([snakeKey(nr, nc)]);
    const q = [[nr, nc]];
    let qi = 0;
    while (qi < q.length) {
      const cur = q[qi++];
      for (let a = 0; a < 4; a++) {
        const ar = cur[0] + DIRS[a][0], ac = cur[1] + DIRS[a][1];
        if (ar < 0 || ar >= R || ac < 0 || ac >= C) continue;
        const k = snakeKey(ar, ac);
        if (blocked.has(k) || seen.has(k)) continue;
        seen.add(k);
        q.push([ar, ac]);
      }
    }
    return seen.size;
  }

  function snakeRefPolicy(state) {
    const snake = state.snake;
    const head = snake[0];
    const food = state.food;
    const dir = state.direction;
    if (!food) return dir;
    const reverse = (dir + 2) % 4;
    const validMoves = [];
    for (let a = 0; a < 4; a++) {
      if (a === reverse) continue;
      const nr = head[0] + DIRS[a][0], nc = head[1] + DIRS[a][1];
      if (nr < 0 || nr >= state.rows || nc < 0 || nc >= state.cols) continue;
      const k = snakeKey(nr, nc);
      if (state.obstacles.some((o) => snakeKey(o[0], o[1]) === k)) continue;
      const isFood = nr === food[0] && nc === food[1];
      let hitBody = false;
      for (let i = 0; i < snake.length; i++) {
        if (i === snake.length - 1 && !isFood && snake.length > 1) continue;
        if (snake[i][0] === nr && snake[i][1] === nc) {
          hitBody = true;
          break;
        }
      }
      if (hitBody) continue;
      validMoves.push({ a, nr, nc, isFood });
    }
    if (!validMoves.length) return (dir + 1) % 4;
    const eatDir = snakeBFSPath(state, head, food, true);
    if (eatDir >= 0 && validMoves.some((m) => m.a === eatDir)) {
      const mv = validMoves.find((m) => m.a === eatDir);
      const space = snakeFloodSpace(state, mv.nr, mv.nc, true);
      if (space >= snake.length + 1) return eatDir;
    }
    let bestMove = validMoves[0].a;
    let bestSpace = -1;
    for (const mv of validMoves) {
      const space = snakeFloodSpace(state, mv.nr, mv.nc, mv.isFood);
      if (space > bestSpace) {
        bestSpace = space;
        bestMove = mv.a;
      }
    }
    return bestMove;
  }

  function snakeReference(level) {
    return memoGet(level, "snake", () => {
      const trace = [];
      const games = [];
      let totalFoods = 0, totalSteps = 0;
      for (let g = 0; g < level.seeds.length; g++) {
        const env = snakeInit(level, level.seeds[g]);
        snakePlaceFood(env);
        trace.push(Object.assign({ game: g }, snakeView(env)));
        while (!env.done) {
          const state = snakeView(env);
          const action = snakeRefPolicy(state);
          const snap = snakeStep(env, action);
          trace.push(Object.assign({ game: g }, snap));
        }
        games.push({ foods: env.foods, steps: env.steps, dead: env.dead });
        totalFoods += env.foods;
        totalSteps += env.steps;
      }
      return { totalFoods, totalSteps, games, trace };
    });
  }

  function finalizeSnake(level, trace, totalFoods, totalSteps, games, error, ms) {
    const ref = snakeReference(level);
    let stars = 0;
    if (!error) {
      if (totalFoods >= ref.totalFoods) stars = 3;
      else if (totalFoods >= Math.max(1, Math.ceil(ref.totalFoods * 0.5)) && totalFoods > 0) stars = 2;
      else if (totalSteps > 0) stars = 1;
    }
    return {
      ok: !error,
      valid: !error,
      error: error || null,
      totalFoods,
      totalSteps,
      expectedFoods: ref.totalFoods,
      games,
      trace,
      stars,
      ms,
    };
  }

  /* ---------------- 隐藏测试变体 ---------------- */

  function makeBanditVariant(level, tag, mode) {
    const v = clone(level);
    v.id = level.id + tag;
    v.hidden = true;
    if (mode === 0) {
      v.probs = level.probs.slice().reverse();
      v.seed = level.seed + 17;
    } else {
      v.probs = level.probs.map((p) => Math.round(Math.min(0.92, Math.max(0.08, p * 0.9 + 0.04)) * 1000) / 1000);
      v.seed = level.seed + 31;
    }
    return v;
  }

  function mirrorRows(grid) {
    return grid.map((row) => row.split("").reverse().join(""));
  }

  function rotateGrid180(grid) {
    return grid.slice().reverse().map((row) => row.split("").reverse().join(""));
  }

  function makeValueIterVariant(level, tag, mode) {
    const v = clone(level);
    v.id = level.id + tag;
    v.hidden = true;
    v.grid = mode === 0 ? mirrorRows(level.grid) : rotateGrid180(level.grid);
    return v;
  }

  function makeQUpdateVariant(level, tag, mode) {
    const v = clone(level);
    v.id = level.id + tag;
    v.hidden = true;
    if (mode === 0) {
      v.transitions = level.transitions.slice().reverse().map((t) => Object.assign({}, t));
    } else {
      v.transitions = level.transitions.map((t) => Object.assign({}, t)).concat(level.transitions.slice(0, 5).map((t) => Object.assign({}, t)));
      v.alpha = Math.round(Math.min(1, level.alpha * 1.1) * 1000) / 1000;
    }
    return v;
  }

  function makeSarsaVariant(level, tag, mode) {
    const v = clone(level);
    v.id = level.id + tag;
    v.hidden = true;
    if (mode === 0) {
      v.transitions = level.transitions.slice().reverse().map((t) => Object.assign({}, t));
    } else {
      v.transitions = level.transitions.map((t) => Object.assign({}, t)).concat(level.transitions.slice(0, 4).map((t) => Object.assign({}, t)));
      v.gamma = Math.round(level.gamma * 0.95 * 1000) / 1000;
    }
    return v;
  }

  function makeMcTdVariant(level, tag, mode) {
    const v = clone(level);
    v.id = level.id + tag;
    v.hidden = true;
    if (mode === 0) {
      v.episodes = level.episodes.slice().reverse().map((ep) => clone(ep));
    } else {
      v.gamma = Math.round(level.gamma * 0.95 * 1000) / 1000;
      v.alpha = Math.round(level.alpha * 0.9 * 1000) / 1000;
      v.episodes = level.episodes.map((ep) => ({
        states: ep.states.slice(),
        rewards: ep.rewards.map((r) => Math.round(r * 1.2 * 1000) / 1000),
      }));
    }
    return v;
  }

  function normalizeProbs(probs) {
    const total = probs.reduce((a, b) => a + b, 0);
    return probs.map((p) => Math.round((p / total) * 10000) / 10000);
  }

  function makeReinforceVariant(level, tag, mode) {
    const v = clone(level);
    v.id = level.id + tag;
    v.hidden = true;
    if (mode === 0) {
      v.episodes = level.episodes.slice().reverse().map((ep) => ({
        states: clone(ep.states),
        actions: ep.actions.slice(),
        probs: clone(ep.probs),
        rewards: ep.rewards.map((r) => Math.round(r * 1.5 * 1000) / 1000),
      }));
    } else {
      v.gamma = Math.round(level.gamma * 0.95 * 1000) / 1000;
      v.episodes = level.episodes.map((ep) => ({
        states: clone(ep.states),
        actions: ep.actions.slice(),
        probs: ep.probs.map((p) => normalizeProbs(p.map((x) => x * 0.9 + 0.05))),
        rewards: ep.rewards.slice(),
      }));
    }
    return v;
  }

  function makeGaeVariant(level, tag, mode) {
    const v = clone(level);
    v.id = level.id + tag;
    v.hidden = true;
    if (mode === 0) {
      v.episodes = level.episodes.slice().reverse().map((ep) => ({
        states: clone(ep.states),
        rewards: ep.rewards.slice(),
        values: ep.values.map((x, i) => Math.round((x + 0.05 * ((i % 3) - 1)) * 1000) / 1000),
      }));
    } else {
      v.gamma = Math.round(level.gamma * 0.95 * 1000) / 1000;
      v.lam = Math.round(Math.min(1, Math.max(0.2, level.lam * 0.85)) * 1000) / 1000;
    }
    return v;
  }

  function makePpoVariant(level, tag, mode) {
    const v = clone(level);
    v.id = level.id + tag;
    v.hidden = true;
    if (mode === 0) {
      v.batch = level.batch.slice().reverse().map((b) => ({ old_probs: b.old_probs.slice(), new_probs: b.new_probs.slice(), action: b.action, advantage: b.advantage }));
      v.clip_eps = Math.round(level.clip_eps * 0.8 * 1000) / 1000;
    } else {
      v.batch = level.batch.map((b) => ({
        old_probs: b.old_probs.slice(),
        new_probs: normalizeProbs(b.new_probs.map((x) => x * 0.9 + 0.05)),
        action: b.action,
        advantage: Math.round(b.advantage * 0.9 * 1000) / 1000,
      }));
    }
    return v;
  }

  function makeSnakeVariant(level, tag, mode) {
    const v = clone(level);
    v.id = level.id + tag;
    v.hidden = true;
    if (mode === 0) {
      v.seeds = level.seeds.map((s) => s + 1000);
    } else {
      v.obstacles = (level.obstacles || []).map(([r, c]) => [r, level.cols - 1 - c]).sort((a, b) => a[0] - b[0] || a[1] - b[1]);
      v.seeds = level.seeds.map((s) => s + 2000);
    }
    return v;
  }

  function makeVariants(level) {
    if (level._variants) return level._variants;
    let variants = [];
    if (level.mode === "bandit") variants = [makeBanditVariant(level, "-h1", 0), makeBanditVariant(level, "-h2", 1)];
    else if (level.mode === "value_iter") variants = [makeValueIterVariant(level, "-h1", 0), makeValueIterVariant(level, "-h2", 1)];
    else if (level.mode === "q_update") variants = [makeQUpdateVariant(level, "-h1", 0), makeQUpdateVariant(level, "-h2", 1)];
    else if (level.mode === "sarsa") variants = [makeSarsaVariant(level, "-h1", 0), makeSarsaVariant(level, "-h2", 1)];
    else if (level.mode === "mc_td") variants = [makeMcTdVariant(level, "-h1", 0), makeMcTdVariant(level, "-h2", 1)];
    else if (level.mode === "reinforce") variants = [makeReinforceVariant(level, "-h1", 0), makeReinforceVariant(level, "-h2", 1)];
    else if (level.mode === "gae") variants = [makeGaeVariant(level, "-h1", 0), makeGaeVariant(level, "-h2", 1)];
    else if (level.mode === "ppo") variants = [makePpoVariant(level, "-h1", 0), makePpoVariant(level, "-h2", 1)];
    else if (level.mode === "snake") variants = [makeSnakeVariant(level, "-h1", 0), makeSnakeVariant(level, "-h2", 1)];
    level._variants = variants;
    return variants;
  }

  const DL = {
    mulberry32,
    maxAbsErr,
    isNumMat,
    isNumVec,
    DIRS,
    ACTION_NAMES,
    prepareBandit,
    banditState,
    banditApply,
    banditRefPolicy,
    banditReference,
    finalizeBandit,
    gridStep,
    valueIterSolve,
    valueIterPath,
    valueIterReference,
    evaluateValueIter,
    qUpdateReference,
    sarsaReference,
    evaluateQUpdate,
    evaluateSarsa,
    mcTdReference,
    evaluateMcTd,
    reinforceReference,
    evaluateReinforce,
    gaeReference,
    evaluateGae,
    ppoReference,
    evaluatePpo,
    snakeInit,
    snakePlaceFood,
    snakeView,
    snakeStep,
    snakeRefPolicy,
    snakeReference,
    finalizeSnake,
    makeVariants,
  };
  root.DL = DL;
  if (typeof module !== "undefined" && module.exports) module.exports = DL;
})(typeof window !== "undefined" ? window : globalThis);
