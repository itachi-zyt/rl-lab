"use strict";

const http = require("http");
const fs = require("fs");
const path = require("path");
const os = require("os");
const { spawn, spawnSync } = require("child_process");
const DL = require("./engine.js");

const ROOT = __dirname;
const JUDGE = path.join(ROOT, "judge");
const PORT = Number(process.env.PORT || 8767);
const IS_WIN = process.platform === "win32";
const PYTHON = process.env.PYTHON || (IS_WIN ? "python" : "python3");
const MAX_BODY = 16 * 1024 * 1024;
const MODES = ["bandit", "value_iter", "q_update", "sarsa", "mc_td", "reinforce", "gae", "ppo", "snake"];
const INTERACTIVE = new Set(["bandit", "snake"]);

function commandExists(cmd, args) {
  try {
    const r = spawnSync(cmd, args, { encoding: "utf8", timeout: 5000 });
    return r.status === 0;
  } catch (e) {
    return false;
  }
}
const health = { python: commandExists(PYTHON, ["--version"]) };

const MIME = {
  ".html": "text/html; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".js": "text/javascript; charset=utf-8",
  ".json": "application/json; charset=utf-8",
  ".png": "image/png",
  ".svg": "image/svg+xml",
  ".ico": "image/x-icon",
  ".md": "text/markdown; charset=utf-8",
};

function sendJson(res, status, obj) {
  const body = JSON.stringify(obj);
  res.writeHead(status, {
    "Content-Type": "application/json; charset=utf-8",
    "Content-Length": Buffer.byteLength(body),
    "Cache-Control": "no-store",
  });
  res.end(body);
}

function readBody(req) {
  return new Promise((resolve, reject) => {
    let size = 0;
    const chunks = [];
    req.on("data", (c) => {
      size += c.length;
      if (size > MAX_BODY) {
        reject(new Error("请求体过大"));
        req.destroy();
        return;
      }
      chunks.push(c);
    });
    req.on("end", () => resolve(Buffer.concat(chunks).toString("utf8")));
    req.on("error", reject);
  });
}

function makeTemp() {
  return fs.mkdtempSync(path.join(os.tmpdir(), "rllab-"));
}
function cleanupDir(dir) {
  try {
    fs.rmSync(dir, { recursive: true, force: true });
  } catch (e) {
    /* ignore */
  }
}

function runProcess(cmd, args, opts) {
  const options = opts || {};
  return new Promise((resolve) => {
    let child;
    try {
      child = spawn(cmd, args, { cwd: options.cwd });
    } catch (e) {
      resolve({ code: -2, stdout: "", stderr: String(e) });
      return;
    }
    let stdout = "";
    let stderr = "";
    let done = false;
    const finish = (r) => {
      if (done) return;
      done = true;
      clearTimeout(timer);
      resolve(r);
    };
    const timer = setTimeout(() => {
      try {
        child.kill("SIGKILL");
      } catch (e) {
        /* ignore */
      }
      finish({ code: -1, stdout, stderr, timeout: true });
    }, options.timeout || 8000);
    child.stdout.on("data", (d) => (stdout += d));
    child.stderr.on("data", (d) => (stderr += d));
    child.on("error", (e) => finish({ code: -2, stdout, stderr: stderr + String(e) }));
    child.on("close", (code) => finish({ code, stdout, stderr }));
  });
}

function prepare(code) {
  if (!health.python) return { error: "本机没有可用的 python，请检查 PATH（可设 PYTHON 环境变量）" };
  const dir = makeTemp();
  fs.writeFileSync(path.join(dir, "user.py"), code, "utf8");
  fs.copyFileSync(path.join(JUDGE, "harness_once.py"), path.join(dir, "harness_once.py"));
  fs.copyFileSync(path.join(JUDGE, "harness_step.py"), path.join(dir, "harness_step.py"));
  return { dir, cleanup: () => cleanupDir(dir) };
}

function evaluateValue(mode, level, value) {
  if (mode === "value_iter") return DL.evaluateValueIter(level, value);
  if (mode === "q_update") return DL.evaluateQUpdate(level, value);
  if (mode === "sarsa") return DL.evaluateSarsa(level, value);
  if (mode === "mc_td") return DL.evaluateMcTd(level, value);
  if (mode === "reinforce") return DL.evaluateReinforce(level, value);
  if (mode === "gae") return DL.evaluateGae(level, value);
  if (mode === "ppo") return DL.evaluatePpo(level, value);
  return { ok: false, stars: 0, error: "不支持的模式：" + mode };
}

async function runOnce(prep, mode, level) {
  const inputPath = path.join(prep.dir, "input.json");
  const outputPath = path.join(prep.dir, "result.json");
  fs.writeFileSync(inputPath, JSON.stringify(level), "utf8");
  try {
    fs.unlinkSync(outputPath);
  } catch (e) {
    /* ignore */
  }
  const proc = await runProcess(
    PYTHON,
    [path.join(prep.dir, "harness_once.py"), mode, inputPath, outputPath],
    { cwd: prep.dir, timeout: 8000 }
  );
  let payload = null;
  try {
    payload = JSON.parse(fs.readFileSync(outputPath, "utf8"));
  } catch (e) {
    payload = null;
  }
  let logs = (proc.stdout || "") + (proc.stderr || "") + (payload && payload.logs ? payload.logs : "");
  if (logs.length > 8000) logs = logs.slice(-8000);
  if (proc.timeout) return { ok: false, stars: 0, error: "运行超时（可能死循环）", logs };
  if (!payload) {
    return {
      ok: false,
      stars: 0,
      error: "程序异常退出" + (proc.code ? `（exit ${proc.code}）` : "") + (proc.stderr ? "\n" + proc.stderr.slice(-1500) : ""),
      logs,
    };
  }
  if (payload.ok === false) return { ok: false, stars: 0, error: payload.error || "执行失败", logs };
  const result = evaluateValue(mode, level, payload.value);
  result.logs = logs;
  return result;
}

class LineRPC {
  constructor(child) {
    this.child = child;
    this.buf = "";
    this.pending = [];
    this.stderr = "";
    this.closed = false;
    child.stdout.setEncoding("utf8");
    child.stdout.on("data", (chunk) => {
      this.buf += chunk;
      let idx;
      while ((idx = this.buf.indexOf("\n")) >= 0) {
        const line = this.buf.slice(0, idx);
        this.buf = this.buf.slice(idx + 1);
        const p = this.pending.shift();
        if (p) {
          clearTimeout(p.timer);
          try {
            p.resolve(JSON.parse(line));
          } catch (e) {
            p.reject(new Error("协议解析失败：" + line.slice(0, 160)));
          }
        }
      }
    });
    child.stderr.setEncoding("utf8");
    child.stderr.on("data", (c) => {
      this.stderr += c;
      if (this.stderr.length > 16000) this.stderr = this.stderr.slice(-16000);
    });
    child.on("error", (e) => {
      this.closed = true;
      this.fail(e);
    });
    child.on("close", () => {
      this.closed = true;
      this.fail(new Error("进程已退出"));
    });
  }
  fail(err) {
    while (this.pending.length) {
      const p = this.pending.shift();
      clearTimeout(p.timer);
      p.reject(err);
    }
  }
  call(obj, timeout) {
    return new Promise((resolve, reject) => {
      if (this.closed) {
        reject(new Error("进程已退出"));
        return;
      }
      const timer = setTimeout(() => {
        try {
          this.child.kill("SIGKILL");
        } catch (e) {
          /* ignore */
        }
        this.closed = true;
        this.fail(new Error("单步超时（可能死循环）"));
      }, timeout || 4000);
      this.pending.push({ resolve, reject, timer });
      try {
        this.child.stdin.write(JSON.stringify(obj) + "\n");
      } catch (e) {
        clearTimeout(timer);
        reject(e);
      }
    });
  }
  kill() {
    this.closed = true;
    try {
      this.child.kill("SIGKILL");
    } catch (e) {
      /* ignore */
    }
    this.fail(new Error("进程已结束"));
  }
}

async function runBandit(prep, level) {
  const started = Date.now();
  const child = spawn(PYTHON, [path.join(prep.dir, "harness_step.py")], { cwd: prep.dir });
  const rpc = new LineRPC(child);
  const env = DL.prepareBandit(level);
  const stats = { counts: new Array(level.k).fill(0), sums: new Array(level.k).fill(0), total: 0, regret: 0 };
  const trace = [];
  let error = null;
  let lastArm = -1;
  let lastReward = 0;
  for (let t = 0; t < level.rounds; t++) {
    if (Date.now() - started > 30000) {
      error = "总运行超时";
      break;
    }
    const state = DL.banditState(level, env, stats, t, lastArm, lastReward);
    let payload;
    try {
      payload = await rpc.call(state, t === 0 ? 8000 : 4000);
    } catch (e) {
      error = e && e.message ? e.message : String(e);
      break;
    }
    if (!payload || payload.ok === false) {
      error = (payload && (payload.error || payload.__error)) || "策略执行失败";
      break;
    }
    const arm = payload.value;
    if (typeof arm !== "number" || !Number.isInteger(arm) || arm < 0 || arm >= level.k) {
      error = `第 ${t + 1} 轮返回的动作非法：需要 0..${level.k - 1} 的整数，收到 ${JSON.stringify(arm)}`;
      break;
    }
    const r = DL.banditApply(level, env, stats, t, arm);
    lastArm = arm;
    lastReward = r.reward;
    trace.push(r.snap);
  }
  rpc.kill();
  const result = DL.finalizeBandit(level, trace, error, Date.now() - started);
  result.logs = (rpc.stderr || "").slice(-8000);
  return result;
}

async function runSnake(prep, level) {
  const started = Date.now();
  const child = spawn(PYTHON, [path.join(prep.dir, "harness_step.py")], { cwd: prep.dir });
  const rpc = new LineRPC(child);
  const trace = [];
  const games = [];
  let totalFoods = 0;
  let totalSteps = 0;
  let error = null;
  for (let g = 0; g < level.seeds.length && !error; g++) {
    const env = DL.snakeInit(level, level.seeds[g]);
    DL.snakePlaceFood(env);
    trace.push(Object.assign({ game: g }, DL.snakeView(env)));
    while (!env.done) {
      if (Date.now() - started > 30000) {
        error = "总运行超时";
        break;
      }
      const state = DL.snakeView(env);
      let payload;
      try {
        payload = await rpc.call(state, state.step === 0 && g === 0 ? 8000 : 4000);
      } catch (e) {
        error = e && e.message ? e.message : String(e);
        break;
      }
      if (!payload || payload.ok === false) {
        error = (payload && (payload.error || payload.__error)) || "策略执行失败";
        break;
      }
      const action = payload.value;
      if (typeof action !== "number" || !Number.isInteger(action) || action < 0 || action > 3) {
        error = `返回的动作非法：需要 0..3 的整数，收到 ${JSON.stringify(action)}`;
        break;
      }
      const snap = DL.snakeStep(env, action);
      trace.push(Object.assign({ game: g }, snap));
    }
    games.push({ foods: env.foods, steps: env.steps, dead: env.dead });
    totalFoods += env.foods;
    totalSteps += env.steps;
  }
  rpc.kill();
  const result = DL.finalizeSnake(level, trace, totalFoods, totalSteps, games, error, Date.now() - started);
  result.logs = (rpc.stderr || "").slice(-8000);
  return result;
}

async function evaluateRemote(prep, mode, level) {
  if (prep.error) return { ok: false, stars: 0, error: prep.error, logs: "" };
  if (mode === "bandit") return await runBandit(prep, level);
  if (mode === "snake") return await runSnake(prep, level);
  return await runOnce(prep, mode, level);
}

async function handleRun(req, res) {
  const body = JSON.parse(await readBody(req));
  const { lang, mode, code, level } = body;
  if (lang !== "python") return sendJson(res, 400, { error: "该服务只支持 Python 判题" });
  if (!MODES.includes(mode)) return sendJson(res, 400, { error: "不支持的模式" });
  if (!level || typeof code !== "string") return sendJson(res, 400, { error: "缺少 code 或 level" });
  const prep = prepare(code);
  try {
    const result = await evaluateRemote(prep, mode, level);
    sendJson(res, 200, { result, logs: result.logs || "" });
  } finally {
    if (prep.cleanup) prep.cleanup();
  }
}

async function handleSubmit(req, res) {
  const body = JSON.parse(await readBody(req));
  const { lang, mode, code, tests } = body;
  if (lang !== "python") return sendJson(res, 400, { error: "该服务只支持 Python 判题" });
  if (!MODES.includes(mode)) return sendJson(res, 400, { error: "不支持的模式" });
  if (!Array.isArray(tests) || !tests.length) return sendJson(res, 400, { error: "缺少 tests" });
  if (typeof code !== "string") return sendJson(res, 400, { error: "缺少 code" });
  const prep = prepare(code);
  const rows = [];
  let logs = "";
  try {
    for (const test of tests) {
      const result = await evaluateRemote(prep, mode, test.level);
      if (result.logs) {
        logs += result.logs;
        if (logs.length > 20000) logs = logs.slice(-20000);
      }
      rows.push({ levelId: test.level.id, levelName: test.level.name, name: test.name, result });
    }
  } finally {
    if (prep.cleanup) prep.cleanup();
  }
  sendJson(res, 200, { rows, logs });
}

function serveStatic(req, res) {
  const url = new URL(req.url, "http://localhost");
  let pathname = decodeURIComponent(url.pathname);
  if (pathname === "/") pathname = "/index.html";
  const file = path.resolve(ROOT, "." + pathname);
  if (!file.startsWith(ROOT + path.sep) && file !== ROOT) {
    res.writeHead(403);
    res.end("Forbidden");
    return;
  }
  fs.readFile(file, (err, data) => {
    if (err) {
      res.writeHead(404, { "Content-Type": "text/plain; charset=utf-8" });
      res.end("Not found");
      return;
    }
    res.writeHead(200, {
      "Content-Type": MIME[path.extname(file).toLowerCase()] || "application/octet-stream",
      "Cache-Control": "no-cache",
    });
    res.end(data);
  });
}

const server = http.createServer(async (req, res) => {
  try {
    if (req.method === "GET" && req.url === "/api/health") return sendJson(res, 200, health);
    if (req.method === "POST" && req.url === "/api/run") return await handleRun(req, res);
    if (req.method === "POST" && req.url === "/api/submit") return await handleSubmit(req, res);
    serveStatic(req, res);
  } catch (e) {
    sendJson(res, 500, { error: e && e.message ? e.message : String(e) });
  }
});

server.listen(PORT, "127.0.0.1", () => {
  console.log(`RL Game Lab: http://127.0.0.1:${PORT}/`);
  console.log(`python: ${health.python ? PYTHON : "NOT FOUND"}`);
});
