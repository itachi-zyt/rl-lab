import json
import sys
import traceback

real_out = sys.stdout
sys.stdout = sys.stderr

try:
    code = open("user.py", encoding="utf-8").read()
    ns = {"__name__": "__user__"}
    exec(compile(code, "user.py", "exec"), ns)
    policy = ns["policy"]
except BaseException:
    real_out.write(json.dumps({"ok": False, "error": traceback.format_exc(limit=4)}, ensure_ascii=False) + "\n")
    real_out.flush()
    sys.exit(0)

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    try:
        state = json.loads(line)
        value = policy(state)
        out = {"ok": True, "value": value}
    except BaseException:
        out = {"ok": False, "error": traceback.format_exc(limit=3)}
    real_out.write(json.dumps(out, ensure_ascii=False) + "\n")
    real_out.flush()
