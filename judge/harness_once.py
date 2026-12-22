import contextlib
import io
import json
import sys
import traceback


def main():
    mode = sys.argv[1]
    in_path = sys.argv[2]
    out_path = sys.argv[3]
    with open(in_path, encoding="utf-8") as f:
        data = json.load(f)
    code = open("user.py", encoding="utf-8").read()
    logs = io.StringIO()
    ns = {"__name__": "__user__"}
    result = {"ok": False, "error": "unknown error"}
    try:
        with contextlib.redirect_stdout(logs):
            exec(compile(code, "user.py", "exec"), ns)
            if mode == "value_iter":
                value = ns["solve"](
                    data["grid"],
                    data["gamma"],
                    data["step_reward"],
                    data["goal_reward"],
                    data["trap_reward"],
                )
            elif mode == "q_update" or mode == "sarsa":
                value = ns["solve"](data["Q0"], data["transitions"], data["alpha"], data["gamma"])
            elif mode == "mc_td":
                value = ns["solve"](
                    data["episodes"],
                    data["n_states"],
                    data["gamma"],
                    data["alpha"],
                    data["passes"],
                    data["method"],
                )
            elif mode == "reinforce":
                value = ns["solve"](data["episodes"], data["gamma"], data["baseline"], data["n_actions"])
            elif mode == "gae":
                value = ns["solve"](data["episodes"], data["gamma"], data["lam"])
            elif mode == "ppo":
                value = ns["solve"](data["batch"], data["clip_eps"], data["ent_coef"])
            else:
                raise RuntimeError("unsupported mode: " + mode)
        result = {"ok": True, "value": value}
    except BaseException:
        result = {"ok": False, "error": traceback.format_exc(limit=4)}
    result["logs"] = logs.getvalue()[-8000:]
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False)


if __name__ == "__main__":
    main()
