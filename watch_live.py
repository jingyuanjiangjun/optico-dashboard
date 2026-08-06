"""
watch_live.py — 实时监控 OptiCo 输出目录, 增量写 events.jsonl
================================================================
方案 B: 不改 OptiCo。轮询 OUTPUT_PATH 目录,
检测 report.csv 新增的行(新轮次), 把新轮转成事件追加到 events.jsonl。
Dashboard 开 Live mode 读这个 events.jsonl, 实时刷新。

用法:
    # 监控单个实验目录
    python watch_live.py --input output_0730/output_llama3_8B_n2
                          --output live_events.jsonl
                          --interval 5

    # 监控整个日期目录(自动找当前正在写的实验)
    python watch_live.py --input output_0730

Ctrl+C 停止。
"""

import json
import os
import re
import sys
import time
import argparse
from datetime import datetime, timedelta
from pathlib import Path

import replay


def find_experiment_dirs(root: Path) -> list:
    """Recursively find experiment dirs (any directory containing report.csv)."""
    results = []
    root = Path(root)
    if (root / "report.csv").exists():
        results.append(root)
    for report in root.rglob("report.csv"):
        results.append(report.parent)
    seen = set()
    unique = []
    for p in results:
        key = str(p)
        if key not in seen:
            seen.add(key)
            unique.append(p)
    return unique


def resolve_input_path(inp: str) -> str:
    """Resolve a root/date dir to the latest modified experiment dir."""
    p = Path(inp)
    if not p.is_dir():
        return inp
    candidates = find_experiment_dirs(p)
    if not candidates:
        return inp
    return str(max(candidates, key=lambda d: d.stat().st_mtime))


def events_for_iteration(data: dict, it_num: int, base_time=None) -> list:
    """Generate iteration events (reuses replay's validation-before-training flow)."""
    return replay.events_for_iteration(data, it_num, base_time)





def parse_live_training(exp_dir, it_num):
    """Parse latest throughput / latency from a running megatron log."""
    log_dir = Path(exp_dir) / str(it_num) / "megatron_log"
    throughput = 0.0
    latency = 0.0
    steps = 0
    if log_dir.is_dir():
        for f in sorted(log_dir.glob("*.txt")):
            try:
                text = f.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            matches = re.findall(
                r"throughput per GPU \(TFLOP/s/GPU\): ([\d.]+)"
                r"|throughput \(tflops/sec/GPU\) : ([\d.]+)",
                text,
            )
            if matches:
                val = matches[-1][0] or matches[-1][1]
                try:
                    throughput = float(val)
                    steps = len(matches)
                except (TypeError, ValueError):
                    pass
            lat = re.findall(r"elapsed time per iteration \(ms\): ([\d.]+)", text)
            if lat:
                try:
                    latency = float(lat[-1]) / 1000.0
                except (TypeError, ValueError):
                    pass
    return throughput, latency, steps


def parse_live_memory(exp_dir, it_num):
    """Parse latest GPU memory usage from memory.txt."""
    mem_file = Path(exp_dir) / str(it_num) / "memory.txt"
    used = 0
    limit = 0
    util = 0.0
    try:
        lines = mem_file.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return used, limit, util
    for line in reversed(lines):
        m = re.search(r"(\d+)MiB\s+(\d+)MiB\s+(\d+)%", line)
        if m:
            used = int(m.group(1))
            limit = int(m.group(2))
            util = float(m.group(3))
            break
    return used, limit, util


def live_config_from_data(it_data, suggestion):
    """Build config dict from parameters.json, fallback to suggestion."""
    params = it_data.get("parameters") or {}
    if params:
        return {k: v for k, v in params.items() if k not in ("timestamp", "iteration", "event")}
    sug = suggestion or {}
    items = []
    if isinstance(sug, dict):
        items = sug.get("suggestion", {}).get("parameters", []) or []
    cfg = {}
    for p in items:
        if isinstance(p, dict) and "name" in p:
            cfg[p["name"]] = p.get("suggested_value")
    return cfg


def live_events_for_iteration(data: dict, it_num: int, base_time=None) -> list:
    """Generate snapshot events for a currently-running (incomplete) iteration."""
    rows = data.get("report", [])
    if it_num <= len(rows):
        return replay.events_for_iteration(data, it_num, base_time)

    it_data = data["iterations"].get(it_num, {})
    fixed = data.get("fixed_args") or {}
    exp_dir = data.get("dir", "")
    base_time = base_time or datetime.now()

    def ts(seconds=0):
        return (base_time + timedelta(seconds=seconds)).isoformat()

    events = []
    events.append({"timestamp": ts(0), "event": "iteration_started", "iteration": it_num})

    config = live_config_from_data(it_data, it_data.get("suggestion"))
    suggestion_reason = str(it_data.get("suggestion", {}).get("reason", ""))[:200]

    events.append({"timestamp": ts(1), "event": "agent_started", "iteration": it_num, "agent": "Aa"})
    events.append({"timestamp": ts(2), "event": "agent_finished", "iteration": it_num,
                   "agent": "Aa", "success": True,
                   "summary": str(it_data.get("analyze_result", ""))[:200]})
    events.append({"timestamp": ts(3), "event": "agent_started", "iteration": it_num, "agent": "Ag"})
    events.append({"timestamp": ts(4), "event": "config_generated", "iteration": it_num,
                   "config": config, "rationale": suggestion_reason})
    events.append({"timestamp": ts(5), "event": "agent_finished", "iteration": it_num,
                   "agent": "Ag", "success": True})

    analyzer = it_data.get("analyzer") or {}
    rejections = analyzer.get("rejections", [])
    for i, rej in enumerate(rejections):
        attempt = rej.get("attempt", i + 1)
        events.append({"timestamp": ts(6 + i * 3), "event": "agent_started",
                       "iteration": it_num, "agent": "Av"})
        events.append({"timestamp": ts(7 + i * 3), "event": "validation_rejected",
                       "iteration": it_num, "agent": "Av", "attempt": attempt,
                       "kind": rej.get("kind", "Validation Failed"),
                       "reason": rej.get("reason", "")})
        events.append({"timestamp": ts(8 + i * 3), "event": "agent_finished",
                       "iteration": it_num, "agent": "Av", "success": False})

    feasibility = it_data.get("feasibility") or {}
    validation_ok = (
        feasibility.get("feasibility_result") == "success"
        or feasibility.get("validation_result") == "VALID"
    )
    if validation_ok:
        offset = 6 + len(rejections) * 3
        events.append({"timestamp": ts(offset), "event": "agent_started",
                       "iteration": it_num, "agent": "Av"})
        events.append({"timestamp": ts(offset + 1), "event": "validation_finished",
                       "iteration": it_num, "agent": "Av", "status": "success",
                       "executability": feasibility.get("executability", {}),
                       "worth_it": feasibility.get("worth_it", {}),
                       "validation_result": feasibility.get("validation_result", ""),
                       "feasibility_result": feasibility.get("feasibility_result", "success"),
                       "summary": f"Feasibility accepted after {analyzer.get('rounds', 1)} round(s)"})
        events.append({"timestamp": ts(offset + 2), "event": "agent_finished",
                       "iteration": it_num, "agent": "Av", "success": True})

    monitor_result = str(it_data.get("monitor_result", "")).strip().lower()
    log_dir = Path(exp_dir) / str(it_num) / "megatron_log"
    training_active = log_dir.exists() or bool(monitor_result) or bool(it_data.get("oom"))
    if training_active:
        events.append({"timestamp": ts(30), "event": "tool_started", "iteration": it_num})
        throughput, latency, steps = parse_live_training(exp_dir, it_num)
        mem_used, mem_limit, mem_util = parse_live_memory(exp_dir, it_num)
        tgs = replay.compute_tgs(latency, fixed)
        mfu = round(throughput / 312.0, 6) if throughput > 0 else 0.0
        metrics = {
            "MFU": mfu,
            "TFLOPS": round(throughput, 2),
            "TGS": tgs,
            "memory_used_mb": mem_used,
            "memory_limit_mb": mem_limit if mem_limit else 81920,
            "latency_seconds": latency,
        }
        if monitor_result in ("success", "fail"):
            success = monitor_result == "success"
            events.append({"timestamp": ts(31), "event": "tool_finished",
                           "iteration": it_num, "success": success, "metrics": metrics})
            if not success:
                loc_err = str(it_data.get("loc_error", ""))
                events.append({"timestamp": ts(32), "event": "agent_started",
                               "iteration": it_num, "agent": "Af"})
                events.append({"timestamp": ts(33), "event": "error_diagnosis_finished",
                               "iteration": it_num, "agent": "Af",
                               "diagnosis": loc_err[:200] or "Training failed"})
        else:
            events.append({"timestamp": ts(31), "event": "tool_progress",
                           "iteration": it_num, "step": min(steps, 5), "total_steps": 5,
                           "elapsed_seconds": latency, "metrics": metrics})

    return events


def main():
    parser = argparse.ArgumentParser(description="Watch OptiCo output dir, incrementally write events.jsonl")
    parser.add_argument("--input", "-i", required=True,
                        help="实验目录 或 含多个 output_* 的根目录")
    parser.add_argument("--output", "-o", default="live_events.jsonl",
                        help="输出 events.jsonl 路径")
    parser.add_argument("--interval", "-t", type=int, default=5,
                        help="轮询间隔(秒), 默认 5")
    args = parser.parse_args()

    exp_path = resolve_input_path(args.input)
    print(f"📡 Watching: {exp_path}")
    print(f"   Output:    {args.output}")
    print(f"   Interval:  {args.interval}s")
    print("   Ctrl+C 停止\n")

    last_iter = 0          # 已处理到第几轮
    wrote_started = False  # 是否已写 experiment_started
    wrote_finished = False  # 是否已写 experiment_finished

    while True:
        try:
            data = replay.load_experiment(exp_path)
            report_rows = data.get("report", [])
            current_iter = len(report_rows)  # report.csv 有几行数据 = 几轮

            # 新事件要追加
            new_events = []

            # 首次: 写 experiment_started
            if not wrote_started and report_rows:
                exp_name = data.get("exp_name", os.path.basename(exp_path))
                new_events.append({
                    "timestamp": datetime.now().isoformat(),
                    "event": "experiment_started",
                    "experiment_name": exp_name,
                })
                wrote_started = True

            # 新轮次: 从 last_iter+1 到 current_iter
            for it in range(last_iter + 1, current_iter + 1):
                evts = events_for_iteration(data, it)
                new_events.extend(evts)
                if evts:
                    last_iter = it
                    print(f"  [{time.strftime('%H:%M:%S')}] +Iter {it}: {len(evts)} events")

            if new_events:
                with open(args.output, "a", encoding="utf-8") as f:
                    for evt in new_events:
                        f.write(json.dumps(evt, ensure_ascii=False) + "\n")
                print(f"  → 已追加 {len(new_events)} events → {args.output}")

            # 检测 experiment_finished (early_stop.json 出现, 只写一次)
            if not wrote_finished and data.get("early_stop"):
                es = data["early_stop"]
                es_reason = str(es.get("reason", es.get("message", "")))[:200] if isinstance(es, dict) else ""
                # 统计整个 events.jsonl 里的最佳 MFU
                best_val = 0.0
                if os.path.exists(args.output):
                    with open(args.output, encoding="utf-8") as f:
                        for line in f:
                            if not line.strip():
                                continue
                            try:
                                ev = json.loads(line)
                                if ev.get("event") == "tool_finished" and ev.get("success", False):
                                    best_val = max(best_val, ev["metrics"].get("MFU", 0.0))
                            except json.JSONDecodeError:
                                pass
                with open(args.output, "a", encoding="utf-8") as f:
                    f.write(json.dumps({
                        "timestamp": datetime.now().isoformat(),
                        "event": "experiment_finished",
                        "total_iterations": current_iter,
                        "best_mfu": round(best_val, 4),
                        "termination_reason": es_reason or "early_stop",
                    }, ensure_ascii=False) + "\n")
                wrote_finished = True
                print("  ✓ experiment_finished 已写入")

        except KeyboardInterrupt:
            print("\n👋 已停止")
            sys.exit(0)
        except Exception as ex:
            print(f"  ⚠ {ex}")

        time.sleep(args.interval)


if __name__ == "__main__":
    main()
