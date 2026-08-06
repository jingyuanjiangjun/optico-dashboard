"""
Replay — 从真实实验输出回放 events.jsonl
=========================================
读取 output_0729/ 或 output_0730/ 目录，
提取 report.csv + parameters.json + suggestion.json 等信息，
生成标准 events.jsonl 供 Dashboard 消费。

用法:
    # 回放单个实验
    python replay.py --input output_0730/output_llama3_8B_n2 --output events.jsonl

    # 扫描所有实验并列出
    python replay.py --scan output_0729

    # 批量回放所有实验
    python replay.py --scan output_0730 --output-dir replay_outputs/
"""

import json
import csv
import re
from datetime import datetime, timedelta
from pathlib import Path
from typing import List, Optional
from collections import defaultdict


def parse_report_csv(csv_path: str) -> List[dict]:
    """解析 report.csv → 迭代历史列表"""
    rows = []
    try:
        with open(csv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                rows.append(row)
    except FileNotFoundError:
        print(f"  ⚠ report.csv not found: {csv_path}")
    return rows


def parse_parameters_json(json_path: str) -> Optional[dict]:
    """解析某轮 iteration 的 parameters.json"""
    try:
        with open(json_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def parse_best_parameters(json_path: str) -> Optional[dict]:
    """解析 best_parameters.json"""
    return parse_parameters_json(json_path)


def parse_suggestion_json(json_path: str) -> Optional[dict]:
    """解析 suggestion.json"""
    return parse_parameters_json(json_path)


def parse_early_stop(json_path: str) -> Optional[dict]:
    """解析 early_stop.json"""
    return parse_parameters_json(json_path)


def parse_fixed_args(json_path: str) -> Optional[dict]:
    """解析 fixed_args.json"""
    return parse_parameters_json(json_path)


def parse_llm_stats(csv_path: str) -> List[dict]:
    """解析 llm_stats.csv"""
    rows = []
    try:
        with open(csv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                rows.append(row)
    except FileNotFoundError:
        pass
    return rows

def parse_analyzer_log(log_path) -> dict:
    """? analyzer ????????????????????"""
    text = ""
    try:
        text = Path(log_path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        pass

    rejections = []
    for m in re.finditer(r"^## (Validation Failed|Early Stop Rejected) \(Attempt #(\d+)\)\s*$", text, re.M):
        kind, attempt = m.group(1), int(m.group(2))
        reasons = []
        for line in text[m.end():].splitlines()[:40]:
            stripped = line.strip()
            if stripped.startswith("## "):
                break
            rm = re.match(r"^-?\s*Reason:\s*(.+)$", stripped)
            if rm:
                reasons.append(rm.group(1).strip())
        rejections.append({
            "kind": kind,
            "attempt": attempt,
            "reasons": reasons,
            "reason": "; ".join(reasons) or "No reason recorded",
        })

    rounds = 1
    m_rounds = re.search(r"Total Rounds:\s*(\d+)", text)
    if m_rounds:
        rounds = int(m_rounds.group(1))

    return {
        "rounds": max(rounds, len(rejections) + 1),
        "rejections": rejections,
        "validated": "feasibility success" in text.lower(),
        "has_conversation": bool(re.search(r"Validation failed, starting round|Early stop rejected, starting round", text, re.I)),
    }


def parse_mem_estimator_csv(csv_path: str) -> List[dict]:
    """?? mem_estimator.csv???????????????"""
    rows = []
    try:
        with open(csv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                rows.append(row)
    except FileNotFoundError:
        pass
    return rows


def aggregate_llm_stats(rows: List[dict]):
    """????? llm_stats.csv??? (per_iter, cumulative)?"""
    per_iter = defaultdict(lambda: {
        "calls": 0, "rounds": 0,
        "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0,
    })
    for r in rows:
        try:
            it = int(r.get("Iter") or 0)
        except (ValueError, TypeError):
            continue
        d = per_iter[it]
        d["calls"] += 1
        d["rounds"] = max(d["rounds"], int(r.get("Round") or 1))
        d["prompt_tokens"] += int(float(r.get("PromptTokens") or 0))
        d["completion_tokens"] += int(float(r.get("CompletionTokens") or 0))
        d["total_tokens"] += int(float(r.get("TotalTokens") or 0))

    cumulative = {
        "calls": 0, "rounds": 0,
        "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0,
    }
    for it in sorted(per_iter):
        for key in cumulative:
            if key == "rounds":
                cumulative[key] = max(cumulative[key], per_iter[it][key])
            else:
                cumulative[key] += per_iter[it][key]
        per_iter[it] = {**per_iter[it], **{"_cumulative": dict(cumulative)}}
    return per_iter, cumulative


def compute_tgs(iter_time: float, fixed_args: dict) -> float:
    """TGS = GBS * SEQ_LENGTH / IterTime(s)?"""
    gbs = fixed_args.get("global_batch_size") or 1024
    seq = fixed_args.get("seq_length") or 4096
    try:
        gbs = float(gbs)
        seq = float(seq)
    except (ValueError, TypeError):
        return 0.0
    if not iter_time or iter_time <= 0:
        return 0.0
    return round(gbs * seq / iter_time, 1)


def compute_best_result(data: dict) -> dict:
    """? best_parameters.json ? report.csv ???????"""
    fixed = data.get("fixed_args") or {}
    rows = data.get("report") or []

    def safe_float(val, default=0.0):
        try:
            return float(val) if val and val != "NULL" else default
        except (ValueError, TypeError):
            return default

    bp = data.get("best_parameters") or {}
    if bp.get("MFU"):
        it = bp.get("iter")
        row = {}
        if isinstance(it, int) and 0 < it <= len(rows):
            row = rows[it - 1]
        tgs = compute_tgs(safe_float(row.get("IterTime(s)")), fixed)
        return {
            "iteration": it,
            "mfu": safe_float(bp.get("MFU")),
            "tflops": safe_float(bp.get("TFLOPS")),
            "tgs": tgs,
            "memory_mb": safe_float(row.get("MemMax")),
            "config": bp.get("parameters") or {},
        }

    best = None
    for idx, row in enumerate(rows, start=1):
        result = str(row.get("Result", "")).lower()
        mfu = safe_float(row.get("MFU"))
        if result != "success" or mfu <= 0:
            continue
        if best is None or mfu > best["mfu"]:
            best = {
                "iteration": idx,
                "mfu": mfu,
                "tflops": safe_float(row.get("TFLOPS")),
                "tgs": compute_tgs(safe_float(row.get("IterTime(s)")), fixed),
                "memory_mb": safe_float(row.get("MemMax")),
                "config": {},
            }
    return best or {"iteration": None, "mfu": 0.0, "tflops": 0.0, "tgs": 0.0,
                    "memory_mb": 0, "config": {}}


def load_experiment(exp_dir: str) -> dict:
    """加载一个实验目录的所有数据"""
    exp_dir = Path(exp_dir)
    exp_name = exp_dir.name

    data = {
        "exp_name": exp_name,
        "dir": str(exp_dir),
        "report": [],
        "iterations": defaultdict(dict),  # {iter_num: {parameters, suggestion, monitor_result, ...}}
        "best_parameters": None,
        "early_stop": None,
        "fixed_args": None,
        "suggestion": None,
        "llm_stats": [],
        "mem_estimator": [],
    }

    # report.csv — 核心性能数据
    report_path = exp_dir / "report.csv"
    if report_path.exists():
        data["report"] = parse_report_csv(str(report_path))

    # best_parameters.json
    bp_path = exp_dir / "best_parameters.json"
    if bp_path.exists():
        data["best_parameters"] = parse_best_parameters(str(bp_path))

    # early_stop.json
    es_path = exp_dir / "early_stop.json"
    if es_path.exists():
        data["early_stop"] = parse_early_stop(str(es_path))

    # fixed_args.json
    fa_path = exp_dir / "fixed_args.json"
    if fa_path.exists():
        data["fixed_args"] = parse_fixed_args(str(fa_path))

    # suggestion.json
    sug_path = exp_dir / "suggestion.json"
    if sug_path.exists():
        data["suggestion"] = parse_suggestion_json(str(sug_path))

    # llm_stats.csv
    ls_path = exp_dir / "llm_stats.csv"
    if ls_path.exists():
        data["llm_stats"] = parse_llm_stats(str(ls_path))

    # mem_estimator.csv
    me_path = exp_dir / "mem_estimator.csv"
    if me_path.exists():
        data["mem_estimator"] = parse_mem_estimator_csv(str(me_path))

    # 每个 iteration 子目录
    for subdir in sorted(exp_dir.iterdir()):
        if not subdir.is_dir() or not subdir.name.isdigit():
            continue
        it_num = int(subdir.name)
        it_data = {}

        # parameters.json
        params_path = subdir / "parameters.json"
        if params_path.exists():
            it_data["parameters"] = parse_parameters_json(str(params_path))

        # suggestion.json
        sug_path = subdir / "suggestion.json"
        if sug_path.exists():
            it_data["suggestion"] = parse_suggestion_json(str(sug_path))

        # feasibility_result.json
        feas_path = subdir / "feasibility_result.json"
        if feas_path.exists():
            it_data["feasibility"] = parse_parameters_json(str(feas_path))

        # analyzer ?????????/????
        analyzer_paths = sorted(subdir.glob("analyzer_log_*_auto.log"))
        if analyzer_paths:
            it_data["analyzer"] = parse_analyzer_log(str(analyzer_paths[-1]))
        loc_error_paths = sorted(subdir.glob("analyzer_log_*_loc_error.log"))
        if loc_error_paths:
            it_data["analyzer_loc_error"] = parse_analyzer_log(str(loc_error_paths[-1]))

        # monitor_result.txt
        mon_path = subdir / "monitor_result.txt"
        if mon_path.exists():
            try:
                with open(mon_path, "r", encoding="utf-8") as f:
                    it_data["monitor_result"] = f.read()
            except:
                pass

        # memory.txt
        mem_path = subdir / "memory.txt"
        if mem_path.exists():
            try:
                with open(mem_path, "r", encoding="utf-8") as f:
                    it_data["memory"] = f.read().strip()
            except:
                pass

        # loc_error.txt
        le_path = subdir / "loc_error.txt"
        if le_path.exists():
            try:
                with open(le_path, "r", encoding="utf-8") as f:
                    it_data["loc_error"] = f.read()
            except:
                pass

        # oom_watchdog.log
        oom_path = subdir / "oom_watchdog.log"
        if oom_path.exists():
            it_data["oom"] = True

        # analyze_result.txt
        ar_path = subdir / "analyze_result.txt"
        if ar_path.exists():
            try:
                with open(ar_path, "r", encoding="utf-8") as f:
                    it_data["analyze_result"] = f.read()
            except:
                pass

        data["iterations"][it_num] = it_data

    return data



def events_for_iteration(data: dict, it_num: int, base_time=None) -> List[dict]:
    """??????????validation ????????"""
    rows = data.get("report", [])
    if it_num < 1 or it_num > len(rows):
        return []
    row = rows[it_num - 1]
    it_data = data["iterations"].get(it_num, {})
    fixed = data.get("fixed_args") or {}
    base_time = base_time or datetime.now()

    def ts(minutes=0, seconds=0):
        return (base_time + timedelta(minutes=minutes, seconds=seconds)).isoformat()

    def safe_float(val, default=0.0):
        try:
            return float(val) if val and val != "NULL" else default
        except (ValueError, TypeError):
            return default

    mbs = row.get("MICRO_BATCH_SIZE", row.get("MBS", "-"))
    tp = row.get("TP", "-")
    pp = row.get("PP", "-")
    cp = row.get("CP", "-")
    sp = row.get("SP", row.get("sp", "-"))
    do = row.get("DO", row.get("do", "-"))
    ac_type = row.get("AC_TYPE", row.get("ac_type", "-"))
    ac_method = row.get("AC_METHOD", row.get("ac_method", "-"))
    overlap_grad = row.get("OVERLAP_GRAD_REDUCE", "-")
    overlap_param = row.get("OVERLAP_PARAM_GATHER", "-")
    tp_comm_overlap = row.get("TP_COMM_OVERLAP", "-")
    fused_ce = row.get("FUSED_CROSS_ENTROPY", "-")
    ep = row.get("EP", "1")
    result = row.get("Result", row.get("result", "success")).lower()

    params = it_data.get("parameters", {})
    if isinstance(params, dict) and params:
        config = {k: v for k, v in params.items()
                  if k not in ("timestamp", "iteration", "event")}
    else:
        config = {
            "MICRO_BATCH_SIZE": mbs, "TP": tp, "PP": pp, "CP": cp, "SP": sp,
            "DO": do, "AC_TYPE": ac_type, "AC_METHOD": ac_method,
            "OVERLAP_GRAD_REDUCE": overlap_grad,
            "OVERLAP_PARAM_GATHER": overlap_param,
            "TP_COMM_OVERLAP": tp_comm_overlap,
            "FUSED_CROSS_ENTROPY": fused_ce,
        }
        if ep and ep != "1":
            config["EP"] = ep

    is_fail = result == "fail" or "OOM" in str(row.get("Reasons for failure", ""))
    failure_reason = str(row.get("Reasons for failure", ""))
    analyzer = it_data.get("analyzer") or {}
    rejections = analyzer.get("rejections", [])
    feasibility = it_data.get("feasibility") or {}
    suggestion = it_data.get("suggestion") or {}
    suggestion_reason = str(suggestion.get("reason", suggestion.get("rationale", "")))[:200]
    mem_limit = safe_float(fixed.get("gpu_memory_limit_mb"), 81920) or 81920
    mem_max = safe_float(row.get("MemMax"))
    itertime = safe_float(row.get("IterTime(s)", row.get("ELAPSED")))
    mfu = safe_float(row.get("MFU"))
    tflops = safe_float(row.get("TFLOPS"))
    tgs = compute_tgs(itertime, fixed)

    events = []
    events.append({"timestamp": ts(0, 0), "event": "iteration_started", "iteration": it_num})

    # ??????? analyzer ? Aa+Ag ????? give_sugg?
    events.append({"timestamp": ts(0, 1), "event": "agent_started", "iteration": it_num, "agent": "Aa"})
    events.append({"timestamp": ts(0, 3), "event": "agent_finished", "iteration": it_num,
                   "agent": "Aa", "success": True,
                   "summary": str(it_data.get("analyze_result", ""))[:200]})
    events.append({"timestamp": ts(0, 4), "event": "agent_started", "iteration": it_num, "agent": "Ag"})
    events.append({"timestamp": ts(0, 6), "event": "config_generated", "iteration": it_num,
                   "config": config, "rationale": suggestion_reason})
    events.append({"timestamp": ts(0, 7), "event": "agent_finished", "iteration": it_num,
                   "agent": "Ag", "success": True})

    # Validation?????????????????
    validation_start = 8
    for i, rej in enumerate(rejections):
        attempt = rej.get("attempt", i + 1)
        events.append({"timestamp": ts(0, validation_start), "event": "agent_started",
                       "iteration": it_num, "agent": "Av"})
        events.append({"timestamp": ts(0, validation_start + 1), "event": "validation_rejected",
                       "iteration": it_num, "agent": "Av", "attempt": attempt,
                       "kind": rej.get("kind", "Validation Failed"),
                       "reason": rej.get("reason", ""),
                       "summary": f"{rej.get('kind', 'Validation Failed')} (Attempt #{attempt}): {rej.get('reason', '')}"})
        events.append({"timestamp": ts(0, validation_start + 2), "event": "agent_finished",
                       "iteration": it_num, "agent": "Av", "success": False})
        validation_start += 3

    events.append({"timestamp": ts(0, validation_start), "event": "agent_started",
                   "iteration": it_num, "agent": "Av"})
    events.append({"timestamp": ts(0, validation_start + 1), "event": "validation_finished",
                   "iteration": it_num, "agent": "Av", "status": "success",
                   "executability": feasibility.get("executability", {}),
                   "worth_it": feasibility.get("worth_it", {}),
                   "validation_result": feasibility.get("validation_result", ""),
                   "feasibility_result": feasibility.get("feasibility_result", "success"),
                   "summary": f"Feasibility accepted after {analyzer.get('rounds', 1)} round(s)"})
    events.append({"timestamp": ts(0, validation_start + 2), "event": "agent_finished",
                   "iteration": it_num, "agent": "Av", "success": True})
    tool_start = validation_start + 3

    # ??
    events.append({"timestamp": ts(0, tool_start), "event": "tool_started", "iteration": it_num})
    for step in range(1, 6):
        if is_fail and step == 3:
            break
        events.append({"timestamp": ts(0, tool_start + step * 5), "event": "tool_progress",
                       "iteration": it_num, "step": step, "total_steps": 5,
                       "elapsed_seconds": round(itertime * step / 5, 1) if itertime else 0.0})
    events.append({"timestamp": ts(0, tool_start + 25), "event": "tool_finished",
                   "iteration": it_num, "success": not is_fail,
                   "metrics": {
                       "MFU": mfu, "TFLOPS": tflops, "TGS": tgs,
                       "memory_used_mb": int(mem_max) if mem_max > 0 else 0,
                       "memory_limit_mb": int(mem_limit),
                       "latency_seconds": itertime,
                   }})

    # ??????????
    if is_fail:
        loc_err = str(it_data.get("loc_error", ""))
        events.append({"timestamp": ts(0, tool_start + 26), "event": "agent_started",
                       "iteration": it_num, "agent": "Af"})
        events.append({"timestamp": ts(0, tool_start + 29), "event": "error_diagnosis_finished",
                       "iteration": it_num, "agent": "Af",
                       "diagnosis": (loc_err or failure_reason)[:200]})

    # ??? + LLM token ??
    success_records = sum(
        1 for r in rows[:it_num] if str(r.get("Result", "")).lower() == "success"
    )
    failure_records = sum(
        1 for r in rows[:it_num] if str(r.get("Result", "")).lower() == "fail"
    )
    events.append({"timestamp": ts(0, tool_start + 30), "event": "memory_updated",
                   "iteration": it_num,
                   "success_records": success_records,
                   "failure_records": failure_records,
                   "knowledge_size": len(data.get("mem_estimator") or []),
                   "latest_experience": f"Iter {it_num}: TP={config.get('TP')} PP={config.get('PP')} "
                                        f"MBS={config.get('MICRO_BATCH_SIZE', config.get('MBS'))}"})
    return events


def build_experiment_events(data: dict) -> List[dict]:
    """Build a full in-memory event list from an experiment dir (no jsonl)."""
    events = []
    base_time = datetime.now()

    def ts(minutes=0, seconds=0):
        return (base_time + timedelta(minutes=minutes, seconds=seconds)).isoformat()

    exp_name = data["exp_name"]
    parts = exp_name.replace("output_", "").split("_")
    model_name = parts[0] if parts else exp_name
    events.append({
        "timestamp": ts(0),
        "event": "experiment_started",
        "experiment_name": exp_name,
        "model_name": model_name,
    })

    best = compute_best_result(data)
    events.append({"timestamp": ts(0, 1), "event": "best_result_updated", "best": best})

    report_rows = data.get("report", [])
    llm_per_iter, llm_cum = aggregate_llm_stats(data.get("llm_stats") or [])

    for idx in range(len(report_rows)):
        it = idx + 1
        events.extend(events_for_iteration(data, it, base_time + timedelta(minutes=idx)))
        llm = llm_per_iter.get(it, {})
        events.append({
            "timestamp": ts(idx, 0),
            "event": "llm_stats_updated",
            "iteration": it,
            "calls": llm.get("calls", 0),
            "rounds": llm.get("rounds", 0),
            "prompt_tokens": llm.get("prompt_tokens", 0),
            "completion_tokens": llm.get("completion_tokens", 0),
            "total_tokens": llm.get("total_tokens", 0),
            "cumulative": llm.get("_cumulative", llm_cum),
        })

    es_reason = ""
    if data.get("early_stop"):
        es = data["early_stop"]
        if isinstance(es, dict):
            es_reason = str(es.get("reason", es.get("message", "")))[:200]
    events.append({
        "timestamp": ts(len(report_rows)),
        "event": "experiment_finished",
        "total_iterations": len(report_rows),
        "best_mfu": round(best.get("mfu", 0.0), 4),
        "best": best,
        "termination_reason": es_reason or "completed",
    })
    return events


if __name__ == "__main__":
    print("replay.py is a library used by dashboard; jsonl conversion was removed.")
