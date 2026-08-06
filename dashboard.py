"""
OptiCo Agent Visualization Dashboard
=====================================
可视化多 Agent 优化流程，支持实验目录回放与实时监控。

用法:
    streamlit run dashboard.py
"""

import streamlit as st
import os
import re
import sys
import time
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go

# 复用 watch_live 的实时转换函数 (方案 B: 内嵌 watch)
import watch_live

st.set_page_config(page_title="OptiCo Dashboard", page_icon="🔬", layout="wide")

# ─── 常量 ───
AGENT_NAMES = {
    "Aa": "Bottleneck Analysis Agent",
    "Ag": "Strategy Generation Agent",
    "Av": "Validation Agent",
    "Af": "Error Localization Agent",
}
TOOL_NAME = "Megatron-LM Training"

STATUS_ICONS = {"waiting": "○", "running": "🟢", "success": "✔", "failed": "❌"}

PARAM_ORDER = [
    "TP", "PP", "CP", "EP", "SP", "MICRO_BATCH_SIZE", "DO",
    "AC_TYPE", "AC_METHOD", "AC_LAYERS", "AC_MODULES",
    "OVERLAP_GRAD_REDUCE", "OVERLAP_PARAM_GATHER",
    "TP_COMM_OVERLAP", "FUSED_CROSS_ENTROPY",
]


# ─── 获取 events 文件路径 ───
def init_session():
    defaults = {
        "state": {
            "experiment": "", "status": "idle", "iteration": 0,
            "agents": {a: "waiting" for a in ["Aa", "Ag", "Av", "Af"]},
            "config": {}, "prev_config": {},
            "training": {"status": "idle", "step": 0, "total_steps": 5, "elapsed": 0.0},
            "metrics": {"MFU": 0.0, "TFLOPS": 0.0, "TGS": 0.0,
                        "memory_used": 0.0, "memory_limit": 80.0, "latency": 0.0},
            "message_pool": {"success": 0, "failure": 0, "knowledge": 0, "latest": ""},
            "validation_rejections": [], "validation": None, "best_result": None,
            "selected_iteration": None,
            "llm_stats": {"calls": 0, "rounds": 0, "prompt_tokens": 0,
                          "completion_tokens": 0, "total_tokens": 0},
            "history": [], "mfu_trace": [], "rationale": "",
            "_history_iters": set(), "last_failure_reason": "",
        },
        "events_file": "",
        "all_events": [],
        "replay_pos": 0,
        "_live_mode": False,
        "_selected_iteration": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


# ─── 事件处理 ───
def apply_event(state, evt):
    e = evt.get("event", "")

    if e == "experiment_started":
        state["experiment"] = evt.get("experiment_name", "")
        state["status"] = "running"

    elif e == "experiment_finished":
        state["status"] = "finished"

    elif e == "iteration_started":
        state["iteration"] = evt["iteration"]
        state["prev_config"] = state["config"].copy()
        state["agents"] = {a: "waiting" for a in ["Aa", "Ag", "Av", "Af"]}
        state["training"] = {"status": "idle", "step": 0, "total_steps": 5, "elapsed": 0.0}
        state["validation_rejections"] = []
        state["validation"] = None
        state["selected_iteration"] = None
        state["last_failure_reason"] = ""
        state["rationale"] = ""

    elif e == "agent_started":
        state["agents"][evt["agent"]] = "running"

    elif e == "agent_finished":
        agent = evt["agent"]
        state["agents"][agent] = "success" if evt.get("success", True) else "failed"

    elif e == "config_generated":
        state["config"] = evt.get("config", {})
        state["rationale"] = evt.get("rationale", "")

    elif e == "best_result_updated":
        state["best_result"] = evt.get("best")

    elif e == "validation_started":
        state["agents"]["Av"] = "running"

    elif e == "validation_rejected":
        state["agents"]["Av"] = "failed"
        key = (evt.get("iteration", state["iteration"]), evt.get("attempt", 1))
        exists = any(
            (r.get("iteration"), r.get("attempt")) == key
            for r in state["validation_rejections"]
        )
        if not exists:
            state["validation_rejections"].append({
                "iteration": evt.get("iteration", state["iteration"]),
                "attempt": evt.get("attempt", 1),
                "kind": evt.get("kind", "Validation Failed"),
                "reason": evt.get("reason", evt.get("summary", "")),
            })

    elif e == "tool_started":
        state["training"]["status"] = "running"

    elif e == "tool_progress":
        state["training"].update({
            "step": evt.get("step", 0), "total_steps": evt.get("total_steps", 5),
            "loss": evt.get("loss", 0.0), "elapsed": evt.get("elapsed_seconds", 0.0),
        })
        m = evt.get("metrics")
        if m:
            state["metrics"] = {
                "MFU": m.get("MFU", state["metrics"].get("MFU", 0.0)),
                "TFLOPS": m.get("TFLOPS", state["metrics"].get("TFLOPS", 0.0)),
                "TGS": m.get("TGS", state["metrics"].get("TGS", 0.0)),
                "memory_used": m.get("memory_used_mb", state["metrics"].get("memory_used", 0.0)) / 1024,
                "memory_limit": m.get("memory_limit_mb", state["metrics"].get("memory_limit", 80.0)) / 1024,
                "latency": m.get("latency_seconds", state["metrics"].get("latency", 0.0)),
            }

    elif e == "tool_finished":
        success = evt.get("success", True)
        state["training"]["status"] = "done" if success else "failed"
        m = evt.get("metrics", {})
        state["metrics"] = {
            "MFU": m.get("MFU", 0.0), "TFLOPS": m.get("TFLOPS", 0.0),
            "TGS": m.get("TGS", 0.0),
            "memory_used": m.get("memory_used_mb", 0) / 1024,
            "memory_limit": m.get("memory_limit_mb", 81920) / 1024,
            "latency": m.get("latency_seconds", 0.0),
        }
        # ????? MFU trend ?? None ??????? 0 ???
        state["mfu_trace"].append((state["iteration"], m.get("MFU", 0.0) if success else None))
        if state["iteration"] not in state.get("_history_iters", set()):
            fail_reason = "" if success else state.get("last_failure_reason", "")
            status = "success" if success else ("OOM" if "OOM" in fail_reason else "failed")
            state["history"].append({
                "iteration": state["iteration"], "status": status,
                "config": state["config"].copy(), "metrics": state["metrics"].copy(),
                "decision": state.get("rationale", ""),
                "failure_reason": fail_reason,
                "agents": state["agents"].copy(),
                "rejections": [dict(r) for r in state["validation_rejections"]
                               if r.get("iteration") == state["iteration"]],
                "validation": dict(state.get("validation") or {}),
                "training_status": state["training"]["status"],
            })
            state.setdefault("_history_iters", set()).add(state["iteration"])

    elif e == "validation_finished":
        success = evt.get("status") == "success"
        state["agents"]["Av"] = "success" if success else "failed"

        # new schema: validation happens before training
        if state["training"]["status"] == "idle":
            state["validation"] = {
                "iteration": state["iteration"],
                "executability": evt.get("executability", {}),
                "worth_it": evt.get("worth_it", {}),
                "validation_result": evt.get("validation_result", ""),
                "feasibility_result": evt.get("feasibility_result", ""),
                "summary": evt.get("summary", ""),
            }
            return state

        # old schema fallback: validation finished after training
        if state["iteration"] in state.get("_history_iters", set()):
            return state
        fail_reason = ""
        if not success:
            fail_reason = evt.get("summary", "")
            if not fail_reason and state["training"]["status"] == "failed":
                fail_reason = "OOM"
            hist_status = "OOM" if "OOM" in fail_reason else "failed"
            state["metrics"] = {
                "MFU": 0.0, "TFLOPS": 0.0, "TGS": 0.0,
                "memory_used": 0.0, "memory_limit": 80.0, "latency": 0.0,
            }
        else:
            hist_status = "success"
        decision = state.get("rationale", "")
        state["history"].append({
            "iteration": state["iteration"], "status": hist_status,
            "config": state["config"].copy(), "metrics": state["metrics"].copy(),
            "decision": decision,
            "failure_reason": fail_reason,
        })
        state.setdefault("_history_iters", set()).add(state["iteration"])

    elif e == "error_diagnosis_finished":
        state["agents"]["Af"] = "success"
        state["last_failure_reason"] = evt.get("diagnosis", "")
        for rec in reversed(state.get("history", [])):
            if rec.get("iteration") == state["iteration"]:
                rec["failure_reason"] = state["last_failure_reason"]
                rec["status"] = "OOM" if "OOM" in state["last_failure_reason"] else "failed"
                break

    elif e == "memory_updated":
        state["message_pool"] = {
            "success": evt.get("success_records", state["message_pool"]["success"]),
            "failure": evt.get("failure_records", state["message_pool"]["failure"]),
            "knowledge": evt.get("knowledge_size", state["message_pool"]["knowledge"]),
            "latest": evt.get("latest_experience", ""),
        }

    elif e == "llm_stats_updated":
        cum = evt.get("cumulative") or {}
        state["llm_stats"] = {
            "calls": cum.get("calls", evt.get("calls", state["llm_stats"].get("calls", 0))),
            "rounds": cum.get("rounds", evt.get("rounds", state["llm_stats"].get("rounds", 0))),
            "prompt_tokens": cum.get("prompt_tokens", evt.get("prompt_tokens", state["llm_stats"].get("prompt_tokens", 0))),
            "completion_tokens": cum.get("completion_tokens", evt.get("completion_tokens", state["llm_stats"].get("completion_tokens", 0))),
            "total_tokens": cum.get("total_tokens", evt.get("total_tokens", state["llm_stats"].get("total_tokens", 0))),
        }

    return state


# ─── UI 渲染 ───

def render_header(state):
    c1, c2, c3 = st.columns([2, 1, 1])
    c1.markdown(f"## 🔬 OptiCo · {state['experiment'] or os.path.basename(st.session_state.events_file)}")
    c2.metric("Iteration", state["iteration"] or "--")
    color = {"idle": "gray", "running": "green", "finished": "blue"}.get(state["status"], "gray")
    c3.markdown(f"**Status:** :{color}[{state['status'].upper()}]")


def render_workflow(state):
    st.subheader("Agent Workflow")
    agents = state["agents"]

    # Aa -> Ag -> Av (validation) -> Tool -> Af
    for agent in ["Aa", "Ag"]:
        s = agents.get(agent, "waiting")
        c1, c2 = st.columns([1, 5])
        c1.markdown(f"<span style='font-size:20px'>{STATUS_ICONS[s]}</span>", unsafe_allow_html=True)
        c2.markdown(f"**{agent}** _{AGENT_NAMES[agent]}_")
        st.markdown("&nbsp;&nbsp;&nbsp;&nbsp;\u2502", unsafe_allow_html=True)

    s = agents.get("Av", "waiting")
    c1, c2 = st.columns([1, 5])
    c1.markdown(f"<span style='font-size:20px'>{STATUS_ICONS[s]}</span>", unsafe_allow_html=True)
    c2.markdown(f"**Av** _{AGENT_NAMES['Av']}_")
    rejections = sorted(
        (r for r in state.get("validation_rejections", []) if r.get("iteration") == state["iteration"]),
        key=lambda r: r.get("attempt", 0),
    )
    for i, r in enumerate(rejections):
        attempt = r.get("attempt", i + 1)
        if i == 0:
            st.markdown("&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;\U0001f501 Ag attempt #1")
        else:
            st.markdown(f"&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;\U0001f501 Ag regenerate attempt #{attempt}")
        st.markdown(f"&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;\u274c Av rejected attempt #{attempt}: {r.get('reason', 'No reason recorded')}")
    if (state.get("validation") or {}).get("feasibility_result") == "success":
        st.markdown("&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;\u2705 Av accepted")
    st.markdown("&nbsp;&nbsp;&nbsp;&nbsp;\u2502", unsafe_allow_html=True)

    tr = state["training"]
    t_icon = {"running": "\U0001f7e2", "done": "\u2714", "failed": "\u274c"}.get(tr["status"], "\u25cb")
    c1, c2 = st.columns([1, 5])
    c1.markdown(f"<span style='font-size:20px'>{t_icon}</span>", unsafe_allow_html=True)
    c2.markdown(f"**\U0001f6e0\ufe0f {TOOL_NAME}**")

    if agents.get("Af", "waiting") != "waiting":
        st.markdown("&nbsp;&nbsp;&nbsp;&nbsp;\u2502", unsafe_allow_html=True)
        c1, c2 = st.columns([1, 5])
        c1.markdown(f"<span style='font-size:20px'>{STATUS_ICONS[agents['Af']]}</span>", unsafe_allow_html=True)
        c2.markdown(f"**Af** _{AGENT_NAMES['Af']}_")

    st.divider()
    if tr["status"] == "running":
        st.info(f"\U0001f7e2 Running \u00b7 Step {tr['step']}/{tr['total_steps']}")
        st.metric("Step Elapsed", f"{tr['elapsed']:.1f}s")
    elif tr["status"] == "done":
        st.success("\u2705 Completed")
    elif tr["status"] == "failed":
        st.error("\u274c Failed")
    else:
        st.caption("Waiting...")


def render_config_diff(state):
    st.subheader("Configuration")
    new = state["config"]
    old = state["prev_config"]
    has_prev = bool(old)

    if not new:
        st.caption("No config yet")
        return

    all_keys = [k for k in PARAM_ORDER if k in new] + [k for k in new if k not in PARAM_ORDER]
    rows = []
    for key in all_keys:
        ov = str(old.get(key, "-")) if has_prev else "--"
        nv = str(new.get(key, "-"))
        changed = "✅" if (has_prev and ov != nv) else "--"
        rows.append({"Parameter": key, "Old": ov, "New": nv, "Changed": changed})

    st.table(pd.DataFrame(rows).set_index("Parameter"))

    if has_prev:
        n = sum(1 for r in rows if r["Changed"] == "✅")
        st.caption(f"{n} parameter(s) changed")
    else:
        st.caption("Initial config — no diff yet")
    if state.get("rationale"):
        st.caption(f"\U0001f4a1 {state['rationale']}")



def render_performance(state):
    st.subheader("Performance")
    m = state["metrics"]
    if not state.get("mfu_trace") and m["MFU"] == 0.0 and m["TFLOPS"] == 0.0 and m["TGS"] == 0.0:
        st.caption("Waiting for results...")
        return

    c1, c2, c3 = st.columns(3)
    c1.metric("MFU", f"{m['MFU']:.1%}")
    c1.metric("TFLOPS", f"{m['TFLOPS']:.1f}")
    c2.metric("TGS", f"{m['TGS']:.0f}")
    c2.metric("Iter Time", f"{m['latency']:.1f} s/iter")
    pct = m["memory_used"] / m["memory_limit"] * 100 if m["memory_limit"] > 0 else 0
    c3.metric("Peak Memory", f"{m['memory_used']:.1f}/{m['memory_limit']:.0f} GB", delta=f"{pct:.0f}%")

    trace = state.get("mfu_trace", [])
    if len(trace) >= 1:
        st.divider()
        st.subheader("MFU Trend")
        df = pd.DataFrame(trace, columns=["Iteration", "MFU"])
        df["success"] = df["MFU"].notna()
        df["MFU_pct"] = df["MFU"].fillna(0) * 100
        max_pct = df["MFU_pct"].max()
        y_top = 90
        tickvals = list(range(0, 61, 10))
        if max_pct > 60:
            tickvals.append(70)
        if max_pct > 70:
            tickvals.append(80)
        if max_pct > 80:
            tickvals.append(90)

        fig = go.Figure()
        current = []
        for _, row in df.iterrows():
            if row["success"]:
                current.append(row)
            else:
                if current:
                    seg = pd.DataFrame(current)
                    fig.add_trace(go.Scatter(
                        x=seg["Iteration"], y=seg["MFU_pct"],
                        mode="lines+markers",
                        line=dict(color="#4c78a8", width=2),
                        marker=dict(size=7),
                        showlegend=False,
                    ))
                    current = []
        if current:
            seg = pd.DataFrame(current)
            fig.add_trace(go.Scatter(
                x=seg["Iteration"], y=seg["MFU_pct"],
                mode="lines+markers",
                line=dict(color="#4c78a8", width=2),
                marker=dict(size=7),
                showlegend=False,
            ))

        failed = df[~df["success"]]
        if not failed.empty:
            fig.add_trace(go.Scatter(
                x=failed["Iteration"], y=failed["MFU_pct"], mode="markers",
                marker=dict(symbol="x", size=12, color="#d64545"), name="Failed",
            ))
        fig.update_layout(
            height=240,
            margin=dict(l=0, r=0, t=20, b=20),
            xaxis_title=None, yaxis_title="MFU (%)",
            yaxis=dict(range=[-5, y_top], tickmode="array", tickvals=tickvals, automargin=True),
        )
        st.plotly_chart(fig, width="stretch")


def render_message_pool(state):
    mp = state["message_pool"]
    c1, c2, c3 = st.columns(3)
    c1.metric("Success", mp["success"])
    c2.metric("Failure", mp["failure"])
    latest = mp.get("latest", "")
    c3.caption(f"Latest: {latest[:80]}..." if len(latest) > 80 else f"Latest: {latest}")


def render_history(state):
    st.subheader("Iteration History")
    history = state.get("history", [])
    if not history:
        st.caption("No iterations completed yet")
        return

    icons = {"success": "✅", "OOM": "💥", "failed": "❌"}
    options = []
    for rec in history:
        icon = icons.get(rec["status"], "❓")
        mfu = rec.get("metrics", {}).get("MFU", 0)
        options.append(f"{icon} Iter {rec['iteration']}  (MFU={mfu:.1%})")

    sel = st.selectbox("Select iteration:", range(len(options)),
                       format_func=lambda i: options[i],
                       index=len(options) - 1,
                       key="history_select")
    if sel is not None:
        rec = history[sel]

        st.divider()
        st.markdown(f"### Iteration {rec['iteration']} Detail")
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown("**Config**")
            # 固定渲染(占位), 保持结构稳定
            if rec["config"]:
                st.table(pd.DataFrame([{"Param": k, "Value": str(v)} for k, v in rec["config"].items()]).set_index("Param"))
            else:
                st.caption("— No config —")
        with c2:
            st.markdown("**Metrics**")
            m = rec["metrics"]
            mfu = m.get("MFU", 0.0)
            # 统一渲染 4 个指标(成功/失败结构一致), 避免 Streamlit 元素错位残留
            # 失败轮次显示 0 或 --
            mfu_str = f"{mfu:.1%}" if mfu > 0 else "--"
            tflops_str = f"{m.get('TFLOPS', 0):.1f}" if mfu > 0 else "--"
            tgs_str = f"{m.get('TGS', 0):.0f}" if mfu > 0 else "--"
            mem_str = f"{m.get('memory_used', 0):.1f}/{m.get('memory_limit', 80):.0f} GB" if mfu > 0 else "--"
            lat_str = f"{m.get('latency', 0):.1f} s/iter" if mfu > 0 else "--"
            c21, c22 = st.columns(2)
            c21.metric("MFU", mfu_str)
            c22.metric("TFLOPS", tflops_str)
            c21.metric("TGS", tgs_str)
            c22.metric("Memory", mem_str)
            c21.metric("Iter Time", lat_str)
            # 固定渲染提示, 保持结构稳定(成功/失败元素数量恒等)
            st.caption("⚠ This iteration failed — no metrics recorded" if mfu <= 0 else " ")
            decision = rec.get("decision", "")
            failure_reason = rec.get("failure_reason", "")
            # 过滤纯 "MFU=0.xx" 数字串(旧数据), 避免看起来像第二个 MFU
            if not decision or re.fullmatch(r"MFU=\d+(\.\d+)?", decision.strip()):
                decision = ""
            # Decision 区域固定渲染(占位), 保持 Streamlit 元素结构稳定, 避免残留
            st.markdown("**Decision**")
            if decision:
                st.info(decision)
            else:
                st.caption("— No decision recorded —")
            # Failure Reason 区域固定渲染(占位)
            st.markdown("**Failure Reason**")
            if failure_reason:
                st.error(failure_reason)
            else:
                st.caption("— No failure —")
        with c3:
            st.markdown("**Agent Workflow**")
            agents = rec.get("agents") or {}
            for agent in ["Aa", "Ag", "Av"]:
                status = agents.get(agent, "waiting")
                st.markdown(f"**{agent}**: {status}")
            rejections = rec.get("rejections") or []
            if rejections:
                st.markdown("**Validation dialogue**")
                for r in rejections:
                    st.markdown(f"- Attempt #{r.get('attempt')}: {r.get('reason', '')}")
            validation = rec.get("validation") or {}
            if validation.get("feasibility_result") == "success":
                st.markdown("**Av accepted**")
            st.markdown(f"**Tool**: {rec.get('training_status', rec.get('status', 'unknown'))}")
            if agents.get("Af", "waiting") != "waiting":
                st.markdown(f"**Af**: {agents.get('Af')}")



def render_best_result(state):
    best = state.get("best_result")
    if not best or not best.get("mfu"):
        st.caption("No best result yet")
        return
    st.subheader("Best Result")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Best MFU", f"{best['mfu']:.1%}")
    c2.metric("Iteration", best.get("iteration") or "--")
    c3.metric("TFLOPS", f"{best.get('tflops', 0):.1f}")
    c4.metric("TGS", f"{best.get('tgs', 0):.0f}")
    config = best.get("config") or {}
    if config:
        items = list(config.items())[:8]
        summary = ", ".join(f"{k}={v}" for k, v in items)
        if len(config) > 8:
            summary += " ..."
        st.caption(f"Config: {summary}")


def render_llm_usage(state):
    st.subheader("LLM Usage")
    s = state.get("llm_stats", {})
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Tokens", f"{s.get('total_tokens', 0):,}")
    c2.metric("Prompt", f"{s.get('prompt_tokens', 0):,}")
    c3.metric("Completion", f"{s.get('completion_tokens', 0):,}")
    c4.metric("Calls", f"{s.get('calls', 0):,}")
    c1.caption("Accumulated across all iterations")
    c2.caption("Input tokens")
    c3.caption("Output tokens")
    c4.caption("API requests")


def switch_events(new_path):
    """切换到新的 events 文件并重置状态"""
    st.session_state.events_file = new_path
    st.session_state.state["experiment"] = ""
    st.session_state.state["status"] = "idle"
    st.session_state.state["history"] = []
    st.session_state.state["mfu_trace"] = []
    st.session_state.state["config"] = {}
    st.session_state.state["prev_config"] = {}
    st.session_state.state["validation_rejections"] = []
    st.session_state.state["selected_iteration"] = None
    st.session_state.state["validation"] = None
    st.session_state.state["best_result"] = None
    st.session_state.state["llm_stats"] = {"calls": 0, "rounds": 0, "prompt_tokens": 0,
                                           "completion_tokens": 0, "total_tokens": 0}
    st.session_state.state["_history_iters"] = set()
    st.session_state.state["last_failure_reason"] = ""
    st.session_state.state["agents"] = {a: "waiting" for a in ["Aa", "Ag", "Av", "Af"]}
    st.session_state.all_events = []
    st.session_state.replay_pos = 0
    st.session_state._watch_started = False
    st.session_state._watch_last_iter = 0
    st.session_state._watch_finished = False
    st.session_state._live_started_iters = set()
    st.session_state._live_resolved_dir = ""
    st.session_state._live_watch_dir = ""
    st.session_state._selected_iteration = None
    if "_live_mode" in st.session_state:
        st.session_state._live_mode = False


# ─── 主循环 ───
@st.fragment(run_every="1s")
def dynamic_body(speed, live_mode):
    watch_dir = st.session_state.get("_live_watch_dir", "")

    if live_mode and watch_dir:
        # ── Live 模式: 直接从实验目录增量生成事件 ──
        # allow user to enter an output root; auto-follow the latest experiment
        manual_dir = watch_dir
        resolved = watch_live.resolve_input_path(manual_dir)
        if resolved != st.session_state.get("_live_resolved_dir", ""):
            st.session_state._live_resolved_dir = resolved
            st.session_state._watch_last_iter = 0
            st.session_state._watch_started = False
            st.session_state._watch_finished = False
            st.session_state._live_started_iters = set()
        watch_dir = resolved

        import replay as replay_mod
        # 记录已处理的轮次
        if "_watch_last_iter" not in st.session_state:
            st.session_state._watch_last_iter = 0

        # 新事件: 首次写 experiment_started
        new_events = []
        if not st.session_state.get("_watch_started", False):
            new_events.append({
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "event": "experiment_started",
                "experiment_name": os.path.basename(os.path.normpath(watch_dir)),
            })
            st.session_state._watch_started = True

        # 读取当前实验数据
        try:
            data = replay_mod.load_experiment(watch_dir)
            report_rows = data.get("report", [])
            completed = len(report_rows)

            # completed iterations
            for it in range(st.session_state._watch_last_iter + 1, completed + 1):
                evts = watch_live.events_for_iteration(data, it)
                new_events.extend(evts)
                if evts:
                    st.session_state._watch_last_iter = it

            # current incomplete iteration: read analyzer/feasibility/megatron_log/memory
            iter_dirs = sorted(
                int(e.name) for e in os.scandir(watch_dir)
                if e.is_dir() and e.name.isdigit()
            )
            live_it = completed + 1
            if live_it in iter_dirs:
                started_iters = st.session_state.setdefault("_live_started_iters", set())
                live_events = watch_live.live_events_for_iteration(data, live_it)
                for evt in live_events:
                    if evt.get("event") == "iteration_started":
                        if live_it in started_iters:
                            continue
                        started_iters.add(live_it)
                    new_events.append(evt)

            current_iter = max(completed, max(iter_dirs, default=0))

            # experiment_finished (only once)
            if (data.get("early_stop")
                    and st.session_state._watch_started
                    and not st.session_state.get("_watch_finished", False)):
                st.session_state._watch_finished = True
                new_events.append({
                    "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    "event": "experiment_finished",
                    "total_iterations": current_iter,
                })
        except Exception:
            pass

        all_events = new_events
        speed_label = f"{len(new_events)} new"
        state = st.session_state.state
        for evt in all_events:
            state = apply_event(state, evt)
        st.session_state.state = state
    else:
        # ── 回放模式: 从 jsonl 文件读取 ──
        # 按速度释放事件
        all_events = st.session_state.all_events
        pos = st.session_state.replay_pos
        batch = all_events[pos:pos + speed]

        state = st.session_state.state
        for evt in batch:
            state = apply_event(state, evt)
        st.session_state.state = state
        st.session_state.replay_pos = pos + len(batch)

    # ─── 渲染 ───
    state["selected_iteration"] = st.session_state.get("_selected_iteration")
    iteration_slot = st.session_state.get("_iteration_view_slot")
    if iteration_slot is not None:
        with iteration_slot.container():
            if live_mode or st.session_state.get("events_file"):
                iter_options = ["Current iteration"] + [
                    f"Iter {h['iteration']}" for h in state.get("history", [])
                ]
            else:
                iter_options = ["Current iteration"]
            current_sel = state.get("selected_iteration")
            iter_index = 0
            if current_sel:
                try:
                    iter_index = iter_options.index(f"Iter {current_sel}")
                except ValueError:
                    iter_index = 0
            sel_iter = st.selectbox("View iteration", iter_options, index=iter_index,
                                    key="sidebar_iter_selector")
            state["selected_iteration"] = None if sel_iter == "Current iteration" else int(sel_iter.split()[1])
    display = display_state(state)
    render_header(display)
    render_best_result(state)
    st.divider()
    left, right = st.columns([1, 2])
    with left:
        render_workflow(display)
    with right:
        render_config_diff(display)
        st.divider()
        render_performance(display)
    st.divider()
    render_message_pool(state)
    st.divider()
    render_llm_usage(state)
    st.divider()
    render_history(state)

    # 进度 / 状态
    if live_mode and watch_dir:
        watched = st.session_state.get("_watch_last_iter", 0)
        st.caption(f"🟢 Live · 已监控到 {watched} 轮 · {speed_label}")
    else:
        total = len(all_events)
        done = st.session_state.replay_pos
        if total > 0:
            st.progress(min(done / total, 1.0), text=f"Replay: {done}/{total} events ({min(done/total, 1.0):.0%})")



def scan_experiment_dirs():
    """List experiment dirs under the project root, newest first."""
    dirs = watch_live.find_experiment_dirs(Path(os.getcwd()))
    return sorted(dirs, key=lambda p: p.stat().st_mtime, reverse=True)


def load_experiment_replay(path_str):
    """Load an experiment dir (or jsonl) into replay state without writing jsonl."""
    import replay as replay_mod
    if os.path.isdir(path_str):
        switch_events(path_str)
        data = replay_mod.load_experiment(path_str)
        st.session_state.all_events = replay_mod.build_experiment_events(data)
        st.session_state.replay_pos = 0
        st.session_state._selected_iteration = None
    else:
        switch_events(path_str)


def display_state(state):
    """Build a display-state for the selected iteration, falling back to live state."""
    selected = state.get("selected_iteration")
    if not selected:
        return state
    snap = next((h for h in state.get("history", []) if h.get("iteration") == selected), None)
    if not snap:
        return state
    display = dict(state)
    display["iteration"] = selected
    display["agents"] = dict(snap.get("agents") or state["agents"])
    display["config"] = dict(snap.get("config") or state["config"])
    display["prev_config"] = {}
    display["metrics"] = dict(snap.get("metrics") or state["metrics"])
    display["validation_rejections"] = [dict(r) for r in snap.get("rejections") or []]
    display["validation"] = dict(snap.get("validation") or {})
    display["training"] = {
        "status": snap.get("training_status", "done"),
        "step": 5,
        "total_steps": 5,
        "elapsed": 0.0,
    }
    return display


def reset_view_state():
    """Clear dashboard view state when switching mode or starting over."""
    st.session_state._selected_iteration = None
    st.session_state.all_events = []
    st.session_state.replay_pos = 0
    s = st.session_state.state
    s["selected_iteration"] = None
    s["history"] = []
    s["mfu_trace"] = []
    s["config"] = {}
    s["prev_config"] = {}
    s["agents"] = {a: "waiting" for a in ["Aa", "Ag", "Av", "Af"]}
    s["validation_rejections"] = []
    s["validation"] = None
    s["best_result"] = None
    s["llm_stats"] = {"calls": 0, "rounds": 0, "prompt_tokens": 0,
                      "completion_tokens": 0, "total_tokens": 0}
    s["_history_iters"] = set()
    s["last_failure_reason"] = ""


def main():
    init_session()

    # 侧边栏
    with st.sidebar:
        st.markdown("### 📂 Data Source")

        # 1. 实时监控开关
        mode = st.radio("Mode", ["Live", "回放"], index=0, horizontal=True, key="mode_control")
        live_mode = mode == "Live"
        st.session_state._live_mode = live_mode
        prev_mode = st.session_state.get("_last_mode")
        if prev_mode is not None and prev_mode != mode:
            reset_view_state()
            if mode == "Live":
                st.session_state._watch_started = False
                st.session_state._watch_last_iter = 0
                st.session_state._watch_finished = False
                st.session_state._live_started_iters = set()
                st.session_state._live_resolved_dir = ""
            else:
                st.session_state.events_file = ""
        st.session_state._last_mode = mode

        # 2. replay experiment selector
        exp_dirs = scan_experiment_dirs()
        labels = {}
        for p in exp_dirs:
            display = os.path.relpath(str(p), os.getcwd())
            labels[display] = str(p)
        display_names = ["— 选择实验目录 —"] + sorted(labels.keys())

        if live_mode:
            # 实时模式: 直接监控 OptiCo 实验目录, 内嵌 watch 逻辑
            resolved_live = watch_live.resolve_input_path(os.getcwd())
            if resolved_live and os.path.abspath(resolved_live).startswith(os.path.abspath(os.getcwd())):
                default_live = st.session_state.get("live_dir", "") or os.path.relpath(resolved_live, os.getcwd())
            else:
                default_live = st.session_state.get("live_dir", "") or resolved_live
            live_dir = st.text_input("OptiCo 实验目录",
                                     value=default_live,
                                     placeholder="/workspace/optico/output_0805/output_llama3_8B_n1",
                                     key="live_dir_input")
            st.session_state.live_dir = live_dir
            st.caption("轮询该目录, 新轮次自动转换为事件, 实时刷新")
            if live_dir:
                st.caption("Current monitor: " + watch_live.resolve_input_path(live_dir))
            # 仅当监控目录真正变化时重置状态
            if live_dir and live_dir != st.session_state.get("_live_watch_dir", ""):
                st.session_state._live_watch_dir = live_dir
                st.session_state._watch_started = False
                st.session_state._watch_last_iter = 0
                # 重置状态, 准备从该目录实时读取
                st.session_state.state["experiment"] = ""
                st.session_state.state["status"] = "idle"
                st.session_state.state["history"] = []
                st.session_state.state["mfu_trace"] = []
                st.session_state.state["config"] = {}
                st.session_state.state["prev_config"] = {}
                st.session_state.state["agents"] = {a: "waiting" for a in ["Aa", "Ag", "Av", "Af"]}
                st.session_state.all_events = []
                st.session_state.replay_pos = 0
        else:
            # 回放模式：下拉选择
            sel_name = st.selectbox("Replay experiment:", display_names, key="replay_select")
            if sel_name != display_names[0]:
                target = labels[sel_name]
                if target != st.session_state.events_file:
                    load_experiment_replay(target)

            # optional manual path (experiment dir or jsonl)
            f = st.text_input("or manual experiment dir", value="", key="manual_path_input",
                              placeholder="output_0803/output_llama3_8B_n1")
            if f and f != st.session_state.events_file:
                load_experiment_replay(f)

            cur = os.path.basename(st.session_state.events_file)
            st.caption(f"Current: {cur}")

        st.session_state._iteration_view_slot = st.empty()
        st.divider()
        st.markdown("### Replay Speed")
        speed = st.slider("Events per tick", 1, 50, 1)
        st.caption(f"500ms × {speed} events")

        if st.button("🔄 Reset"):
            st.session_state.state["experiment"] = ""
            st.session_state.state["status"] = "idle"
            st.session_state.state["history"] = []
            st.session_state.state["mfu_trace"] = []
            st.session_state.state["config"] = {}
            st.session_state.state["prev_config"] = {}
            st.session_state.state["validation_rejections"] = []
            st.session_state.state["validation"] = None
            st.session_state.state["best_result"] = None
            st.session_state.state["selected_iteration"] = None
            st.session_state.state["llm_stats"] = {"calls": 0, "rounds": 0, "prompt_tokens": 0,
                                                   "completion_tokens": 0, "total_tokens": 0}
            st.session_state.state["_history_iters"] = set()
            st.session_state.state["last_failure_reason"] = ""
            st.session_state.state["agents"] = {a: "waiting" for a in ["Aa", "Ag", "Av", "Af"]}
            st.session_state.all_events = []
            st.session_state.replay_pos = 0
            if live_mode:
                # reset live monitoring only; do not start replay
                st.session_state._watch_started = False
                st.session_state._watch_last_iter = 0
                st.session_state._watch_finished = False
                st.session_state._live_started_iters = set()
                st.session_state._live_resolved_dir = ""
            else:
                if os.path.isdir(st.session_state.get("events_file", "")):
                    load_experiment_replay(st.session_state.events_file)
                else:
                    st.session_state.events_file = ""

    # ─── 加载事件到内存 ───
    dynamic_body(speed, live_mode)


if __name__ == "__main__":
    # 允许在 PyCharm 里直接点 Run (python dashboard.py) 启动
    # 检测到不是 streamlit run 时, 自动转调 streamlit 启动本文件
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx
        in_streamlit = get_script_run_ctx() is not None
    except Exception:
        in_streamlit = False

    if in_streamlit:
        main()
    else:
        import subprocess, sys
        cmd = [sys.executable, "-m", "streamlit", "run", __file__]
        if "--events" in sys.argv:
            i = sys.argv.index("--events")
            if i + 1 < len(sys.argv):
                cmd += ["--", "--events", sys.argv[i + 1]]
        print("Launching OptiCo Dashboard...")
        subprocess.run(cmd)
