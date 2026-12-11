"""Mini-vLLM playground: type a prompt, watch it generate, see the metrics live.

Start it on the GPU box:   uv run streamlit run ui/app.py
Open it from your laptop:  ssh -L 8501:localhost:8501 kk_user@<gpu-ip>   then  http://localhost:8501

Tab 1 "Playground": generate text with the current engine and see TTFT, per-token latency
                    (colored by prefill/decode), tokens/s and GPU memory.
Tab 2 "Saved runs": open any results/*.jsonl file from a lesson (or from this app) and see
                    its summary, step latencies, and a request timeline.
"""
import json
from pathlib import Path

import plotly.graph_objects as go
import streamlit as st

from common.sampling import SamplingParams
from engine import LLM
from observability import MetricsCollector, load_jsonl
from observability.system import snapshot

ROOT = Path(__file__).resolve().parents[1]
UI_RUNS = ROOT / "ui" / "runs"
PHASE_COLORS = {"queued": "#9c9c9c", "prefill": "#257de0", "decode": "#f47230"}

st.set_page_config(page_title="mini-vLLM", layout="wide")


@st.cache_resource  # load the model once, not on every button click
def get_engine():
    return LLM()


def latency_chart(steps):
    """Per-step latency, one bar per generated token, colored by phase."""
    fig = go.Figure()
    for phase in ("prefill", "decode"):
        xs = [i for i, s in enumerate(steps) if s["phase"] == phase]
        ys = [s["latency_s"] * 1000 for s in steps if s["phase"] == phase]
        fig.add_bar(x=xs, y=ys, name=phase, marker_color=PHASE_COLORS[phase])
    fig.update_layout(height=300, margin=dict(t=30, b=40), xaxis_title="token #", yaxis_title="ms",
                      title="Time per step")
    return fig


def timeline_chart(records):
    """Gantt chart: for each request, a bar for queued -> prefill -> decode."""
    reqs = {}
    for r in records:
        if r["type"] in ("arrival", "scheduled", "finish"):
            reqs.setdefault(r["req"], {})[r["type"]] = r["t"]
        elif r["type"] == "token":
            reqs.setdefault(r["req"], {}).setdefault("first_token", r["t"])

    fig = go.Figure()
    for phase, (start_key, end_key) in {"queued": ("arrival", "scheduled"),
                                        "prefill": ("scheduled", "first_token"),
                                        "decode": ("first_token", "finish")}.items():
        names, starts, lengths = [], [], []
        for req_id, t in reqs.items():
            if start_key in t and end_key in t:
                names.append(f"req {req_id}")
                starts.append(t[start_key])
                lengths.append(t[end_key] - t[start_key])
        fig.add_bar(y=names, x=lengths, base=starts, orientation="h", name=phase,
                    marker_color=PHASE_COLORS[phase])
    fig.update_layout(barmode="overlay", height=120 + 30 * len(reqs), margin=dict(t=30, b=40),
                      xaxis_title="seconds since start", title="Request timeline")
    return fig


# ------------------------------------------------------------------------------------------
tab_play, tab_runs = st.tabs(["Playground", "Saved runs"])

with tab_play:
    engine = get_engine()
    st.caption(f"Engine: **{engine.name}**")

    left, right = st.columns([2, 1])
    prompt = left.text_area("Prompt", "The key idea behind an inference engine for large language models is",
                            height=120)
    max_new = right.slider("Max new tokens", 1, 512, 64)
    temperature = right.slider("Temperature (0 = greedy)", 0.0, 1.5, 0.0, 0.1)
    use_kv_cache = right.toggle("Use KV cache (Lesson 3)", value=True)
    go_button = right.button("Generate", type="primary")

    if go_button:
        params = SamplingParams(temperature=temperature, top_p=0.95 if temperature > 0 else 1.0,
                                max_new_tokens=max_new)
        prompt_ids = engine.tokenizer(prompt)["input_ids"]

        text_box = st.empty()
        m1, m2, m3, m4 = st.columns(4)
        ttft_box, itl_box, tps_box, mem_box = m1.empty(), m2.empty(), m3.empty(), m4.empty()
        chart_box = st.empty()

        run_name = f"ui_{len(list(UI_RUNS.glob('*.jsonl'))) + 1:03d}" if UI_RUNS.exists() else "ui_001"
        metrics = MetricsCollector(run_name, UI_RUNS, meta={"prompt": prompt, "engine": engine.name,
                                                            "kv_cache": use_kv_cache})
        metrics.on_arrival(0, len(prompt_ids))
        metrics.on_scheduled(0)

        steps, new_ids = [], []
        for i, event in enumerate(engine.stream(prompt_ids, params, use_kv_cache=use_kv_cache)):
            metrics.on_step(event["phase"], event["latency_s"], batch_size=1, num_tokens=event["tokens_in"])
            metrics.on_token(0)
            steps.append(event)
            new_ids.append(event["token_id"])

            text_box.markdown(f"**{prompt}**{engine.tokenizer.decode(new_ids, skip_special_tokens=True)}")
            ttft_box.metric("TTFT (prefill)", f"{steps[0]['latency_s'] * 1000:.0f} ms")
            decode = [s["latency_s"] for s in steps if s["phase"] == "decode"]
            if decode:
                itl_box.metric("Avg time per token (decode)", f"{1000 * sum(decode) / len(decode):.0f} ms")
                tps_box.metric("Decode speed", f"{len(decode) / sum(decode):.1f} tok/s")
            if i % 8 == 0:  # redrawing every token would slow generation down
                gpu = snapshot()["gpu_mem_used_mb"]
                mem_box.metric("GPU memory used", f"{gpu:,.0f} MB" if gpu else "n/a")
                chart_box.plotly_chart(latency_chart(steps), width="stretch", key=f"c{i}")

        metrics.on_finish(0)
        metrics.close()
        chart_box.plotly_chart(latency_chart(steps), width="stretch", key="final")

        # Lesson 4: the KV cache reserved prompt + max_new_tokens slots up front. How much was used?
        if use_kv_cache:
            c = engine.model.config
            kb_per_slot = 2 * c.num_hidden_layers * c.num_key_value_heads * c.head_dim * 2 / 1024
            reserved, used = len(prompt_ids) + max_new, len(prompt_ids) + len(new_ids)
            k1, k2, k3 = st.columns(3)
            k1.metric("KV cache reserved", f"{reserved * kb_per_slot / 1024:.1f} MB", f"{reserved} slots",
                      delta_color="off")
            k2.metric("KV cache actually used", f"{used * kb_per_slot / 1024:.1f} MB", f"{used} slots",
                      delta_color="off")
            k3.metric("Wasted (reserved, never used)", f"{100 * (1 - used / reserved):.0f}%")

        st.caption(f"Prompt: {len(prompt_ids)} tokens. Generated: {len(new_ids)} tokens. "
                   f"Saved to ui/runs/{run_name}.jsonl")

with tab_runs:
    files = sorted(ROOT.glob("lessons/*/results/*.jsonl")) + sorted(UI_RUNS.glob("*.jsonl"))
    if not files:
        st.info("No runs yet. Run a lesson or use the Playground first.")
    else:
        choice = st.selectbox("Run", files, format_func=lambda p: str(p.relative_to(ROOT)))
        records = load_jsonl(choice)
        steps = [r for r in records if r["type"] == "step"]
        summary = next((r for r in records if r["type"] == "summary"), None)

        if summary:
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Requests", summary["num_requests"])
            c2.metric("TTFT (mean)", f"{summary['ttft_s']['mean'] * 1000:.0f} ms" if summary["ttft_s"]["mean"] else "-")
            c3.metric("ITL p50", f"{summary['itl_s']['p50'] * 1000:.0f} ms" if summary["itl_s"]["p50"] else "-")
            c4.metric("Output tok/s", f"{summary['output_tokens_per_s']:.1f}" if summary["output_tokens_per_s"] else "-")
        if steps:
            st.plotly_chart(latency_chart(steps), width="stretch")
        st.plotly_chart(timeline_chart(records), width="stretch")
        with st.expander("Raw summary JSON"):
            st.code(json.dumps(summary, indent=2) if summary else "(run still in progress)")
