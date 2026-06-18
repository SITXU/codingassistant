import asyncio
import html
import os
import re
import sys
import threading
import time
import warnings

import streamlit as st

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from Agents.agents import APPROVED, auto_execution_approval, run_task_stream

warnings.filterwarnings("ignore", category=UserWarning, module="autogen_ext")
warnings.filterwarnings("ignore", message=".*LocalCommandLineCodeExecutor.*")
warnings.filterwarnings("ignore", message=".*ScriptRunContext.*")


st.set_page_config(
    page_title="Multi-Agent Coding Assistant",
    page_icon=":material/code:",
    layout="wide",
)

st.markdown(
    """
<style>
.agent-bubble {
    border-radius: 8px;
    padding: 12px 16px;
    margin-bottom: 8px;
    font-size: 14px;
    line-height: 1.55;
    border-left: 4px solid;
}
.agent-label {
    font-size: 12px;
    font-weight: 700;
    margin-bottom: 4px;
    text-transform: uppercase;
    letter-spacing: 0;
}
.phase-header {
    font-size: 13px;
    font-weight: 700;
    color: #888;
    text-transform: uppercase;
    letter-spacing: 0;
    margin: 16px 0 8px;
    border-bottom: 1px solid #333;
    padding-bottom: 4px;
}
.stage-strip {
    display: grid;
    grid-template-columns: repeat(6, minmax(0, 1fr));
    gap: 8px;
    margin: 10px 0 16px;
}
.stage-pill {
    border: 1px solid #3a3a3a;
    border-radius: 8px;
    padding: 8px 10px;
    min-height: 62px;
    background: #171717;
}
.stage-pill-active {
    border-width: 2px;
    background: #202020;
}
.stage-name {
    font-size: 12px;
    font-weight: 700;
    line-height: 1.25;
}
.stage-action {
    font-size: 11px;
    color: #999;
    line-height: 1.25;
    margin-top: 4px;
}
.stage-status {
    font-size: 11px;
    color: #bbb;
    line-height: 1.25;
    margin-top: 6px;
}
</style>
""",
    unsafe_allow_html=True,
)


AGENT_COLORS = {
    "Orchestrator": "#6F5CC2",
    "Coder": "#16865F",
    "Reviewer": "#C94F2D",
    "QA": "#2F77C8",
    "Executioner": "#9A6418",
    "Human": "#C68A19",
    "user": "#777777",
    "Unknown": "#777777",
}

WORKFLOW = [
    ("Orchestrator", "Planning"),
    ("Coder", "Coding"),
    ("Reviewer", "Reviewing"),
    ("Human", "Approval"),
    ("QA", "Testing"),
    ("Executioner", "Executing"),
]

DEFAULTS = {
    "messages": [],
    "final_code": "",
    "task_done": False,
    "running": False,
    "pipeline_error": "",
    "_human_queue": None,
    "_result_store": [],
    "_human_signal": [],
    "_loop": None,
    "_thread": None,
}

for key, value in DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = value


def extract_code(text: str) -> str:
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", text, re.DOTALL | re.IGNORECASE)
    return "\n\n".join(blocks).strip() if blocks else ""


def latest_message(messages: list[dict[str, str]], source: str) -> str:
    for msg in reversed(messages):
        if msg.get("source") == source:
            return msg.get("content", "")
    return ""


def latest_code(messages: list[dict[str, str]]) -> str:
    for msg in reversed(messages):
        if msg.get("source") in ("Coder", "Reviewer", "QA"):
            code = extract_code(msg.get("content", ""))
            if code:
                return code
    return ""


def render_bubble(source: str, content: str) -> None:
    color = AGENT_COLORS.get(source, AGENT_COLORS["Unknown"])
    safe_content = html.escape(content).replace("\n", "<br>")
    st.markdown(
        f"""
<div class="agent-bubble" style="border-color:{color}; background:{color}18;">
    <div class="agent-label" style="color:{color};">{html.escape(source)}</div>
    <div>{safe_content}</div>
</div>
""",
        unsafe_allow_html=True,
    )


def render_chat(messages: list[dict[str, str]]) -> None:
    current_phase = None
    for msg in messages:
        source = msg.get("source", "Unknown")
        content = msg.get("content", "")
        if source != current_phase:
            st.markdown(
                f'<div class="phase-header">{html.escape(source)}</div>',
                unsafe_allow_html=True,
            )
            current_phase = source
        render_bubble(source, content)


def get_progress_state(
    messages: list[dict[str, str]],
    running: bool,
    human_signal: list,
    task_done: bool,
    has_error: bool,
) -> tuple[int, int, str]:
    if has_error:
        return 0, 0, "Stopped because the pipeline hit an error."

    workflow_names = [name for name, _ in WORKFLOW]
    seen = {msg.get("source") for msg in messages}
    completed_indices = [idx for idx, name in enumerate(workflow_names) if name in seen]

    if task_done:
        return len(WORKFLOW), len(WORKFLOW), "Complete."

    if human_signal:
        human_index = workflow_names.index("Human")
        return human_index, human_index + 1, "Waiting for human approval."

    if completed_indices:
        latest = max(completed_indices)
        active = min(latest + 1, len(WORKFLOW) - 1) if running else latest
        completed = latest + 1
        active_name, active_action = WORKFLOW[active]
        return active, completed, f"{active_name} is heading into {active_action.lower()}."

    if running:
        return 0, 0, "Starting with Orchestrator planning."

    return 0, 0, "Ready to start."


def render_progress_bar(
    messages: list[dict[str, str]],
    running: bool,
    human_signal: list,
    task_done: bool,
    has_error: bool,
) -> None:
    active_index, completed_count, status_text = get_progress_state(
        messages,
        running,
        human_signal,
        task_done,
        has_error,
    )
    total = len(WORKFLOW)
    progress_value = completed_count / total

    st.progress(progress_value, text=f"{completed_count}/{total} stages - {status_text}")

    pills = []
    for idx, (name, action) in enumerate(WORKFLOW):
        color = AGENT_COLORS.get(name, AGENT_COLORS["Unknown"])
        if idx < completed_count:
            status = "Done"
            opacity = "1"
        elif idx == active_index and running:
            status = "Current"
            opacity = "1"
        else:
            status = "Next"
            opacity = "0.52"

        active_class = " stage-pill-active" if idx == active_index and running else ""
        pills.append(
            f"""
<div class="stage-pill{active_class}" style="border-color:{color}; opacity:{opacity};">
    <div class="stage-name" style="color:{color};">{html.escape(name)}</div>
    <div class="stage-action">{html.escape(action)}</div>
    <div class="stage-status">{status}</div>
</div>
"""
        )

    st.markdown(
        f'<div class="stage-strip">{"".join(pills)}</div>',
        unsafe_allow_html=True,
    )


def render_workflow(messages: list[dict[str, str]]) -> None:
    seen = {msg.get("source") for msg in messages}
    for name, action in WORKFLOW:
        color = AGENT_COLORS.get(name, AGENT_COLORS["Unknown"])
        done = name in seen
        status = "Done" if done else "Pending"
        opacity = "1.0" if done else "0.45"
        st.markdown(
            f"""
<div style="display:flex;align-items:center;gap:10px;padding:6px 0;opacity:{opacity};">
    <span style="color:{color};font-size:13px;font-weight:700;min-width:110px;">{name}</span>
    <span style="font-size:13px;">{action}</span>
    <span style="margin-left:auto;font-size:12px;color:#888;">{status}</span>
</div>
""",
            unsafe_allow_html=True,
        )


def run_pipeline_in_thread(
    task: str,
    human_queue: asyncio.Queue,
    result_store: list,
    human_signal: list,
    loop: asyncio.AbstractEventLoop,
) -> None:
    async def ui_human_input(prompt: str, cancellation_token=None) -> str:
        human_signal.append({"waiting": True, "prompt": prompt})
        response = await human_queue.get()
        human_signal.clear()
        return response

    async def _run() -> None:
        try:
            def publish_event(event: dict[str, str]) -> None:
                result_store.append({"success": None, "event": event})

            messages = await run_task_stream(
                task,
                human_input_func=ui_human_input,
                execution_approval_func=auto_execution_approval,
                on_event=publish_event,
            )
            result_store.append({"success": True, "messages": messages})
        except Exception as exc:
            result_store.append({"success": False, "error": f"{type(exc).__name__}: {exc}"})

    asyncio.set_event_loop(loop)
    loop.run_until_complete(_run())


st.title("Multi-Agent Coding Assistant")
st.caption("Orchestrator - Coder - Reviewer - Human - QA")

col1, col2 = st.columns([3, 2])

with col1:
    st.markdown("#### Project Direction")
    render_progress_bar(
        st.session_state.messages,
        st.session_state.running,
        st.session_state._human_signal,
        st.session_state.task_done,
        bool(st.session_state.pipeline_error),
    )

    if not st.session_state.running:
        with st.form("task_form"):
            task_input = st.text_area(
                "Describe your coding task",
                height=120,
                placeholder="e.g. Write a binary search function with edge case handling",
            )
            submitted = st.form_submit_button("Run agents", use_container_width=True)

        if submitted and task_input.strip():
            st.session_state.messages = []
            st.session_state.final_code = ""
            st.session_state.task_done = False
            st.session_state.pipeline_error = ""
            st.session_state._result_store = []
            st.session_state._human_signal = []

            loop = asyncio.new_event_loop()
            human_queue = asyncio.Queue()

            st.session_state._human_queue = human_queue
            st.session_state._loop = loop
            st.session_state.running = True

            thread = threading.Thread(
                target=run_pipeline_in_thread,
                args=(
                    task_input.strip(),
                    human_queue,
                    st.session_state._result_store,
                    st.session_state._human_signal,
                    loop,
                ),
                daemon=True,
            )
            thread.start()
            st.session_state._thread = thread
            st.rerun()

    if st.session_state.running:
        result_store = st.session_state._result_store
        human_signal = st.session_state._human_signal

        while result_store and result_store[0].get("success") is None:
            event = result_store.pop(0)["event"]
            if event.get("content", "").strip():
                st.session_state.messages.append(event)

        if human_signal:
            signal = human_signal[0]
            st.warning("Human checkpoint: the pipeline is waiting for your approval.")
            latest_review = latest_message(st.session_state.messages, "Reviewer")
            candidate_code = latest_code(st.session_state.messages)

            if latest_review:
                st.markdown("**Review to approve:**")
                st.write(latest_review)
            else:
                st.markdown("**Approval prompt:**")
                st.write(signal["prompt"])

            if candidate_code:
                with st.expander("Code candidate awaiting approval", expanded=True):
                    st.code(candidate_code, language="python")

            feedback = st.text_input(
                "Type feedback to send back to Coder, or leave blank to approve:",
                key="human_feedback_input",
            )
            c1, c2 = st.columns(2)
            with c1:
                if st.button("Approve", use_container_width=True):
                    response = feedback.strip() or APPROVED
                    st.session_state._loop.call_soon_threadsafe(
                        st.session_state._human_queue.put_nowait,
                        response,
                    )
                    st.rerun()
            with c2:
                if st.button("Reject with feedback", use_container_width=True):
                    response = feedback.strip()
                    if response:
                        st.session_state._loop.call_soon_threadsafe(
                            st.session_state._human_queue.put_nowait,
                            response,
                        )
                        st.rerun()
                    else:
                        st.error("Please type feedback before rejecting.")

        elif result_store and result_store[0].get("success") is not None:
            result = result_store[0]
            st.session_state.running = False
            st.session_state.task_done = True

            if result.get("success"):
                st.session_state.messages = result["messages"]
                st.session_state.final_code = latest_code(result["messages"])
            else:
                st.session_state.pipeline_error = result.get("error", "Unknown error")

            st.rerun()
        else:
            st.info("Agents are working. This page refreshes automatically.")

    if st.session_state.pipeline_error:
        st.error(f"Pipeline error: {st.session_state.pipeline_error}")

    if st.session_state.messages:
        st.markdown("#### Agent Conversation")
        render_chat(st.session_state.messages)

with col2:
    st.markdown("### Final Code")
    current_code = st.session_state.final_code or latest_code(st.session_state.messages)
    if current_code:
        st.code(current_code, language="python")
        st.download_button(
            "Download solution.py",
            data=current_code,
            file_name="solution.py",
            mime="text/plain",
            use_container_width=True,
        )
    elif st.session_state.task_done:
        st.info("No extractable code block found in agent responses.")
    else:
        st.markdown("Final implementation will appear here after agents complete the task.")

if st.session_state.running and not st.session_state._human_signal:
    time.sleep(1)
    st.rerun()
