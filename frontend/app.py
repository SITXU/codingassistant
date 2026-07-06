import time
import requests
import streamlit as st
import uuid

API_BASE = "http://localhost:8000"

st.set_page_config(
    page_title="Agent Workflow Assistant",
    page_icon="🤖",
    layout="wide"
)

# -------------------------------------------------------
# Styling
# -------------------------------------------------------
st.markdown("""
<style>
    .block-container { padding-top: 2rem; }
    .status-badge {
        display: inline-block;
        padding: 4px 14px;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 600;
        letter-spacing: 0.02em;
    }
    .status-running { background: #1f2937; color: #fbbf24; border: 1px solid #fbbf24; }
    .status-completed { background: #052e16; color: #4ade80; border: 1px solid #4ade80; }
    .status-failed { background: #2e0505; color: #f87171; border: 1px solid #f87171; }
    .status-awaiting { background: #1e293b; color: #38bdf8; border: 1px solid #38bdf8; }
    .agent-pill {
        display: inline-block;
        padding: 2px 10px;
        border-radius: 6px;
        font-size: 0.75rem;
        background: #1e293b;
        color: #cbd5e1;
        margin-bottom: 6px;
    }
    .file-chip {
        display: inline-block;
        padding: 3px 10px;
        margin: 3px;
        border-radius: 6px;
        background: #1e293b;
        color: #93c5fd;
        font-family: monospace;
        font-size: 0.82rem;
    }
</style>
""", unsafe_allow_html=True)

st.title("🤖 Agent Workflow Assistant")
st.caption("Multi-agent coding pipeline — coder → reviewer → QA → executor")

# -------------------------------------------------------
# Session state
# -------------------------------------------------------
defaults = {
    "workflow_id": None,
    "messages": [],
    "awaiting_human": False,
    "pending_question": None,
}
for key, val in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = val

STATUS_CLASS = {
    "running": "status-running",
    "completed": "status-completed",
    "failed": "status-failed",
    "awaiting_human": "status-awaiting",
}

AGENT_ICONS = {
    "orchestrator": "🧭",
    "coder": "👨‍💻",
    "reviewer": "🔍",
    "qa": "✅",
    "executor": "⚙️",
    "human": "🙋",
    "user": "💬",
    "system": "⚠️",
}

# -------------------------------------------------------
# Sidebar — workflow id input (only editable before a session starts)
# -------------------------------------------------------
with st.sidebar:
    st.subheader("Workflow")

    if st.session_state.workflow_id:
        st.success(f"Current: {st.session_state.workflow_id}")
        if st.button("🔄 New session"):
            for key, val in defaults.items():
                st.session_state[key] = val
            st.rerun()
    else:
        st.text_input(
            "Workflow ID (optional)",
            key="workflow_input",
            placeholder="Leave empty to auto-generate",
        )

# -------------------------------------------------------
# Full agent conversation (collapsible)
# -------------------------------------------------------
with st.expander("🗨️ View full agent conversation", expanded=False):
    if st.session_state.messages:
        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
    else:
        st.caption("No conversation yet.")

# -------------------------------------------------------
# Poll workflow state (once per script run — no blocking loop)
# -------------------------------------------------------
if st.session_state.workflow_id and not st.session_state.awaiting_human:

    try:
        response = requests.get(
            f"{API_BASE}/workflow/{st.session_state.workflow_id}",
            timeout=30
        )

        if response.status_code != 200:
            st.error(response.text)
        else:
            data = response.json()
            status = data.get("status", "running")

            badge_class = STATUS_CLASS.get(
                "awaiting_human" if data.get("awaiting_human") else status,
                "status-running"
            )

            col1, col2 = st.columns([3, 1])
            with col1:
                st.markdown(
                    f'<span class="status-badge {badge_class}">{status.upper().replace("_", " ")}</span> '
                    f'<span class="agent-pill">{AGENT_ICONS.get(data.get("current_agent") or "", "🤖")} '
                    f'{(data.get("current_agent") or "starting").upper()}</span>',
                    unsafe_allow_html=True
                )
            with col2:
                st.caption(f"{data.get('progress', 0)}% complete")

            st.progress(data.get("progress", 0) / 100)

            for i, event in enumerate(data.get("events", [])):
                already_present = any(
                    m.get("event_idx") == i for m in st.session_state.messages
                )
                if not already_present:
                    role = "user" if event["agent"] in ("user", "human") else "assistant"
                    icon = AGENT_ICONS.get(event["agent"], "🤖")
                    content = f"{icon} **{event['agent'].upper()}**\n\n{event['content']}"
                    st.session_state.messages.append(
                        {"role": role, "content": content, "event_idx": i}
                    )
                    with st.chat_message(role):
                        st.markdown(content)

            if data.get("awaiting_human"):
                st.session_state.awaiting_human = True
                st.session_state.pending_question = data["question"]
                st.rerun()

            elif status == "completed":
                st.success("✅ Workflow completed")

                filenames = data.get("files", [])

                if filenames:
                    st.markdown("**Generated files:**")
                    st.markdown(
                        "".join(f'<span class="file-chip">📄 {f}</span>' for f in filenames),
                        unsafe_allow_html=True
                    )

                    zip_resp = requests.get(
                        f"{API_BASE}/workflow/{st.session_state.workflow_id}/download",
                        timeout=30
                    )

                    if zip_resp.status_code == 200:
                        st.download_button(
                            label=f"📦 Download project ({len(filenames)} files)",
                            data=zip_resp.content,
                            file_name=f"{st.session_state.workflow_id}.zip",
                            mime="application/zip",
                            use_container_width=True,
                        )
                    else:
                        st.error(f"Could not build zip: {zip_resp.text}")
                else:
                    final_answer = data.get("final_answer", "")
                    st.code(final_answer or "No final answer.", language="python")

            elif status == "failed":
                st.error("❌ Workflow failed. Check the conversation log above for details.")

            else:
                time.sleep(2)
                st.rerun()

    except Exception as e:
        st.error(f"Connection error: {e}")

# -------------------------------------------------------
# Exactly ONE chat_input per run, chosen by branch.
# -------------------------------------------------------
if st.session_state.awaiting_human:

    st.warning(f"🙋 Agent needs input:\n\n{st.session_state.pending_question}")

    human_reply = st.chat_input("Reply to the agent...")

    if human_reply:
        st.session_state.messages.append({"role": "user", "content": human_reply})
        with st.chat_message("user"):
            st.markdown(human_reply)

        try:
            r = requests.post(
                f"{API_BASE}/chat",
                json={
                    "workflow_id": st.session_state.workflow_id,
                    "message": human_reply,
                },
                timeout=30
            )
            if r.status_code == 200:
                st.session_state.awaiting_human = False
                st.session_state.pending_question = None
                st.rerun()
            else:
                st.error(r.text)
        except Exception as e:
            st.error(f"Connection error: {e}")

elif not st.session_state.workflow_id:

    prompt = st.chat_input("Describe the task you want the agents to build...")

    if prompt:
        # lock in the id for the rest of the session: user-typed value,
        # or a fresh uuid if they left it blank
        workflow_id = (
            st.session_state.get("workflow_input", "").strip()
            or str(uuid.uuid4())
        )

        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        try:
            response = requests.post(
                f"{API_BASE}/chat",
                json={"workflow_id": workflow_id, "message": prompt},
                timeout=30
            )
            if response.status_code == 200:
                st.session_state.workflow_id = response.json()["workflow_id"]
                st.rerun()
            else:
                st.error(response.text)
        except Exception as e:
            st.error(f"Connection error: {e}")