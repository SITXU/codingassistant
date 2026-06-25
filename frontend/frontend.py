import time
import requests
import streamlit as st

API_BASE = "http://localhost:8000"

st.set_page_config(
    page_title="Agent Workflow Assistant",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 Agent Workflow Assistant")

if "workflow_id" not in st.session_state:
    st.session_state.workflow_id = None
if "messages" not in st.session_state:
    st.session_state.messages = []
if "awaiting_human" not in st.session_state:
    st.session_state.awaiting_human = False
if "pending_question" not in st.session_state:
    st.session_state.pending_question = None

# -------------------------------------------------------
# Display chat history
# -------------------------------------------------------
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# -------------------------------------------------------
# Sync latest workflow state ONCE per run (no inner loop,
# no blocking while/sleep — let Streamlit's natural rerun
# cadence drive polling instead).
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

            st.subheader("Workflow Progress")
            st.progress(data.get("progress", 0))
            st.info(f"Current Agent: {data.get('current_agent', 'Unknown')}")

            for event in data["events"]:
                already_present = any(
                    m.get("event_id") == id(event)
                    for m in st.session_state.messages
                )
                if not already_present:
                    role = "user" if event["agent"] == "user" else "assistant"
                    content = f"**{event['agent'].upper()}**\n\n{event['content']}"
                    st.session_state.messages.append(
                        {"role": role, "content": content, "event_id": id(event)}
                    )
                    with st.chat_message(role):
                        st.markdown(content)

            if data.get("awaiting_human"):
                st.session_state.awaiting_human = True
                st.session_state.pending_question = data["question"]
                st.rerun()  # rerun NOW so the rest of this run doesn't
                            # also try to render the task chat_input below

            elif data["status"] == "completed":
                st.success("Workflow Completed")
                st.code(data.get("final_answer", "No final answer."), language="python")
                st.session_state.workflow_id = None
                st.session_state.awaiting_human = False

            else:
                # Still running, not awaiting human, not done — poll again shortly
                time.sleep(2)
                st.rerun()

    except Exception as e:
        st.error(str(e))

# -------------------------------------------------------
# EXACTLY ONE chat_input per run, chosen by branch
# -------------------------------------------------------
if st.session_state.awaiting_human:

    st.warning(f"Agent needs input:\n\n{st.session_state.pending_question}")

    human_reply = st.chat_input("Reply to the agent...")

    if human_reply:
        st.session_state.messages.append({"role": "user", "content": human_reply})
        with st.chat_message("user"):
            st.markdown(human_reply)

        r = requests.post(
            f"{API_BASE}/workflow/{st.session_state.workflow_id}/human",
            json={"feedback": human_reply},
            timeout=30
        )

        if r.status_code == 200:
            st.session_state.awaiting_human = False
            st.session_state.pending_question = None
            st.rerun()
        else:
            st.error(r.text)

elif not st.session_state.workflow_id:

    prompt = st.chat_input("Enter your task...")

    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        try:
            response = requests.post(f"{API_BASE}/chat", json={"message": prompt}, timeout=30)
            if response.status_code == 200:
                st.session_state.workflow_id = response.json()["workflow_id"]
                st.rerun()
            else:
                st.error(response.text)
        except Exception as e:
            st.error(str(e))