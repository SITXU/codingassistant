import importlib
import sys

import streamlit as st


def load_coding_assistant():
    sys.modules.pop("caa", None)
    module = importlib.import_module("caa")
    if not hasattr(module, "run_coding_assistant"):
        raise ImportError("run_coding_assistant is not available in caa.py")
    return module.run_coding_assistant


run_coding_assistant = load_coding_assistant()

st.set_page_config(page_title="Coding Assistant", page_icon="💻")
st.title("My Coding Assistant")
st.caption("Ask a coding question or task and see the full multi-agent output in the browser.")

user_input = st.text_area(
    "Enter your coding question or task:",
    placeholder="Example: Write a Python function to reverse a string and add tests.",
    height=140,
)

if st.button("Run Agents", type="primary"):
    if user_input.strip():
        st.info("Processing your request with the Orchestrator, Coder, Reviewer, Executioner, and QA agents...")
        try:
            with st.spinner("Running the coding assistant..."):
                responses = run_coding_assistant(user_input)

            st.success("Done.")

            for item in responses:
                with st.expander(f"Agent: {item['source']}", expanded=True):
                    st.markdown(item['content'])
        except Exception as exc:
            st.error(f"An error occurred while running the assistant: {exc}")
    else:
        st.warning("Please enter a coding question or task first.")
