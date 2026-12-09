import os
import uuid
import gradio as gr
from langgraph_agent import run_langgraph_architect

def chat_with_langgraph(user_prompt: str, session_id: str):
    if not user_prompt.strip():
        return "Please enter a question or system requirement.", "", session_id

    if not session_id:
        session_id = f"teacher-eval-{uuid.uuid4().hex[:6]}"

    answer, trace = run_langgraph_architect(user_query=user_prompt, thread_id=session_id)
    return answer, trace, session_id


with gr.Blocks(theme=gr.themes.Soft(), title="LangGraph AI Architecture Agent") as demo:
    gr.Markdown("# 🕸️ LangGraph Stateful AI Agent (Multi-Node Cyclic Workflow)")
    gr.Markdown(
        "Ask for an AI agent architecture, RAG pipeline, human-in-the-loop workflow, or cloud RAM/cost estimate. "
        "Watch the **LangGraph Execution Trace** on the right as the graph routes between `agent`, `tools`, and `reviewer` nodes."
    )

    session_state = gr.State(value=f"eval-{uuid.uuid4().hex[:6]}")

    with gr.Row():
        with gr.Column(scale=2):
            query_box = gr.Textbox(
                value="Design a production LangGraph multi-agent system with human-in-the-loop approval and estimate if it fits on Render Free Tier.",
                label="1. System Requirement or Follow-Up Question",
                lines=3,
            )
            run_btn = gr.Button("Execute LangGraph Workflow", variant="primary")
            output_report = gr.Markdown(label="Architect Recommendation")

        with gr.Column(scale=1):
            gr.Markdown("### 🔍 Live LangGraph Node Trace")
            trace_box = gr.Markdown("_Run a query to inspect node transitions and tool calls._")
            thread_display = gr.Textbox(label="Active Checkpoint Thread ID", interactive=False)

    run_btn.click(
        fn=chat_with_langgraph,
        inputs=[query_box, session_state],
        outputs=[output_report, trace_box, thread_display],
    )

if __name__ == "__main__":
    demo.launch(
        server_name=os.environ.get("GRADIO_SERVER_NAME", "0.0.0.0"),
        server_port=int(os.environ.get("GRADIO_SERVER_PORT", 10000)),
    )