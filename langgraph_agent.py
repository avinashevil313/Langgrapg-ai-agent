import json
import os
from typing import Annotated, Literal
from typing_extensions import TypedDict

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

# =====================================================================
# 1. DEFINE AGENT TOOLS (Pydantic-Validated Functions)
# =====================================================================

@tool
def recommend_agent_architecture(use_case: str, latency_priority: str = "balanced") -> str:
    """Recommends the optimal LangGraph topology, state store, and model tier for a given AI agent use case."""
    use_case_lower = use_case.lower()

    if any(k in use_case_lower for k in ["rag", "document", "pdf", "knowledge", "search"]):
        pattern = "Agentic RAG Graph (Query Rewriter -> Hybrid Retriever -> Grader -> Generator)"
        storage = "Qdrant or ChromaDB (vectors) + PostgreSQL Checkpointer (state)"
    elif any(k in use_case_lower for k in ["multi-agent", "team", "supervisor", "research", "code"]):
        pattern = "Supervisor-Worker Multi-Agent Subgraphs with Shared State"
        storage = "PostgreSQL Checkpointer + Redis Short-Term Cache"
    elif any(k in use_case_lower for k in ["approval", "finance", "medical", "payment", "delete"]):
        pattern = "Human-in-the-Loop (HITL) Graph using LangGraph `interrupt()` before critical tool execution"
        storage = "PostgreSQL Checkpointer with Audit Trail Logging"
    else:
        pattern = "ReAct Cyclic Tool-Calling Graph (Agent Node <-> ToolNode -> Reviewer)"
        storage = "SQLite Checkpointer (dev) / PostgreSQL Checkpointer (prod)"

    model_tier = (
        "gemini-3.5-flash-lite (ultra-low latency routing & tool calls)"
        if latency_priority == "low"
        else "gemini-3.8-flash (complex reasoning, multi-step planning & structured synthesis)"
    )

    return json.dumps({
        "recommended_graph_pattern": pattern,
        "recommended_model": model_tier,
        "persistence_layer": storage,
        "observability": "LangSmith Tracing (LANGCHAIN_TRACING_V2=true)",
    })


@tool
def estimate_deployment_footprint(
    include_local_embeddings: bool = False,
    concurrent_users: int = 10,
) -> str:
    """Calculates RAM, CPU, and cloud hosting requirements (e.g., Render Free vs Paid) for a LangGraph app."""
    base_ram_mb = 180  # Python + FastAPI/Gradio + LangGraph + GenAI SDK
    embed_ram_mb = 420 if include_local_embeddings else 0
    session_ram_mb = concurrent_users * 8
    total_ram_mb = base_ram_mb + embed_ram_mb + session_ram_mb

    fits_render_free = total_ram_mb <= 480  # Render Free tier limit is 512 MB

    return json.dumps({
        "estimated_ram_mb": total_ram_mb,
        "fits_render_free_tier_512mb": fits_render_free,
        "hosting_recommendation": (
            "Render Free Web Service (512 MB RAM) works cleanly when using API-based embeddings."
            if fits_render_free
            else "Upgrade to Render Starter (2 GB RAM) or switch to cloud API embeddings to stay under 512 MB."
        ),
    })


@tool
def generate_langgraph_boilerplate(graph_type: str = "react") -> str:
    """Returns clean LangGraph StateGraph wiring syntax for 'react', 'hitl', or 'supervisor' patterns."""
    templates = {
        "react": (
            "workflow = StateGraph(AgentState)\n"
            "workflow.add_node('agent', call_model)\n"
            "workflow.add_node('tools', ToolNode(tools))\n"
            "workflow.add_edge(START, 'agent')\n"
            "workflow.add_conditional_edges('agent', tools_condition)\n"
            "workflow.add_edge('tools', 'agent')\n"
            "app = workflow.compile(checkpointer=MemorySaver())"
        ),
        "hitl": (
            "workflow = StateGraph(AgentState)\n"
            "workflow.add_node('agent', call_model)\n"
            "workflow.add_node('sensitive_action', execute_with_interrupt)\n"
            "workflow.add_edge(START, 'agent')\n"
            "app = workflow.compile(checkpointer=MemorySaver(), interrupt_before=['sensitive_action'])"
        ),
    }
    return templates.get(graph_type.lower(), templates["react"])


TOOLS = [recommend_agent_architecture, estimate_deployment_footprint, generate_langgraph_boilerplate]

# =====================================================================
# 2. DEFINE LANGGRAPH STATE & NODES
# =====================================================================

class AgentState(TypedDict):
    messages: Annotated[list, add_messages]
    revision_count: int


SYSTEM_PROMPT = """You are a Principal AI Solutions Architect specializing in LangChain and LangGraph production systems.
When answering user requests:
1. Always call `recommend_agent_architecture` first to ground your recommendation in the right LangGraph topology and state persistence layer.
2. Call `estimate_deployment_footprint` whenever hosting, memory, or scaling is relevant.
3. Call `generate_langgraph_boilerplate` if the user asks for implementation patterns or architecture blueprints.
4. Synthesize a clear, actionable technical recommendation with exact package names, state management strategy, and deployment guidance."""


def get_llm_with_tools(model_name: str = "gemini-3.5-flash-lite"):
    llm = ChatGoogleGenerativeAI(
        model=model_name,
        temperature=0.2,
    )
    return llm.bind_tools(TOOLS)


def agent_node(state: AgentState):
    """Primary reasoning node: decides which LangGraph tools to invoke or writes the final answer."""
    messages = [SystemMessage(content=SYSTEM_PROMPT)] + state["messages"]
    candidate_models = ["gemini-3.5-flash-lite", "gemini-3.8-flash", "gemini-3.6-flash"]

    last_error = None
    for model_name in candidate_models:
        try:
            llm_with_tools = get_llm_with_tools(model_name)
            response = llm_with_tools.invoke(messages)
            return {"messages": [response]}
        except Exception as exc:
            last_error = exc
            continue

    raise RuntimeError(f"All Gemini models unavailable: {last_error}")


def route_after_agent(state: AgentState) -> Literal["tools", "reviewer"]:
    """Conditional edge: routes to ToolNode if tool calls exist, otherwise to quality reviewer."""
    last_message = state["messages"][-1]
    if isinstance(last_message, AIMessage) and last_message.tool_calls:
        return "tools"
    return "reviewer"


def reviewer_node(state: AgentState):
    """Self-reflection node: checks if the response is thorough; triggers 1 revision if too brief."""
    last_message = state["messages"][-1]
    revisions = state.get("revision_count", 0)

    if revisions < 1 and isinstance(last_message, AIMessage) and len(str(last_message.content)) < 250:
        critique = HumanMessage(
            content="Your previous draft is too brief. Expand it with concrete LangGraph node/edge details, persistence setup, and deployment steps."
        )
        return {"messages": [critique], "revision_count": revisions + 1}

    return {"revision_count": revisions}


def route_after_reviewer(state: AgentState) -> Literal["agent", "__end__"]:
    """Routes back to agent if reviewer injected a revision prompt; otherwise ends execution."""
    last_message = state["messages"][-1]
    if isinstance(last_message, HumanMessage):
        return "agent"
    return END


# =====================================================================
# 3. COMPILE THE CYCLIC LANGGRAPH WORKFLOW
# =====================================================================

workflow = StateGraph(AgentState)

workflow.add_node("agent", agent_node)
workflow.add_node("tools", ToolNode(TOOLS))
workflow.add_node("reviewer", reviewer_node)

workflow.add_edge(START, "agent")
workflow.add_conditional_edges("agent", route_after_agent, {"tools": "tools", "reviewer": "reviewer"})
workflow.add_edge("tools", "agent")
workflow.add_conditional_edges("reviewer", route_after_reviewer, {"agent": "agent", END: END})

# Checkpointer enables stateful multi-turn conversation memory per thread_id
memory_checkpointer = MemorySaver()
langgraph_app = workflow.compile(checkpointer=memory_checkpointer)


def run_langgraph_architect(user_query: str, thread_id: str = "default-session") -> tuple[str, str]:
    """Executes the compiled LangGraph workflow and returns (final_answer, execution_trace)."""
    config = {"configurable": {"thread_id": thread_id}}
    input_state = {"messages": [HumanMessage(content=user_query)], "revision_count": 0}

    trace_steps = []
    final_state = None

for event in langgraph_app.stream(input_state, config=config, stream_mode="updates"):
        for node_name, node_output in event.items():
            if node_name == "agent":
                msg = node_output["messages"][-1]
                if getattr(msg, "tool_calls", None):
                    called = [tc["name"] for tc in msg.tool_calls]
                    trace_steps.append(f"🧠 **Node `agent`** → Dispatched tools: `{', '.join(called)}`")
                else:
                    trace_steps.append("🧠 **Node `agent`** → Generated architectural synthesis")
            elif node_name == "tools":
                tool_msgs = [m.name for m in node_output["messages"] if isinstance(m, ToolMessage)]
                trace_steps.append(f"🛠️ **Node `tools`** → Executed: `{', '.join(tool_msgs)}`")
            elif node_name == "reviewer":
                trace_steps.append("✅ **Node `reviewer`** → Verified output completeness")

    # Retrieve and cleanly extract text from checkpointed state
    snapshot = langgraph_app.get_state(config)
    raw_content = snapshot.values["messages"][-1].content
    if isinstance(raw_content, list):
        final_answer = "\n".join(
            block.get("text", "") for block in raw_content if isinstance(block, dict) and block.get("type") == "text"
        )
    else:
        final_answer = str(raw_content)

    trace_markdown = "\n\n".join(trace_steps) if trace_steps else "Executed single-pass graph."
    return final_answer, trace_markdown
