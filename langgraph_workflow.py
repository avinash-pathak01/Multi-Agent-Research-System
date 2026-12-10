import operator

from typing import Annotated, Literal
from typing_extensions import TypedDict, NotRequired

from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver

from agent1 import run_agent
from agent2 import analyze_research


# ==========================================
# 1. DEFINE SHARED STATE
# ==========================================

class MultiAgentState(TypedDict):

    user_query: str

    # Conversation history with automatic appending
    history: Annotated[list[str], operator.add]

    research: NotRequired[str]
    research_attempts: NotRequired[int]
    research_quality: NotRequired[str]
    quality_feedback: NotRequired[str]
    analysis: NotRequired[str]


MAX_RESEARCH_ATTEMPTS = 1


# ==========================================
# 2. RESET CURRENT TURN DATA
# ==========================================

def prepare_turn_node(state: MultiAgentState):

    print("\n[Memory] Loading previous conversation...")

    return {
        "research": "",
        "research_attempts": 0,
        "research_quality": "",
        "quality_feedback": "",
        "analysis": ""
    }


# ==========================================
# 3. RESEARCH AGENT NODE
# ==========================================

def research_node(state: MultiAgentState):

    print("\n[Research Agent] Collecting information...")

    user_query = state["user_query"]

    attempts = state.get("research_attempts", 0)

    previous_research = state.get("research", "")

    # Retrieve previous conversation context
    previous_history = state["history"][:-1]

    context = "\n".join(previous_history[-6:])

    research_query = user_query

    if context:

        research_query = f"""
        Current question:
        {user_query}

        Previous conversation context:
        {context}

        Use previous context only when relevant.
        """

    # Request additional research if required
    if attempts > 0:

        research_query += f"""

        Previous research:
        {previous_research[:2000]}

        Quality feedback:
        {state.get('quality_feedback', '')}

        Find additional useful information.
        Avoid repeating existing findings.
        """

    research = run_agent(research_query)

    if (
        not research
        or research.startswith("Agent execution failed:")
    ):
        raise RuntimeError(f"Research failed: {research}")

    if previous_research:

        research = (
            previous_research
            + "\n\nAdditional Research:\n"
            + research
        )

    print("[Research Agent] Research completed.")

    return {
        "research": research,
        "research_attempts": attempts + 1
    }


# ==========================================
# 4. QUALITY CHECK NODE
# ==========================================

def quality_check_node(state: MultiAgentState):

    print("\n[Quality Checker] Checking research...")

    research = state.get("research", "")

    has_content = len(research.strip()) >= 300

    has_source = (
        "https://" in research
        or "http://" in research
    )

    if has_content and has_source:

        quality = "sufficient"

        feedback = "Research contains sufficient information."

    else:

        quality = "insufficient"

        feedback = "More detailed research and sources are needed."

    print(f"[Quality Checker] Result: {quality}")

    return {
        "research_quality": quality,
        "quality_feedback": feedback
    }


# ==========================================
# 5. CONDITIONAL ROUTING
# ==========================================

def route_after_quality_check(
    state: MultiAgentState
) -> Literal["research", "analysis"]:

    attempts = state.get("research_attempts", 0)

    if (
        state["research_quality"] == "sufficient"
        or attempts >= MAX_RESEARCH_ATTEMPTS
    ):

        print("\n[Router] Sending to Analysis Agent.")

        return "analysis"

    print("\n[Router] Additional research required.")

    return "research"


# ==========================================
# 6. ANALYSIS AGENT NODE
# ==========================================

def analysis_node(state: MultiAgentState):

    print("\n[Analysis Agent] Analyzing research...")

    research = state["research"]

    analysis = analyze_research(research)

    if (
        not analysis
        or analysis.startswith("Analysis failed:")
    ):
        raise RuntimeError(f"Analysis failed: {analysis}")

    print("[Analysis Agent] Analysis completed.")

    return {
        "analysis": analysis,

        # Save assistant response in conversation history
        "history": [
            f"Assistant: {analysis[:1200]}"
        ]
    }


# ==========================================
# 7. CREATE STATE GRAPH
# ==========================================

workflow = StateGraph(MultiAgentState)


# Register nodes

workflow.add_node("prepare_turn", prepare_turn_node)

workflow.add_node("research_agent", research_node)

workflow.add_node("quality_check", quality_check_node)

workflow.add_node("analysis_agent", analysis_node)


# Define workflow

workflow.add_edge(START, "prepare_turn")

workflow.add_edge("prepare_turn", "research_agent")

workflow.add_edge("research_agent", "quality_check")


# Conditional routing

workflow.add_conditional_edges(
    "quality_check",
    route_after_quality_check,
    {
        "research": "research_agent",
        "analysis": "analysis_agent"
    }
)

workflow.add_edge("analysis_agent", END)


# ==========================================
# 8. INITIALIZE MEMORY CHECKPOINTER
# ==========================================

memory = InMemorySaver()

app = workflow.compile(
    checkpointer=memory
)


# ==========================================
# 9. RUN WORKFLOW WITH MEMORY
# ==========================================

def run_workflow(user_query: str, thread_id: str):

    if not user_query.strip():

        return None

    config = {
        "configurable": {
            "thread_id": thread_id
        }
    }

    result = app.invoke(
        {
            "user_query": user_query,

            "history": [
                f"User: {user_query}"
            ]
        },
        config=config
    )

    return result


# ==========================================
# 10. MAIN EXECUTION
# ==========================================

if __name__ == "__main__":

    print("\n===== MULTI-AGENT SYSTEM WITH MEMORY =====")

    # Same thread means same conversation
    thread_id = "multiagent-conversation-1"

    while True:

        query = input("\nYou: ").strip()

        if query.lower() in ["exit", "quit"]:

            print("\nConversation ended.")

            break

        if query.lower() == "/new":

            import uuid

            thread_id = str(uuid.uuid4())

            print("\nStarted a new conversation.")

            continue

        try:

            result = run_workflow(query, thread_id)

            if result:

                print("\n===== FINAL ANALYSIS =====\n")

                print(result["analysis"])

                print("\n[Memory] Conversation saved in checkpoint.")

        except Exception as e:

            print(
                f"\nWorkflow failed: "
                f"{type(e).__name__}: {str(e)}"
            )