import operator
import uuid
from pathlib import Path

from typing import Annotated, Literal
from typing_extensions import TypedDict, NotRequired

from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.sqlite import SqliteSaver

from agent1 import run_agent
from agent2 import analyze_research


# ==========================================
# 1. APPLICATION CONFIGURATION
# ==========================================

DATABASE_PATH = Path(__file__).with_name(
    "multiagent_checkpoints.sqlite"
)

DEFAULT_THREAD_ID = "main-conversation"

MAX_RESEARCH_ATTEMPTS = 1


# ==========================================
# 2. DEFINE SHARED STATE
# ==========================================

class MultiAgentState(TypedDict):

    user_query: str

    history: Annotated[list[str], operator.add]

    research: NotRequired[str]

    research_attempts: NotRequired[int]

    research_quality: NotRequired[str]

    quality_feedback: NotRequired[str]

    analysis: NotRequired[str]


# ==========================================
# 3. PREPARE NEW CONVERSATION TURN
# ==========================================

def prepare_turn(state: MultiAgentState):

    print("\n[Memory] Loading conversation context...")

    return {
        "research": "",
        "research_attempts": 0,
        "research_quality": "",
        "quality_feedback": "",
        "analysis": ""
    }


# ==========================================
# 4. RESEARCH AGENT
# ==========================================

def research_agent_node(state: MultiAgentState):

    print("\n[Agent 1] Research Agent started...")

    user_query = state["user_query"]

    attempts = state.get("research_attempts", 0)

    # Retrieve previous conversation
    history = state.get("history", [])

    previous_history = history[:-1]

    context = "\n".join(previous_history[-4:])

    # Prepare research query
    research_query = user_query

    if context:

        research_query = f"""
        Current user query:
        {user_query}

        Previous conversation:
        {context}

        Use previous context when relevant.
        Avoid unnecessary searches.
        """

    # Execute Agent 1
    research = run_agent(research_query)

    if (
        not research
        or research.startswith("Agent execution failed:")
    ):

        raise RuntimeError(
            f"Research Agent failed: {research}"
        )

    print("\n[Agent 1] Research completed.")

    return {
        "research": research,
        "research_attempts": attempts + 1
    }


# ==========================================
# 5. RESEARCH QUALITY CHECKER
# ==========================================

def quality_checker_node(state: MultiAgentState):

    print("\n[Quality Checker] Evaluating research...")

    research = state.get("research", "")

    has_content = len(research.strip()) >= 250

    has_source = (
        "https://" in research
        or "http://" in research
    )

    if has_content and has_source:

        quality = "sufficient"

        feedback = "Research is sufficient."

    else:

        quality = "insufficient"

        feedback = "Research may need additional information."

    print(f"[Quality Checker] Status: {quality}")

    return {
        "research_quality": quality,
        "quality_feedback": feedback
    }


# ==========================================
# 6. CONDITIONAL ROUTER
# ==========================================

def route_after_quality_check(
    state: MultiAgentState
) -> Literal["research", "analysis"]:

    attempts = state.get("research_attempts", 0)

    if (
        state["research_quality"] == "sufficient"
        or attempts >= MAX_RESEARCH_ATTEMPTS
    ):

        print("\n[Router] Proceeding to Analysis Agent.")

        return "analysis"

    print("\n[Router] Additional research required.")

    return "research"


# ==========================================
# 7. ANALYSIS AGENT
# ==========================================

def analysis_agent_node(state: MultiAgentState):

    print("\n[Agent 2] Analysis Agent started...")

    research = state["research"]

    analysis = analyze_research(research)

    if (
        not analysis
        or analysis.startswith("Analysis failed:")
    ):

        raise RuntimeError(
            f"Analysis Agent failed: {analysis}"
        )

    print("\n[Agent 2] Analysis completed.")

    return {
        "analysis": analysis,

        "history": [
            f"Assistant: {analysis[:1500]}"
        ]
    }


# ==========================================
# 8. BUILD LANGGRAPH WORKFLOW
# ==========================================

workflow = StateGraph(MultiAgentState)


# Register nodes

workflow.add_node(
    "prepare_turn",
    prepare_turn
)

workflow.add_node(
    "research_agent",
    research_agent_node
)

workflow.add_node(
    "quality_checker",
    quality_checker_node
)

workflow.add_node(
    "analysis_agent",
    analysis_agent_node
)


# Define edges

workflow.add_edge(
    START,
    "prepare_turn"
)

workflow.add_edge(
    "prepare_turn",
    "research_agent"
)

workflow.add_edge(
    "research_agent",
    "quality_checker"
)


# Conditional routing

workflow.add_conditional_edges(
    "quality_checker",
    route_after_quality_check,
    {
        "research": "research_agent",
        "analysis": "analysis_agent"
    }
)


workflow.add_edge(
    "analysis_agent",
    END
)


# ==========================================
# 9. DATABASE AND GRAPH INITIALIZATION
# ==========================================

def run_application():

    print("\n======================================")

    print("   MULTI-AGENT AI RESEARCH SYSTEM")

    print("======================================")

    print("\nInitializing SQLite memory...")

    with SqliteSaver.from_conn_string(
        str(DATABASE_PATH)
    ) as checkpointer:

        app = workflow.compile(
            checkpointer=checkpointer
        )

        print("SQLite memory initialized successfully.")

        thread_id = DEFAULT_THREAD_ID

        print("\nSystem ready!")

        print("\nCommands:")
        print("/new      - Start new conversation")
        print("/history  - Show conversation history")
        print("/thread   - Show current thread ID")
        print("exit      - Exit application")

        # ==================================
        # INTERACTIVE CONVERSATION
        # ==================================

        while True:

            user_query = input("\nYou: ").strip()

            if not user_query:

                continue

            # Exit application
            if user_query.lower() in ["exit", "quit"]:

                print("\nThank you for using Multi-Agent AI!")

                break

            # New conversation
            if user_query.lower() == "/new":

                thread_id = str(uuid.uuid4())

                print("\nNew conversation started.")

                print("Thread ID:", thread_id)

                continue

            config = {
                "configurable": {
                    "thread_id": thread_id
                },
                "recursion_limit": 8
            }

            # Show conversation history
            if user_query.lower() == "/history":

                snapshot = app.get_state(config)

                history = snapshot.values.get(
                    "history", []
                )

                print("\n===== CONVERSATION HISTORY =====")

                if history:

                    for item in history:

                        print("\n", item)

                else:

                    print("No conversation history found.")

                continue

            # Show current thread
            if user_query.lower() == "/thread":

                print("\nCurrent Thread ID:", thread_id)

                continue

            # ==================================
            # EXECUTE MULTI-AGENT WORKFLOW
            # ==================================

            try:

                print("\nProcessing your query...")

                result = app.invoke(

                    {
                        "user_query": user_query,

                        "history": [
                            f"User: {user_query}"
                        ]
                    },

                    config=config

                )

                print("\n======================================")

                print("             FINAL RESPONSE")

                print("======================================\n")

                print(result["analysis"])

                print("\n[Memory] Checkpoint saved successfully.")

            except Exception as e:

                error_message = str(e)

                print(
                    f"\nApplication Error: "
                    f"{type(e).__name__}: {error_message}"
                )

                if (
                    "RESOURCE_EXHAUSTED" in error_message
                    or "429" in error_message
                    or "quota" in error_message.lower()
                ):

                    print(
                        "\nGemini API quota exhausted. "
                        "Check your Google AI Studio usage."
                    )


# ==========================================
# 10. START APPLICATION
# ==========================================

if __name__ == "__main__":

    run_application()