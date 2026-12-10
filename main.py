from agent1 import run_agent
from agent2 import analyze_research


# ==========================================
# MAIN MULTI-AGENT WORKFLOW
# ==========================================

def main():

    print("\n===== MULTI-AGENT AI SYSTEM =====")

    # Get user query
    user_query = input("\nEnter your research query: ")

    if not user_query.strip():
        print("Please enter a valid query.")
        return

    try:

        # ==================================
        # AGENT 1: RESEARCH
        # ==================================

        print("\n[Agent 1] Research Agent is working...\n")

        research = run_agent(user_query)

        if not research or research.startswith("Agent execution failed:"):
            print("Research failed:")
            print(research)
            return

        print("\n===== RESEARCH RESULTS =====\n")
        print(research)


        # ==================================
        # AGENT 2: ANALYSIS
        # ==================================

        print("\n[Agent 2] Analysis Agent is working...\n")

        analysis = analyze_research(research)

        print("\n===== FINAL ANALYSIS =====\n")
        print(analysis)


    except Exception as e:

        print(f"\nWorkflow error: {type(e).__name__}: {e}")


# ==========================================
# EXECUTION
# ==========================================

if __name__ == "__main__":
    main()