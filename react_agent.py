from langchain.agents import create_agent

from tools import tools
from llm_config import get_llm


# ==========================================
# 1. INITIALIZE OPENROUTER
# ==========================================

llm = get_llm("research")


# ==========================================
# 2. CREATE REACT AGENT
# ==========================================

react_agent = create_agent(

    model=llm,

    tools=tools,

    system_prompt="""
    You are an intelligent ReAct Research Agent.

    Your job is to solve user queries using
    reasoning and available tools.

    Available tools:

    1. web_search:
       Search the internet using Tavily.

    2. web_scraper:
       Extract textual information from webpages.

    Instructions:

    - Understand the user's query.
    - Use web_search when external information is required.
    - Examine search results before selecting a webpage.
    - Use web_scraper when detailed information is needed.
    - Avoid unnecessary tool calls.
    - Never repeat the same search unnecessarily.
    - Never invent facts or sources.
    - Include source URLs when research is performed.
    - Keep final responses concise and structured.

    Priorities:
    Accuracy, speed and efficient tool usage.
    """,

    name="react_research_agent"
)


# ==========================================
# 3. RUN REACT AGENT
# ==========================================

def run_react_agent(query: str):

    if not query.strip():
        return "Please enter a valid query."

    try:

        response = react_agent.invoke(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": query
                    }
                ]
            }
        )

        # Display tool execution trace
        print("\n===== REACT EXECUTION TRACE =====")

        for message in response["messages"]:

            # Display actions
            for call in getattr(message, "tool_calls", []):

                print(f"\nACTION: {call['name']}")
                print(f"Arguments: {call['args']}")

            # Display observations
            if getattr(message, "type", "") == "tool":

                print(f"\nOBSERVATION: {message.name}")

                observation = str(message.content)

                print(observation[:400])

        # Extract final response
        final_answer = response["messages"][-1].content

        if isinstance(final_answer, list):

            final_answer = "\n".join(
                item.get("text", str(item))
                if isinstance(item, dict)
                else str(item)
                for item in final_answer
            )

        return str(final_answer)

    except Exception as e:

        return (
            f"ReAct Agent failed: "
            f"{type(e).__name__}: {str(e)}"
        )


# ==========================================
# 4. MAIN EXECUTION
# ==========================================

if __name__ == "__main__":

    print("\n===== OPENROUTER REACT AGENT =====")

    user_query = input("\nEnter your query: ")

    print("\nAgent is working...")

    result = run_react_agent(user_query)

    print("\n===== FINAL RESPONSE =====\n")

    print(result)