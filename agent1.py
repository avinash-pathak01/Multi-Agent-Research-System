from dotenv import load_dotenv
from langchain.agents import create_agent

from tools import tools
from llm_config import get_llm


# ==========================================
# 1. LOAD ENVIRONMENT VARIABLES
# ==========================================

load_dotenv(override=True)


# ==========================================
# 2. INITIALIZE OPENROUTER LLM
# ==========================================

llm = get_llm("research")


# ==========================================
# 3. CREATE RESEARCH AGENT
# ==========================================

agent = create_agent(

    model=llm,

    tools=tools,

    system_prompt="""
    You are a fast and efficient AI Research Agent.

    Available tools:

    1. web_search:
       Search the internet using Tavily.

    2. web_scraper:
       Extract textual content from webpages.

    Instructions:

    - Understand the user's query.
    - Answer simple questions directly.
    - Use web_search when external information is required.
    - Perform only one search initially.
    - Scrape at most one relevant webpage when useful.
    - Never repeat unnecessary tool calls.
    - Use previous conversation context when relevant.
    - Never invent facts or sources.
    - Include source URLs when research is performed.
    - Keep responses concise and structured.

    Priorities:
    Accuracy, speed and efficient tool usage.
    """,

    name="research_agent"
)


# ==========================================
# 4. RUN RESEARCH AGENT
# ==========================================

def run_agent(query: str):

    if not query.strip():
        return "Please enter a valid query."

    try:

        response = agent.invoke(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": query
                    }
                ]
            }
        )

        # Display tools used
        print("\n===== TOOLS USED =====")

        for message in response["messages"]:

            for tool_call in getattr(message, "tool_calls", []):

                print(f"Tool: {tool_call['name']}")

        # Extract final response
        final_response = response["messages"][-1].content

        if isinstance(final_response, list):

            final_response = "\n".join(
                item.get("text", str(item))
                if isinstance(item, dict)
                else str(item)
                for item in final_response
            )

        return str(final_response)

    except Exception as e:

        return (
            f"Agent execution failed: "
            f"{type(e).__name__}: {str(e)}"
        )


# ==========================================
# 5. MAIN EXECUTION
# ==========================================

if __name__ == "__main__":

    print("\n===== OPENROUTER RESEARCH AGENT =====")

    query = input("\nEnter your research query: ")

    print("\nResearching...\n")

    answer = run_agent(query)

    print("\n===== FINAL RESPONSE =====\n")

    print(answer)