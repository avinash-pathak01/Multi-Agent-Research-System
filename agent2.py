from dotenv import load_dotenv
from langchain.agents import create_agent
from llm_config import get_llm


# Load environment variables
load_dotenv(override=True)


# Initialize OpenRouter
llm = get_llm("analysis")


# Create Analysis Agent
analysis_agent = create_agent(

    model=llm,

    tools=[],

    system_prompt="""
    You are an intelligent AI Research Analysis Agent.

    Your responsibility is to analyze research
    collected by the Research Agent.

    Instructions:

    - Identify important findings.
    - Remove irrelevant information.
    - Extract key insights.
    - Organize information logically.
    - Never invent facts.
    - Preserve relevant source URLs.
    - Keep responses concise.

    Return your analysis in this format:

    1. Overview
    2. Key Findings
    3. Important Insights
    4. Conclusion
    """,

    name="analysis_agent"
)


# Analysis Function
def analyze_research(research_text: str):

    if not research_text.strip():
        return "No research information provided."

    try:

        response = analysis_agent.invoke(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": (
                            "Analyze the following research:\n\n"
                            + research_text
                        )
                    }
                ]
            }
        )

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

        return f"Analysis failed: {type(e).__name__}: {str(e)}"


# Main Execution
if __name__ == "__main__":

    print("\n===== OPENROUTER ANALYSIS AGENT =====")

    research = input("\nEnter research information: ")

    print("\nAnalyzing...\n")

    print(analyze_research(research))