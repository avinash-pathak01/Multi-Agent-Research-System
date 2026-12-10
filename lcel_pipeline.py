from dotenv import load_dotenv

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from langchain_core.runnables import (
    RunnableParallel,
    RunnablePassthrough,
    RunnableLambda
)

from agent1 import run_agent
from llm_config import get_llm


# ==========================================
# 1. LOAD ENVIRONMENT VARIABLES
# ==========================================

load_dotenv(override=True)


# ==========================================
# 2. INITIALIZE OPENROUTER
# ==========================================

llm = get_llm("analysis")


# ==========================================
# 3. CREATE PROMPT TEMPLATE
# ==========================================

prompt = ChatPromptTemplate.from_template(
    """
    You are an AI Research Analyst.

    Analyze the following research information
    and generate a concise report.

    Research Information:
    {research_text}

    Total Words: {word_count}

    Requirements:

    1. Provide a brief overview.
    2. Identify important findings.
    3. Explain key insights.
    4. Provide a conclusion.
    5. Preserve relevant source URLs.

    Keep the report accurate and structured.
    Do not invent facts.
    """
)


# ==========================================
# 4. RUNNABLE PARALLEL
# ==========================================

prepare_research = RunnableParallel(

    research_text=RunnablePassthrough(),

    word_count=RunnableLambda(
        lambda text: len(text.split())
    )

)


# ==========================================
# 5. CREATE LCEL PIPELINE
# ==========================================

lcel_pipeline = (
    prepare_research
    | prompt
    | llm
    | StrOutputParser()
)


# ==========================================
# 6. RUN LCEL PIPELINE
# ==========================================

def run_lcel_pipeline(user_query: str):

    if not user_query.strip():
        return "Please enter a valid query."

    try:

        # Agent 1: Research
        print("\n[1] Research Agent is working...\n")

        research = run_agent(user_query)

        if (
            not research
            or research.startswith("Agent execution failed:")
        ):
            return f"Research failed: {research}"

        print(
            "\n[2] LCEL Pipeline is processing research...\n"
        )

        # Execute LCEL
        final_report = lcel_pipeline.invoke(research)

        return final_report

    except Exception as e:

        return (
            f"LCEL Pipeline Error: "
            f"{type(e).__name__}: {str(e)}"
        )


# ==========================================
# 7. MAIN EXECUTION
# ==========================================

if __name__ == "__main__":

    print("\n===== OPENROUTER LCEL RESEARCH PIPELINE =====")

    user_query = input("\nEnter your research query: ")

    result = run_lcel_pipeline(user_query)

    print("\n===== FINAL RESEARCH REPORT =====\n")

    print(result)