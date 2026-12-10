from io import BytesIO
from pathlib import Path

from pypdf import PdfReader
from docx import Document

from langchain.agents import create_agent
from llm_config import get_llm


# ==========================================
# 1. INITIALIZE GROQ MODEL
# ==========================================

llm = get_llm("pdf")


# ==========================================
# 2. CREATE DOCUMENT ANALYSIS AGENT
# ==========================================

document_agent = create_agent(

    model=llm,

    tools=[],

    system_prompt="""
    You are an intelligent Document Analysis Agent.

    Your responsibility is to analyze uploaded
    PDF and Word documents.

    Instructions:

    - Understand the uploaded document.
    - Answer questions using document content.
    - Summarize important information.
    - Identify key findings and concepts.
    - Extract important details.
    - Never invent information.
    - Mention when information is not available
      in the document.
    - Keep answers clear and structured.

    Focus on accuracy and document understanding.
    """
)


# ==========================================
# 3. EXTRACT TEXT FROM DOCUMENT
# ==========================================

def extract_document_text(file_name, file_bytes):

    extension = Path(file_name).suffix.lower()

    # PDF extraction
    if extension == ".pdf":

        reader = PdfReader(BytesIO(file_bytes))

        pages = []

        for page in reader.pages:

            text = page.extract_text() or ""

            if text.strip():

                pages.append(text)

        extracted_text = "\n".join(pages)

    # DOCX extraction
    elif extension == ".docx":

        document = Document(BytesIO(file_bytes))

        paragraphs = [
            paragraph.text
            for paragraph in document.paragraphs
            if paragraph.text.strip()
        ]

        tables = []

        for table in document.tables:

            for row in table.rows:

                tables.append(
                    " | ".join(cell.text for cell in row.cells)
                )

        extracted_text = "\n".join(
            paragraphs + tables
        )

    # TXT extraction
    elif extension == ".txt":

        extracted_text = file_bytes.decode(
            "utf-8",
            errors="replace"
        )

    else:

        raise ValueError(
            "Supported formats: PDF, DOCX and TXT."
        )

    if not extracted_text.strip():

        raise ValueError(
            "No readable text found. "
            "The PDF may contain scanned images."
        )

    return extracted_text


# ==========================================
# 4. ANALYZE DOCUMENT
# ==========================================

def analyze_document(
    file_name,
    file_bytes,
    question,
    conversation_context=""
):

    try:

        # Extract document content
        document_text = extract_document_text(
            file_name,
            file_bytes
        )

        # Limit input size for the initial version
        max_chars = 50000

        truncated = len(document_text) > max_chars

        document_text = document_text[:max_chars]

        prompt = f"""
        Document Name: {file_name}

        Previous Conversation:
        {conversation_context}

        User Question:
        {question}

        Document Content:
        {document_text}

        {"Note: The document was truncated because it was too long." if truncated else ""}

        Analyze the document and answer the user's question.
        Use only the provided document content.
        """

        # Invoke Groq document agent
        response = document_agent.invoke(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": prompt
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

        if truncated:

            final_response = (
                "Note: Only the first 50,000 characters "
                "were analyzed.\n\n"
                + str(final_response)
            )

        return str(final_response)

    except Exception as e:

        return (
            f"Document analysis failed: "
            f"{type(e).__name__}: {str(e)}"
        )