import uuid
import sqlite3

import streamlit as st

from langgraph.checkpoint.sqlite import SqliteSaver

from app import workflow, DATABASE_PATH
from document_agent import analyze_document


# ==========================================
# 1. STREAMLIT CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Multi-Agent AI Research System",
    page_icon="🤖",
    layout="wide"
)


# ==========================================
# 2. CUSTOM UI STYLING
# ==========================================

st.markdown("""
<style>

.main-title {
    font-size: 32px;
    font-weight: 700;
    text-align: center;
    margin-bottom: 5px;
}

.subtitle {
    text-align: center;
    color: gray;
    margin-bottom: 25px;
}

.stButton button {
    border-radius: 8px;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# 3. DATABASE INITIALIZATION
# ==========================================

def initialize_chat_database():

    with sqlite3.connect(str(DATABASE_PATH)) as conn:

        conn.execute("""
            CREATE TABLE IF NOT EXISTS ui_messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                thread_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)


def save_message(thread_id, role, content):

    with sqlite3.connect(str(DATABASE_PATH)) as conn:

        conn.execute(
            """
            INSERT INTO ui_messages
            (thread_id, role, content)
            VALUES (?, ?, ?)
            """,
            (thread_id, role, content)
        )


def get_messages(thread_id):

    with sqlite3.connect(str(DATABASE_PATH)) as conn:

        rows = conn.execute(
            """
            SELECT role, content
            FROM ui_messages
            WHERE thread_id = ?
            ORDER BY id
            """,
            (thread_id,)
        ).fetchall()

    return [
        {
            "role": role,
            "content": content
        }
        for role, content in rows
    ]


initialize_chat_database()


# ==========================================
# 4. SESSION STATE
# ==========================================

if "thread_id" not in st.session_state:

    st.session_state.thread_id = "streamlit-main"


# ==========================================
# 5. RESEARCH WORKFLOW - OPENROUTER
# ==========================================

def execute_research(query, thread_id):

    config = {
        "configurable": {
            "thread_id": thread_id
        },
        "recursion_limit": 8
    }

    initial_state = {

        "user_query": query,

        "history": [
            f"User: {query}"
        ]
    }

    try:

        with SqliteSaver.from_conn_string(
            str(DATABASE_PATH)
        ) as checkpointer:

            checkpointer.setup()

            graph = workflow.compile(
                checkpointer=checkpointer
            )

            with st.status(
                "Researching your query...",
                expanded=True
            ) as status:

                for event in graph.stream(
                    initial_state,
                    config=config,
                    stream_mode="updates"
                ):

                    for node_name in event:

                        if node_name == "prepare_turn":

                            status.write(
                                "Loading conversation memory..."
                            )

                        elif node_name == "research_agent":

                            status.write(
                                "Research Agent completed."
                            )

                        elif node_name == "quality_checker":

                            status.write(
                                "Research quality checked."
                            )

                        elif node_name == "analysis_agent":

                            status.write(
                                "Analysis Agent completed."
                            )

                snapshot = graph.get_state(config)

                answer = snapshot.values.get(
                    "analysis",
                    "No response generated."
                )

                status.update(
                    label="Research completed successfully!",
                    state="complete",
                    expanded=False
                )

                return answer

    except Exception as e:

        return (
            f"Research error: "
            f"{type(e).__name__}: {str(e)}"
        )


# ==========================================
# 6. DOCUMENT ANALYSIS - GROQ
# ==========================================

def execute_document_analysis(
    uploaded_file,
    question,
    thread_id
):

    # Retrieve previous conversation
    previous_messages = get_messages(thread_id)

    context = "\n".join(
        f"{message['role']}: {message['content']}"
        for message in previous_messages[-6:]
    )

    try:

        with st.status(
            "Analyzing your document...",
            expanded=True
        ) as status:

            status.write("Extracting document text...")

            status.write("Sending extracted content for analysis...")

            answer = analyze_document(
                file_name=uploaded_file.name,
                file_bytes=uploaded_file.getvalue(),
                question=question,
                conversation_context=context
            )

            status.update(
                label="Document analysis completed!",
                state="complete",
                expanded=False
            )

        return answer

    except Exception as e:

        return (
            f"Document analysis error: "
            f"{type(e).__name__}: {str(e)}"
        )


# ==========================================
# 7. MAIN PAGE HEADER
# ==========================================

st.markdown(
    """
    <div class="main-title">
        🤖 Multi-Agent AI Research System
    </div>

    <div class="subtitle">
        Research • Analyze • Understand
    </div>
    """,
    unsafe_allow_html=True
)


# ==========================================
# 8. SIDEBAR
# ==========================================

with st.sidebar:

    st.title("⚙️ Controls")

    st.markdown("### Conversation")

    # New Chat
    if st.button(
        "➕ New Chat",
        use_container_width=True
    ):

        st.session_state.thread_id = str(uuid.uuid4())

        st.rerun()

    st.markdown("---")

    st.markdown("### Current Conversation")

    st.code(
        st.session_state.thread_id
    )

    # Resume previous conversation
    resume_id = st.text_input(
        "Resume existing conversation",
        placeholder="Enter Thread ID"
    )

    if st.button(
        "Resume Chat",
        use_container_width=True
    ):

        if resume_id.strip():

            st.session_state.thread_id = resume_id.strip()

            st.rerun()

    st.markdown("---")

    st.markdown("### System Components")

    st.success("AI Research")

    st.success("Document Analysis")

    st.success("Web Search")

    st.success("Conversation Memory")

    st.markdown("---")

    st.caption(
        "Built using Python, LangChain, LangGraph, "
        "OpenRouter, Groq, Tavily and SQLite."
    )


# ==========================================
# 9. DOCUMENT UPLOAD SECTION
# ==========================================

st.markdown("### 📎 Upload Your Documents")

uploaded_file = st.file_uploader(
    "Attach a PDF, Word document or text file",
    type=["pdf", "docx", "txt"],
    accept_multiple_files=False,
    key="document_upload"
)


# Display uploaded file information

if uploaded_file:

    if uploaded_file.size > 20 * 1024 * 1024:

        st.error("Maximum document size is 20 MB.")

        st.stop()

    st.success(
        f"📄 Selected document: {uploaded_file.name}"
    )

    st.info(
        "Questions will be answered using your uploaded document."
    )

else:

    st.caption(
        "Upload a document to analyze its content, "
        "or continue with normal AI research."
    )


# ==========================================
# 10. DISPLAY CHAT HISTORY
# ==========================================

messages = get_messages(
    st.session_state.thread_id
)

for message in messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])


# ==========================================
# 11. CHAT INPUT
# ==========================================

if uploaded_file:

    placeholder = "Ask a question about your uploaded document..."

else:

    placeholder = "Ask anything or start your research..."


user_query = st.chat_input(placeholder)


# ==========================================
# 12. PROCESS USER QUERY
# ==========================================

if user_query:

    # Prepare user message
    display_query = user_query

    if uploaded_file:

        display_query += (
            f"\n\n📎 Attached document: "
            f"**{uploaded_file.name}**"
        )

    # Save user message
    save_message(
        st.session_state.thread_id,
        "user",
        display_query
    )

    # Display user message
    with st.chat_message("user"):

        st.markdown(display_query)

    # Generate AI response
    with st.chat_message("assistant"):

        try:

            # ==================================
            # ROUTE 1: DOCUMENT -> GROQ
            # ==================================

            if uploaded_file:

                answer = execute_document_analysis(
                    uploaded_file,
                    user_query,
                    st.session_state.thread_id
                )

            # ==================================
            # ROUTE 2: NORMAL CHAT -> OPENROUTER
            # ==================================

            else:

                answer = execute_research(
                    user_query,
                    st.session_state.thread_id
                )

            # Display final answer
            st.markdown(answer)

            # Save assistant response
            save_message(
                st.session_state.thread_id,
                "assistant",
                answer
            )

        except Exception as e:

            error_message = (
                f"Application error: "
                f"{type(e).__name__}: {str(e)}"
            )

            st.error(error_message)

            save_message(
                st.session_state.thread_id,
                "assistant",
                error_message
            )