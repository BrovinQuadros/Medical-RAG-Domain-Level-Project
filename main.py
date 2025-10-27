import streamlit as st
import os
from dotenv import load_dotenv

# LangChain and Pinecone v1.x compatible imports
# NOTE: The original code implies an environment where these are available.
# We include them here for completeness.
try:
    from langchain_pinecone import PineconeVectorStore
    from langchain_openai import ChatOpenAI
    from langchain.chains import create_retrieval_chain
    from langchain.chains.combine_documents import create_stuff_documents_chain
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_community.embeddings import HuggingFaceEmbeddings # Used for the mock helper
    from pinecone import Pinecone
except ImportError:
    st.error("Missing required libraries. Please ensure you have `streamlit`, `langchain-pinecone`, `langchain-openai`, `langchain-community`, and `pinecone` installed.")
    st.stop()


# --- MOCK EXTERNAL DEPENDENCIES ---
# Mocking the helper function from src.helper
@st.cache_resource
def download_hugging_face_embeddings():
    """Mocks the function to download and initialize Hugging Face Embeddings."""
    # Using a common and lightweight model for this example
    model_name = "sentence-transformers/all-MiniLM-L6-v2"
    embeddings = HuggingFaceEmbeddings(model_name=model_name)
    return embeddings

# Mocking the system prompt from src.prompt
system_prompt = (
    "You are a helpful and reliable Medical RAG Chatbot. "
    "Use the provided context to answer the user's question concisely. "
    "If the context does not contain the answer, state clearly that you cannot find "
    "the information in the provided documents. "
    "Maintain a professional and empathetic tone."
)
# --- END MOCK ---

# --- Configuration and Initialization (Runs only once) ---

@st.cache_resource
def initialize_rag_chain():
    """Initializes all RAG components: Environment, Embeddings, Pinecone, LLM, and Chain."""
    # Removed st.toast/st.success/st.error - Streamlit elements should not be inside cached functions.

    # Load Environment Variables
    load_dotenv()
    PINECONE_API_KEY = os.environ.get('PINECONE_API_KEY')
    NVIDIA_API_KEY = os.environ.get('NVIDIA_API_KEY')

    if not PINECONE_API_KEY or not NVIDIA_API_KEY:
        # Raising an exception here will be caught by the outer try/except and displayed to the user
        raise ValueError("API Keys missing. Please ensure PINECONE_API_KEY and NVIDIA_API_KEY are set in your environment or a .env file.")

    # 1. Initialize Embeddings
    with st.spinner("Initializing embeddings..."):
        embeddings = download_hugging_face_embeddings()

    # 2. Initialize Pinecone Client and Vector Store
    index_name = "medical-rag-chatbot" # Replace with your actual index name
    try:
        with st.spinner(f"Connecting to Pinecone index '{index_name}'..."):
            # Initialize Pinecone Client (v3+)
            pc = Pinecone(api_key=PINECONE_API_KEY)
            # Get the index object
            index = pc.Index(index_name)
            # Initialize LangChain Vector Store
            vectorstore = PineconeVectorStore(index=index, embedding=embeddings)
    except Exception as e:
        # Raise the exception to be caught by the outer try/except
        raise RuntimeError(f"Failed to initialize Pinecone. Check index name and API key. Error: {e}")

    # 3. Initialize Retriever
    with st.spinner("Creating Retriever..."):
        retriever = vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": 3})

    # 4. Initialize LLM via NVIDIA endpoint
    nvidia_base_url = "https://integrate.api.nvidia.com/v1"
    nvidia_model_name = "openai/gpt-oss-120b"
    try:
        with st.spinner(f"Initializing LLM via NVIDIA endpoint ({nvidia_model_name})..."):
            llm = ChatOpenAI(
                model=nvidia_model_name,
                openai_api_key=NVIDIA_API_KEY,
                openai_api_base=nvidia_base_url,
                temperature=0.7
            )
    except Exception as e:
        # Raise the exception to be caught by the outer try/except
        raise RuntimeError(f"Failed to initialize LLM via NVIDIA endpoint. Error: {e}")

    # 5. Define Prompt and Chain
    with st.spinner("Configuring RAG Chain..."):
        # FIX: Include {context} in the system message for create_stuff_documents_chain
        prompt = ChatPromptTemplate.from_messages(
            [
                ("system", system_prompt + "\n\nRetrieved context:\n{context}"),
                ("human", "{input}"),
            ]
        )

        question_answer_chain = create_stuff_documents_chain(llm, prompt)
        rag_chain = create_retrieval_chain(retriever, question_answer_chain)

    return rag_chain

# Initialize the RAG chain (this runs once and is cached)
# Use a single, visible status message outside the cached function
with st.status("Initializing RAG System. This may take a moment...", expanded=True) as status:
    try:
        rag_chain = initialize_rag_chain()
        status.update(label="RAG System Ready!", state="complete", expanded=False)
    except (ValueError, RuntimeError, Exception) as e:
        # Catch and display specific initialization errors
        status.update(label="Initialization Failed!", state="error", expanded=True)
        st.error(f"Critical error during startup: {e}")
        st.stop()


# --- Streamlit UI and Logic ---

st.set_page_config(page_title="Medical RAG Chatbot", layout="centered")

# --- Custom CSS for Alignment and Fixed Disclaimer ---
st.markdown("""
<style>
/* Chat Message Alignment */
/* Target user messages (role="user") and align the container to the right */
[data-testid="stChatMessage"]:has([data-testid="chat-message-container"][role="user"]) {
    justify-content: flex-end;
}
/* Force the text content inside the user message bubble to be right-aligned */
[data-testid="stChatMessage"]:has([data-testid="chat-message-container"][role="user"]) [data-testid="stMarkdownContainer"] {
    text-align: right;
}
/* Ensure the assistant message (default) stays left aligned */
[data-testid="stChatMessage"]:has([data-testid="chat-message-container"][role="assistant"]) {
    justify-content: flex-start;
}
/* Ensure the text content inside the assistant message bubble is left-aligned */
[data-testid="stChatMessage"]:has([data-testid="chat-message-container"][role="assistant"]) [data-testid="stMarkdownContainer"] {
    text-align: left;
}

/* FIX: Fixed Footer Disclaimer */
/* Target the last alert container on the page (which is the st.warning) and make it fixed */
[data-testid="stAlert"]:last-child {
    position: fixed;
    bottom: 70px; /* Position it 70px from the bottom to sit right above the sticky chat input */
    
    /* Set width and center it */
    max-width: 700px; /* Matches Streamlit's default centered layout max width */
    width: 90%; /* Use 90% of the screen width for better responsiveness */
    left: 50%;
    transform: translateX(-50%);
    
    z-index: 1000;
}

/* Add padding to the main content area so the last message isn't hidden by the fixed elements */
.main > div {
    padding-bottom: 120px; /* Ensure content clears the sticky input + disclaimer */
}
</style>
""", unsafe_allow_html=True)
# --- END Custom CSS ---

st.title("🩺 Medical RAG Chatbot")
st.caption("Powered by LangChain, Pinecone, and NVIDIA LLMs.")

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []
    st.session_state.messages.append({"role": "assistant", "content": "Hello! I am ready to answer your questions based on the medical documents. How can I help you today?"})

# Display chat messages from history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Function to handle user input and RAG invocation
def generate_response(prompt_text):
    """Invokes the RAG chain and yields chunks for streaming UI."""
    try:
        with st.spinner("Searching and generating response..."):
            response = rag_chain.invoke({"input": prompt_text})
            answer = response.get("answer", "Sorry, I encountered an issue processing the answer.")
        return answer

    except Exception as e:
        error_message = f"An error occurred during chain execution: {e}"
        print(f"❌ {error_message}")
        return "I am experiencing technical difficulties. Please check the logs."


# Handle user input (The chat input remains in its sticky position)
if prompt := st.chat_input("Ask a medical question..."):
    # 1. Add user message to chat history
    st.session_state.messages.append({"role": "user", "content": prompt})
    # Display user message immediately
    with st.chat_message("user"):
        st.markdown(prompt)

    # 2. Get assistant response
    response_text = generate_response(prompt)

    # 3. Display assistant message
    with st.chat_message("assistant"):
        st.markdown(response_text)

    # 4. Add assistant response to chat history
    st.session_state.messages.append({"role": "assistant", "content": response_text})
    

# --- WARNING MESSAGE / DISCLAIMER (Placed last in the main flow) ---
# The fixed positioning is now handled entirely by the CSS targeting the :last-child stAlert element.

# --- END WARNING MESSAGE ---
