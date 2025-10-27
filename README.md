# Medical RAG Chatbot System (NVIDIA API & Pinecone) 🎈

This project implements a Retrieval-Augmented Generation (RAG) system for medical question-answering. It uses **Streamlit** for the user interface and LangChain to connect a vector database (Pinecone) containing domain-specific documents with a powerful Large Language Model (LLM) hosted on the **NVIDIA AI Endpoints**.

## ⚙️ Tech Stack & Architecture

* **Framework:** Python, **Streamlit** 👈 (Corrected)
* **Vector Database:** Pinecone (Serverless)
* **LLM Provider:** NVIDIA AI Endpoints (via the `ChatOpenAI` wrapper or `ChatNVIDIA` class)
* **Embeddings:** HuggingFace Sentence Transformers (`all-MiniLM-L6-v2`)
* **Orchestration:** LangChain v1.x (Stable)

***

## 🚀 Local Setup and Run Instructions

This guide assumes you have **Anaconda/Conda** installed for environment management.

### STEP 01: Environment Setup

1.  **Activate Environment:** Open your terminal and activate your environment:
    
    conda activate medibot_nvidia
    

### STEP 02: Install Dependencies

Ensure your project includes a **`requirements.txt`** file listing all necessary packages (including `streamlit`). Install them with:

pip install -r requirements.txt

STEP 03: Configure API Keys
Create a file named .env in the root directory and add your credentials.

Note: The LLM uses the NVIDIA API, but the LangChain integration requires the key to be loaded as NVIDIA_API_KEY.

# .env file

# Get this key from the NVIDIA AI Catalog / NGC
NVIDIA_API_KEY="nvapi-XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX"

# Get this key from app.pinecone.io
PINECONE_API_KEY="XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX"

STEP 04: Process Data and Store Index
Run the script to load PDFs from the ./data folder, generate embeddings, and upload them to your Pinecone index (e.g., medical-chatbot).

python store_index.py
(Ensure your PDFs are inside the ./data directory before running.)

STEP 05: Run the Streamlit Application 👈 (Corrected Title)
Start the Streamlit application. Your main Streamlit file should be named something like app.py or main.py.

streamlit run app.py

STEP 06: Access the Chatbot 👈 (Corrected Port)
Open your web browser and navigate to the local address displayed in the terminal (usually port 8501):

http://localhost:8501


☁️ Streamlit Community Cloud Deployment
Deployment is simplified by using the Streamlit Community Cloud (share.streamlit.io).

GitHub Integration Your application must be pushed to a public GitHub repository. Ensure the repository contains:

The Streamlit app file (e.g., app.py or main.py).

The requirements.txt file.

The .env file (for local testing, but you'll use Secrets for deployment).

Configure Secrets The Streamlit Cloud needs your API keys securely.

Go to share.streamlit.io and click "New app."

After selecting your repository, click "Advanced settings."

Add the following as Secrets (Key-Value pairs):

NVIDIA_API_KEY = nvapi-XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX

PINECONE_API_KEY = XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX

Note: Your Streamlit app code must be configured to load secrets from the st.secrets object when deployed to the cloud, rather than from a local .env file.

Deploy Click the "Deploy!" button. The Streamlit Cloud will handle environment creation, dependency installation, and running the app, making it publicly accessible via a dedicated URL.