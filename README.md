# Autonomous RAG Agent

A sophisticated Retrieval-Augmented Generation (RAG) application built using LangChain and LangGraph, following the official LangChain documentation tutorial. This application demonstrates advanced RAG techniques with structured query analysis and section-based document retrieval.

## 🚀 Features

- **Intelligent Query Analysis**: Uses LLM to extract search queries and determine target document sections
- **Section-Based Retrieval**: Automatically routes queries to beginning, middle, or end sections of documents
- **Advanced RAG Pipeline**: Implements a multi-step graph-based approach using LangGraph
- **Web Document Loading**: Loads and processes web content from specified URLs
- **Vector Search**: Uses HuggingFace embeddings for semantic similarity search
- **Interactive CLI**: User-friendly command-line interface for asking questions

## 🏗️ Architecture

The application follows a sophisticated graph-based architecture:

1. **Query Analysis**: LLM analyzes user questions and determines search strategy
2. **Section Routing**: Routes queries to appropriate document sections (beginning/middle/end)
3. **Context Retrieval**: Retrieves relevant documents using vector similarity search
4. **Answer Generation**: Generates comprehensive answers using retrieved context

## 📋 Prerequisites

- Python 3.13 or higher
- Google Gemini API key
- Internet connection for downloading models and web content

## 🛠️ Installation

1. **Clone the repository**:
   ```bash
   git clone <your-repo-url>
   cd RAG-1
   ```

2. **Install dependencies**:
   ```bash
   pip install -e .
   ```
   
   Or using uv (recommended):
   ```bash
   uv sync
   ```

3. **Set up environment variables**:
   Create a `.env` file in the project root:
   ```env
   GOOGLE_API_KEY=your_google_gemini_api_key_here
   ```

## 🚀 Usage

1. **Run the application**:
   ```bash
   python main.py
   ```

2. **Ask questions**:
   The application will prompt you to enter questions. You can ask questions like:
   - "Explain ReAct in the middle section"
   - "What are the key concepts in the beginning?"
   - "Summarize the main points from the end section"

3. **Exit the application**:
   Type `quit`, `exit`, or `q` to exit the application.

## 📊 Example Output

Here's what the application looks like when running:

![RAG Application Output](assets/output.png)

## 🔧 Configuration

### Model Configuration
- **Embeddings**: `sentence-transformers/all-MiniLM-L6-v2`
- **LLM**: Google Gemini 2.5 Flash
- **Text Splitting**: Recursive character splitter with 1000 character chunks and 200 character overlap

### Document Processing
- **Source**: Lilian Weng's blog post on autonomous agents
- **Sections**: Documents are automatically divided into beginning, middle, and end sections
- **Vector Store**: In-memory vector store for fast retrieval

## 🏛️ Project Structure

```
RAG-1/
├── main.py              # Main application file
├── pyproject.toml       # Project dependencies and metadata
├── README.md           # This file
├── assets/
│   └── output.png      # Application output screenshot
├── chroma_langchain_db/ # Vector database (if using persistent storage)
└── test.ipynb          # Jupyter notebook for testing
```

## 🧠 How It Works

1. **Document Loading**: The application loads content from Lilian Weng's blog post about autonomous agents
2. **Text Processing**: Documents are split into manageable chunks and organized by sections
3. **Vector Embedding**: Text chunks are converted to vector embeddings using HuggingFace models
4. **Query Processing**: When you ask a question:
   - The LLM analyzes your question and determines the search query
   - It identifies which section (beginning/middle/end) to search
   - Retrieves relevant documents from that section
   - Generates a comprehensive answer using the retrieved context

## 🔍 Key Components

- **StateGraph**: Manages the flow between different processing stages
- **Structured Output**: Uses TypedDict for type-safe query analysis
- **RAG Prompt**: Leverages LangChain Hub's optimized RAG prompt
- **Error Handling**: Graceful error handling for API failures and invalid inputs

## 📄 License

This project is open source and available under the MIT License.

**Note**: Make sure you have a valid Google Gemini API key before running the application. The API key will be prompted for if not found in environment variables.