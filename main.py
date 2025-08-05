import os
from typing import Literal, List, TypedDict
from typing_extensions import Annotated

import getpass
import bs4
from dotenv import load_dotenv
from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain import hub
from langgraph.graph import StateGraph, START
from langchain.chat_models import init_chat_model

load_dotenv()

# Set Google API Key (for Gemini LLM)
if not os.environ.get("GOOGLE_API_KEY"):
  os.environ["GOOGLE_API_KEY"] = getpass.getpass("Enter API key for Google Gemini: ")


# Embedding model
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# LLM for reasoning and generation
llm = init_chat_model("gemini-2.5-flash", model_provider="google_genai")


#load data
loader = WebBaseLoader(
  web_paths=("https://lilianweng.github.io/posts/2023-06-23-agent/",),
  bs_kwargs=dict(
      parse_only=bs4.SoupStrainer(class_=("post-content", "post-title", "post-header"))
  ),
)
docs = loader.load()

# Split documents
text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
all_splits = text_splitter.split_documents(docs)

# Add section metadata: beginning, middle, end
total_documents = len(all_splits)
third = total_documents // 3
for i, document in enumerate(all_splits):
  if i < third:
    document.metadata["section"] = "beginning"
  elif i < 2 * third:
    document.metadata["section"] = "middle"
  else:
    document.metadata["section"] = "end"

# Create vector store and add documents
vector_store = InMemoryVectorStore(embeddings)
vector_store.add_documents(all_splits)


# Define State and Structured Output Schema
class Search(TypedDict):
  """Search query with section routing."""
  query: Annotated[str, ..., "Search query to run."]
  section: Annotated[
    Literal["beginning", "middle", "end"],
    ...,
    "Section to query.",
  ]


class State(TypedDict):
  question: str
  query: Search
  context: List[Document]
  answer: str


# Pull RAG prompt
prompt = hub.pull("rlm/rag-prompt")


# === Define Graph Nodes ===
def analyze_query(state: State):
  """Use LLM to extract search query and target section."""
  structured_llm = llm.with_structured_output(Search)
  result = structured_llm.invoke(state["question"])
  return {"query": result}


def retrieve(state: State):
  """Retrieve documents from the specified section."""
  query = state["query"]
  retrieved_docs = vector_store.similarity_search(
    query["query"],
    filter=lambda doc: doc.metadata.get("section") == query["section"],
  )
  return {"context": retrieved_docs}


def generate(state: State):
  """Generate answer using retrieved context."""
  docs_content = "\n\n".join(doc.page_content for doc in state["context"])
  messages = prompt.invoke({"question": state["question"], "context": docs_content})
  response = llm.invoke(messages)
  return {"answer": response.content}


# === Build Graph ===
graph_builder = StateGraph(State).add_sequence([analyze_query, retrieve, generate])
graph_builder.add_edge(START, "analyze_query")
graph = graph_builder.compile()


# === Run the Application ===
if __name__ == "__main__":
  print("📘 Autonomous RAG Agent Ready!")
  print("Enter your question below. Example: 'Explain ReAct in the middle section.'\n")

  while True:
    question = input("\n❓ Your Question (or 'quit' to exit): ").strip()
    if question.lower() in {"quit", "exit", "q"}:
      print("👋 Goodbye!")
      break
    if not question:
      continue

    try:
      # Run the full graph
      final_state = graph.invoke({"question": question})
      print("\n✅ Answer:")
      print(final_state["answer"])
    except Exception as e:
      print(f"❌ Error: {e}")