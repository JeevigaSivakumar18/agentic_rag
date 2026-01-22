from langchain_community.document_loaders import TextLoader, DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_ollama import OllamaLLM
from langchain_core.messages import HumanMessage, AIMessage
import os


# Custom TextLoader with encoding fallback
class EncodingTextLoader(TextLoader):
    def __init__(self, file_path: str):
        super().__init__(file_path, encoding='utf-8', autodetect_encoding=True)


# Load documents with better error handling
try:
    loader = DirectoryLoader(
        "data",
        glob="*.txt",
        loader_cls=EncodingTextLoader,
        show_progress=True,
        use_multithreading=False  # Easier to debug errors
    )
    
    documents = loader.load()
    print(f"✅ Successfully loaded {len(documents)} documents")
    
except Exception as e:
    print(f"❌ Error loading documents: {e}")
    print("\n🔧 Trying alternative method...")
    
    # Fallback: Load files manually
    documents = []
    data_path = "data"
    
    for filename in os.listdir(data_path):
        if filename.endswith('.txt'):
            filepath = os.path.join(data_path, filename)
            try:
                # Try UTF-8 first
                with open(filepath, 'r', encoding='utf-8') as f:
                    content = f.read()
                    from langchain_core.documents import Document
                    documents.append(Document(page_content=content, metadata={"source": filename}))
                    print(f"✅ Loaded {filename}")
            except UnicodeDecodeError:
                # Fallback to other encodings
                for encoding in ['latin-1', 'cp1252', 'iso-8859-1']:
                    try:
                        with open(filepath, 'r', encoding=encoding) as f:
                            content = f.read()
                            from langchain_core.documents import Document
                            documents.append(Document(page_content=content, metadata={"source": filename}))
                            print(f"✅ Loaded {filename} with {encoding} encoding")
                            break
                    except:
                        continue
            except Exception as e:
                print(f"⚠️  Skipped {filename}: {e}")

if not documents:
    raise ValueError("No documents were loaded! Check your data folder.")

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100
)

chunks = text_splitter.split_documents(documents)
print(f"📄 Created {len(chunks)} chunks from documents")

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vectorstore = FAISS.from_documents(chunks, embeddings)
print("🗄️  Vector store created successfully")

retriever = vectorstore.as_retriever(
    search_kwargs={"k": 5}
)

llm = OllamaLLM(model="llama3.2")


def format_history(chat_history):
    """Format chat history for the prompt"""
    if not chat_history:
        return "No previous conversation"
    return "\n".join(
        f"{'User' if isinstance(m, HumanMessage) else 'Assistant'}: {m.content}"
        for m in chat_history
    )


rag_prompt = PromptTemplate.from_template(
    """You are a knowledgeable assistant. Use the context provided to give a comprehensive and informative answer.

Instructions:
- Provide detailed, well-explained answers using the context
- Include relevant facts, details, and examples from the context
- If multiple aspects are mentioned in the context, cover them
- Be conversational and engaging
- If the context doesn't contain enough information, say so clearly

Chat History:
{chat_history}

Context from documents:
{context}

Question: {question}

Detailed Answer:"""
)

rag_chain = (
    {
        "context": lambda x: "\n\n".join([doc.page_content for doc in retriever.invoke(x["question"])]),
        "question": lambda x: x["question"],
        "chat_history": lambda x: format_history(x["chat_history"])
    }
    | rag_prompt
    | llm
)

direct_prompt = PromptTemplate.from_template(
    """You are a friendly and helpful assistant. Provide thoughtful, engaging responses.

Instructions:
- Be conversational and warm
- Provide helpful context and explanations
- Give examples when appropriate
- Keep responses informative but natural

Chat History:
{chat_history}

Question: {question}

Answer:"""
)

direct_chain = (
    {
        "question": lambda x: x["question"],
        "chat_history": lambda x: format_history(x["chat_history"])
    }
    | direct_prompt
    | llm
)

router_prompt = PromptTemplate.from_template(
    """Analyze this question and decide if it needs document search.

Question: {question}

Rules:
- Answer RETRIEVE if the question asks about:
  * Specific facts, data, or information that might be in documents
  * "What", "Which", "Who", "Where", "When", "How" questions about specific topics
  * Technical, scientific, or specialized information
  * Historical facts or events
  * Specific entities, places, or things
  
- Answer DIRECT if the question is:
  * A greeting (hi, hello, how are you)
  * General conversation or chitchat
  * Asking about opinions or preferences
  * Math calculations or logic puzzles
  * Asking the assistant about itself

Respond with ONLY ONE WORD: RETRIEVE or DIRECT

Decision:"""
)

router_chain = router_prompt | llm


def agentic_answer(question, chat_history):
    """Main function that routes and answers questions"""
    
    decision = router_chain.invoke({"question": question}).strip().upper()
    
    print(f"\n{'='*50}")
    print(f"Question: {question}")
    print(f"Router decision: {decision}")
    print(f"{'='*50}\n")
    
    if "RETRIEVE" in decision:
        print("📚 Using RAG chain (searching documents)...")
        answer = rag_chain.invoke({
            "question": question,
            "chat_history": chat_history
        })
    else:
        print("💬 Using direct chain (general knowledge)...")
        answer = direct_chain.invoke({
            "question": question,
            "chat_history": chat_history
        })
    
    return answer


if __name__ == "__main__":
    chat_history = []
    
    print("🤖 Agentic RAG Chatbot")
    print("Type 'exit' to quit\n")
    
    while True:
        query = input("YOU: ")
        if query.lower() == "exit":
            break
        
        answer = agentic_answer(query, chat_history)
        print(f"\nBOT: {answer}\n")
        print("-" * 50)

        chat_history.append(HumanMessage(content=query))
        chat_history.append(AIMessage(content=answer))