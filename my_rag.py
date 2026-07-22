import chromadb
import requests
import json
import os
import time

OLLAMA_URL = "http://localhost:11434"
MODEL = "llama3.1:8b"

# Ingestion

def load_documents(directory):
    """Loading all .txt and .md files from a directory."""
    docs = []
    for filename in sorted(os.listdir(directory)):
        if filename.endswith(('.txt', '.md')):
            with open(os.path.join(directory, filename), 'r', encoding="utf-8") as f:
                content = f.read()

            # Chunking by paragraphs

            paragraphs = [p.strip() for p in content.split('\n\n') if p.strip()]

            for i, para in enumerate(paragraphs):
                docs.append({
                    "text": para,
                    "id": f"{filename}_{i}",
                    "metadata": {"source": filename, "chunk_index": str(i)}
                })
    return docs

def ingest(collection, docs_directory):
    """ Loading, chunking, and storing documents in ChromaDB."""
    chunks = load_documents(docs_directory)
    if not chunks:
        print("No documents found!")
        return 0

    collection.upsert(
        documents=[c["text"] for c in chunks],
        metadatas=[c["metadata"] for c in chunks],
        ids=[c["id"] for c in chunks]
    )
    return len(chunks)

# Storing the documents in ChromaDB in Main

# Retrieval

def retrieve(collection, query, n_results=3):
    """Searching ChromaDB for relevant document chunks."""
    results = collection.query(
        query_texts=[query],
        n_results=min(n_results, collection.count())
    )

    chunks = []

    for i in range(len(results['documents'][0])):
        chunks.append({
            "text": results['documents'][0][i],
            "metadata": results['metadatas'][0][i],
            "distance": results['distances'][0][i]
        })

    return chunks

# Prompt Building

SYSTEM_PROMPT = """You are a helpful assistant that answers questions based ONLY on the provided context.
Do not make up information. If the answer is not in the context, say "I don't know."
Follow these rules strictly:
- Only use information from the CONTEXT section.
- If the context doesn't contain the answer, say "I don't have enough information to answer that based on the available documents."
- Always provide the source of the information in your answer, including the filename and chunk index.
- Keep your answers concise, to the point, relevant, accurate, clear and under 150 words.
"""

def messages_builder(question, retrieved_chunks):
    """Building the RAG prompt with retrieved context."""
    context_parts = []
    
    for chunk in retrieved_chunks:
        source = chunk['metadata']['source']
        chunk_index = chunk['metadata']['chunk_index']
        context_parts.append(f"[Source: {source}, Chunk Index: {chunk_index}]\n{chunk['text']}")

    context = "\n\n---\n\n".join(context_parts)
    system_and_context = f"{SYSTEM_PROMPT}\nCONTEXT:\n{context}"
    
    return [
        {"role": "system", "content": system_and_context},
        {"role": "user", "content": question}
    ]

# Generation

def generate_answer(messages, stream=False):
    """Calling Ollama to generate a response."""
    try:
        response = requests.post(
            f"{OLLAMA_URL}/api/chat", 
            json={
                "model": MODEL,
                "messages": messages,
                "stream": stream
            }, 
            stream=stream
        )

        if stream:
            full_response = ""
            for line in response.iter_lines():
                if line:
                    data = json.loads(line)
                    token = data.get("message", {}).get("content", "")
                    if token:
                        print(token, end='', flush=True)
                        full_response += token
            print()

            return full_response
        else:
            return response.json()["message"]["content"]
        
    except requests.exceptions.ConnectionError:
        return "ERROR: Cannot connect to Ollama. Please ensure the Ollama server is running and accessible at the specified URL."
    
# RAG Function

def rag_query(collection, question, n_results=3, stream=True):
    """Complete RAG pipeline: retrieve + build prompt + generate."""
    print(f"\n{'='*60}")
    print(f"Question: {question}")
    print(f"{'='*60}")

    # Retrieve
    chunks = retrieve(collection, question, n_results)
    print(f"\nRetrieved {len(chunks)} chunks:")
    for i, chunk in enumerate(chunks):
        print(f"  [{i+1}] (dist: {chunk['distance']:.4f}) {chunk['metadata']['source']}")


    messages = messages_builder(question, chunks)

    # Generate
    print("\nGenerating answer...")
    start_time = time.time()
    answer = generate_answer(messages, stream=stream)
    elapsed_time = time.time() - start_time
    print(f"\n[Generated in {elapsed_time:.1f}s]")

    return answer




# Main
if __name__ == "__main__":
    # Setting up ChromaDB client and collection and storing documents in persistent ChromaDB
    client = chromadb.PersistentClient(path="./rag_db")
    collection = client.get_or_create_collection("test_docs")

    # Ingest documents only if the collection is empty
    if collection.count() == 0:
        count = ingest(collection, "docs")
        print(f"Ingested {count} document chunks.")
    else:
        print(f"Collection already has {collection.count()} document chunks. Skipping ingestion.")

    # Interactive loop for continuous querying
    print("\nRAG Pipeline Ready! Ask questions about your documents.")
    print("Type 'quit' or 'q' to exit.\n")
    while True:
        question = input("\nYou: ").strip()
        
        if question.lower() in ('quit', 'q'):
            break
        if question:
            rag_query(collection, question)