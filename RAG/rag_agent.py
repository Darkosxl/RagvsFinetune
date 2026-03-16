from eval.MedQA_bench import pull_questions
import getpass
import os
import dotenv
from langchain_groq import ChatGroq
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain.tools import tool
from langchain.agents import create_agent
from pydantic import BaseModel, Field
import csv
from datetime import datetime


dotenv.load_dotenv()

llm = ChatGroq(
    model="qwen/qwen3-32b",
    temperature=0,
    max_tokens=None,
    reasoning_format="parsed",
    timeout=None,
    max_retries=2,
    # other params...
)
embeddings = OpenAIEmbeddings(model="text-embedding-3-large")

vector_store = Chroma(
    collection_name="RAG_medQA_information",
    embedding_function=embeddings,
    persist_directory="./chroma_langchain_db",
)
print("step 1")
loader = DirectoryLoader(
    path="eval/data_clean/data_clean/textbooks/en",
    glob="*.txt",
    loader_cls=TextLoader,
)

if vector_store._collection.count() == 0:
    documents = loader.load()
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        add_start_index=True,
    )
    all_splits = text_splitter.split_documents(documents)
    vector_store.add_documents(documents=all_splits)
    print(f"Loaded {len(all_splits)} chunks into vector store")
else:
    print(f"Using existing vector store ({vector_store._collection.count()} chunks)")

@tool(response_format="content_and_artifact")
def retrieve_context(query: str):
    """"Retrieve information to help answer a query."""
    retrieved_docs = vector_store.similarity_search(query, k=4)
    serialized = "\n\n".join(
            (f"Source: {doc.metadata}\nContent: {doc.page_content}")
            for doc in retrieved_docs
        )
    return serialized, retrieved_docs

tools = [retrieve_context]
print("step 2")
system_prompt = ("You have access to a large knowledge base of medical information. Use it to answer every query the user asks. Only output your answer.")

class QuestionAnswering(BaseModel):
    """Question Answering"""
    answer: str = Field(description="a letter answer among the options of the question (i.e. A, B, C, D...)")
    
agent = create_agent(llm,tools, system_prompt=system_prompt, response_format=QuestionAnswering)

questions, answers = pull_questions(file_path="/eval/data_clean/data_clean/US/US_qbank.jsonl", num_questions=120)


correct = 0
total = len(questions)
print("step 3")
for i, (question, ground_truth) in enumerate(zip(questions, answers)):
    if i % 40 == 0 and i > 0:
        print(f"{i}/{total} — {correct} correct")
    result = agent.invoke(
        {"messages": [{"role": "user", "content": question}]}
    )
    predicted = result["structured_response"].answer.strip().upper()
    if predicted == ground_truth.strip().upper():
        correct += 1
accuracy = correct / total

results_path = "eval/results.csv"
file_exists = os.path.isfile(results_path)

with open(results_path, "a", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=["timestamp", "model", "num_questions", "correct", "accuracy"])
    if not file_exists:
        writer.writeheader()
    writer.writerow({
        "timestamp": datetime.now().isoformat(),
        "model": llm.model_name,
        "num_questions": total,
        "correct": correct,
        "accuracy": f"{accuracy:.4f}",
    })
