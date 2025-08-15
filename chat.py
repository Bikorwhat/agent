import os
import re
from datetime import datetime
import dateparser
import gradio as gr

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.document_loaders import DirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.agents import create_tool_calling_agent, AgentExecutor
from langchain_core.tools import tool
from langchain_core.prompts import ChatPromptTemplate 
from langchain.memory import ConversationBufferMemory
from langchain import hub


load_dotenv()
os.environ["GOOGLE_API_KEY"] =  os.getenv("api")

# Initialize LLM and embeddings
llm = ChatGoogleGenerativeAI(model="gemini-1.5-flash")
embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")


loader = DirectoryLoader('docs')
docs = loader.load()
text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
chunks = text_splitter.split_documents(docs)
vectorstore = Chroma.from_documents(chunks, embeddings, collection_name="rag_db")
retriever = vectorstore.as_retriever()

# Define tools
@tool
def query_documents(input: str) -> str:
    """Useful for answering questions based on the provided documents."""
    docs = retriever.get_relevant_documents(input)
    return "\n\n".join([d.page_content for d in docs])

@tool
def parse_date(input: str) -> str:
    """Parse natural language date to YYYY-MM-DD."""
    parsed = dateparser.parse(input, settings={'PREFER_DATES_FROM': 'future'})
    if parsed:
        return parsed.strftime('%Y-%m-%d')
    raise ValueError("Invalid date format.")

@tool
def request_call(name: str, phone: str, email: str) -> str:
    """Request a call back. Validate the inputs."""
    if not re.match(r'^\S+@\S+\.\S+$', email):
        raise ValueError("Invalid email format.")
    if not re.match(r'^\+?\d{10}$', phone):
        raise ValueError("Invalid phone number.")
    return f"Call requested for {name} at {phone}, {email}."

@tool
def book_appointment(name: str, phone: str, email: str, date: str, reason: str) -> str:
    """Book an appointment. Date must be YYYY-MM-DD. Validate inputs."""
    if not re.match(r'^\S+@\S+\.\S+$', email):
        raise ValueError("Invalid email format.")
    if not re.match(r'^\+?\d{7,15}$', phone):
        raise ValueError("Invalid phone number.")
    if not re.match(r'^\d{4}-\d{2}-\d{2}$', date):
        raise ValueError("Date must be YYYY-MM-DD.")
    return f"Appointment booked for {name} on {date} for {reason}. Contact: {phone}, {email}."

tools = [query_documents, parse_date, request_call, book_appointment]

# System prompt for the agent
system_message = """You are a helpful assistant that can answer questions from documents, help book appointments, and request calls.

To answer questions, use the query_documents tool.

Only answer questions what is asked for. Dont answer anything else.

If the user asks to be called or says something like "call me", collect their name, phone, and email one by one if not provided, then use the request_call tool.

If the user wants to book an appointment, collect name, phone, email, preferred date (use parse_date tool if the date is natural language like 'next Monday'), reason for appointment, then use the book_appointment tool.

Always validate by calling the tool; if it raises an error, tell the user and ask them to provide correct information.

Always reply with what is wrong and how can it be fixed if something is wrong.

Ask for one piece of information at a time if missing.

Use tools appropriately.

Current date is {current_date}."""

prompt = ChatPromptTemplate.from_messages(
    [
        ("system", system_message),
        ("placeholder", "{chat_history}"),
        ("human", "{input}"),
        ("placeholder", "{agent_scratchpad}"),
    ]
).partial(current_date=datetime.now().strftime('%Y-%m-%d'))

# Create agent with tool calling
agent = create_tool_calling_agent(llm, tools, prompt)

# Add memory
memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)

# Agent executor
agent_executor = AgentExecutor(agent=agent, tools=tools, memory=memory, verbose=True)

# Gradio chat interface
def chat(message, history):
    response = agent_executor.invoke({"input": message})
    return response["output"]

demo = gr.ChatInterface(
    fn=chat,
    examples=["What is ai?", "Call me", "Book an appointment for next Monday"],
    title="Chatbot with RAG, Conversational Forms, and Agent Tools"
)

if __name__ == "__main__":
    demo.launch()