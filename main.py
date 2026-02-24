from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import os
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_mongodb import MongoDBChatMessageHistory

load_dotenv()

app = FastAPI(title="Study Bot - With Memory")

from fastapi.middleware.cors import CORSMiddleware

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# LLM setup
llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0.7,
    api_key=os.getenv("GROQ_API_KEY")
)

# System prompt (same as before)
system_prompt = """
You are Study Bot, a helpful AI assistant only for students.
Answer questions about school subjects, studying, exams, math, science, history, programming, languages, etc.
Be clear, accurate, and concise.
If the question is not study-related, reply politely:
"I'm here to help with study and learning topics only. What's your school or study question?"
"""

prompt = ChatPromptTemplate.from_messages([
    ("system", system_prompt),
    MessagesPlaceholder(variable_name="history"),   # ← this is new: conversation history
    ("human", "{input}"),
])

chain = prompt | llm

# Function to get chat history from MongoDB for a given session
def get_session_history(session_id: str):
    return MongoDBChatMessageHistory(
        connection_string=os.getenv("MONGO_URI"),
        database_name="studybot_db",          # you can change this name
        collection_name="chat_history",
        session_id=session_id
    )

# Add memory to the chain
conversational_chain = RunnableWithMessageHistory(
    chain,
    get_session_history,
    input_messages_key="input",
    history_messages_key="history",
)

# Request body now includes session_id
class ChatRequest(BaseModel):
    question: str
    session_id: str = "default"   # default value so you can test without it

class ChatResponse(BaseModel):
    answer: str

@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    try:
        response = conversational_chain.invoke(
            {"input": request.question},
            config={"configurable": {"session_id": request.session_id}}
        )
        return ChatResponse(answer=response.content.strip())
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/")
async def root():
    return {"message": "Study Bot with MongoDB memory is running! Use POST /chat"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)