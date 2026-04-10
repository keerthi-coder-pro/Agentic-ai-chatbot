import os
from dotenv import load_dotenv
import streamlit as st
from langgraph.graph import StateGraph, START, END
from utils import Utility, State

# Load .env
load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
OPEN_WEATHER_API_KEY = os.getenv("OPEN_WEATHER_API_KEY")

if not GEMINI_API_KEY:
    st.error("GEMINI_API_KEY missing")
    st.stop()

# Initialize Utility
my = Utility(gemini_api_key=GEMINI_API_KEY, open_weather_api_key=OPEN_WEATHER_API_KEY)

# Build LangGraph
graph_builder = StateGraph(State)
graph_builder.add_node("decide_weather_or_PDF", my.decideWeatherOrPDF)
graph_builder.add_node("call_weather_api", my.callWeatherApi)
graph_builder.add_node("fetch_pdf", my.fetchPDF)


graph_builder.add_edge(START, "decide_weather_or_PDF")
graph_builder.add_conditional_edges(
    "decide_weather_or_PDF",
    my.isWeatherRelated,
    {True: "call_weather_api", False: "fetch_pdf"}
)
graph_builder.add_edge(["call_weather_api", "fetch_pdf"], END)

# compile the graph.
graph = graph_builder.compile()

# Chat session
if "messages" not in st.session_state:
    st.session_state.messages = []

st.title("Neura Dynamics Chatbot 🤖")

# update all the chat messages from the session_state.
for msg in st.session_state.messages:
    st.chat_message(msg["role"]).write(msg["content"])

# Chat input
user_input = st.chat_input("Ask a weather or medical info query...")

if user_input:
    st.session_state.messages.append({"role": "user", "content": user_input})

    msg = st.session_state.messages[-1]
    st.chat_message(msg["role"]).write(msg["content"])
    # Invoke LangGraph
    try:
        with st.spinner("Thinking.."):
            response = graph.invoke({"messages": {"role": "user", "content": user_input}})
            print(f"response: {response}")
            st.session_state.messages.append({"role": "assistant", "content": response["messages"][-1].content})
    except Exception as e:
        st.session_state.messages.append({"role": "assistant", "content": f"Error: {e}"})
    

    msg = st.session_state.messages[-1]
    st.chat_message(msg["role"]).write(msg["content"])
