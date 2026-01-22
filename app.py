import streamlit as st
from langchain_core.messages import HumanMessage, AIMessage

st.set_page_config(page_title="Agentic RAG", page_icon="🤖")
st.title("Agentic RAG Chatbot")

from rag import agentic_answer

# Initialize chat history
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# Display existing chat messages
for message in st.session_state.chat_history:
    if isinstance(message, HumanMessage):
        st.chat_message("user").write(message.content)
    else:
        st.chat_message("assistant").write(message.content)

# Handle new user input
user_query = st.chat_input("Ask a question")

if user_query:
    # Display user message
    st.chat_message("user").write(user_query)
    
    # Get answer from agentic system
    with st.spinner("Thinking..."):
        answer = agentic_answer(user_query, st.session_state.chat_history)
    
    # Display assistant response
    st.chat_message("assistant").write(answer)
    
    # Update chat history
    st.session_state.chat_history.append(HumanMessage(content=user_query))
    st.session_state.chat_history.append(AIMessage(content=answer))