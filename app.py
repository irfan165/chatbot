import streamlit as st
from chat import ask_chatbot

st.set_page_config(page_title="RAG Chatbot", page_icon="🤖")

st.title("RAG-Based Document Chatbot")
st.write("Ask questions based on your uploaded documents.")

question = st.text_input("Enter your question:")

if st.button("Ask"):
    if question.strip():
        with st.spinner("Thinking..."):
            answer = ask_chatbot(question)
            st.write(answer)
    else:
        st.warning("Please enter a question.")