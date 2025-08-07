import streamlit as st
import os
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq

# Set your Groq API key
os.environ["GROQ_API_KEY"] = os.environ.get("GROQ_API_KEY", "your-groq-api-key")

# Build the LCEL chain
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant."),
    ("user", "{input}")
])

llm = ChatGroq(api_key=os.environ["GROQ_API_KEY"], model_name="llama3-70b-8192")
chain = prompt | llm | StrOutputParser()

# Streamlit UI
st.set_page_config(page_title="Groq Chatbot", page_icon="🤖")
st.title("🤖 GroqBot - Chat with LLaMA3 or Mixtral")

user_input = st.text_input("You:", placeholder="Ask me anything...")

if user_input:
    with st.spinner("Thinking..."):
        result = chain.invoke({"input": user_input})
        st.success(result)
