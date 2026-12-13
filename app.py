import uuid
import streamlit as st 
from src.agent import call_pa


st.set_page_config(page_title="Mr.HIT Portfolio Assistant", page_icon=r"C:\Users\VISHAL\Desktop\personal_rag\public\favicon.ico")


# -------- Session State Manage ----------
if "messages" not in st.session_state:
    st.session_state.messages = []

if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())
thread_id = st.session_state.thread_id

# --------------- Side Bar ---------------
st.sidebar.header("Menu")

if st.sidebar.button("Clear Chat", width = "stretch"):
    st.session_state.messages = []
    st.session_state.thread_id = str(uuid.uuid4())

# -------------- Main Sections -----------
st.header("Mr.HIT - Vishal's PA")

for message in st.session_state.messages:
    with st.chat_message(message['role']):
        st.markdown(message['content'])

if prompt := st.chat_input("Ask about Vishal..."):
    with st.chat_message("user"):
        st.markdown(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})
    response = call_pa(prompt = prompt, thread_id = thread_id)
    with st.chat_message("assistant"):
        st.markdown(response)
    st.session_state.messages.append({"role": "assistant", "content": response})

