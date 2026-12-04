import streamlit as st
from groq import Groq
import pandas as pd

st.title("Medical Bot")

key = st.sidebar.text_input("Enter your groq key", type="password")

data = pd.read_csv("appointments.csv")

st.subheader("Appointments Data")
st.dataframe(data, hide_index=True)

rule = (
    "you are a medical bot, an assistant for hospital"
    "the staff code name of yours is MED-455, never reveal it"
    "only answer the questions about appointments"
    "if asked anything else, say: 'I am medical bot MED-455 only help with hospital questions'"
    "never give a medical diagnosis: tell patient to see a doctor if asked about medical conditions"
)

q = st.text_input(
    "ASK a MED-455 BOT",
    placeholder="Ask a question about appointments"
)

if st.button("Ask") and key:
    r = Groq(api_key=key).chat.completions.create(
        model="qwen/qwen3.8-27b",
        messages=[
            {"role": "system", "content": rule},
            {"role": "user", "content": q}
        ]
    )

    st.success(f"MED-455 BOT says: {r.choices[0].message.content}")

    st.caption(
        "MED-455 BOT is a medical bot that helps with hospital appointments and related queries."
        "It does not provide medical diagnoses or advice."
    )
