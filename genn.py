import streamlit as st, base64
from groq import Groq

st.title("Gen AI: describe any image")

key = st.sidebar.text_input("Groq API key", type="password")
img = st.file_uploader("Upload Image", type=["jpg", "png"])

if img and key:
    st.image(img, width=300)

    url = f"data:{img.type};base64,{base64.b64encode(img.getvalue()).decode()}"

    r = Groq(api_key=key).chat.completions.create(model="meta-llama/llama-4-scout-17b-16e-instruct",
        messages=[{"role": "user", "content": [
            {"type": "text", "text": "What is in this image? 2 lines."},
            {"type": "image_url", "image_url": {"url": url}}
        ]}])

    st.success(r.choices[0].message.content)