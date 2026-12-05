import streamlit as st
import groq
from groq import Groq
import json

c = Groq(api_key="GROQ_API_KEY")

t = st.text_area("Paste a messy invoice/email")

p = "Return ONLY valid JSON, no markdown, no code fences, no explanation. If the field is not null, return Keys: name (person being billed), date (invoice date), amount, category. From:\n" + t

if st.button("Extract") and t:
    for n in range(1, 4):
        r = c.chat.completions.create(
            model="openai/gpt-oss-120b",
            messages=[{"role": "user", "content": p + t}]
        )

        try:
            j = json.loads(r.choices[0].message.content)
            break
        except:
            j = None

    if j:
        st.json(j)
    else:
        st.error(f"Failed after {n} tries: {r}")

    open("day3.md", "a").write(
        f"| {j}|40|{r}| valid={bool(j)} | tries={n} | FIELDS CORRECT: ?/4\n"
    )
