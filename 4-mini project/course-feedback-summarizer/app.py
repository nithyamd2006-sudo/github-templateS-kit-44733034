"""Course Feedback Summarizer - Streamlit + Groq API + Pandas (T.I.M.E. mini-project AI-17)."""
import json
import os
from pathlib import Path

import groq
import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from groq import Groq

import feedback_utils as fu

load_dotenv()

DEFAULT_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
SAMPLE_CSV = Path(__file__).parent / "data" / "course_feedback.csv"
BATCH_SIZE = 40
PROMPT_VERSIONS = {"v2 (verbatim-quote rules)": "summary", "v1 (baseline)": "summary_v1"}

st.set_page_config(page_title="Course Feedback Summarizer", page_icon="📝", layout="wide")


class AIError(Exception):
    """Raised with a user-friendly message when the Groq call or its output fails."""


# --------------------------------------------------------------------------- Groq helpers
def get_api_key() -> str | None:
    try:
        key = st.secrets.get("GROQ_API_KEY")
    except Exception:  # no secrets.toml present
        key = None
    return key or os.getenv("GROQ_API_KEY")


def call_llm(client: Groq, model: str, prompt: str) -> str:
    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": "You are a careful assistant that answers with valid JSON only."},
                {"role": "user", "content": prompt},
            ],
            temperature=0,
            response_format={"type": "json_object"},
        )
    except groq.AuthenticationError:
        raise AIError("The Groq API key was rejected. Check GROQ_API_KEY in your secrets or .env file.")
    except groq.RateLimitError:
        raise AIError("Groq rate limit reached. Please wait a minute and try again.")
    except groq.APIConnectionError:
        raise AIError("Could not reach the Groq API. Check your internet connection and try again.")
    except groq.APIStatusError as exc:
        raise AIError(f"Groq API error (status {exc.status_code}). Check the model name and try again.")
    content = resp.choices[0].message.content if resp.choices else ""
    if not content or not content.strip():
        raise AIError("The AI returned an empty response. Please try again.")
    return content


def call_json(client: Groq, model: str, prompt: str, parser):
    """Call the LLM and parse/validate its output; retry once on invalid output."""
    last_error = None
    for _ in range(2):
        raw = call_llm(client, model, prompt)
        try:
            return parser(raw)
        except ValueError as exc:
            last_error = exc
    raise AIError(f"The AI returned invalid output twice ({last_error}). Please try again.")


def classify_themes(client: Groq, model: str, usable: pd.DataFrame, progress) -> tuple[pd.Series, int]:
    template = fu.load_prompt("theme_classification")
    themes: dict[int, str] = {}
    missing_total = 0
    batches = [usable.iloc[i:i + BATCH_SIZE] for i in range(0, len(usable), BATCH_SIZE)]
    for n, batch in enumerate(batches, 1):
        prompt = fu.render_prompt(template, COMMENTS=json.dumps(fu.theme_payload(batch), ensure_ascii=False))
        mapping, missing = call_json(client, model, prompt, lambda raw, b=batch: fu.parse_theme_response(raw, b["cid"]))
        themes.update(mapping)
        missing_total += missing
        progress.progress(n / len(batches), text=f"Classifying comments... batch {n}/{len(batches)}")
    return usable["cid"].map(themes), missing_total


# --------------------------------------------------------------------------- UI
st.title("📝 Course Feedback Summarizer")
st.caption("Upload student feedback and get a theme-wise summary: strengths, issues and action points.")

with st.sidebar:
    st.header("Settings")
    model = st.text_input("Groq model", value=DEFAULT_MODEL)
    prompt_label = st.selectbox("Summary prompt version", list(PROMPT_VERSIONS))
    extra_names = st.text_area(
        "Extra student names to remove (comma separated)",
        help="Names are removed from comments before anything is sent to the API.",
    )
    source = st.radio("Data source", ["Upload CSV", "Use sample CSV (data/)"])
    st.markdown("**Required columns:** `response_id, course, faculty_rating, content_rating, comment`")

# ---- 1. load + validate ---------------------------------------------------------------
raw_df = None
try:
    if source == "Upload CSV":
        uploaded = st.file_uploader("Upload course_feedback.csv", type=["csv"])
        if uploaded is not None:
            raw_df = fu.read_csv_safe(uploaded)
    else:
        raw_df = fu.read_csv_safe(SAMPLE_CSV)
    if raw_df is None:
        st.info("Upload a CSV (or choose the sample CSV in the sidebar) to begin.")
        st.stop()
    df, warnings = fu.validate_feedback(raw_df)
except ValueError as exc:
    st.error(f"❌ {exc}")
    st.stop()

for w in warnings:
    st.warning(w)

st.subheader("1. Data preview")
st.dataframe(df.head(20), use_container_width=True)
st.caption(f"{len(df)} valid rows · {df['course'].nunique()} course(s)")

# ---- 2. ratings (pandas only) ---------------------------------------------------------
st.subheader("2. Ratings summary")
ratings = fu.ratings_summary(df)
st.dataframe(
    ratings.rename(columns={
        "avg_faculty_rating": "Avg faculty", "avg_content_rating": "Avg content",
        "low_faculty_pct": "Low faculty % (1-2)", "low_content_pct": "Low content % (1-2)",
    }),
    use_container_width=True, hide_index=True,
)
st.bar_chart(ratings.set_index("course")[["avg_faculty_rating", "avg_content_rating"]])

# ---- 3. AI summary --------------------------------------------------------------------
st.subheader("3. AI feedback summary")
course_choice = st.selectbox("Course to summarise", ["All courses"] + sorted(df["course"].unique()))
course_df = df if course_choice == "All courses" else df[df["course"] == course_choice]

names = [n.strip() for n in extra_names.split(",") if n.strip()]
usable, stats = fu.prepare_comments(course_df, names)
c1, c2, c3, c4 = st.columns(4)
c1.metric("Responses", stats["total"])
c2.metric("Empty comments (skipped)", stats["empty"])
c3.metric("Abusive comments (excluded)", stats["abusive"])
c4.metric("Comments analysed", stats["usable"])

run = st.button("Generate summary", type="primary")
state_key = (course_choice, prompt_label, model, tuple(names), len(df))

if run:
    api_key = get_api_key()
    if not api_key:
        st.error("❌ GROQ_API_KEY not found. Add it to `.env` locally or to Streamlit Secrets when deployed.")
        st.stop()
    if stats["usable"] == 0:
        st.error("❌ There are no usable comments for this selection (all empty or abusive).")
        st.stop()
    try:
        client = Groq(api_key=api_key)
        progress = st.progress(0.0, text="Classifying comments...")
        usable = usable.copy()
        usable["theme"], unclassified = classify_themes(client, model, usable, progress)
        counts = fu.theme_counts(usable)

        progress.progress(1.0, text="Writing summary...")
        template = fu.load_prompt(PROMPT_VERSIONS[prompt_label])
        prompt = fu.render_prompt(
            template,
            COURSE=course_choice,
            THEME_COUNTS=json.dumps({t: int(n) for t, n in counts.items()}),
            COMMENTS=json.dumps(fu.summary_payload(usable), ensure_ascii=False),
        )
        summary = call_json(client, model, prompt, fu.parse_summary_response)
        summary, removed = fu.verify_quotes(summary, usable["comment"], usable["clean"])
        progress.empty()
        st.session_state["result"] = {
            "key": state_key, "usable": usable, "counts": counts, "summary": summary,
            "removed": removed, "unclassified": unclassified,
        }
    except AIError as exc:
        st.error(f"❌ {exc}")
        st.stop()

result = st.session_state.get("result")
if result and result["key"] == state_key:
    counts, summary = result["counts"], result["summary"]

    if result["unclassified"]:
        st.warning(f"{result['unclassified']} comment(s) were not classified by the AI and were counted as 'other'.")

    st.markdown("#### Theme counts (computed with pandas)")
    st.bar_chart(counts)
    with st.expander("See comments by theme (names redacted)"):
        for theme in fu.THEMES:
            subset = result["usable"][result["usable"]["theme"] == theme]
            st.markdown(f"**{theme}** ({len(subset)})")
            for text in subset["clean"].head(10):
                st.write(f"- {text}")

    def show(title, items, icon):
        st.markdown(f"#### {icon} {title}")
        if not items:
            st.write("_None identified._")
        for it in items:
            st.markdown(f"**{it['title']}** — {it['explanation']}")
            if it.get("quote"):
                st.markdown(f"> “{it['quote']}”")
            else:
                st.caption("No verified quote available for this item.")

    show("Strengths", summary["strengths"], "✅")
    show("Issues", summary["issues"], "⚠️")
    st.markdown("#### 🎯 Action points for next semester")
    for i, a in enumerate(summary["action_points"], 1):
        st.markdown(f"{i}. **{a['action']}**" + (f" — {a['reason']}" if a["reason"] else ""))

    if result["removed"]:
        st.info(f"🔍 {result['removed']} AI quote(s) were removed because they were not found word-for-word "
                "in the uploaded comments.")
    else:
        st.success("🔍 All quotes were verified word-for-word against the uploaded comments.")

    md = fu.summary_to_markdown(
        course_choice, summary, counts,
        ratings if course_choice == "All courses" else ratings[ratings["course"] == course_choice],
        model, result["removed"],
    )
    st.download_button("⬇️ Download summary (Markdown)", md, file_name="feedback_summary.md", mime="text/markdown")
