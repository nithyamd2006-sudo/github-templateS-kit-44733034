"""Pure-Python helpers for the Course Feedback Summarizer (no Streamlit imports).

Everything that must be deterministic lives here so it can be tested offline:
CSV validation, pandas statistics, name redaction, abusive-text filtering,
JSON parsing of AI output, and word-for-word quote verification.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

REQUIRED_COLUMNS = ["response_id", "course", "faculty_rating", "content_rating", "comment"]
RATING_COLUMNS = ["faculty_rating", "content_rating"]
THEMES = ["pace", "clarity", "examples", "assessment", "other"]
LOW_RATING_MAX = 2          # ratings 1-2 count as "low"
MAX_COMMENT_CHARS = 300     # each comment is truncated before being sent to the LLM
PROMPT_DIR = Path(__file__).parent / "prompts"


# --------------------------------------------------------------------------- prompts
def load_prompt(name: str) -> str:
    return (PROMPT_DIR / f"{name}.txt").read_text(encoding="utf-8")


def render_prompt(template: str, **values) -> str:
    """Fill {{PLACEHOLDER}} tokens (str.replace, so JSON braces in prompts are safe)."""
    for key, value in values.items():
        template = template.replace("{{" + key + "}}", str(value))
    return template


# --------------------------------------------------------------------------- CSV handling
def read_csv_safe(source) -> pd.DataFrame:
    """Read a CSV (path or uploaded file) and turn pandas errors into clear messages."""
    try:
        return pd.read_csv(source)
    except pd.errors.EmptyDataError:
        raise ValueError("The uploaded file is empty. Please upload a CSV with a header row and data.")
    except UnicodeDecodeError:
        raise ValueError("The file could not be read as text. Please save it as a UTF-8 CSV.")
    except pd.errors.ParserError as exc:
        raise ValueError(f"The file is not a valid CSV: {exc}")


def validate_feedback(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Validate required columns / ratings. Returns (clean_df, warnings)."""
    df = df.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(
            f"Missing required column(s): {', '.join(missing)}. "
            f"The CSV must contain: {', '.join(REQUIRED_COLUMNS)}."
        )
    if df.empty:
        raise ValueError("The file has the right columns but contains no rows.")

    df = df[REQUIRED_COLUMNS]
    warnings: list[str] = []

    for col in RATING_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    valid = df[RATING_COLUMNS].apply(lambda s: s.between(1, 5)).all(axis=1)
    if (~valid).any():
        warnings.append(f"{int((~valid).sum())} row(s) with a missing or out-of-range (not 1-5) rating were ignored.")
        df = df[valid]
    if df.empty:
        raise ValueError("No rows with valid ratings (1-5) were found.")

    df["course"] = df["course"].fillna("Unknown").astype(str).str.strip()
    df["comment"] = df["comment"].fillna("").astype(str).str.strip()
    if df["response_id"].duplicated().any():
        warnings.append("Some response_id values are duplicated.")
    return df.reset_index(drop=True), warnings


# --------------------------------------------------------------------------- pandas statistics
def ratings_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Average ratings per course and share (%) of low ratings (1-2). Pandas only."""
    d = df.assign(
        _low_f=(df["faculty_rating"] <= LOW_RATING_MAX).astype(float),
        _low_c=(df["content_rating"] <= LOW_RATING_MAX).astype(float),
    )
    out = d.groupby("course", as_index=False).agg(
        responses=("response_id", "size"),
        avg_faculty_rating=("faculty_rating", "mean"),
        avg_content_rating=("content_rating", "mean"),
        low_faculty_pct=("_low_f", "mean"),
        low_content_pct=("_low_c", "mean"),
    )
    out["avg_faculty_rating"] = out["avg_faculty_rating"].round(2)
    out["avg_content_rating"] = out["avg_content_rating"].round(2)
    out["low_faculty_pct"] = (out["low_faculty_pct"] * 100).round(1)
    out["low_content_pct"] = (out["low_content_pct"] * 100).round(1)
    return out.sort_values("course").reset_index(drop=True)


def theme_counts(df_with_theme: pd.DataFrame) -> pd.Series:
    counts = df_with_theme["theme"].value_counts()
    return counts.reindex(THEMES, fill_value=0).astype(int)


# --------------------------------------------------------------------------- responsible AI
_ABUSIVE_TERMS = [
    "idiot", "idiots", "moron", "morons", "stupid", "dumb", "bastard", "bastards", "jerk",
    "loser", "fool", "shut up", "fuck", "fucking", "shit", "bullshit", "bitch", "asshole",
    "crap", "damn", "hate him", "hate her", "piece of trash",
]
_ABUSIVE_RE = re.compile(r"\b(?:" + "|".join(re.escape(t) for t in _ABUSIVE_TERMS) + r")\b", re.IGNORECASE)

COMMON_STUDENT_NAMES = [
    "Aarav", "Aditya", "Ananya", "Anjali", "Arjun", "Deepak", "Dinesh", "Divya", "Gokul",
    "Harini", "Karthik", "Kavya", "Lakshmi", "Manoj", "Meena", "Nandini", "Nithya", "Pooja",
    "Priya", "Rahul", "Ravi", "Rohit", "Sanjay", "Sneha", "Suresh", "Swathi", "Varun",
    "Vignesh", "Vikram", "Yash",
]
_EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_PHONE_RE = re.compile(r"(?<!\w)\+?\d[\d\s-]{8,}\d(?!\w)")
_INTRO_RE = re.compile(r"(?i)\b(my name is|this is|i am|i'm)\s+([A-Z][a-z]+(?:\s[A-Z][a-z]+)?)")
_SIGNOFF_RE = re.compile(r"(?i)\b(regards|thanks|thank you|sincerely|yours truly)[,.]?\s+([A-Z][a-z]+(?:\s[A-Z][a-z]+)?)")
_DASH_SIGN_RE = re.compile(r"(?:^|\s)[-\u2013\u2014~]\s*([A-Z][a-z]+(?:\s[A-Z][a-z]+)?)\s*$")


def is_abusive(text: str) -> bool:
    return bool(_ABUSIVE_RE.search(text or ""))


def redact_names(text: str, extra_names=()) -> str:
    """Remove student names / contact details before any text reaches the API."""
    if not text:
        return ""
    text = _EMAIL_RE.sub("[EMAIL]", text)
    text = _PHONE_RE.sub("[PHONE]", text)
    text = _INTRO_RE.sub(lambda m: f"{m.group(1)} [NAME]", text)
    text = _SIGNOFF_RE.sub(lambda m: f"{m.group(1)} [NAME]", text)
    text = _DASH_SIGN_RE.sub(lambda m: m.group(0).replace(m.group(1), "[NAME]"), text)
    names = [n.strip() for n in list(COMMON_STUDENT_NAMES) + list(extra_names) if n and n.strip()]
    if names:
        pattern = r"\b(?:" + "|".join(re.escape(n) for n in names) + r")\b"
        text = re.sub(pattern, "[NAME]", text, flags=re.IGNORECASE)
    return text


def prepare_comments(df: pd.DataFrame, extra_names=()) -> tuple[pd.DataFrame, dict]:
    """Drop empty + abusive comments, redact names. Returns (usable_df, stats).

    usable_df columns: cid (internal id sent to the LLM), response_id, course,
    comment (original), clean (redacted, the only text ever sent to the API).
    """
    work = df[["response_id", "course", "comment"]].copy()
    work["comment"] = work["comment"].fillna("").astype(str).str.strip()
    empty = work["comment"] == ""
    abusive = work["comment"].map(is_abusive) & ~empty
    usable = work[~empty & ~abusive].copy()
    usable["clean"] = usable["comment"].map(lambda t: redact_names(t, extra_names))
    usable = usable.reset_index(drop=True)
    usable.insert(0, "cid", usable.index)
    stats = {
        "total": int(len(work)),
        "empty": int(empty.sum()),
        "abusive": int(abusive.sum()),
        "usable": int(len(usable)),
    }
    return usable, stats


# --------------------------------------------------------------------------- AI output parsing
def extract_json(raw: str):
    """Parse JSON from a model reply (tolerates ``` fences and surrounding text)."""
    if not raw or not raw.strip():
        raise ValueError("empty AI response")
    text = raw.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start != -1 and end > start:
            try:
                return json.loads(text[start:end + 1])
            except json.JSONDecodeError:
                pass
    raise ValueError("AI response was not valid JSON")


def theme_payload(batch: pd.DataFrame) -> list[dict]:
    """The only data sent for classification: an id and the redacted comment text."""
    return [{"id": int(r.cid), "comment": r.clean[:MAX_COMMENT_CHARS]} for r in batch.itertuples()]


def parse_theme_response(raw: str, valid_ids) -> tuple[dict[int, str], int]:
    """Return ({id: theme}, number_of_ids_missing_from_AI_reply). Unknown themes -> 'other'."""
    data = extract_json(raw)
    items = data.get("themes") if isinstance(data, dict) else data
    if not isinstance(items, list) or not items:
        raise ValueError("AI response had no 'themes' list")
    valid_ids = {int(i) for i in valid_ids}
    result: dict[int, str] = {}
    for item in items:
        if not isinstance(item, dict):
            continue
        try:
            cid = int(item.get("id"))
        except (TypeError, ValueError):
            continue
        if cid not in valid_ids:
            continue
        theme = str(item.get("theme", "")).strip().lower()
        result[cid] = theme if theme in THEMES else "other"
    if not result:
        raise ValueError("AI response did not contain any valid comment ids")
    missing = len(valid_ids - set(result))
    for cid in valid_ids - set(result):
        result[cid] = "other"
    return result, missing


def summary_payload(df: pd.DataFrame, max_comments: int = 100, seed: int = 42) -> list[dict]:
    sample = df if len(df) <= max_comments else df.sample(max_comments, random_state=seed).sort_index()
    return [{"id": int(r.cid), "theme": r.theme, "comment": r.clean[:MAX_COMMENT_CHARS]} for r in sample.itertuples()]


def parse_summary_response(raw: str) -> dict:
    """Validate the summary JSON: <=3 strengths, <=3 issues, <=2 action points."""
    data = extract_json(raw)
    if not isinstance(data, dict):
        raise ValueError("AI summary must be a JSON object")

    def _items(key: str, limit: int) -> list[dict]:
        value = data.get(key)
        if not isinstance(value, list):
            raise ValueError(f"AI summary is missing the '{key}' list")
        out = []
        for item in value:
            if not isinstance(item, dict) or not str(item.get("title", "")).strip():
                continue
            entry = {
                "title": str(item.get("title", "")).strip(),
                "explanation": str(item.get("explanation", "")).strip(),
                "quote": str(item.get("quote", "") or "").strip(),
            }
            if is_abusive(entry["title"] + " " + entry["explanation"]):
                continue  # never carry abusive wording into the summary
            out.append(entry)
        return out[:limit]

    strengths, issues = _items("strengths", 3), _items("issues", 3)
    if not strengths and not issues:
        raise ValueError("AI summary contained no usable strengths or issues")

    actions = []
    for item in data.get("action_points") or []:
        if isinstance(item, str) and item.strip():
            actions.append({"action": item.strip(), "reason": ""})
        elif isinstance(item, dict) and str(item.get("action", "")).strip():
            actions.append({"action": str(item["action"]).strip(), "reason": str(item.get("reason", "")).strip()})
    if not actions:
        raise ValueError("AI summary contained no action points")
    return {"strengths": strengths, "issues": issues, "action_points": actions[:2]}


# --------------------------------------------------------------------------- critical AI rule
def _norm(text: str) -> str:
    return " ".join(str(text).split())


def verify_quotes(summary: dict, originals, cleaned) -> tuple[dict, int]:
    """Keep a quote ONLY if it appears word-for-word (Python substring match) inside a
    single uploaded comment - both the original and the redacted version - and is not
    abusive. Everything else is removed. Returns (summary, number_removed)."""
    orig = [_norm(t) for t in originals]
    clean = [_norm(t) for t in cleaned]
    removed = 0
    for key in ("strengths", "issues"):
        for item in summary.get(key, []):
            quote = _norm(item.get("quote", "")).strip('"\u201c\u201d')
            found = (
                len(quote.split()) >= 3
                and not is_abusive(quote)
                and any(quote in o for o in orig)
                and any(quote in c for c in clean)
            )
            if found:
                item["quote"] = quote
                item["quote_verified"] = True
            else:
                if item.get("quote"):
                    removed += 1
                item["quote"] = ""
                item["quote_verified"] = False
    return summary, removed


# --------------------------------------------------------------------------- export
def summary_to_markdown(course: str, summary: dict, counts: pd.Series, ratings_row: pd.DataFrame,
                        model: str, removed: int) -> str:
    lines = [f"# Course Feedback Summary - {course}", "", f"_Model: {model}_", "", "## Ratings (computed with pandas)", ""]
    lines += ["| Course | Responses | Avg faculty | Avg content | Low faculty % | Low content % |",
              "|---|---|---|---|---|---|"]
    for r in ratings_row.itertuples():
        lines.append(f"| {r.course} | {r.responses} | {r.avg_faculty_rating} | {r.avg_content_rating} | "
                     f"{r.low_faculty_pct} | {r.low_content_pct} |")
    lines += ["", "## Theme counts", "", "| Theme | Comments |", "|---|---|"]
    lines += [f"| {t} | {int(n)} |" for t, n in counts.items()]

    def section(title, items):
        out = ["", f"## {title}", ""]
        if not items:
            out.append("_None identified._")
        for i, it in enumerate(items, 1):
            out.append(f"{i}. **{it['title']}** - {it['explanation']}")
            out.append(f"   > \"{it['quote']}\"" if it.get("quote") else "   > _(no verified quote)_")
        return out

    lines += section("Strengths", summary["strengths"]) + section("Issues", summary["issues"])
    lines += ["", "## Action points for next semester", ""]
    for i, a in enumerate(summary["action_points"], 1):
        lines.append(f"{i}. **{a['action']}**" + (f" - {a['reason']}" if a["reason"] else ""))
    lines += ["", "---", f"_{removed} AI quote(s) removed because they were not found word-for-word in the uploaded comments._"]
    return "\n".join(lines)
