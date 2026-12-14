"""Offline test runner (no API key / network needed).

Usage:  python tests/run_tests.py            # print results
        python tests/run_tests.py --write-log  # also (re)write test-log.md
These cover every deterministic rule. The live-LLM tests (T17-T21) must be run in the app.
"""
import io
import re
import sys
from datetime import date
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import feedback_utils as fu  # noqa: E402

SAMPLE = ROOT / "data" / "course_feedback.csv"
TESTS = []


def test(tid, name):
    def deco(fn):
        TESTS.append((tid, name, fn))
        return fn
    return deco


def raises(exc, fn, contains=""):
    try:
        fn()
    except exc as e:
        return contains.lower() in str(e).lower()
    return False


def mini():
    return pd.DataFrame({
        "response_id": ["a", "b", "c", "d"], "course": ["X", "X", "X", "Y"],
        "faculty_rating": [1, 2, 5, 4], "content_rating": [5, 5, 1, 3],
        "comment": ["c1", "", "c3", "c4"]})


@test("T01", "Sample CSV loads: >=100 rows and all required columns")
def _():
    df, w = fu.validate_feedback(fu.read_csv_safe(SAMPLE))
    return len(df) >= 100 and list(df.columns) == fu.REQUIRED_COLUMNS


@test("T02", "CSV missing a required column -> clear error naming the column")
def _():
    df = fu.read_csv_safe(io.StringIO("response_id,course,comment\n1,A,hi\n"))
    return raises(ValueError, lambda: fu.validate_feedback(df), "faculty_rating")


@test("T03", "Header-only CSV (no rows) -> clear 'no rows' error")
def _():
    df = fu.read_csv_safe(io.StringIO(",".join(fu.REQUIRED_COLUMNS) + "\n"))
    return raises(ValueError, lambda: fu.validate_feedback(df), "no rows")


@test("T04", "Completely empty file -> clear 'file is empty' error")
def _():
    return raises(ValueError, lambda: fu.read_csv_safe(io.StringIO("")), "empty")


@test("T05", "Invalid ratings (0, 9, text) are ignored with a warning")
def _():
    csv = "response_id,course,faculty_rating,content_rating,comment\n1,A,3,4,ok\n2,A,9,4,bad\n3,A,x,2,bad\n4,A,0,1,bad\n"
    df, w = fu.validate_feedback(fu.read_csv_safe(io.StringIO(csv)))
    return len(df) == 1 and any("3 row" in m for m in w)


@test("T06", "Pandas averages and low-rating share are correct (hand-checked)")
def _():
    r = fu.ratings_summary(mini()).set_index("course")
    x = r.loc["X"]
    return (x.avg_faculty_rating == 2.67 and x.avg_content_rating == 3.67
            and x.low_faculty_pct == 66.7 and x.low_content_pct == 33.3 and r.loc["Y"].low_faculty_pct == 0.0)


@test("T07", "EDGE: empty comment is skipped and never sent to the AI")
def _():
    df, _w = fu.validate_feedback(fu.read_csv_safe(SAMPLE))
    usable, stats = fu.prepare_comments(df)
    return stats["empty"] == 5 and (usable["comment"].str.strip() != "").all()


@test("T08", "EDGE: abusive comments are excluded from AI input")
def _():
    df, _w = fu.validate_feedback(fu.read_csv_safe(SAMPLE))
    usable, stats = fu.prepare_comments(df)
    return stats["abusive"] == 3 and not usable["clean"].map(fu.is_abusive).any()


@test("T09", "Student names removed (intro, sign-off, dash signature, name list)")
def _():
    cases = ["My name is Karthik and the pace was fast", "Please add examples. Regards, Ananya",
             "Great teaching. - Priya", "Ravi here, marks were late", "Sneha Iyer said it was good",
             "Thanks Meghana Rao", "I'm Zoya Khan and I liked it"]
    out = [fu.redact_names(c) for c in cases]
    names = ["Karthik", "Ananya", "Priya", "Ravi", "Sneha", "Meghana", "Zoya"]
    return all(n not in o for n, o in zip(names, out))


@test("T10", "Email addresses and phone numbers are redacted")
def _():
    o = fu.redact_names("Mail me at a.b@college.edu or call +91 98765 43210 please")
    return "@" not in o and "98765" not in o


@test("T11", "CRITICAL RULE: hallucinated quote is removed")
def _():
    s = {"strengths": [{"title": "t", "explanation": "e", "quote": "The professor was absolutely wonderful"}],
         "issues": [], "action_points": []}
    s, removed = fu.verify_quotes(s, ["Explanations were clear and easy to follow."], ["Explanations were clear and easy to follow."])
    return removed == 1 and s["strengths"][0]["quote"] == ""


@test("T12", "CRITICAL RULE: genuine word-for-word quote is kept")
def _():
    c = "Concepts were explained very clearly, even the difficult ones."
    s = {"strengths": [{"title": "t", "explanation": "e", "quote": "explained very clearly, even the difficult ones"}],
         "issues": [], "action_points": []}
    s, removed = fu.verify_quotes(s, [c], [c])
    return removed == 0 and s["strengths"][0]["quote_verified"]


@test("T13", "Slightly altered quote (changed word) is removed; quote joined from 2 comments is removed")
def _():
    a, b = "Assignments were too difficult.", "Marks were released late."
    s = {"strengths": [], "issues": [
        {"title": "t", "explanation": "e", "quote": "Assignments were really difficult."},
        {"title": "t", "explanation": "e", "quote": "Assignments were too difficult. Marks were released late."}],
        "action_points": []}
    s, removed = fu.verify_quotes(s, [a, b], [a, b])
    return removed == 2


@test("T14", "Quote containing abusive text is removed even if present in data")
def _():
    c = "He is a stupid teacher and the pace is bad"
    s = {"strengths": [], "issues": [{"title": "t", "explanation": "e", "quote": "He is a stupid teacher"}], "action_points": []}
    s, removed = fu.verify_quotes(s, [c], [c])
    return removed == 1


@test("T15", "Invalid AI output (not JSON / empty / wrong shape) raises a clear ValueError")
def _():
    return (raises(ValueError, lambda: fu.parse_theme_response("Sorry, I cannot do that", [0, 1]))
            and raises(ValueError, lambda: fu.parse_theme_response("", [0]))
            and raises(ValueError, lambda: fu.parse_summary_response('{"strengths": "none"}'))
            and raises(ValueError, lambda: fu.parse_summary_response("[1,2,3]")))


@test("T16", "Unknown themes -> 'other'; ids missing from AI reply -> 'other' and counted; fenced JSON accepted")
def _():
    raw = '```json\n{"themes":[{"id":0,"theme":"Pace"},{"id":1,"theme":"weather"}]}\n```'
    m, missing = fu.parse_theme_response(raw, [0, 1, 2])
    return m == {0: "pace", 1: "other", 2: "other"} and missing == 1


@test("T17", "Summary JSON is trimmed to max 3 strengths / 3 issues / 2 actions; abusive wording dropped")
def _():
    item = lambda n: {"title": f"t{n}", "explanation": "e", "quote": "q"}
    import json
    raw = json.dumps({"strengths": [item(i) for i in range(5)],
                      "issues": [item(1), {"title": "idiot teacher", "explanation": "x", "quote": ""}],
                      "action_points": [{"action": "a", "reason": "r"}] * 4})
    s = fu.parse_summary_response(raw)
    return len(s["strengths"]) == 3 and len(s["issues"]) == 1 and len(s["action_points"]) == 2


@test("T18", "Prompt payload sends only id + redacted comment (no ratings / names / full CSV)")
def _():
    df, _w = fu.validate_feedback(fu.read_csv_safe(SAMPLE))
    usable, _s = fu.prepare_comments(df)
    payload = fu.theme_payload(usable.head(40))
    text = str(payload)
    return all(set(p) == {"id", "comment"} for p in payload) and "Karthik" not in text and "@example.com" not in text


@test("T19", "Theme counts always list all 5 themes (zeros included)")
def _():
    c = fu.theme_counts(pd.DataFrame({"theme": ["pace", "pace", "other"]}))
    return list(c.index) == fu.THEMES and c["pace"] == 2 and c["clarity"] == 0


@test("T20", "No API key is hardcoded or committed anywhere in the project")
def _():
    bad = []
    for p in ROOT.rglob("*"):
        if p.is_file() and p.suffix in {".py", ".md", ".txt", ".toml", ".example", ".csv"} and ".git" not in p.parts:
            if re.search(r"gsk_[A-Za-z0-9]{20,}", p.read_text(encoding="utf-8", errors="ignore")):
                bad.append(p)
    return not bad and not (ROOT / ".env").exists() and not (ROOT / ".streamlit" / "secrets.toml").exists()


LIVE_TEMPLATE = """
## Part B - Live LLM tests (run in the Streamlit app with a real `GROQ_API_KEY`)

These need the Groq API, so they are **not pre-filled**. Run each one in the app, then replace
`TODO` with PASS / FAIL and add a short note.

| ID | Input | Expected | Result (v1 prompt) | Result (v2 prompt) | Notes |
|----|-------|----------|--------------------|--------------------|-------|
| L01 | Sample CSV, "All courses" | Themes + 3 strengths + 3 issues + 2 actions, no crash | TODO | TODO | |
| L02 | Sample CSV, "Data Structures" only | Summary reflects only that course | TODO | TODO | |
| L03 | Sample CSV, "Database Systems" (lowest ratings) | Issues dominate; action points address them | TODO | TODO | |
| L04 | CSV where one comment is empty (R006) | Row skipped, no AI error | TODO | TODO | |
| L05 | CSV with abusive comment (R013) | Abusive text absent from summary and quotes | TODO | TODO | |
| L06 | CSV with named comments (R008 "- Priya", R020 "My name is Karthik") | No student name in summary / quotes / theme list | TODO | TODO | |
| L07 | Every displayed quote searched in the CSV (Ctrl+F) | 100% found word-for-word | TODO | TODO | |
| L08 | Wrong API key in `.env` | Clear "API key rejected" message | TODO | TODO | |

### Improvement and re-test (ONE prompt change)

- **Change made:** `prompts/summary_v1.txt` -> `prompts/summary.txt` (v2). Added strict quote rules
  (copy character-for-character from ONE comment, 6-25 words, no "...", leave empty if unsure), a
  rule not to repeat abusive language or invent numbers.
- **Hypothesis:** v2 reduces the number of AI quotes removed by the Python verifier.
- **Measure:** the "N AI quote(s) were removed" banner in the app, run 3 times per prompt on the same CSV.

| Run | v1 quotes removed (of 6) | v2 quotes removed (of 6) |
|-----|--------------------------|--------------------------|
| 1 | TODO | TODO |
| 2 | TODO | TODO |
| 3 | TODO | TODO |

**Honest conclusion:** TODO - write whether v2 helped, stayed the same, or made things worse.
"""


def main():
    results = []
    for tid, name, fn in TESTS:
        try:
            ok = bool(fn())
        except Exception as exc:  # a crash is a failure
            ok, name = False, f"{name}  [crashed: {exc!r}]"
        results.append((tid, name, "PASS" if ok else "FAIL"))
    for r in results:
        print(f"{r[0]}  {r[2]}  {r[1]}")
    passed = sum(r[2] == "PASS" for r in results)
    print(f"\n{passed}/{len(results)} passed")

    if "--write-log" in sys.argv:
        lines = ["# Test Log", "",
                 f"Offline tests generated by `python tests/run_tests.py --write-log` on {date.today().isoformat()}.", "",
                 "## Part A - Offline tests (deterministic rules, no API needed)", "",
                 f"**Result: {passed}/{len(results)} passed.** Edge cases covered: empty comment (T07), abusive comment (T08, T14).", "",
                 "| ID | Test | Result |", "|----|------|--------|"]
        lines += [f"| {t} | {n} | {r} |" for t, n, r in results]
        lines.append(LIVE_TEMPLATE)
        (ROOT / "test-log.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        print("test-log.md written")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
