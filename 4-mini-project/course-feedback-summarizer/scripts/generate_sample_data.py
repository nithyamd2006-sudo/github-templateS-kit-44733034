"""Generate the SYNTHETIC sample dataset data/course_feedback.csv (no real student data)."""
import csv
import random
from pathlib import Path

random.seed(42)
COURSES = {  # course: (faculty mean, content mean)
    "Data Structures": (4.2, 3.9),
    "Machine Learning": (3.6, 4.1),
    "Database Systems": (3.1, 3.3),
    "Web Development": (4.4, 4.3),
}
POS = {
    "pace": ["The pace of the lectures was comfortable and I could follow every topic.",
             "Topics were covered at a steady speed with enough time for doubts."],
    "clarity": ["Concepts were explained very clearly, even the difficult ones.",
                "The faculty breaks down complex ideas into simple steps.",
                "Explanations were clear and easy to follow."],
    "examples": ["Real-world examples made the topics much easier to remember.",
                 "The live coding demos in class were really helpful.",
                 "Case studies from industry kept the sessions interesting."],
    "assessment": ["Assignments were well designed and matched what was taught.",
                   "The weekly quizzes helped me revise regularly.",
                   "Grading was fair and feedback came on time."],
    "other": ["Overall a good course and I enjoyed attending the classes.",
              "The study material shared on the portal was very useful."],
}
NEG = {
    "pace": ["The course moves too fast and we hardly get time to absorb each topic.",
             "Too many topics were rushed in the last two weeks before exams.",
             "Lectures felt rushed whenever a new chapter started."],
    "clarity": ["Some explanations were confusing and I had to rely on YouTube to understand.",
                "The faculty speaks too softly and the board work is hard to read.",
                "Core concepts were not explained clearly in the first month."],
    "examples": ["We need more practical examples instead of only theory slides.",
                 "Very few worked examples were shown for the harder problems.",
                 "The examples used were outdated and not related to current industry practice."],
    "assessment": ["The internal assessment pattern was unclear and marks were released late.",
                   "Assignments were too difficult compared to what was covered in class.",
                   "Too many assignments were due in the same week."],
    "other": ["The classroom projector often did not work properly.",
              "The class timing right after lunch made it hard to stay focused.",
              "Lab systems were slow and kept crashing during practicals."],
}
# Edge cases (placed at fixed positions): names to redact, abusive, empty
NAMED = ["Great teaching and very clear slides. - Priya",
         "My name is Karthik and I felt the pace was too fast for beginners.",
         "Please add more examples in class. Regards, Ananya",
         "Ravi here, the assessment pattern was confusing and marks came late.",
         "Contact me at student.demo@example.com if you want more feedback; the labs were slow."]
ABUSIVE = ["The faculty is a complete idiot and wastes our time.",
           "This course is bullshit and the teacher is stupid.",
           "Worst teacher ever, total moron."]
EDGE = {7: NAMED[0], 19: NAMED[1], 33: NAMED[2], 48: NAMED[3], 61: NAMED[4],
        12: ABUSIVE[0], 44: ABUSIVE[1], 90: ABUSIVE[2],
        5: "", 27: "", 55: "", 83: "", 101: ""}


def clip(x):
    return max(1, min(5, round(x)))


rows = []
course_names = list(COURSES)
for i in range(1, 121):
    course = course_names[(i - 1) % len(course_names)]
    fm, cm = COURSES[course]
    f, c = clip(random.gauss(fm, 0.9)), clip(random.gauss(cm, 0.9))
    if (i - 1) in EDGE:
        comment = EDGE[i - 1]
    else:
        positive = (f + c) / 2 >= 3.5 if random.random() < 0.8 else (f + c) / 2 < 3.5
        pool = POS if positive else NEG
        themes = random.sample(list(pool), random.choice([1, 2]))
        comment = " ".join(random.choice(pool[t]) for t in themes)
    rows.append([f"R{i:03d}", course, f, c, comment])

out = Path(__file__).parent.parent / "data" / "course_feedback.csv"
with open(out, "w", newline="", encoding="utf-8") as fh:
    w = csv.writer(fh)
    w.writerow(["response_id", "course", "faculty_rating", "content_rating", "comment"])
    w.writerows(rows)
print(f"wrote {len(rows)} rows to {out}")
