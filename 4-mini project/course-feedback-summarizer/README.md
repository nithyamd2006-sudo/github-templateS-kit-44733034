# AI-17 Course Feedback Summarizer

An AI-powered application that analyzes student course feedback and generates meaningful summaries using Generative AI.

## About Me

**Name:** Nithya Sri  
**Course:** B.E. Computer Science and Engineering

## Project Description

The Course Feedback Summarizer is an AI-based application that helps faculty understand student feedback easily. It analyzes feedback comments, identifies common themes, and generates summaries of strengths, issues, and suggested action points.

## Features

- Upload student feedback using CSV files.
- Preview uploaded feedback data.
- Analyze feedback using Generative AI.
- Identify positive and negative feedback themes.
- Generate strengths and issues.
- Provide action points for the next semester.
- Display theme counts using charts.
- Show student comments with names redacted.
- Support different AI summary prompt versions.

## Technologies Used

- Python
- Streamlit
- Pandas
- Groq API
- Generative AI
- HTML / CSS (Streamlit interface)

## Project Workflow

1. Upload the student feedback CSV file.
2. The application reads and processes the dataset using Pandas.
3. Feedback comments are analyzed using the Groq API.
4. AI identifies common feedback themes.
5. The application generates strengths, issues, and action points.
6. Results are displayed through summaries and charts.

## Dataset Details

The project uses a sample dataset containing 120 synthetic feedback records.

**Dataset Columns:**
- response_id
- course
- faculty_rating
- content_rating
- comment

## Installation and Execution

### Step 1: Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### Step 2: Install Required Libraries

```bash
pip install -r requirements.txt
```

### Step 3: Configure Groq API Key

Create a `.env` file and add:

```env
GROQ_API_KEY=your_api_key
GROQ_MODEL=openai/gpt-oss-120b
```

### Step 4: Run the Application

```bash
streamlit run app.py
```

## Expected Output

The application generates:

- Feedback theme counts
- Strengths
- Issues
- Action points for the next semester
- Verified student feedback quotes

## Future Enhancements

- Support multiple feedback file formats.
- Add course-wise comparison.
- Generate downloadable PDF reports.
- Add faculty performance analytics.
- Improve dashboard visualizations.

## Conclusion

The AI-17 Course Feedback Summarizer reduces the manual effort required to analyze student feedback. It helps faculty identify teaching strengths, understand student concerns, and improve teaching quality through AI-generated insights.
