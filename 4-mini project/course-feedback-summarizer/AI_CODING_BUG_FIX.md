# AI Coding – Bug Identification and Fix

## Project
AI-17 Course Feedback Summarizer

## Programming Language
Python

## Bug Identified
Incorrect environment variable configuration for the default Groq model.

## Original Code (Before Fix)

```python
DEFAULT_MODEL = os.getenv("GROQ_model="openai/gpt-oss-120b"")
```

## Problem
The quotation marks and environment variable syntax were incorrect. This could cause a Python syntax error.

## Corrected Code (After Fix)

```python
DEFAULT_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
```

## Explanation
The corrected code uses the proper os.getenv() syntax.

- GROQ_MODEL is the environment variable.
- openai/gpt-oss-120b is the default model.
- The application can use the configured model or fall back to the default.

## Testing
The updated application was deployed through Streamlit Community Cloud.

The application opened successfully, loaded sample feedback data, and generated an AI-based feedback summary.

## Learning Outcome
I learned how to identify Python syntax errors, correct environment variable configuration, and test an updated application after deployment.
