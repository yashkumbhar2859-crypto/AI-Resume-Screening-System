import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import re

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z ]', '', text)
    return text

def calculate_match(resume, job):
    resume = clean_text(resume)
    job = clean_text(job)
    
    text = [resume, job]
    tfidf = TfidfVectorizer()
    vectors = tfidf.fit_transform(text)
    
    score = cosine_similarity(vectors[0:1], vectors[1:2])
    
    return score[0][0] * 100

st.title("AI Resume Screening System")
resume = st.text_area("Enter Resume Text")
job = st.text_area("Enter Job Description")

skills_list = [
    "python", "sql", "machine learning", "data analysis",
    "deep learning", "excel", "power bi"
]

def skill_match(resume, job):
    resume = resume.lower()
    job = job.lower()
    
    matched = []
    missing = []
    
    for skill in skills_list:
        if skill in job:
            if skill in resume:
                matched.append(skill)
            else:
                missing.append(skill)
    
    return matched, missing
if st.button("Analyze"):
    score = calculate_match(resume, job)
    matched, missing = skill_match(resume, job)

    st.subheader(f"Match Score: {score:.2f}%")

    st.subheader("Matched Skills")
    st.write(", ".join(matched) if matched else "None")

    st.subheader("Missing Skills")
    st.write(", ".join(missing) if missing else "None")