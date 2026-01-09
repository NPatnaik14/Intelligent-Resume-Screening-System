from .extract_text import extract_text_from_pdf
from .preprocess import clean_text
from .vectorize import ResumeVectorizer
from .similarity import calculate_similarity
import pandas as pd

def process_resumes(resume_files, job_description):
    """
    End-to-end pipeline to process resumes and rank them based on JD similarity.
    
    Args:
        resume_files (list): List of file-like objects (PDFs).
        job_description (str): The job description text.
        
    Returns:
        pd.DataFrame: Ranked resumes with scores.
    """
    # 1. Extraction & Preprocessing
    processed_resumes = []
    resume_names = []
    
    for pdf in resume_files:
        raw_text = extract_text_from_pdf(pdf)
        clean_res = clean_text(raw_text)
        processed_resumes.append(clean_res)
        # Handle both file objects (with .name) and paths
        name = getattr(pdf, 'name', f"Resume_{len(resume_names)+1}")
        resume_names.append(name)
        
    clean_jd = clean_text(job_description)
    
    # 2. Vectorization
    # We combine them to ensure same vocabulary/dimension
    all_texts = processed_resumes + [clean_jd]
    vectorizer = ResumeVectorizer()
    all_vectors = vectorizer.get_vectors(all_texts)
    
    # Split back into resumes and JD
    resume_vectors = all_vectors[:-1]
    jd_vector = all_vectors[-1:]
    
    # 3. Similarity Ranking
    scores = calculate_similarity(resume_vectors, jd_vector)
    
    # 4. Results Formatting
    results = pd.DataFrame({
        'Resume Name': resume_names,
        'Similarity Score': scores
    })
    
    # Convert to percentage and sort
    results['Similarity Score'] = (results['Similarity Score'] * 100).round(2)
    results = results.sort_values(by='Similarity Score', ascending=False)
    
    return results
