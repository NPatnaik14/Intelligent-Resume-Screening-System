from sklearn.metrics.pairwise import cosine_similarity

def calculate_similarity(resume_vectors, jd_vector):
    """
    Computes cosine similarity between resume vectors and the job description vector.
    
    Args:
        resume_vectors: Feature matrix of resumes.
        jd_vector: Feature vector of the job description.
        
    Returns:
        list: Similarity scores for each resume.
    """
    # jd_vector is typically the last row if we fit_transform on [resumes + jd]
    # or it's a separate vector. To keep it simple, we assume they are from the same fit.
    scores = cosine_similarity(resume_vectors, jd_vector)
    return scores.flatten()
