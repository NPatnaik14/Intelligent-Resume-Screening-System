from sklearn.feature_extraction.text import TfidfVectorizer

class ResumeVectorizer:
    """
    Abstracted vectorization class. Currently uses TF-IDF but can be 
    extended to use BERT or other embeddings in the future.
    """
    def __init__(self):
        self.vectorizer = TfidfVectorizer()

    def get_vectors(self, texts):
        """
        Fits and transforms a list of texts into numerical vectors.
        
        Args:
            texts (list): List of preprocessed strings.
            
        Returns:
            sparse matrix: TF-IDF feature matrix.
        """
        return self.vectorizer.fit_transform(texts)
