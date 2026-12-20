from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

class SemanticCache:
    def __init__(self, threshold=0.45):
        self.threshold=threshold; self.questions=[]; self.answers=[]; self.vectorizer=None; self.matrix=None
    def add(self, question, answer):
        self.questions.append(question); self.answers.append(answer)
        self.vectorizer=TfidfVectorizer(stop_words="english")
        self.matrix=self.vectorizer.fit_transform(self.questions)
    def get(self, question):
        if not self.questions: return None
        q=self.vectorizer.transform([question])
        scores=cosine_similarity(q,self.matrix)[0]
        best=int(scores.argmax())
        if scores[best]>=self.threshold:
            return {"hit":True,"matched_question":self.questions[best],"answer":self.answers[best],"similarity":round(float(scores[best]),4)}
        return {"hit":False,"best_similarity":round(float(scores[best]),4)}
