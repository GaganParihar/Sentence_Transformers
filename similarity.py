from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

sentences = [
    "I love programming",
    "I enjoy writing code",
    "I love eating pizza",
    "Python is a programming language"
]

embeddings = model.encode(sentences)
similarity_matrix = cosine_similarity(embeddings)

print("Similarity Matrix:\n")
for i in range(len(sentences)):
    for j in range(len(sentences)):
        print(
            round(similarity_matrix[i][j], 3),
            end=" "
        )
    print()
