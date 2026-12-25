from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# Load model
model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

# Our document collection
documents = [
    "Java is a popular programming language.",
    "Python is widely used in artificial intelligence.",
    "Spring Boot is used to build Java backend applications.",
    "Machine learning helps computers learn from data.",
    "React is a JavaScript library for building user interfaces.",
    "Deep learning is a subset of machine learning.",
    "SQL is used to manage relational databases.",
    "Neural networks are inspired by the human brain."
]

# Convert documents into embeddings
document_embeddings = model.encode(documents)

def semantic_search(query, top_k=3):
    # Convert query into embedding
    query_embedding = model.encode([query])

    # Calculate similarities
    scores = cosine_similarity(
        query_embedding,
        document_embeddings
    )[0]

    # Get highest scoring document indices
    ranked_indices = scores.argsort()[::-1][:top_k]

    print("\nSearch Query:", query)
    print("\nTop Results:\n")

    for index in ranked_indices:
        print("Document:", documents[index])
        print("Similarity:", round(float(scores[index]), 4))
        print()


while True:
    query = input("Enter search query (exit to stop): ")
    if query.lower() == "exit":
        break
    semantic_search(query)
