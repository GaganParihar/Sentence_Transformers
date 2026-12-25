from sentence_transformers import SentenceTransformer

# Load pretrained embedding model
model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

sentences = [
    "I love programming",
    "I enjoy writing code",
    "Machine learning is interesting",
    "I like artificial intelligence",
    "I hate waiting"
]

# Generate sentence embeddings
embeddings = model.encode(sentences)
print("Embeddings shape:", embeddings.shape)

for sentence, embedding in zip(sentences, embeddings):
    print("\nSentence:", sentence)
    print("Vector dimensions:", len(embedding))
    print("First five values:", embedding[:5])