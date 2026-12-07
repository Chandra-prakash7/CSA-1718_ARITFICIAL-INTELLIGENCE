import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

ratings = np.array([
    [5, 4, 0, 0],
    [4, 5, 0, 0],
    [0, 0, 5, 4],
    [0, 0, 4, 5]
])

similarity = cosine_similarity(ratings)
user = 0

scores = similarity[user] @ ratings
scores[ratings[user] > 0] = 0

print("Recommended Item:", np.argmax(scores) + 1)