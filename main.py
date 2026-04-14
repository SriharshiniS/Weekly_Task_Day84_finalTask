# -----------------------------
# IMPORTS
# -----------------------------
import os
import pickle
import numpy as np

from pipeline.data_pipeline import load_data, encode, create_matrix
from models.neural_cf_tf import build_model
from models.matrix_factorization import MatrixFactorization
from pipeline.streaming import simulate_stream

# -----------------------------
# CREATE MODEL FOLDER (FIX)
# -----------------------------
os.makedirs("model", exist_ok=True)

# -----------------------------
# LOAD DATA
# -----------------------------
df = load_data("data/interactions.csv")

# -----------------------------
# ENCODE USERS & ITEMS
# -----------------------------
df, user_map, item_map = encode(df)

# -----------------------------
# CREATE USER-ITEM MATRIX
# -----------------------------
R = create_matrix(df, len(user_map), len(item_map))

# -----------------------------
# 1. MATRIX FACTORIZATION
# -----------------------------
mf = MatrixFactorization(R)
mf.train()
mf_preds = mf.predict()

print("Matrix Factorization Done")

# -----------------------------
# 2. NEURAL CF (TensorFlow)
# -----------------------------
model = build_model(len(user_map), len(item_map))

model.fit(
    [df["user"], df["item"]],
    df["rating"] / 5.0,
    epochs=5,
    batch_size=4,
    verbose=1
)

print("Neural CF Done")

# -----------------------------
# SAVE MODEL + MAPPINGS (FIXED)
# -----------------------------
model.save("model/recommender_model.keras")

with open("model/user_map.pkl", "wb") as f:
    pickle.dump(user_map, f)

with open("model/item_map.pkl", "wb") as f:
    pickle.dump(item_map, f)

print("Model + mappings saved ✅")

# -----------------------------
# RECOMMENDATION FUNCTION
# -----------------------------
def recommend(user_id, top_k=3):
    if user_id not in user_map:
        print("User not found")
        return

    user_idx = user_map[user_id]

    items = np.array(list(item_map.values()))
    users = np.full(len(items), user_idx)

    preds = model.predict([users, items], verbose=0)

    top_items = preds.flatten().argsort()[-top_k:][::-1]

    reverse_map = {v: k for k, v in item_map.items()}

    print(f"\nTop {top_k} recommendations for User {user_id}:")
    for i in top_items:
        print(f"Item {reverse_map[i]} Score: {preds[i][0]:.3f}")

# -----------------------------
# TEST RECOMMENDATION
# -----------------------------
recommend(1)

# -----------------------------
# STREAMING SIMULATION
# -----------------------------
new_data = {
    "user_id": 1,
    "item_id": 105,
    "rating": 5,
    "timestamp": 1710010000,
    "user": user_map[1],
    "item": item_map[105]
}

df = simulate_stream(df, new_data)

print("\nStreaming update done")

# -----------------------------
# FINAL STATUS
# -----------------------------
print("\nSYSTEM READY 🚀")