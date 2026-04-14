from flask import Flask, request, jsonify
import tensorflow as tf
import pickle
import numpy as np
from pipeline.utils import log_interaction

app = Flask(__name__)

# Load model
model = tf.keras.models.load_model("model/recommender_model.keras", compile=False)

# Load mappings
user_map = pickle.load(open("model/user_map.pkl", "rb"))
item_map = pickle.load(open("model/item_map.pkl", "rb"))

reverse_item_map = {v:k for k,v in item_map.items()}

@app.route("/")
def home():
    return "Recommender API Running 🚀"

@app.route("/recommend", methods=["GET"])
def recommend():
    user_id = int(request.args.get("user_id"))

    if user_id not in user_map:
        return jsonify({"error": "User not found"})

    user_idx = user_map[user_id]

    items = list(item_map.values())
    users = [user_idx] * len(items)

    preds = model.predict([np.array(users), np.array(items)], verbose=0)

    top_items = np.argsort(preds.flatten())[-5:][::-1]

    recommendations = []
    for i in top_items:
        item_id = reverse_item_map[i]
        score = float(preds[i])

        # Log interaction
        log_interaction(user_id, item_id, "recommended")

        recommendations.append({
            "item": item_id,
            "score": score,
            "reason": "Based on similar users & preferences"
        })

    return jsonify(recommendations)

if __name__ == "__main__":
    app.run(debug=True)