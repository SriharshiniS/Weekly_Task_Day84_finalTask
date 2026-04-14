# 🚀 Production-Level Recommender System

## 📌 Overview

This project is a **full-scale, production-ready recommendation system** built using Machine Learning and Deep Learning techniques. It simulates how companies like Netflix, Amazon, and Spotify recommend content in real time.

The system includes:

* Model training (Matrix Factorization + Neural Collaborative Filtering)
* Real-time API for recommendations
* User interaction logging
* A/B testing framework
* Streaming simulation
* Dashboard for monitoring

---

## 🎯 Key Features

### 🔹 Recommendation Models

* ✅ Matrix Factorization (from scratch)
* ✅ Neural Collaborative Filtering (TensorFlow/Keras)
* ✅ Embedding layers for users & items

### 🔹 Real-Time System

* ✅ Flask API for live recommendations
* ✅ Batch prediction for scalability
* ✅ Streaming simulation (real-time updates)

### 🔹 Production Enhancements

* ✅ User interaction logging
* ✅ A/B testing (Model comparison)
* ✅ Explainable recommendations ("Why recommended")

### 🔹 Dashboard

* ✅ Streamlit dashboard
* ✅ User activity tracking
* ✅ Top recommended items visualization

---

## 🏗️ Project Architecture

User → API → ML Model → Recommendations
     ↓
   Feature Store
     ↓
   Logging System
     ↓
   A/B Testing
     ↓
   Dashboard

---

## 📁 Project Structure

```
recommender_system/
│
├── data/
│   └── user_item.csv
│
├── model/
│   ├── recommender_model.keras
│   ├── user_map.pkl
│   └── item_map.pkl
│
├── api/
│   └── app.py
│
├── pipeline/
│   ├── train.py
│   ├── predict.py
│   └── utils.py
│
├── logs/
│   └── user_logs.csv
│
├── dashboard/
│   └── streamlit_app.py
│
├── main.py
├── requirements.txt
└── README.md
```

---

## ⚙️ Installation & Setup

### 🔹 1. Clone Repository

```bash
git clone https://github.com/YOUR_USERNAME/recommender-system.git
cd recommender-system
```

### 🔹 2. Install Dependencies

```bash
pip install -r requirements.txt
```

---

## ▶️ Run the Project

### 🔹 Step 1: Train Model

```bash
python main.py
```

✔ Saves model and mappings

---

### 🔹 Step 2: Run API

```bash
python api/app.py
```

👉 API runs at:

```
http://127.0.0.1:5000
```

---

### 🔹 Step 3: Get Recommendations

```
http://127.0.0.1:5000/recommend?user_id=1
```

---

### 🔹 Step 4: Run Dashboard

```bash
streamlit run dashboard/streamlit_app.py
```

---

## 📊 Sample Output

```
Top Recommendations for User 1:

Item 102 → Score: 0.63  
Item 101 → Score: 0.62  
Item 104 → Score: 0.62  
```

---

## 🧠 Machine Learning Approach

### 🔹 Matrix Factorization

* Learns latent features for users & items
* Predicts missing interactions

### 🔹 Neural Collaborative Filtering

* Deep learning-based recommender
* Uses embedding layers
* Captures non-linear relationships

---

## 🔁 A/B Testing

* Randomly assigns users to Model A or Model B
* Logs performance for comparison
* Helps optimize recommendation strategy

---

## 📈 User Interaction Logging

Tracks:

* User ID
* Item ID
* Action (recommended/clicked)
* Timestamp

Used for:

* Model improvement
* Analytics
* Personalization

---

## 🔍 Explainable Recommendations

Each recommendation includes:

* Score
* Reason:

  > "Based on similar users & preferences"

---

## 🚀 Deployment Options

### 🔹 Option 1: Render (Easy)

* Deploy Flask API
* Free hosting available

### 🔹 Option 2: Docker (Professional)

```bash
docker build -t recommender .
docker run -p 5000:5000 recommender
```

---

## ⚡ Performance Optimizations

* Batch predictions
* Embedding-based computation
* Lightweight model storage
* Scalable API design

---

## 🧪 Future Improvements

* 🔥 Kafka real-time streaming
* 🔥 Reinforcement Learning recommender
* 🔥 Graph-based recommendation (Neo4j)
* 🔥 Personalized homepage UI
* 🔥 Recommendation chatbot

---

## 💼 Resume Description (Use This)

**Production-Level Recommender System**

* Built an end-to-end recommendation system using Matrix Factorization and Neural Collaborative Filtering
* Developed real-time recommendation API using Flask
* Implemented A/B testing and user interaction logging
* Created dashboard using Streamlit for monitoring user behavior
* Designed scalable architecture simulating real-world ML systems

---

## 🛠️ Tech Stack

* Python
* TensorFlow / Keras
* Flask
* Streamlit
* NumPy / Pandas

---

## 👨‍💻 Author

Sriharshini Subramanian

---

## ⭐ If you like this project, give it a star!
