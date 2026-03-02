import pandas as pd
from flask import Flask, request, jsonify, render_template
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
 

# -------------------------------
# LOAD DATASET
# -------------------------------
df = pd.read_csv("ai-medical-chatbot.csv")
df = df[['Description', 'Doctor']]
df.dropna(inplace=True)

# -------------------------------
# TRAIN NLP MODEL
# -------------------------------
vectorizer = TfidfVectorizer(stop_words='english')
X = vectorizer.fit_transform(df['Description'])

print("✅ Medical NLP Model Loaded")

# -------------------------------
# FLASK APP
# -------------------------------
app = Flask(__name__)

@app.route("/")
def home():
    print("✅ Medical AI Chatbot is running!")
    return render_template("index.html")

@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json(force=True)
    user_input = data.get("message", "")

    print("User:", user_input)  # DEBUG LINE

    user_vec = vectorizer.transform([user_input])
    similarity = cosine_similarity(user_vec, X)
    index = similarity.argmax()

    response = df.iloc[index]['Doctor']
    return jsonify({"reply": response})


# -------------------------------
# RUN SERVER
# -------------------------------
if __name__ == "__main__":
    app.run(debug=False)
