from flask import Flask, render_template, request
import joblib
from preprocess import clean_text

app = Flask(__name__)

model = joblib.load("model/fake_news_model.pkl")
tfidf = joblib.load("model/tfidf_vectorizer.pkl")

@app.route("/", methods=["GET", "POST"])
def index():
    result = ""
    if request.method == "POST":
        news = request.form["news"]
        news = clean_text(news)
        news_vec = tfidf.transform([news])
        prediction = model.predict(news_vec)

        result = "REAL NEWS" if prediction[0] == 1 else "FAKE NEWS"

    return render_template("index.html", result=result)

if __name__ == "__main__":
    app.run(debug=True)
