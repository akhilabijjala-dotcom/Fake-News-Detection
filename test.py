import joblib
from preprocess import clean_text

model = joblib.load("model/fake_news_model.pkl")
tfidf = joblib.load("model/tfidf_vectorizer.pkl")

news = input("Enter News Text: ")

news = clean_text(news)
news_vec = tfidf.transform([news])

prediction = model.predict(news_vec)

if prediction[0] == 1:
    print("🟢 REAL News")
else:
    print("🔴 FAKE News")
