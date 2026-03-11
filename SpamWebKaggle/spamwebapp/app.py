from flask import Flask, render_template, request
import joblib
import pandas as pd

app = Flask(__name__)

# Load trained model and vectorizer
model = joblib.load("model.pkl")
vectorizer = joblib.load("vectorizer.pkl")


@app.route('/')
def home():
    return render_template("index.html")


@app.route('/predict_csv', methods=['POST'])
def predict_csv():
    try:
        file = request.files['file']

        if file.filename == '':
            return "No file selected"

        # Read CSV file
        df = pd.read_csv(file, encoding='latin1')

        # Check if required column exists
        if 'v2' not in df.columns:
            return "Error: CSV must contain 'v2' column"

        # Extract messages
        messages = df['v2']

        # Convert text to vectors
        vectors = vectorizer.transform(messages)

        # Predict
        predictions = model.predict(vectors)

        # Add prediction column
        df['Prediction'] = predictions
        df['Prediction'] = df['Prediction'].map({
            1: "Spam ❌",
            0: "Not Spam ✅"
        })

        # Show result as HTML table
        return df.to_html(classes='table table-striped')

    except Exception as e:
        return f"Error occurred: {str(e)}"


if __name__ == "__main__":
    app.run(debug=True)