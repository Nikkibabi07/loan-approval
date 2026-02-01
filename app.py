from flask import Flask, render_template, request, redirect, url_for
import numpy as np
import pickle

app = Flask(__name__)

model = pickle.load(open("loan_model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

@app.route("/", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        if request.form["username"] == "NIKITHA" and request.form["password"] == "nikki07":
            return redirect(url_for("predict"))
        else:
            return render_template("login.html", error="Invalid Credentials")
    return render_template("login.html")

@app.route("/predict", methods=["GET", "POST"])
def predict():
    if request.method == "POST":
        data = [
            int(request.form["dependents"]),
            int(request.form["education"]),
            int(request.form["self_employed"]),
            float(request.form["income"]),
            float(request.form["loan_amount"]),
            int(request.form["loan_term"]),
            int(request.form["cibil"]),
            float(request.form["residential"]),
            float(request.form["commercial"]),
            float(request.form["luxury"]),
            float(request.form["bank"])
        ]

        data_scaled = scaler.transform([data])
        prediction = model.predict(data_scaled)

        result = "LOAN APPROVED ✅" if prediction[0] == 1 else "LOAN REJECTED ❌"
        return render_template("result.html", result=result)

    return render_template("predict.html")

if __name__ == "__main__":
    app.run(debug=True)
