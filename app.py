from flask import Flask, render_template, request, redirect, url_for, send_file, session, flash
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from pymongo import MongoClient
from reportlab.pdfgen import canvas
from reportlab.lib.utils import ImageReader
from werkzeug.security import generate_password_hash, check_password_hash
from datetime import datetime
import numpy as np
import json
import os

app = Flask(__name__)
app.secret_key = "plant_secret_key"

# Load CNN Model
model = load_model("plant_model.h5")

# Load Class Names
with open("class_names.json", "r") as f:
    class_names = json.load(f)
# MongoDB Connection
client = MongoClient("mongodb://localhost:27017/")

db = client["plant_disease_db"]

users = db["users"]
predictions = db["predictions"]

UPLOAD_FOLDER = "static/uploads"
REPORT_FOLDER = "reports"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(REPORT_FOLDER, exist_ok=True)

suggestions={
"Pepper bell - Bacterial spot":"Remove infected leaves, improve air circulation and use a copper-based bactericide if required.",
"Pepper bell - healthy":"The plant is healthy. Continue regular watering and monitoring.",
"Potato - Early blight":"Remove infected leaves and apply a recommended fungicide.",
"Potato - Late blight":"Remove infected plants and avoid excess moisture.",
"Potato - healthy":"The plant is healthy. Continue proper irrigation.",
"Tomato Bacterial spot":"Remove infected leaves and avoid overhead watering.",
"Tomato Early blight":"Remove infected leaves and apply fungicide.",
"Tomato Late blight":"Improve drainage and remove infected plants.",
"Tomato Leaf Mold":"Reduce humidity and improve air circulation.",
"Tomato Septoria leaf spot":"Remove infected leaves and use fungicide.",
"Tomato Spider mites Two spotted spider mite":"Use neem oil or insecticidal soap.",
"Tomato Target Spot":"Improve ventilation and remove infected leaves.",
"Tomato Tomato YellowLeaf Curl Virus":"Control whiteflies and remove infected plants.",
"Tomato Tomato mosaic virus":"Remove infected plants and disinfect tools.",
"Tomato healthy":"The plant is healthy. Continue regular care.",
"default":"Maintain proper irrigation, nutrition and inspect plants regularly."
}
@app.route("/")
def home():
    return redirect(url_for("login"))
@app.route("/login", methods=["GET", "POST"])
def login():

    if request.method == "POST":

        username = request.form["username"]
        password = request.form["password"]

        user = users.find_one({"username": username})

        if user and check_password_hash(user["password"], password):
            session["username"] = username
            return redirect(url_for("dashboard"))
        else:
            flash("Invalid Username or Password")

    return render_template("login.html")
@app.route("/register", methods=["GET", "POST"])
def register():

    if request.method == "POST":

        name = request.form["name"]
        email = request.form["email"]
        username = request.form["username"]
        password = request.form["password"]
        confirm_password = request.form["confirm_password"]

        if password != confirm_password:
            flash("Passwords do not match")
            return redirect(url_for("register"))

        if users.find_one({"username": username}):
            flash("Username already exists")
            return redirect(url_for("register"))

        users.insert_one({
            "name": name,
            "email": email,
            "username": username,
            "password": generate_password_hash(password)
        })

        flash("Registration Successful. Please Login")
        return redirect(url_for("login"))

    return render_template("register.html")
@app.route("/dashboard")
def dashboard():

    if "username" not in session:
        return redirect(url_for("login"))

    return render_template(
        "index.html",
        username=session["username"]
    )
@app.route("/predict", methods=["POST"])
def predict():

    if "username" not in session:
        return redirect(url_for("login"))

    if "file" not in request.files:
        flash("Please upload an image.")
        return redirect(url_for("dashboard"))

    file = request.files["file"]

    if file.filename == "":
        flash("Please select an image.")
        return redirect(url_for("dashboard"))

    filepath = os.path.join(UPLOAD_FOLDER, file.filename)
    file.save(filepath)

    # Image Preprocessing
    img = image.load_img(filepath, target_size=(128, 128))
    img_array = image.img_to_array(img)
    img_array = img_array / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # Prediction
    prediction = model.predict(img_array)
    predicted_index = np.argmax(prediction)

    result = class_names[predicted_index]
    result = result.replace("___", " - ").replace("_", " ")

    confidence = round(float(np.max(prediction)) * 100, 2)

    # Suggestion
    if confidence < 60:
        result = "Unknown Leaf"
        suggestion = "Please upload a clearer image or use a supported plant leaf."
    else:
        suggestion = suggestions.get(result, suggestions["default"])

    # Date & Time
    now = datetime.now()
    current_date = now.strftime("%d-%m-%Y")
    current_time = now.strftime("%I:%M %p")

    # Save Prediction in MongoDB
    try:
        result_db = predictions.insert_one({
            "username": session["username"],
            "image_name": file.filename,
            "prediction": result,
            "confidence": confidence,
            "date": current_date,
            "time": current_time
        })
        print("Prediction saved:", result_db.inserted_id)
    except Exception as e:
        print("MongoDB Error:", e)

    # PDF Report
    pdf_name = "Plant_Report.pdf"
    pdf_path = os.path.join(REPORT_FOLDER, pdf_name)

    c = canvas.Canvas(pdf_path)

    c.setFont("Helvetica-Bold", 18)
    c.drawString(120, 800, "Plant Disease Detection Report")

    c.setFont("Helvetica", 12)
    c.drawString(50, 770, f"User : {session['username']}")
    c.drawString(50, 745, f"Image : {file.filename}")
    c.drawString(50, 720, f"Prediction : {result}")
    c.drawString(50, 695, f"Confidence : {confidence}%")
    c.drawString(50, 670, f"Date : {current_date}")
    c.drawString(50, 645, f"Time : {current_time}")

    try:
        c.drawImage(ImageReader(filepath), 50, 430, width=180, height=180)
    except:
        pass

    c.drawString(50, 400, "Suggestion:")

    text = c.beginText(50, 380)
    text.setFont("Helvetica", 11)

    for line in suggestion.split(". "):
        text.textLine(line)

    c.drawText(text)
    c.save()

    return render_template(
        "index.html",
        username=session["username"],
        prediction=result,
        confidence=confidence,
        suggestion=suggestion,
        image_path=filepath,
        pdf_file=pdf_name
    )
@app.route("/download")
def download():

        if "username" not in session:
            return redirect(url_for("login"))

        pdf_path = os.path.join(REPORT_FOLDER, "Plant_Report.pdf")

        return send_file(
            pdf_path,
            as_attachment=True
        )
if __name__ == "__main__":
    app.run(debug=True)