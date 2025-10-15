# app.py
from flask import Flask, render_template, request
from detector import detect_ai, export_results_csv

app = Flask(__name__)

@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    text_input = ""
    if request.method == "POST":
        text_input = request.form.get("input_text", "")
        if text_input.strip():
            result = detect_ai(text_input)
    return render_template("index.html", result=result, text_input=text_input)

@app.route("/download")
def download_csv():
    path = export_results_csv()
    return app.send_static_file(path)  # optional if you want to allow downloading results

if __name__ == "__main__":
    app.run(debug=True)
