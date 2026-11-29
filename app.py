import os
from flask import Flask, render_template, request
from services import run_intraday_screener

app = Flask(__name__, template_folder="templates")

AVAILABLE_MODELS = [
    ("gemini-4-argon", "Gemini 4 Argon (Default)"),
    ("gemini-4-carbon", "Gemini 4 Carbon"),
    ("gemini-4-neon", "Gemini 4 Neon"),
    ("gemini-4-hydrogen", "Gemini 4 Hydrogen"),
]

@app.route("/", methods=["GET", "POST"])
def dashboard():
    market = "IN"
    selected_model = "gemini-4-argon"
    result = None

    # Only run heavy stock scanning + Gemini AI when user clicks Submit
    if request.method == "POST":
        market = request.form.get("market", "IN").upper()
        selected_model = request.form.get("model_name", "gemini-4-argon")
        result = run_intraday_screener(market=market, model_name=selected_model, top_n=12)

    return render_template(
        "index.html",
        data=result,
        market=market,
        selected_model=selected_model,
        models=AVAILABLE_MODELS
    )

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8080))
    app.run(host="0.0.0.0", port=port, debug=True)