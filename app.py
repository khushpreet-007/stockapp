import os
from flask import Flask, render_template, request, jsonify
from services import run_intraday_screener, handle_emergency_chat

app = Flask(__name__, template_folder="templates")

AVAILABLE_MODELS = [
    ("gemini-4-argon", "Gemini 4 Argon (Default)"),
    ("gemini-4-carbon", "Gemini 4 Carbon"),
    ("gemini-4-neon", "Gemini 4 Neon"),
    ("gemini-4-hydrogen", "Gemini 4 Hydrogen (Free Default)"),
]

@app.route("/", methods=["GET", "POST"])
def dashboard():
    market = "IN"
    selected_model = "gemini-4-argon"
    result = None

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

@app.route("/chat", methods=["POST"])
def emergency_chat():
    payload = request.get_json(force=True)
    question = payload.get("question", "").strip()
    market = payload.get("market", "IN")
    model_name = payload.get("model_name", "gemini-4-argon")

    if not question:
        return jsonify({"error": "Please enter your question."}), 400

    res = handle_emergency_chat(question, market=market, model_name=model_name)
    return jsonify(res)

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8080))
    app.run(host="0.0.0.0", port=port, debug=True)