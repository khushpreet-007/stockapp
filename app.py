import os
from flask import Flask, render_template, request, jsonify
from services import run_intraday_screener, handle_emergency_chat

app = Flask(__name__, template_folder="templates")

AVAILABLE_MODELS = [
    ("gemini-4-argon", "Gemini 4 Argon (Default)"),
    ("gemini-4-carbon", "Gemini 4 Carbon (Deep Reasoning)"),
    ("gemini-4-neon", "Gemini 4 Neon (Fast Frontier)"),
    ("gemini-4-hydrogen", "Gemini 4 Hydrogen (High-Speed / Fallback)"),
]

VALID_MODEL_IDS = {m[0] for m in AVAILABLE_MODELS}
DEFAULT_MODEL = "gemini-4-argon"


@app.route("/", methods=["GET", "POST"])
def dashboard():
    market = "IN"
    selected_model = DEFAULT_MODEL
    result = None

    if request.method == "POST":
        market = request.form.get("market", "IN").strip().upper()
        if market not in ("IN", "US"):
            market = "IN"

        req_model = request.form.get("model_name", DEFAULT_MODEL).strip().lower()
        selected_model = req_model if req_model in VALID_MODEL_IDS else DEFAULT_MODEL

        result = run_intraday_screener(
            market=market,
            model_name=selected_model,
            top_n=12,
        )

    return render_template(
        "index.html",
        data=result,
        market=market,
        selected_model=selected_model,
        models=AVAILABLE_MODELS,
    )


@app.route("/chat", methods=["POST"])
def emergency_chat():
    payload = request.get_json(force=True, silent=True) or {}
    question = str(payload.get("question", "")).strip()
    market = str(payload.get("market", "IN")).strip().upper()
    if market not in ("IN", "US"):
        market = "IN"

    req_model = str(payload.get("model_name", DEFAULT_MODEL)).strip().lower()
    model_name = req_model if req_model in VALID_MODEL_IDS else DEFAULT_MODEL

    if not question:
        return jsonify({"error": "Please enter your question."}), 400

    res = handle_emergency_chat(question, market=market, model_name=model_name)
    return jsonify(res)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8080))
    app.run(host="0.0.0.0", port=port, debug=True)
