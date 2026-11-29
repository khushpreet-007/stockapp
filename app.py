import os
from flask import Flask, render_template, request
from services import run_intraday_screener

app = Flask(__name__, template_folder="templates")

@app.route("/")
def dashboard():
    market = request.args.get("market", "IN").upper()
    result = run_intraday_screener(market=market, top_n=10)
    return render_template("index.html", data=result, market=market)

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8080))
    app.run(host="0.0.0.0", port=port, debug=True)
