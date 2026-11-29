import os
from flask import Flask, render_template, request
from app.services import run_intraday_screener

app = Flask(__name__, template_folder="app/templates")

@app.route("/")
def dashboard():
    market = request.args.get("market", "IN").upper()
    stocks = run_intraday_screener(market=market, top_n=8)
    return render_template("index.html", stocks=stocks, market=market)

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8080))
    app.run(host="0.0.0.0", port=port, debug=True)