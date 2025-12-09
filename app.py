from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
import pickle
import os

app = Flask(__name__)

# --------- File paths (place files in same folder or update paths) ----------
MODEL_PATH = "youth.pkl"
COUNTRY_ENCODER_PATH = "country_encoder.pkl"
CODE_ENCODER_PATH = "countrycode_encoder.pkl"
CSV_PATH = "youth_unemployment_global.csv" 
countries = pickle.load(open("country_list.pkl", "rb"))
countrycodes = pickle.load(open("countrycode_list.pkl", "rb"))
  # your dataset CSV used in training

# --------- Load model and encoders ----------
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")
if not os.path.exists(COUNTRY_ENCODER_PATH):
    raise FileNotFoundError(f"Country encoder not found: {COUNTRY_ENCODER_PATH}")
if not os.path.exists(CODE_ENCODER_PATH):
    raise FileNotFoundError(f"CountryCode encoder not found: {CODE_ENCODER_PATH}")
if not os.path.exists(CSV_PATH):
    raise FileNotFoundError(f"CSV dataset not found: {CSV_PATH}")

model = pickle.load(open(MODEL_PATH, "rb"))
country_encoder = pickle.load(open(COUNTRY_ENCODER_PATH, "rb"))
code_encoder = pickle.load(open(CODE_ENCODER_PATH, "rb"))

# --------- Load CSV to build Country -> CountryCode mapping and lists ----------
df = pd.read_csv(CSV_PATH, usecols=["Country", "CountryCode", "Year", "YouthUnemployment"])

# Keep original string values (the CSV should contain the textual country and countrycode)
# Build mapping: country -> sorted unique list of codes
mapping = df.groupby("Country")["CountryCode"].unique().apply(lambda arr: sorted([str(x) for x in arr if pd.notna(x)])).to_dict()

# lists for dropdowns
countries = sorted(mapping.keys())
all_countrycodes = sorted(df["CountryCode"].dropna().unique().astype(str).tolist())

# ---------- Routes ----------
@app.route("/")
def index():
    return render_template("index.html", countries=countries, countrycodes=all_countrycodes)

@app.route("/get_country_codes", methods=["POST"])
def get_country_codes():
    req = request.get_json(force=True)
    country = req.get("country")
    codes = mapping.get(country, [])
    return jsonify(codes)

@app.route("/predict", methods=["POST"])
def predict():
    try:
        country = request.form.get("country")
        countrycode = request.form.get("countrycode")
        year_raw = request.form.get("year")

        # basic validation
        if not country or not countrycode or not year_raw:
            return render_template("result.html", error="Please select Country, Country Code and Year.")

        try:
            year = float(year_raw)
        except ValueError:
            return render_template("result.html", error="Year must be numeric (e.g. 2024).")

        # Ensure the chosen country & code are among encoder classes
        # If they are not in encoder classes, let user know (avoid silent failure)
        if country not in getattr(country_encoder, "classes_", []):
            return render_template("result.html", error=f"Country '{country}' not known to encoder. Please choose from dropdown.")
        if countrycode not in getattr(code_encoder, "classes_", []):
            return render_template("result.html", error=f"CountryCode '{countrycode}' not known to encoder. Please choose from dropdown.")

        # Encode categorical values the same way as training
        country_enc = int(country_encoder.transform([country])[0])
        code_enc = int(code_encoder.transform([countrycode])[0])

        # Build feature vector in the same order you trained on: [Country_enc, CountryCode_enc, Year]
        X = np.array([[country_enc, code_enc, year]])

        # Predict
        pred = model.predict(X)[0]
        pred_val = float(pred)

        return render_template("result.html",
                               country=country,
                               countrycode=countrycode,
                               year=year,
                               unemployment=round(pred_val, 3))
    except Exception as e:
        # Return stack trace for debugging (remove in production)
        import traceback
        tb = traceback.format_exc()
        return render_template("result.html", error=str(e), traceback=tb)

if __name__ == "__main__":
    app.run(debug=True)
