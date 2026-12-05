import streamlit as st
import pytesseract
from PIL import Image
import pandas as pd
import requests
import re
import math
from difflib import get_close_matches

st.set_page_config(page_title="Punters Challenge Predictor", layout="centered")
st.title("⚽ Punters Challenge Predictor")
st.write("Upload screenshots, tweak misread teams/odds, and adjust model weights.")

# --- SIDEBAR / EXPANDER CONTROLS ---
with st.expander("⚙️ Model Weight & Goal Settings", expanded=True):
    odds_weight = st.slider(
        "Hollywoodbets Odds Weight (%)",
        min_value=0,
        max_value=100,
        value=65,
        step=5,
        help="Remaining percentage automatically goes to ESPN season form."
    )
    form_weight = 100 - odds_weight
    st.caption(f"Current Split: **{odds_weight}% Market Odds** / **{form_weight}% Season Form**")

    goal_factor = st.slider(
        "Expected Goals Multiplier",
        min_value=0.7,
        max_value=1.4,
        value=1.0,
        step=0.05,
        help="Increase if you expect a high-scoring weekend; decrease for tight games."
    )

# --- ESPN PUBLIC API ENDPOINTS ---
LEAGUE_ENDPOINTS = {
    "Premier League": "https://espn.com",
    "Championship": "https://espn.com",
    "Bundesliga": "https://espn.com",
    "LaLiga": "https://espn.com",
    "Serie A": "https://espn.com",
    "Ligue 1": "https://espn.com",
}

@st.cache_data(ttl=3600)
def fetch_espn_data():
    """Fetches current fixtures and team win-draw-loss records from ESPN."""
    espn_matches = {}
    for league, url in LEAGUE_ENDPOINTS.items():
        try:
            res = requests.get(url, timeout=10).json()
            for event in res.get("events", []):
                comp = event["competitions"][0]
                competitors = comp["competitors"]
                home = next(c for c in competitors if c["homeAway"] == "home")
                away = next(c for c in competitors if c["homeAway"] == "away")

                home_name = home["team"]["shortDisplayName"].upper()
                home_rec = home.get("records", [{}])[0].get("summary", "0-0-0")
                away_rec = away.get("records", [{}])[0].get("summary", "0-0-0")

                espn_matches[home_name] = {
                    "League": league,
                    "Home Record": home_rec,
                    "Away Record": away_rec,
                }
        except Exception:
            continue
    return espn_matches

def calculate_form_win_pct(record_str):
    """Converts 'W-D-L' string into a points-per-game percentage."""
    try:
        w, d, l = map(int, record_str.split("-"))
        total_games = w + d + l
        if total_games == 0:
            return 50.0
        pts = (w * 3) + d
        return (pts / (total_games * 3)) * 100
    except Exception:
        return 50.0

def poisson_prob(k, lamb):
    """Calculates Poisson probability of k goals given expected goals lambda."""
    return (lamb ** k) * math.exp(-lamb) / math.factorial(k)

def predict_scorelines(home_strength, away_strength, g_factor=1.0):
    """Calculates top 2 scorelines and winning margin via Poisson distribution."""
    total = home_strength + away_strength
    h_share = home_strength / total if total > 0 else 0.55
    a_share = away_strength / total if total > 0 else 0.45

    home_xg = max(0.30, min(4.0, h_share * 2.85 * g_factor))
    away_xg = max(0.20, min(3.5, a_share * 2.65 * g_factor))

    scores = []
    for h_goals in range(6):
        for a_goals in range(6):
            prob = poisson_prob(h_goals, home_xg) * poisson_prob(a_goals, away_xg)
            scores.append((h_goals, a_goals, prob))

    scores.sort(key=lambda x: x[2], reverse=True)
    top1, top2 = scores[0], scores[1]

    diff = abs(top1[0] - top1[1])
    if top1[0] == top1[1]:
        margin = "Draw"
    elif diff == 1:
        margin = "Win by 1"
    elif diff == 2:
        margin = "Win by 2"
    else:
        margin = "Win by 3+"

    return f"{top1[0]}-{top1[1]} ({round(top1[2]*100, 1)}%)", f"{top2[0]}-{top2[1]}", margin

def extract_matches_from_image(image):
    raw_text = pytesseract.image_to_string(image)
    cleaned_text = re.sub(r'\s+', ' ', raw_text)
    pattern = r'([A-Z\s]{3,25})\s*\((\d+\.\d+)\)\s*vs\s*([A-Z\s]{3,25})\s*\((\d+\.\d+)\)'
    return re.findall(pattern, cleaned_text)

# --- FILE UPLOAD & EDITABLE TABLE ---
uploaded_files = st.file_uploader(
    "1. Upload Punters Challenge Screenshots",
    type=["png", "jpg", "jpeg"],
    accept_multiple_files=True
)

if uploaded_files:
    raw_rows = []
    for file in uploaded_files:
        img = Image.open(file)
        matches = extract_matches_from_image(img)
        for home, h_odds, away, a_odds in matches:
            raw_rows.append({
                "Home Team": home.strip(),
                "Home Odds": float(h_odds),
                "Away Team": away.strip(),
                "Away Odds": float(a_odds),
            })

    if raw_rows:
        st.subheader("2. Review & Fix OCR Text (Tap any cell to edit)")
        edited_df = st.data_editor(
            pd.DataFrame(raw_rows),
            num_rows="dynamic",
            use_container_width=True,
            key="ocr_editor"
        )

        # --- RUN PREDICTIONS ON EDITED DATA ---
        espn_data = fetch_espn_data()
        espn_teams = list(espn_data.keys())
        final_predictions = []

        w_odds = odds_weight / 100.0
        w_form = form_weight / 100.0

        for _, row in edited_df.iterrows():
            home_clean = str(row["Home Team"]).upper().strip()
            away_clean = str(row["Away Team"]).upper().strip()
            h_odds = float(row["Home Odds"])
            a_odds = float(row["Away Odds"])

            hb_home_prob = (1 / (h_odds + 1)) * 100
            hb_away_prob = (1 / (a_odds + 1)) * 100

            matched_team = get_close_matches(home_clean, espn_teams, n=1, cutoff=0.5)
            if matched_team:
                info = espn_data[matched_team[0]]
                h_form = calculate_form_win_pct(info["Home Record"])
                a_form = calculate_form_win_pct(info["Away Record"])
                form_str = f"{info['Home Record']} / {info['Away Record']}"

                model_home = (hb_home_prob * w_odds) + (h_form * w_form)
                model_away = (hb_away_prob * w_odds) + (a_form * w_form)
            else:
                form_str = "Not found"
                model_home = hb_home_prob
                model_away = hb_away_prob

            pick = home_clean if model_home >= model_away else away_clean
            top_score, alt_score, margin = predict_scorelines(model_home, model_away, goal_factor)

            final_predictions.append({
                "Fixture": f"{home_clean} vs {away_clean}",
                "Form (H / A)": form_str,
                "Pick": pick,
                "Margin": margin,
                "Top Score": top_score,
                "Alt": alt_score
            })

        st.subheader("3. Final Punters Challenge Picks")
        results_df = pd.DataFrame(final_predictions)
        st.dataframe(results_df, use_container_width=True)

        csv = results_df.to_csv(index=False).encode('utf-8')
        st.download_button("Download Picks CSV", csv, "punters_picks.csv", "text/csv")
    else:
        st.warning("No matches detected. Try cropping closer to the team names and odds.")
