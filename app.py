import streamlit as st
import pytesseract
from PIL import Image, ImageOps
import pandas as pd
import requests
import re
import math
from difflib import get_close_matches

st.set_page_config(page_title="Punters Challenge Predictor", layout="centered")
st.title("⚽ Punters Challenge Predictor")
st.write("Upload screenshots, tweak misread teams/odds, and spot Banker picks with H2H stats.")

with st.expander("⚙️ Model Weight & Goal Settings", expanded=False):
    odds_weight = st.slider(
        "Hollywoodbets Odds Weight (%)",
        min_value=0,
        max_value=100,
        value=65,
        step=5
    )
    form_weight = 100 - odds_weight
    st.caption(f"Current Split: **{odds_weight}% Market Odds** / **{form_weight}% Season Form**")

    goal_factor = st.slider(
        "Expected Goals Multiplier",
        min_value=0.7,
        max_value=1.4,
        value=1.0,
        step=0.05
    )

# --- LIVE APIS (NO PAID KEYS REQUIRED) ---
ESPN_HOST = "site.api." + "espn.com"
ESPN_PATH = "apis/site/v2/sports/soccer"
LEAGUE_CODES = ["eng.1", "eng.2", "ger.1", "esp.1", "ita.1", "fra.1"]

TSDB_HOST = "www." + "thesportsdb.com"
TSDB_PATH = "api/v1/json/3/searchevents.php"

@st.cache_data(ttl=3600)
def fetch_espn_data():
    """Fetches live fixtures, event IDs, and W-D-L records from ESPN."""
    espn_matches = {}
    for code in LEAGUE_CODES:
        url = f"https://{ESPN_HOST}/{ESPN_PATH}/{code}/scoreboard"
        try:
            res = requests.get(url, timeout=10).json()
            for event in res.get("events", []):
                event_id = event.get("id")
                comp = event["competitions"][0]
                competitors = comp["competitors"]
                home = next(c for c in competitors if c["homeAway"] == "home")
                away = next(c for c in competitors if c["homeAway"] == "away")

                home_name = home["team"]["shortDisplayName"].upper()
                home_full = home["team"]["displayName"].upper()
                home_id = home["team"]["id"]
                home_rec = home.get("records", [{}])[0].get("summary", "0-0-0")
                away_rec = away.get("records", [{}])[0].get("summary", "0-0-0")

                record_info = {
                    "Home Record": home_rec,
                    "Away Record": away_rec,
                    "Event ID": event_id,
                    "League Code": code,
                    "Home ID": home_id,
                }
                espn_matches[home_name] = record_info
                espn_matches[home_full] = record_info
        except Exception:
            continue
    return espn_matches


@st.cache_data(ttl=86400)
def fetch_espn_h2h(league_code, event_id, home_id):
    """Fetches real head-to-head results from ESPN's match summary endpoint."""
    if not league_code or not event_id:
        return "No H2H history", 0.0

    url = f"https://{ESPN_HOST}/{ESPN_PATH}/{league_code}/summary?event={event_id}"
    try:
        res = requests.get(url, timeout=8).json()
        h2h_groups = res.get("headToHeadGames", [])
        past_events = []
        for grp in h2h_groups:
            past_events.extend(grp.get("events", []))

        if not past_events:
            return "No H2H history", 0.0

        recent = past_events[:5]
        h_wins, draws, a_wins, total_goals = 0, 0, 0, 0

        for ev in recent:
            comps = ev.get("competitors", [])
            if len(comps) < 2:
                continue
            c1, c2 = comps[0], comps[1]
            s1, s2 = int(c1.get("score", 0)), int(c2.get("score", 0))
            total_goals += (s1 + s2)

            if s1 == s2:
                draws += 1
            elif (c1.get("id") == home_id and s1 > s2) or (c2.get("id") == home_id and s2 > s1):
                h_wins += 1
            else:
                a_wins += 1

        count = h_wins + draws + a_wins
        if count == 0:
            return "No H2H history", 0.0

        avg_goals = round(total_goals / count, 1)
        h2h_edge = ((h_wins - a_wins) / count) * 5.0
        return f"{h_wins}W-{draws}D-{a_wins}L ({avg_goals}g)", h2h_edge
    except Exception:
        return "No H2H history", 0.0


    completed = []
    seen_ids = set()
    for ev in events:
        eid = ev.get("idEvent")
        if eid in seen_ids:
            continue
        seen_ids.add(eid)
        if ev.get("strSport") == "Soccer" and ev.get("intHomeScore") is not None and ev.get("intAwayScore") is not None:
            completed.append(ev)

    if not completed:
        return "No H2H history", 0.0

    completed.sort(key=lambda x: x.get("dateEvent", ""), reverse=True)
    recent = completed[:5]

    h_wins, draws, a_wins, total_goals = 0, 0, 0, 0
    h_key = h_query.replace("_", " ").lower()[:6]

    for ev in recent:
        hs = int(ev["intHomeScore"])
        as_ = int(ev["intAwayScore"])
        total_goals += (hs + as_)
        ev_home = ev.get("strHomeTeam", "").lower()

        if hs == as_:
            draws += 1
        elif (h_key in ev_home and hs > as_) or (h_key not in ev_home and as_ > hs):
            h_wins += 1
        else:
            a_wins += 1

    avg_goals = round(total_goals / len(recent), 1)
    h2h_edge = ((h_wins - a_wins) / len(recent)) * 5.0
    summary = f"{h_wins}W-{draws}D-{a_wins}L ({avg_goals}g)"
    return summary, h2h_edge

def calculate_form_win_pct(record_str):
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
    return (lamb ** k) * math.exp(-lamb) / math.factorial(k)

def predict_scorelines(home_name, away_name, home_strength, away_strength, g_factor=1.0):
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
    top_prob_pct = round(max(home_strength, away_strength), 1)

    if top1[0] == top1[1]:
        pick = "DRAW"
        margin = "Draw"
        confidence = "🔴 Toss-Up"
    elif top1[0] > top1[1]:
        pick = home_name
        margin = f"Win by {diff}" if diff < 3 else "Win by 3+"
        if top_prob_pct >= 65 and diff >= 2:
            confidence = "🟢 Banker"
        elif top_prob_pct >= 52:
            confidence = "🟡 Lean"
        else:
            confidence = "🔴 Toss-Up"
    else:
        pick = away_name
        margin = f"Win by {diff}" if diff < 3 else "Win by 3+"
        if top_prob_pct >= 65 and diff >= 2:
            confidence = "🟢 Banker"
        elif top_prob_pct >= 52:
            confidence = "🟡 Lean"
        else:
            confidence = "🔴 Toss-Up"

    return pick, confidence, f"{top1[0]}-{top1[1]} ({round(top1[2]*100, 1)}%)", f"{top2[0]}-{top2[1]}", margin

def normalize_odds(odds_str):
    val = float(odds_str.replace(",", "."))
    if val >= 20:
        val = val / 100.0
    return round(val, 2)

def clean_team_name(name):
    name = name.upper().strip()
    name = re.sub(r'^[^A-Z]+', '', name)
    name = re.sub(r'^(VV|YY|WA|VW|WW|SV|BV|[A-Z])\s+', '', name)
    name = re.sub(r'\s+(VV|YY|WA|D|S|[A-Z])$', '', name)
    name = re.sub(r'[^A-Z\s\.\'-]', '', name).strip()

    replacements = {
        "AVCSPURE": "AUGSBURG",
        "AVCSSURE": "AUGSBURG",
        "LLARREAL": "VILLARREAL",
        "MAN U": "MANCHESTER UNITED",
        "MAN UTD": "MANCHESTER UNITED",
    }
    for bad, good in replacements.items():
        if bad in name:
            name = good
    return name.strip()

def preprocess_for_ocr(image):
    gray = ImageOps.grayscale(image)
    w, h = gray.size
    return gray.resize((w * 2, h * 2), Image.Resampling.LANCZOS)

def extract_matches_from_image(image):
    processed_img = preprocess_for_ocr(image)
    raw_text = pytesseract.image_to_string(processed_img, config="--psm 6")

    noise_patterns = [
        r'Germany\s*BUNDESLIGA\w*', r'Spain\s*LaLiga\s*\d*/?\d*',
        r'Italy\s*Serie\s*A\w*', r'France\s*[-_]*\s*Ligue\s*1\w*',
        r'England\s*Premier\s*League\w*', r'England\s*Championship\w*',
        r'\b(BUNDESLIGA|LALIGA|SERIE\s*A|LIGUE\s*1|PREMIER\s*LEAGUE|CHAMPIONSHIP)\b',
        r'(Mon|Tue|Wed|Thu|Fri|Sat|Sun),?\s*\d+\s*[A-Za-z]+,?\s*\d{1,2}:\d{2}',
        r'\(\s*[A-Z]\s*\(',
        r'[~=@®¢£¥§©™&|\\\/_]+'
    ]
    cleaned = raw_text
    for npat in noise_patterns:
        replacement = '(' if npat == r'\(\s*[A-Z]\s*\(' else ' '
        cleaned = re.sub(npat, replacement, cleaned, flags=re.IGNORECASE)

    cleaned = re.sub(r'\s+', ' ', cleaned)
    pattern = r'([A-Za-z][A-Za-z\s\.\'-]{2,34}?)\s*[\(\[]\s*(\d+(?:[\.,]\d+)?)\s*[\)\]]\s*v[s\.]?\s*([A-Za-z][A-Za-z\s\.\'-]{2,34}?)\s*[\(\[]\s*(\d+(?:[\.,]\d+)?)\s*[\)\]]'
    matches = re.findall(pattern, cleaned, flags=re.IGNORECASE)
    return matches, raw_text

uploaded_files = st.file_uploader(
    "1. Upload Punters Challenge Screenshots",
    type=["png", "jpg", "jpeg"],
    accept_multiple_files=True
)

if uploaded_files:
    raw_rows = []
    all_debug_text = []

    for idx, file in enumerate(uploaded_files, start=1):
        img = Image.open(file)
        matches, raw_txt = extract_matches_from_image(img)
        all_debug_text.append(f"--- Screenshot {idx} ---\n{raw_txt}")
        for home, h_odds, away, a_odds in matches:
            raw_rows.append({
                "Home Team": clean_team_name(home),
                "Home Odds": normalize_odds(h_odds),
                "Away Team": clean_team_name(away),
                "Away Odds": normalize_odds(a_odds),
            })

    if raw_rows:
        st.subheader("2. Review & Fix OCR Text (Tap any cell to edit)")
        edited_df = st.data_editor(
            pd.DataFrame(raw_rows),
            num_rows="dynamic",
            width="stretch",
            key="ocr_editor"
        )

        espn_data = fetch_espn_data()
        espn_teams = list(espn_data.keys())
        final_predictions = []

        w_odds = odds_weight / 100.0
        w_form = form_weight / 100.0

        with st.spinner("Fetching live form & head-to-head history..."):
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
                    h2h_str, h2h_edge = fetch_espn_h2h(
                        info.get("League Code"), info.get("Event ID"), info.get("Home ID")
                    )
                else:
                    form_str = "No live match"
                    model_home = hb_home_prob
                    model_away = hb_away_prob
                    h2h_str, h2h_edge = "No H2H history", 0.0


                h2h_str, h2h_edge = fetch_h2h_stats(home_clean, away_clean)
                model_home = max(5.0, model_home + h2h_edge)
                model_away = max(5.0, model_away - h2h_edge)

                pick, confidence, top_score, alt_score, margin = predict_scorelines(
                    home_clean, away_clean, model_home, model_away, goal_factor
                )

                final_predictions.append({
                    "Fixture": f"{home_clean} vs {away_clean}",
                    "Confidence": confidence,
                    "Pick": pick,
                    "Top Score": top_score,
                    "Margin": margin,
                    "H2H (Last 5)": h2h_str,
                    "Form (H / A)": form_str,
                    "Alt": alt_score
                })

        st.subheader("3. Final Punters Challenge Picks")
        results_df = pd.DataFrame(final_predictions)

        bankers = sum(1 for c in results_df["Confidence"] if "Banker" in c)
        leans = sum(1 for c in results_df["Confidence"] if "Lean" in c)
        tossups = sum(1 for c in results_df["Confidence"] if "Toss-Up" in c)

        col1, col2, col3 = st.columns(3)
        col1.metric("🟢 Bankers", bankers)
        col2.metric("🟡 Leans", leans)
        col3.metric("🔴 Toss-Ups", tossups)

        st.dataframe(results_df, width="stretch")

        csv = results_df.to_csv(index=False).encode('utf-8')
        st.download_button("Download Picks CSV", csv, "punters_picks.csv", "text/csv")
    else:
        st.warning("No matches detected. Check the raw OCR text below to see what was read.")

    with st.expander("🔍 Debug: View Raw OCR Text"):
        st.text("\n\n".join(all_debug_text))

