"""Static team / venue / default-stat tables (values copied verbatim from streamlit_app.py)."""

TEAMS = {
    "Mumbai Indians": "MI",
    "Chennai Super Kings": "CSK",
    "Royal Challengers Bengaluru": "RCB",
    "Kolkata Knight Riders": "KKR",
    "Delhi Capitals": "DC",
    "Sunrisers Hyderabad": "SRH",
    "Rajasthan Royals": "RR",
    "Punjab Kings": "PK",
    "Lucknow Super Giants": "LSG",
    "Gujarat Titans": "GT",
}

VENUES = [
    "Wankhede Stadium",
    "MA Chidambaram Stadium",
    "M Chinnaswamy Stadium",
    "Eden Gardens",
    "Arun Jaitley Stadium",
    "Rajiv Gandhi International Stadium",
    "Sawai Mansingh Stadium",
    "Maharaja Yadavindra Singh Stadium",
    "BRSABV Ekana Cricket Stadium",
    "Narendra Modi Stadium",
    "Shaheed Veer Narayan Singh International Cricket Stadium",
    "HPCA Cricket Stadium",
    "ACA Cricket Stadium",
]

HOME_GROUNDS = {
    "MI": "Wankhede Stadium",
    "CSK": "MA Chidambaram Stadium",
    "RCB": "M Chinnaswamy Stadium",
    "KKR": "Eden Gardens",
    "DC": "Arun Jaitley Stadium",
    "SRH": "Rajiv Gandhi International Stadium",
    "RR": "Sawai Mansingh Stadium",
    "PK": "Maharaja Yadavindra Singh Stadium",
    "LSG": "BRSABV Ekana Cricket Stadium",
    "GT": "Narendra Modi Stadium",
}

# Secondary home venues (also count as "home" for these teams)
SECONDARY_GROUNDS = {
    "RCB": "Shaheed Veer Narayan Singh International Cricket Stadium",
    "PK": "HPCA Cricket Stadium",
    "RR": "ACA Cricket Stadium",
}

# Relative to the data root; written by build_player_stats.py
SUPPLEMENTAL_PROFILES_PATH = "Datasets/player_2027_supplemental_profiles.csv"

DEFAULT_STATS = {
    "batting_sr": 120.0,
    "bowling_econ": 8.0,
    "experience": 0,
    "avg_runs": 20.0,
    "batting_innings": 0,
    "bowling_innings": 0,
    "balls_bowled": 0,
    "wickets": 0,
}

ELO_K_FACTOR = 32

TEAM_SHORT = {
    "Royal Challengers Bengaluru": "RCB", "Mumbai Indians": "MI",
    "Chennai Super Kings": "CSK", "Delhi Capitals": "DC",
    "Kolkata Knight Riders": "KKR", "Sunrisers Hyderabad": "SRH",
    "Rajasthan Royals": "RR", "Punjab Kings": "PK",
    "Lucknow Super Giants": "LSG", "Gujarat Titans": "GT",
}
