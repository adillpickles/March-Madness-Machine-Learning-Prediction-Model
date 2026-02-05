# 217_model/model.py

import streamlit as st
import pandas as pd
import numpy as np
import os
from math import exp
from sklearn.ensemble import RandomForestRegressor, GradientBoostingClassifier
from sklearn.neural_network import MLPRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.model_selection import train_test_split
from collections import defaultdict

# -----------------------------------------------------------------------------
# Constants & Configuration
# -----------------------------------------------------------------------------
GOTO_WEIGHT = 2.0       # Weight to emphasize the betting odds conversion
TAU = 2.0               # Exponential decay constant for weighting historical seasons
META_MODEL_TYPE = 'gb'  # Options: 'gb' for Gradient Boosting, 'lr' for Logistic Regression
RANDOM_SEED = 42

GB_PARAM_GRID = [
    {"max_depth": 3,  "n_estimators": 100, "learning_rate": 0.05},
    {"max_depth": 3,  "n_estimators": 200, "learning_rate": 0.05},
    {"max_depth": 5,  "n_estimators": 100, "learning_rate": 0.05},
    {"max_depth": 3,  "n_estimators": 100, "learning_rate": 0.1},
]

# -----------------------------------------------------------------------------
# Custom CSS for Centering & Select Box Alignment and Pop-up Notifications
# -----------------------------------------------------------------------------
st.markdown(
    """
    <style>
    /* Remove extra top margin and center all headings and paragraphs */
    body { margin-top: 0px !important; }
    h1, h2, h3, p, div { text-align: center; }
    /* Override select dropdown alignment to left */
    select { text-align: left !important; }
    /* Pop-up notifications using CSS variables (adapt to dark mode) */
    .popup {
        position: fixed;
        bottom: 10px;
        left: 50%;
        transform: translateX(-50%);
        background-color: var(--primary-background-color, #f0f8ff);
        border: 1px solid var(--primary-border-color, #ccc);
        padding: 10px 20px;
        border-radius: 5px;
        z-index: 9999;
        opacity: 1;
        transition: opacity 2s ease-out;
    }
    @media (prefers-color-scheme: dark) {
        .popup {
            background-color: #333;
            border: 1px solid #555;
            color: #fff;
        }
    }
    </style>
    """, unsafe_allow_html=True
)

# -----------------------------------------------------------------------------
# Pop-up Notification Function
# -----------------------------------------------------------------------------
def show_popup(message):
    st.markdown(f"""
    <div class="popup" id="popup">{message}</div>
    <script>
    setTimeout(function() {{
        var popup = document.getElementById("popup");
        if (popup) {{
            popup.style.opacity = '0';
        }}
    }}, 15000);
    </script>
    """, unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# Data Loaders with Error Handling
# -----------------------------------------------------------------------------

BASE_DIR = os.path.dirname(__file__)
KAGGLE_DIR = os.path.join(BASE_DIR, "data", "kaggle")
# Use KenPom for 2025 tournament teams
KENPOM_FILE = os.path.join(KAGGLE_DIR, "KenPom.csv")
BETTING_ODDS_FILE = os.path.join(BASE_DIR, "data", "betting_odds.csv")
# Use new Elo file (standardized) for Elo lookups
ELO_FILE = os.path.join(BASE_DIR, "data", "new_elo_rankings.csv")

def load_csv(filepath):
    return pd.read_csv(filepath)

@st.cache_data
def load_kenpom_data():
    try:
        df_kenpom = load_csv(KENPOM_FILE)
        show_popup("✅ Successfully loaded KenPom data")
        return df_kenpom
    except Exception as e:
        show_popup(f"❌ Failed to load KenPom data: {str(e)}")
        return None

df_kenpom = load_kenpom_data()

@st.cache_data
def load_kaggle_data():
    try:
        # Load historical data (men's only)
        df_seasons = load_csv(os.path.join(KAGGLE_DIR, "MSeasons.csv"))
        df_tourney_seeds = load_csv(os.path.join(KAGGLE_DIR, "MNCAATourneySeeds.csv"))
        df_reg_compact = load_csv(os.path.join(KAGGLE_DIR, "MRegularSeasonCompactResults.csv"))
        df_reg_detailed = load_csv(os.path.join(KAGGLE_DIR, "MRegularSeasonDetailedResults.csv"))
        df_massey = load_csv(os.path.join(KAGGLE_DIR, "MMasseyOrdinals.csv"))
        show_popup("✅ Successfully loaded all Kaggle historical data")
        return df_seasons, df_tourney_seeds, df_reg_compact, df_reg_detailed, df_massey
    except Exception as e:
        show_popup(f"❌ Failed to load Kaggle historical data: {str(e)}")
        return None, None, None, None, None

df_seasons, df_tourney_seeds, df_reg_compact, df_reg_detailed, df_massey = load_kaggle_data()

@st.cache_data
def load_elo_data():
    try:
        # Load new Elo rankings using TeamID as key.
        elo_df = load_csv(ELO_FILE)
        if "TeamID" not in elo_df.columns or "ELO" not in elo_df.columns:
            raise ValueError("Missing required columns in new Elo file")
        show_popup("✅ Successfully loaded all Elo data")
        return dict(zip(elo_df["TeamID"], elo_df["ELO"]))
    except Exception as e:
        show_popup(f"❌ Failed to load Elo data: {os.path.basename(ELO_FILE)}: {str(e)}")
        return {}

elo_dict = load_elo_data()

@st.cache_data
def load_betting_odds():
    try:
        odds_df = load_csv(BETTING_ODDS_FILE)
        # Expected columns: "TeamName", "TeamID", "Odds" (American odds)
        show_popup("✅ Successfully loaded all Betting Odds")
        odds_df["Odds"] = odds_df["Odds"].astype(float)
        return dict(zip(odds_df["TeamID"], odds_df["Odds"]))
    except Exception as e:
        show_popup(f"❌ Failed to load Betting Odds: {str(e)}")
        return {}

betting_odds_dict = load_betting_odds()

# -----------------------------------------------------------------------------
# Advanced Stats: Offensive & Defensive Efficiency (Existing)
# -----------------------------------------------------------------------------
def compute_advanced_team_stats(df_reg_detailed):
    winners = df_reg_detailed[["Season", "WTeamID", "WScore", "WFGA", "WFTA", "WOR", "WTO", "LScore"]].copy()
    winners.rename(columns={
        "WTeamID": "TeamID", "WScore": "PointsScored", "LScore": "PointsAllowed",
        "WFGA": "FGA", "WFTA": "FTA", "WOR": "OR", "WTO": "TO"
    }, inplace=True)
    losers = df_reg_detailed[["Season", "LTeamID", "LScore", "LFGA", "LFTA", "LOR", "LTO", "WScore"]].copy()
    losers.rename(columns={
        "LTeamID": "TeamID", "LScore": "PointsScored", "WScore": "PointsAllowed",
        "LFGA": "FGA", "LFTA": "FTA", "LOR": "OR", "LTO": "TO"
    }, inplace=True)
    all_detailed = pd.concat([winners, losers], axis=0)
    all_detailed["Possessions"] = (all_detailed["FGA"] - all_detailed["OR"] + all_detailed["TO"] + 0.475 * all_detailed["FTA"])
    all_detailed["OffEff"] = all_detailed["PointsScored"] / all_detailed["Possessions"]
    all_detailed["DefEff"] = all_detailed["PointsAllowed"] / all_detailed["Possessions"]
    adv_stats = all_detailed.groupby(["Season", "TeamID"]).agg({"OffEff": "mean", "DefEff": "mean"}).reset_index()
    return adv_stats

adv_team_stats = compute_advanced_team_stats(df_reg_detailed)

# -----------------------------------------------------------------------------
# NEW: Compute Additional Boxscore Features from Detailed Results (Men's Only)
# -----------------------------------------------------------------------------
@st.cache_data
def compute_boxscore_features(df):
    # For winners: select key boxscore columns
    winners = df[["Season", "WTeamID", "WScore", "WFGM", "WFGA", "WFGM3", "WFGA3", "WFTM", "WFTA"]].copy()
    winners.rename(columns={
        "WTeamID": "TeamID",
        "WScore": "Score",
        "WFGM": "FGM",
        "WFGA": "FGA",
        "WFGM3": "FGM3",
        "WFGA3": "FGA3",
        "WFTM": "FTM",
        "WFTA": "FTA"
    }, inplace=True)
    # For losers: select corresponding columns
    losers = df[["Season", "LTeamID", "LScore", "LFGM", "LFGA", "LFGM3", "LFGA3", "LFTM", "LFTA"]].copy()
    losers.rename(columns={
        "LTeamID": "TeamID",
        "LScore": "Score",
        "LFGM": "FGM",
        "LFGA": "FGA",
        "LFGM3": "FGM3",
        "LFGA3": "FGA3",
        "LFTM": "FTM",
        "LFTA": "FTA"
    }, inplace=True)
    combined = pd.concat([winners, losers], axis=0)
    # Group by Season and TeamID to get per-game averages
    agg_features = combined.groupby(["Season", "TeamID"]).agg({
        "Score": "mean",
        "FGM": "mean",
        "FGA": "mean",
        "FGM3": "mean",
        "FGA3": "mean",
        "FTM": "mean",
        "FTA": "mean"
    }).reset_index()
    # Compute shooting percentages (avoid division by zero)
    agg_features["FG_pct"] = agg_features.apply(lambda row: row["FGM"] / row["FGA"] if row["FGA"] > 0 else 0, axis=1)
    agg_features["3P_pct"] = agg_features.apply(lambda row: row["FGM3"] / row["FGA3"] if row["FGA3"] > 0 else 0, axis=1)
    agg_features["FT_pct"] = agg_features.apply(lambda row: row["FTM"] / row["FTA"] if row["FTA"] > 0 else 0, axis=1)
    return agg_features

boxscore_features = compute_boxscore_features(df_reg_detailed)

# -----------------------------------------------------------------------------
# Process Kaggle Data with Advanced Stats, KenPom Info & Additional Boxscore Features
# -----------------------------------------------------------------------------
@st.cache_data
def process_team_stats(df_reg_compact, df_massey, df_kenpom, adv_team_stats, boxscore_features):
    winners = df_reg_compact[["Season", "WTeamID", "WScore", "LScore"]].copy()
    winners = winners.rename(columns={"WTeamID": "TeamID", "WScore": "PointsScored", "LScore": "PointsAllowed"})
    losers = df_reg_compact[["Season", "LTeamID", "LScore", "WScore"]].copy()
    losers = losers.rename(columns={"LTeamID": "TeamID", "LScore": "PointsScored", "WScore": "PointsAllowed"})
    all_games = pd.concat([winners, losers])
    team_stats = (all_games.groupby(["Season", "TeamID"])
                  .agg(GamesPlayed=("TeamID", "count"),
                       AvgPointsScored=("PointsScored", "mean"),
                       AvgPointsAllowed=("PointsAllowed", "mean")).reset_index())
    team_stats["AvgMargin"] = team_stats["AvgPointsScored"] - team_stats["AvgPointsAllowed"]
    
    # Use KenPom file (which contains only the 2025 teams) for team names and seeds.
    kenpom_subset = df_kenpom[["TeamID", "TeamName", "Seed"]].copy()
    kenpom_subset["SeedNum"] = kenpom_subset["Seed"].astype(float)
    
    # Filter team_stats to only include teams in the current tournament (from KenPom)
    team_stats = team_stats[team_stats["TeamID"].isin(kenpom_subset["TeamID"])]
    
    team_stats = pd.merge(team_stats, adv_team_stats, on=["Season", "TeamID"], how="left")
    team_stats = pd.merge(team_stats, kenpom_subset, on="TeamID", how="left")
    team_stats = team_stats.dropna(subset=["SeedNum", "OffEff", "DefEff"])
    # Merge additional boxscore features (e.g., shooting percentages)
    team_stats = pd.merge(team_stats, boxscore_features[["Season", "TeamID", "FG_pct", "3P_pct", "FT_pct"]], 
                            on=["Season", "TeamID"], how="left")
    return team_stats

team_stats = process_team_stats(df_reg_compact, df_massey, df_kenpom, adv_team_stats, boxscore_features)

# -----------------------------------------------------------------------------
# Build Training Data (Including New Boxscore Differences)
# -----------------------------------------------------------------------------
@st.cache_data
def build_training_data(df_reg_compact, team_stats):
    examples = []
    def get_team_feats(season, team_id):
        ts = team_stats[(team_stats["Season"] == season) & (team_stats["TeamID"] == team_id)]
        return ts.iloc[0] if not ts.empty else None
    for idx, row in df_reg_compact.iterrows():
        season = row["Season"]
        win_id = row["WTeamID"]
        lose_id = row["LTeamID"]
        teamA = get_team_feats(season, win_id)
        teamB = get_team_feats(season, lose_id)
        if teamA is None or teamB is None:
            continue
        examples.append({
            "season": season,
            "seed_diff": teamA["SeedNum"] - teamB["SeedNum"],
            "margin_diff": teamA["AvgMargin"] - teamB["AvgMargin"],
            "off_eff_diff": teamA["OffEff"] - teamB["OffEff"],
            "def_eff_diff": teamA["DefEff"] - teamB["DefEff"],
            "fg_pct_diff": teamA["FG_pct"] - teamB["FG_pct"],
            "3p_pct_diff": teamA["3P_pct"] - teamB["3P_pct"],
            "ft_pct_diff": teamA["FT_pct"] - teamB["FT_pct"],
            "outcome": 1,
            "team1_id": teamA["TeamID"],
            "team2_id": teamB["TeamID"],
            "team1_name": teamA["TeamName"],
            "team2_name": teamB["TeamName"]
        })
        examples.append({
            "season": season,
            "seed_diff": teamB["SeedNum"] - teamA["SeedNum"],
            "margin_diff": teamB["AvgMargin"] - teamA["AvgMargin"],
            "off_eff_diff": teamB["OffEff"] - teamA["OffEff"],
            "def_eff_diff": teamB["DefEff"] - teamA["DefEff"],
            "fg_pct_diff": teamB["FG_pct"] - teamA["FG_pct"],
            "3p_pct_diff": teamB["3P_pct"] - teamA["3P_pct"],
            "ft_pct_diff": teamB["FT_pct"] - teamA["FT_pct"],
            "outcome": 0,
            "team1_id": teamB["TeamID"],
            "team2_id": teamA["TeamID"],
            "team1_name": teamB["TeamName"],
            "team2_name": teamA["TeamName"]
        })
    train_df = pd.DataFrame(examples).dropna()
    max_season = train_df["season"].max()
    train_df["weight"] = train_df["season"].apply(lambda s: np.exp((s - max_season) / TAU))
    return train_df

train_df = build_training_data(df_reg_compact, team_stats)

# -----------------------------------------------------------------------------
# (Optional) Dynamic Elo using new Elo file with TeamID
# -----------------------------------------------------------------------------
def compute_dynamic_elo(team1_id, team2_id):
    elo_A = elo_dict.get(team1_id, 1500)
    elo_B = elo_dict.get(team2_id, 1500)
    return 1 / (1 + 10 ** ((elo_B - elo_A) / 400))

# -----------------------------------------------------------------------------
# New Futures Odds Recalibration: Map Tournament Odds to Head-to-Head Probability
# -----------------------------------------------------------------------------
def futures_to_implied_prob(odds):
    # Convert American futures odds to an implied probability for winning the tournament.
    if odds >= 0:
        return 100.0 / (odds + 100.0)
    else:
        return -odds / (-odds + 100.0)

def goto_futures_head2head(team1_id, team2_id):
    odds_A = betting_odds_dict.get(team1_id, 100.0)
    odds_B = betting_odds_dict.get(team2_id, 100.0)
    p_A_tournament = futures_to_implied_prob(odds_A)
    p_B_tournament = futures_to_implied_prob(odds_B)
    if (p_A_tournament + p_B_tournament) > 0:
        return p_A_tournament / (p_A_tournament + p_B_tournament)
    else:
        return 0.5

# -----------------------------------------------------------------------------
# Base Models
# -----------------------------------------------------------------------------
# Update FEATURES list to include new boxscore differences
FEATURES = ["seed_diff", "margin_diff", "off_eff_diff", "def_eff_diff", "fg_pct_diff", "3p_pct_diff", "ft_pct_diff"]
X = train_df[FEATURES]
y = train_df["outcome"]
weights = train_df["weight"]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

@st.cache_resource
def train_rf_model(X, y, weights):
    rf = RandomForestRegressor(n_estimators=200, max_depth=12, random_state=RANDOM_SEED, n_jobs=-1)
    rf.fit(X, y, sample_weight=weights)
    return rf

@st.cache_resource
def train_mlp_model(X, y):
    mlp = MLPRegressor(hidden_layer_sizes=(50, 25), max_iter=500, random_state=RANDOM_SEED)
    mlp.fit(X, y)
    return mlp

@st.cache_resource
def train_lr_model(X, y, weights):
    lr = LogisticRegression(random_state=RANDOM_SEED, max_iter=500)
    lr.fit(X, y, sample_weight=weights)
    return lr

rf_model = train_rf_model(X_scaled, y, weights)
mlp_model = train_mlp_model(X_scaled, y)
lr_model = train_lr_model(X_scaled, y, weights)

def predict_rf(seed_diff, margin_diff, off_eff_diff, def_eff_diff, fg_pct_diff, threep_pct_diff, ft_pct_diff):
    X_feat = np.array([seed_diff, margin_diff, off_eff_diff, def_eff_diff, fg_pct_diff, threep_pct_diff, ft_pct_diff]).reshape(1, -1)
    return rf_model.predict(scaler.transform(X_feat))[0]

def predict_mlp(seed_diff, margin_diff, off_eff_diff, def_eff_diff, fg_pct_diff, threep_pct_diff, ft_pct_diff):
    X_feat = np.array([seed_diff, margin_diff, off_eff_diff, def_eff_diff, fg_pct_diff, threep_pct_diff, ft_pct_diff]).reshape(1, -1)
    return mlp_model.predict(scaler.transform(X_feat))[0]

def predict_lr(seed_diff, margin_diff, off_eff_diff, def_eff_diff, fg_pct_diff, threep_pct_diff, ft_pct_diff):
    X_feat = np.array([seed_diff, margin_diff, off_eff_diff, def_eff_diff, fg_pct_diff, threep_pct_diff, ft_pct_diff]).reshape(1, -1)
    return lr_model.predict_proba(scaler.transform(X_feat))[0, 1]

def predict_elo(team1_id, team2_id, team1_name, team2_name):
    return compute_dynamic_elo(team1_id, team2_id)

# -----------------------------------------------------------------------------
# Year-by-Year CV for the Meta-Model
# -----------------------------------------------------------------------------
def robust_year_by_year_cv(train_df, param_grid):
    meta_rows = []
    for idx, row in train_df.iterrows():
        sd  = row["seed_diff"]
        mgd = row["margin_diff"]
        offd = row["off_eff_diff"]
        defd = row["def_eff_diff"]
        fgd = row["fg_pct_diff"]
        tpd = row["3p_pct_diff"]
        ftd = row["ft_pct_diff"]
        rf_pred  = predict_rf(sd, mgd, offd, defd, fgd, tpd, ftd)
        mlp_pred = predict_mlp(sd, mgd, offd, defd, fgd, tpd, ftd)
        lr_pred  = predict_lr(sd, mgd, offd, defd, fgd, tpd, ftd)
        elo_pred = predict_elo(row["team1_id"], row["team2_id"], row["team1_name"], row["team2_name"])
        goto_pred = goto_futures_head2head(row["team1_id"], row["team2_id"]) * GOTO_WEIGHT
        meta_rows.append({
            "season": row["season"],
            "rf": rf_pred,
            "mlp": mlp_pred,
            "lr": lr_pred,
            "elo": elo_pred,
            "goto": goto_pred,
            "label": row["outcome"]
        })
    meta_df = pd.DataFrame(meta_rows)
    seasons = sorted(meta_df["season"].unique())
    best_param_set = None
    best_avg_acc = -1
    for params in param_grid:
        yearly_accuracies = []
        for test_season in seasons:
            train_slice = meta_df[meta_df["season"] < test_season]
            test_slice = meta_df[meta_df["season"] == test_season]
            if len(train_slice) == 0 or len(test_slice) == 0:
                continue
            X_train = train_slice[["rf", "mlp", "lr", "elo", "goto"]]
            y_train = train_slice["label"]
            X_test = test_slice[["rf", "mlp", "lr", "elo", "goto"]]
            y_test = test_slice["label"]
            gb = GradientBoostingClassifier(
                max_depth=params["max_depth"],
                n_estimators=params["n_estimators"],
                learning_rate=params["learning_rate"],
                random_state=RANDOM_SEED
            )
            gb.fit(X_train, y_train)
            preds = gb.predict(X_test)
            acc = accuracy_score(y_test, preds)
            yearly_accuracies.append(acc)
        if yearly_accuracies:
            avg_acc = np.mean(yearly_accuracies)
            if avg_acc > best_avg_acc:
                best_avg_acc = avg_acc
                best_param_set = params
    return best_param_set, best_avg_acc, meta_df

if "tuning_msg" not in st.session_state:
    st.session_state.tuning_msg = None

@st.cache_resource
def train_meta_model(train_df):
    if META_MODEL_TYPE == 'lr':
        return train_meta_model_lr(train_df)
    else:
        best_params, best_cv_acc, meta_df = robust_year_by_year_cv(train_df, GB_PARAM_GRID)
        if best_params is None:
            gb_final = GradientBoostingClassifier(random_state=RANDOM_SEED)
            tuning_msg = "No suitable param set found. Using default GB."
        else:
            gb_final = GradientBoostingClassifier(
                max_depth=best_params["max_depth"],
                n_estimators=best_params["n_estimators"],
                learning_rate=best_params["learning_rate"],
                random_state=RANDOM_SEED
            )
            tuning_msg = f"Best GB Params: {best_params}, Avg CV Accuracy: {best_cv_acc:.3f}"
        st.session_state.tuning_msg = tuning_msg
        X_all = meta_df[["rf", "mlp", "lr", "elo", "goto"]]
        y_all = meta_df["label"]
        gb_final.fit(X_all, y_all)
        return gb_final

def train_meta_model_lr(train_df):
    meta_rows = []
    for idx, row in train_df.iterrows():
        sd  = row["seed_diff"]
        mgd = row["margin_diff"]
        offd = row["off_eff_diff"]
        defd = row["def_eff_diff"]
        fgd = row["fg_pct_diff"]
        tpd = row["3p_pct_diff"]
        ftd = row["ft_pct_diff"]
        rf_pred  = predict_rf(sd, mgd, offd, defd, fgd, tpd, ftd)
        mlp_pred = predict_mlp(sd, mgd, offd, defd, fgd, tpd, ftd)
        lr_pred  = predict_lr(sd, mgd, offd, defd, fgd, tpd, ftd)
        elo_pred = predict_elo(row["team1_id"], row["team2_id"], row["team1_name"], row["team2_name"])
        goto_pred = goto_futures_head2head(row["team1_id"], row["team2_id"]) * GOTO_WEIGHT
        meta_rows.append({
            "rf": rf_pred,
            "mlp": mlp_pred,
            "lr": lr_pred,
            "elo": elo_pred,
            "goto": goto_pred,
            "label": row["outcome"]
        })
    meta_df = pd.DataFrame(meta_rows)
    meta = LogisticRegression(random_state=RANDOM_SEED, max_iter=500)
    X_all = meta_df[["rf", "mlp", "lr", "elo", "goto"]]
    y_all = meta_df["label"]
    meta.fit(X_all, y_all)
    return meta

meta_model = train_meta_model(train_df)

def predict_final(team1_id, team2_id, team1_name, team2_name, seed_diff, margin_diff, off_eff_diff, def_eff_diff, fg_pct_diff, threep_pct_diff, ft_pct_diff):
    rf_pred = predict_rf(seed_diff, margin_diff, off_eff_diff, def_eff_diff, fg_pct_diff, threep_pct_diff, ft_pct_diff)
    mlp_pred = predict_mlp(seed_diff, margin_diff, off_eff_diff, def_eff_diff, fg_pct_diff, threep_pct_diff, ft_pct_diff)
    lr_pred = predict_lr(seed_diff, margin_diff, off_eff_diff, def_eff_diff, fg_pct_diff, threep_pct_diff, ft_pct_diff)
    elo_pred = predict_elo(team1_id, team2_id, team1_name, team2_name)
    # Use the new futures-to-head2head odds conversion
    goto_pred = goto_futures_head2head(team1_id, team2_id) * GOTO_WEIGHT
    meta_input = np.array([rf_pred, mlp_pred, lr_pred, elo_pred, goto_pred]).reshape(1, -1)
    final_prob = meta_model.predict_proba(meta_input)[0, 1]
    return {
        "Team1": team1_name,
        "Team2": team2_name,
        "Seed Difference": seed_diff,
        "Average Margin Difference": margin_diff,
        "OffEff Diff": off_eff_diff,
        "DefEff Diff": def_eff_diff,
        "FG% Diff": fg_pct_diff,
        "3P% Diff": threep_pct_diff,
        "FT% Diff": ft_pct_diff,
        "RF Prediction": rf_pred,
        "MLP Prediction": mlp_pred,
        "LR Prediction": lr_pred,
        "Elo Prediction": elo_pred,
        "Goto Prediction": goto_pred,
        "Final Stacked Probability": final_prob,
        "Predicted Winner": team1_name if final_prob >= 0.5 else team2_name,
        "team1_id": team1_id,
        "team2_id": team2_id
    }

# -----------------------------------------------------------------------------
# Cache the Backtesting Function
# -----------------------------------------------------------------------------
@st.cache_data
def run_backtesting():
    preds = []
    actual = train_df["outcome"].tolist()
    for idx, row in train_df.iterrows():
        details = predict_final(
            row["team1_id"], row["team2_id"],
            row["team1_name"], row["team2_name"],
            row["seed_diff"], row["margin_diff"],
            row["off_eff_diff"], row["def_eff_diff"],
            row["fg_pct_diff"], row["3p_pct_diff"], row["ft_pct_diff"]
        )
        pred = 1 if details["Final Stacked Probability"] >= 0.5 else 0
        preds.append(pred)
    accuracy = accuracy_score(actual, preds)
    conf_mat = confusion_matrix(actual, preds)
    report = classification_report(actual, preds, output_dict=True)
    return accuracy, conf_mat, report

# -----------------------------------------------------------------------------
# Streamlit Web Interface
# -----------------------------------------------------------------------------
st.title("2024-2025 March Madness Predictor (Stacked Ensemble)")
st.markdown("<hr>", unsafe_allow_html=True)

mode = st.sidebar.radio("Select Mode", ["Single Game Prediction", "Tournament Simulation", "Backtesting"])

# Use KenPom-based teams only (the 2025 tournament teams)
if df_kenpom is not None:
    team_options = df_kenpom[["TeamID", "TeamName"]].drop_duplicates().sort_values("TeamName")
else:
    team_options = None

# For current_stats, filter team_stats for the most recent season.
recent_season = team_stats["Season"].max()
current_stats = team_stats[team_stats["Season"] == recent_season].copy()

if mode == "Single Game Prediction":
    st.header("Single Game Prediction")
    team1_name = st.selectbox("Select Team A", team_options["TeamName"].tolist())
    team2_name = st.selectbox("Select Team B", team_options["TeamName"].tolist(), index=1)
    team1_id = team_options[team_options["TeamName"] == team1_name]["TeamID"].iloc[0]
    team2_id = team_options[team_options["TeamName"] == team2_name]["TeamID"].iloc[0]
    t1_stats = current_stats[current_stats["TeamID"] == team1_id].iloc[0]
    t2_stats = current_stats[current_stats["TeamID"] == team2_id].iloc[0]
    seed_diff = t1_stats["SeedNum"] - t2_stats["SeedNum"]
    margin_diff = t1_stats["AvgMargin"] - t2_stats["AvgMargin"]
    off_eff_diff = t1_stats["OffEff"] - t2_stats["OffEff"]
    def_eff_diff = t1_stats["DefEff"] - t2_stats["DefEff"]
    fg_pct_diff = t1_stats["FG_pct"] - t2_stats["FG_pct"]
    threep_pct_diff = t1_stats["3P_pct"] - t2_stats["3P_pct"]
    ft_pct_diff = t1_stats["FT_pct"] - t2_stats["FT_pct"]

    if st.button("Predict Outcome"):
        details = predict_final(team1_id, team2_id, team1_name, team2_name, seed_diff, margin_diff, off_eff_diff, def_eff_diff, fg_pct_diff, threep_pct_diff, ft_pct_diff)
        st.subheader(f"Predicted Winner: 🏆 {details['Predicted Winner']} 🏆")
        st.markdown(f"<small>{details['Final Stacked Probability']*100:.1f}% {details['Team1']} wins, {(1-details['Final Stacked Probability'])*100:.1f}% {details['Team2']} wins</small>", unsafe_allow_html=True)
        
        # Enhanced Detailed Calculations Section
        with st.expander("Show Detailed Calculations", expanded=False):
            st.markdown("### Detailed Feature Breakdown & Aggregated Prediction")
            st.markdown("#### Feature Differences Calculation")
            # Seed Difference
            st.latex(r"\Delta_{\text{seed}} = \text{Seed}_A - \text{Seed}_B")
            st.latex(f"= {t1_stats['SeedNum']} - {t2_stats['SeedNum']} = {seed_diff}")
            # Average Margin Difference
            st.latex(r"\Delta_{\text{AvgMargin}} = \text{AvgMargin}_A - \text{AvgMargin}_B")
            st.latex(f"= {t1_stats['AvgMargin']:.2f} - {t2_stats['AvgMargin']:.2f} = {margin_diff:.2f}")
            # Offensive Efficiency Difference
            st.latex(r"\Delta_{\text{OffEff}} = \text{OffEff}_A - \text{OffEff}_B")
            st.latex(f"= {t1_stats['OffEff']:.2f} - {t2_stats['OffEff']:.2f} = {off_eff_diff:.2f}")
            # Defensive Efficiency Difference
            st.latex(r"\Delta_{\text{DefEff}} = \text{DefEff}_A - \text{DefEff}_B")
            st.latex(f"= {t1_stats['DefEff']:.2f} - {t2_stats['DefEff']:.2f} = {def_eff_diff:.2f}")
            # FG% Difference
            st.latex(r"\Delta_{\text{FG\%}} = \text{FG\%}_A - \text{FG\%}_B")
            st.latex(f"= {t1_stats['FG_pct']:.3f} - {t2_stats['FG_pct']:.3f} = {fg_pct_diff:.3f}")
            # 3P% Difference
            st.latex(r"\Delta_{\text{3P\%}} = \text{3P\%}_A - \text{3P\%}_B")
            st.latex(f"= {t1_stats['3P_pct']:.3f} - {t2_stats['3P_pct']:.3f} = {threep_pct_diff:.3f}")
            # FT% Difference
            st.latex(r"\Delta_{\text{FT\%}} = \text{FT\%}_A - \text{FT\%}_B")
            st.latex(f"= {t1_stats['FT_pct']:.3f} - {t2_stats['FT_pct']:.3f} = {ft_pct_diff:.3f}")
            
            st.markdown("#### Elo Calculation (Pulled from: new_elo_rankings.csv)")
            elo_A = elo_dict.get(team1_id, 1500)
            elo_B = elo_dict.get(team2_id, 1500)
            final_elo = 1/(1+10**((elo_B-elo_A)/400))
            st.latex(r"P(\text{win})_{\text{ELO}} = \frac{1}{1+10^{\frac{ELO_B - ELO_A}{400}}}")
            st.latex(f"= 1/(1+10^{{({elo_B}-{elo_A})/400}}) = {final_elo:.3f}")
            
            st.markdown("#### Betting Odds Conversion (Futures Odds Recalibrated)")
            # New mapping from futures odds to tournament win probability, then to head-to-head probability.
            odds_A = betting_odds_dict.get(team1_id, 100.0)
            odds_B = betting_odds_dict.get(team2_id, 100.0)
            p_A_tourn = futures_to_implied_prob(odds_A)
            p_B_tourn = futures_to_implied_prob(odds_B)
            st.latex(r"P(\text{tourn})_A = \frac{100}{\text{Odds}_A + 100}")
            st.latex(f"= 100/({odds_A}+100) = {p_A_tourn:.3f}")
            st.latex(r"P(\text{tourn})_B = \frac{100}{\text{Odds}_B + 100}")
            st.latex(f"= 100/({odds_B}+100) = {p_B_tourn:.3f}")
            if (p_A_tourn + p_B_tourn) > 0:
                p_A_head2head = p_A_tourn / (p_A_tourn + p_B_tourn)
            else:
                p_A_head2head = 0.5
            st.latex(r"P(\text{head2head})_A = \frac{P(\text{tourn})_A}{P(\text{tourn})_A+P(\text{tourn})_B}")
            st.latex(f"= {p_A_head2head:.3f}")
            
            st.markdown("#### Aggregated Prediction Breakdown (Stacking Ensemble)")
            st.markdown(r"Let:")
            st.markdown(r"- $p_{RF}$ = RF Prediction")
            st.markdown(r"- $p_{MLP}$ = MLP Prediction")
            st.markdown(r"- $p_{LR}$ = LR Prediction")
            st.markdown(r"- $p_{ELO}$ = Elo Prediction")
            st.markdown(r"- $p_{GOTO}$ = Goto Prediction (from futures odds recalibration)")
            st.markdown(r"Then the final probability is computed as a function:")
            st.latex(r"P(\text{win}) = f(p_{RF}, p_{MLP}, p_{LR}, p_{ELO}, p_{GOTO})")
            st.markdown("For example, if the meta-model were a linear combination followed by a sigmoid, it would be:")
            st.latex(r"P(\text{win}) = \sigma(\beta_0 + \beta_1 p_{RF} + \beta_2 p_{MLP} + \beta_3 p_{LR} + \beta_4 p_{ELO} + \beta_5 p_{GOTO})")
            st.markdown("The base model predictions for this game are:")
            st.markdown(f"- RF Prediction: **{details['RF Prediction']:.3f}**")
            st.markdown(f"- MLP Prediction: **{details['MLP Prediction']:.3f}**")
            st.markdown(f"- LR Prediction: **{details['LR Prediction']:.3f}**")
            st.markdown(f"- Elo Prediction: **{details['Elo Prediction']:.3f}**")
            st.markdown(f"- Goto Prediction: **{details['Goto Prediction']:.3f}**")
            st.markdown(f"These values are combined by the meta-model to yield a final win probability of **{details['Final Stacked Probability']*100:.1f}%**.")
            
elif mode == "Tournament Simulation":
    st.header("Tournament Simulation")
    st.write("Select teams in matchup order (e.g., [Team A, Team B, Team C, Team D]) for Round 1.")
    selected_team_names = st.multiselect("Select Teams (order matters)", team_options["TeamName"].tolist())
    if len(selected_team_names) % 2 != 0:
        st.error("Please select an even number of teams (e.g., 2, 4, 8, ...).")
    elif len(selected_team_names) < 2:
        st.error("Please select at least two teams.")
    else:
        selected_team_ids = [team_options[team_options["TeamName"] == name]["TeamID"].iloc[0] for name in selected_team_names]
        initial_matchups = [(selected_team_ids[i], selected_team_ids[i+1]) for i in range(0, len(selected_team_ids), 2)]
        
        def simulate_round(matchups):
            winners = []
            for team1_id, team2_id in matchups:
                t1 = current_stats[current_stats["TeamID"] == team1_id].iloc[0]
                t2 = current_stats[current_stats["TeamID"] == team2_id].iloc[0]
                sd = t1["SeedNum"] - t2["SeedNum"]
                mgd = t1["AvgMargin"] - t2["AvgMargin"]
                offd = t1["OffEff"] - t2["OffEff"]
                defd = t1["DefEff"] - t2["DefEff"]
                fgd = t1["FG_pct"] - t2["FG_pct"]
                tpd = t1["3P_pct"] - t2["3P_pct"]
                ftd = t1["FT_pct"] - t2["FT_pct"]
                details = predict_final(team1_id, team2_id, t1["TeamName"], t2["TeamName"], sd, mgd, offd, defd, fgd, tpd, ftd)
                st.markdown(
                    f"<div class='centered-content'><strong>{details['Team1']} vs. {details['Team2']}</strong><br>Final Probability: {details['Final Stacked Probability']:.3f}<br>Winner: 🏆 {details['Predicted Winner']} 🏆</div>",
                    unsafe_allow_html=True,
                )
                winner_name = details["Predicted Winner"]
                winner_id = team_options[team_options["TeamName"] == winner_name]["TeamID"].iloc[0]
                winners.append(winner_id)
            return winners
        
        current_matchups = initial_matchups
        round_number = 1
        while True:
            st.subheader(f"Round {round_number}")
            round_winners = simulate_round(current_matchups)
            if len(round_winners) < 2:
                final_team = team_options[team_options["TeamID"] == round_winners[0]]["TeamName"].iloc[0]
                st.subheader(f"Tournament Champion: 🏆 {final_team} 🏆")
                break
            current_matchups = [(round_winners[i], round_winners[i+1]) for i in range(0, len(round_winners), 2)]
            round_number += 1

elif mode == "Backtesting":
    st.header("Backtesting on Historical Data")
    if st.session_state.tuning_msg:
        st.markdown(f"<small>{st.session_state.tuning_msg}</small>", unsafe_allow_html=True)
    accuracy, conf_mat, report = run_backtesting()
    st.write(f"**Accuracy on Historical Training Data:** {accuracy:.3f}")
    st.write("**Confusion Matrix:**")
    st.table(pd.DataFrame(conf_mat, index=["Actual 0", "Actual 1"], columns=["Predicted 0", "Predicted 1"]))
    st.write("**Classification Report:**")
    st.table(pd.DataFrame(report).transpose())
