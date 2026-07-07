import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, r2_score

st.set_page_config(page_title="Music Recommendation System", page_icon="🎵", layout="wide")

# ----------------------------------------------------------------------------
# Data loading & cleaning (mirrors the notebook's preprocessing steps)
# ----------------------------------------------------------------------------

NUMERIC_COLS = [
    "danceability", "energy", "loudness", "speechiness", "acousticness",
    "instrumentalness", "liveness", "valence", "tempo",
]

MODEL_FEATURES = [
    "duration_ms", "danceability", "energy", "loudness", "speechiness",
    "acousticness", "instrumentalness", "liveness", "valence", "tempo",
    "time_signature",
]


@st.cache_data(show_spinner=False)
def load_and_clean(file) -> pd.DataFrame:
    df = pd.read_csv(file)

    # Drop rows with missing values
    df = df.dropna()

    # Drop unnecessary/index columns if present
    drop_cols = [c for c in ["Unnamed: 0.1", "Unnamed: 0", "track_id"] if c in df.columns]
    if drop_cols:
        df = df.drop(columns=drop_cols)

    # Remove duplicate rows
    df = df.drop_duplicates()

    # Remove outliers via IQR on the audio-feature columns
    for col in NUMERIC_COLS:
        if col in df.columns:
            q1 = df[col].quantile(0.25)
            q3 = df[col].quantile(0.75)
            iqr = q3 - q1
            lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
            df = df[(df[col] >= lower) & (df[col] <= upper)]

    df = df.reset_index(drop=True)

    # Combined text field used for content-based recommendations
    df["features"] = (
        df["artists"].astype(str) + " "
        + df["album_name"].astype(str) + " "
        + df["track_genre"].astype(str)
    )

    return df


@st.cache_resource(show_spinner=False)
def build_similarity_index(df: pd.DataFrame):
    tfidf = TfidfVectorizer(stop_words="english")
    feature_matrix = tfidf.fit_transform(df["features"])
    return feature_matrix


def recommend(df: pd.DataFrame, feature_matrix, song_name: str, top_n: int = 5):
    matches = df[df["track_name"].str.lower() == song_name.lower()]
    if len(matches) == 0:
        return None, None

    song_index = matches.index[0]
    song_vector = feature_matrix[song_index]
    similarity_scores = cosine_similarity(song_vector, feature_matrix)[0]

    scores = list(enumerate(similarity_scores))
    scores = sorted(scores, key=lambda x: x[1], reverse=True)
    scores = [s for s in scores if s[0] != song_index][:top_n]

    rec_rows = []
    for idx, score in scores:
        row = df.iloc[idx]
        rec_rows.append({
            "track_name": row["track_name"],
            "artists": row["artists"],
            "album_name": row["album_name"],
            "track_genre": row["track_genre"],
            "similarity": round(float(score), 3),
        })
    return matches.iloc[0], pd.DataFrame(rec_rows)


@st.cache_resource(show_spinner=False)
def train_popularity_model(df: pd.DataFrame, model_name: str):
    X = df[MODEL_FEATURES]
    y = df["popularity"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    if model_name == "LightGBM":
        from lightgbm import LGBMRegressor
        model = LGBMRegressor(n_estimators=500, learning_rate=0.03, random_state=42)
    else:
        from xgboost import XGBRegressor
        model = XGBRegressor(
            n_estimators=500, learning_rate=0.05, max_depth=8,
            subsample=0.8, colsample_bytree=0.8, random_state=42,
        )

    model.fit(X_train_s, y_train)
    pred = model.predict(X_test_s)

    mae = mean_absolute_error(y_test, pred)
    r2 = r2_score(y_test, pred)

    importances = pd.DataFrame({
        "feature": MODEL_FEATURES,
        "importance": model.feature_importances_,
    }).sort_values("importance", ascending=False)

    return mae, r2, importances


# ----------------------------------------------------------------------------
# Sidebar — data source
# ----------------------------------------------------------------------------

st.sidebar.title("🎵 Music Recommender")
st.sidebar.markdown(
    "Upload the **Spotify Tracks Dataset** CSV "
    "([Kaggle: spotify-tracks-dataset](https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset)) "
    "to get started."
)
uploaded_file = st.sidebar.file_uploader("Upload CSV", type=["csv"])

if uploaded_file is None:
    st.title("🎵 Music Recommendation System")
    st.info(
        "👈 Upload the Spotify tracks CSV in the sidebar to explore the data, "
        "predict song popularity, and get song recommendations."
    )
    st.markdown(
        """
        **Expected columns include:** `track_name`, `artists`, `album_name`, `track_genre`,
        `popularity`, `duration_ms`, `danceability`, `energy`, `loudness`, `speechiness`,
        `acousticness`, `instrumentalness`, `liveness`, `valence`, `tempo`, `time_signature`.
        """
    )
    st.stop()

with st.spinner("Loading and cleaning data..."):
    df = load_and_clean(uploaded_file)

st.sidebar.success(f"Loaded {len(df):,} tracks after cleaning.")

tab_overview, tab_eda, tab_recommend, tab_predict = st.tabs(
    ["📋 Overview", "📊 Explore", "🎧 Recommend", "📈 Predict Popularity"]
)

# ----------------------------------------------------------------------------
# Overview tab
# ----------------------------------------------------------------------------

with tab_overview:
    st.header("Dataset Overview")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Tracks", f"{len(df):,}")
    c2.metric("Artists", f"{df['artists'].nunique():,}")
    c3.metric("Genres", f"{df['track_genre'].nunique():,}")
    c4.metric("Avg. popularity", f"{df['popularity'].mean():.1f}")

    st.subheader("Sample data")
    st.dataframe(df.head(20), use_container_width=True)

    st.subheader("Summary statistics")
    st.dataframe(df.describe(), use_container_width=True)

# ----------------------------------------------------------------------------
# EDA tab
# ----------------------------------------------------------------------------

with tab_eda:
    st.header("Explore the Data")

    st.subheader("Top 10 Genres")
    top_genres = df["track_genre"].value_counts().head(10).reset_index()
    top_genres.columns = ["track_genre", "count"]
    fig_genres = px.bar(
        top_genres, x="count", y="track_genre", orientation="h",
        title="Top 10 Genres by Track Count", color="count",
        color_continuous_scale="Tealgrn",
    )
    fig_genres.update_layout(yaxis={"categoryorder": "total ascending"})
    st.plotly_chart(fig_genres, use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Popularity distribution")
        fig_pop = px.histogram(df, x="popularity", nbins=40, color_discrete_sequence=["#1DB954"])
        st.plotly_chart(fig_pop, use_container_width=True)
    with col2:
        st.subheader("Audio feature correlation")
        corr = df[NUMERIC_COLS + ["popularity"]].corr()
        fig_corr = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r", aspect="auto")
        st.plotly_chart(fig_corr, use_container_width=True)

    st.subheader("Feature vs. Popularity")
    feature_choice = st.selectbox("Choose a feature", NUMERIC_COLS)
    fig_scatter = px.scatter(
        df.sample(min(3000, len(df)), random_state=42),
        x=feature_choice, y="popularity", opacity=0.4,
        color="track_genre" if df["track_genre"].nunique() <= 15 else None,
        title=f"{feature_choice} vs popularity",
    )
    st.plotly_chart(fig_scatter, use_container_width=True)

# ----------------------------------------------------------------------------
# Recommend tab
# ----------------------------------------------------------------------------

with tab_recommend:
    st.header("Get Song Recommendations")
    st.caption("Content-based recommendations using TF-IDF over artist, album, and genre, ranked by cosine similarity.")

    with st.spinner("Building similarity index..."):
        feature_matrix = build_similarity_index(df)

    song_options = sorted(df["track_name"].dropna().unique().tolist())
    song_name = st.selectbox("Pick a song", song_options, index=None, placeholder="Start typing a song name...")

    top_n = st.slider("Number of recommendations", 3, 15, 5)

    if song_name:
        seed, recs = recommend(df, feature_matrix, song_name, top_n=top_n)
        if recs is None:
            st.warning("Song not found.")
        else:
            st.markdown(f"**Seed track:** {seed['track_name']} — *{seed['artists']}* ({seed['track_genre']})")
            st.dataframe(recs, use_container_width=True, hide_index=True)

# ----------------------------------------------------------------------------
# Predict tab
# ----------------------------------------------------------------------------

with tab_predict:
    st.header("Predict Song Popularity")
    st.caption("Trains a regression model on audio features to predict the `popularity` score (0-100).")

    model_choice = st.radio("Model", ["LightGBM", "XGBoost"], horizontal=True)

    if st.button("Train model", type="primary"):
        try:
            with st.spinner(f"Training {model_choice}..."):
                mae, r2, importances = train_popularity_model(df, model_choice)
            c1, c2 = st.columns(2)
            c1.metric("MAE", f"{mae:.2f}")
            c2.metric("R²", f"{r2:.3f}")

            st.subheader("Feature importance")
            fig_imp = px.bar(
                importances, x="importance", y="feature", orientation="h",
                color="importance", color_continuous_scale="Purples",
            )
            fig_imp.update_layout(yaxis={"categoryorder": "total ascending"})
            st.plotly_chart(fig_imp, use_container_width=True)
        except ImportError as e:
            st.error(
                f"Missing package: {e}. Install with `pip install lightgbm xgboost` and rerun."
            )
