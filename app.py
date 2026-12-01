
import os
import datetime
import joblib
import pandas as pd
import streamlit as st

# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================
st.set_page_config(
    page_title="Hostel Meal Evaluation System",
    page_icon="🍽️",
    layout="wide",
    initial_sidebar_state="expanded"
)

DATA_FILE = "meal_evaluations.csv"
MODEL_FILE = "hostel_meal_model.pkl"

FACTORS = [
    "Taste_Rating",
    "Quantity_Rating",
    "Freshness_Rating",
    "Cleanliness_Rating"
]

COLUMNS = [
    "Date", "Day", "Meal_Type", "Dish_Name",
    "Taste_Rating", "Quantity_Rating",
    "Freshness_Rating", "Cleanliness_Rating",
    "Overall_Rating"
]

# =====================================================
# 2. PROFESSIONAL DESIGN
# =====================================================
st.markdown("""
<style>
    .stApp {
        background: #F4F7F3;
    }

    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #103C30, #185743);
    }

    [data-testid="stSidebar"] * {
        color: #F3F8F2;
    }

    .block-container {
        padding-top: 1.8rem;
        padding-bottom: 2rem;
        max-width: 1500px;
    }

    h1, h2, h3 {
        color: #174C3B;
    }

    [data-testid="stMetric"] {
        background: #FFFFFF;
        padding: 20px;
        border: 1px solid #DDE9DF;
        border-radius: 16px;
        box-shadow: 0 3px 12px rgba(20, 65, 45, 0.05);
    }

    [data-testid="stMetricLabel"] {
        color: #537568;
    }

    [data-testid="stMetricValue"] {
        color: #174C3B;
    }

    [data-testid="stVerticalBlockBorderWrapper"] {
        background: #FFFFFF;
        border-radius: 16px;
        border-color: #DFE9E0;
    }

    .hero {
        background: linear-gradient(115deg, #DDEFE0, #F8F8EF);
        padding: 30px;
        border-radius: 20px;
        border: 1px solid #D5E7D7;
        margin-bottom: 24px;
    }

    .hero h1 {
        font-size: 35px;
        margin-bottom: 8px;
    }

    .hero p {
        color: #46685A;
        font-size: 16px;
        margin-bottom: 0;
    }

    .section-note {
        color: #648072;
        font-size: 14px;
        margin-top: -10px;
        margin-bottom: 18px;
    }

    .insight {
        padding: 15px;
        border-radius: 12px;
        background: #E8F3E9;
        color: #20543D;
        margin: 8px 0;
    }

    div.stButton > button {
        background: #176448;
        color: white;
        border: none;
        border-radius: 10px;
        padding: 10px 18px;
        font-weight: 600;
        width: 100%;
    }

    div.stButton > button:hover {
        background: #104C36;
        color: white;
        border: none;
    }

    div[data-testid="stForm"] {
        background: white;
        padding: 22px;
        border-radius: 16px;
        border: 1px solid #DFE9E0;
    }

    [data-testid="stDataFrame"] {
        border: 1px solid #DFE9E0;
        border-radius: 12px;
        overflow: hidden;
    }

    hr {
        border-color: #DDE7DF;
    }
</style>
""", unsafe_allow_html=True)

# =====================================================
# 3. LOAD MODEL AND DATA
# =====================================================
if not os.path.exists(MODEL_FILE):
    st.error(
        f"Model file '{MODEL_FILE}' was not found. "
        "Place it in the project folder."
    )
    st.stop()

@st.cache_resource
def load_model():
    return joblib.load(MODEL_FILE)

try:
    model = load_model()
except Exception as e:
    st.error(f"Could not load the ML model: {e}")
    st.stop()


def load_evaluations():
    if os.path.exists(DATA_FILE):
        try:
            df = pd.read_csv(DATA_FILE)

            if df.empty:
                return pd.DataFrame(columns=COLUMNS)

            for col in COLUMNS:
                if col not in df.columns:
                    df[col] = None

            for col in FACTORS + ["Overall_Rating"]:
                df[col] = pd.to_numeric(
                    df[col], errors="coerce"
                )

            return df
        except Exception as e:
            st.error(f"Could not read evaluation data: {e}")
            st.stop()

    return pd.DataFrame(columns=COLUMNS)


evaluations = load_evaluations()

# =====================================================
# 4. SIDEBAR NAVIGATION
# =====================================================
with st.sidebar:
    st.markdown(
        """
        <div style="text-align:center;padding:18px 0 22px;">
            <div style="font-size:48px;">🍽️</div>
            <div style="font-size:24px;font-weight:800;">
                Hostel Meal
            </div>
            <div style="font-size:24px;font-weight:800;color:#B8E59B;">
                Evaluation System
            </div>
            <div style="font-size:12px;margin-top:10px;">
                Better meals. Better feedback.
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "🏠 Dashboard",
            "⭐ Rate a Meal",
            "📋 Evaluations",
            "📊 Analytics",
            "🤖 Rating Prediction",
            "ℹ️ About Project"
        ],
        label_visibility="visible"
    )

    st.divider()

    st.caption("AI/ML • Food Quality Analytics")
    st.caption("Hostel Meal Evaluation System")

# =====================================================
# 5. SHARED FUNCTIONS
# =====================================================
def predict_rating(taste, quantity, freshness, cleanliness):
    features = [[taste, quantity, freshness, cleanliness]]
    return float(model.predict(features)[0])


def save_evaluation(record):
    new_row = pd.DataFrame([record], columns=COLUMNS)

    file_exists = (
        os.path.exists(DATA_FILE)
        and os.path.getsize(DATA_FILE) > 0
    )

    new_row.to_csv(
        DATA_FILE,
        mode="a" if file_exists else "w",
        header=not file_exists,
        index=False
    )


def show_hero(subtitle):
    st.markdown(
        f"""
        <div class="hero">
            <div style="font-size:15px;color:#41705A;">
                🍃 SMART HOSTEL FOOD ANALYTICS
            </div>
            <h1>Hostel Meal Evaluation System</h1>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True
    )


def show_metrics(df):
    if df.empty:
        avg = 0
        total = 0
        best = "—"
        needs_attention = "—"
    else:
        avg = df["Overall_Rating"].mean()
        total = len(df)

        dish_means = (
            df.dropna(subset=["Dish_Name", "Overall_Rating"])
            .groupby("Dish_Name")["Overall_Rating"]
            .mean()
        )

        best = dish_means.idxmax() if not dish_means.empty else "—"
        needs_attention = (
            dish_means.idxmin() if not dish_means.empty else "—"
        )

    a, b, c, d = st.columns(4)

    a.metric(
        "⭐ Average Rating",
        f"{avg:.2f} / 5" if total else "—"
    )
    b.metric("📝 Total Evaluations", f"{total:,}")
    c.metric("🏆 Best Rated Dish", str(best))
    d.metric("🔎 Needs Improvement", str(needs_attention))


def show_charts(df):
    if df.empty:
        st.info("Submit meal evaluations to unlock your analytics.")
        return

    left, right = st.columns(2)

    with left:
        st.subheader("🏆 Top 5 Rated Dishes")

        top = (
            df.dropna(subset=["Dish_Name", "Overall_Rating"])
            .groupby("Dish_Name")["Overall_Rating"]
            .mean()
            .sort_values(ascending=False)
            .head(5)
        )

        if not top.empty:
            st.bar_chart(top, height=280)
        else:
            st.info("No dish ratings available.")

    with right:
        st.subheader("⚠️ Bottom 5 Rated Dishes")

        bottom = (
            df.dropna(subset=["Dish_Name", "Overall_Rating"])
            .groupby("Dish_Name")["Overall_Rating"]
            .mean()
            .sort_values(ascending=True)
            .head(5)
        )

        if not bottom.empty:
            st.bar_chart(bottom, height=280)
        else:
            st.info("No dish ratings available.")

    left, right = st.columns(2)

    with left:
        st.subheader("🍛 Ratings by Meal Type")

        meal_avg = (
            df.dropna(subset=["Meal_Type", "Overall_Rating"])
            .groupby("Meal_Type")["Overall_Rating"]
            .mean()
            .sort_values(ascending=False)
        )

        if not meal_avg.empty:
            st.bar_chart(meal_avg, height=280)
        else:
            st.info("No meal-type data available.")

    with right:
        st.subheader("✨ Ratings by Quality Factor")

        factor_avg = df[FACTORS].mean().dropna()
        factor_avg.index = [
            "Taste", "Quantity", "Freshness", "Cleanliness"
        ]

        if not factor_avg.empty:
            st.bar_chart(factor_avg, height=280)
        else:
            st.info("No quality-factor ratings available.")

    st.subheader("📈 Overall Rating Distribution")

    distribution = (
        df["Overall_Rating"]
        .dropna()
        .round(1)
        .value_counts()
        .sort_index()
    )

    if not distribution.empty:
        st.bar_chart(distribution, height=250)


def show_rating_form():
    st.subheader("⭐ Share Your Meal Experience")
    st.markdown(
        '<p class="section-note">'
        'Your feedback helps improve hostel food quality.'
        '</p>',
        unsafe_allow_html=True
    )

    with st.form("meal_evaluation_form"):
        col1, col2 = st.columns(2)

        with col1:
            meal_type = st.selectbox(
                "Meal Type",
                ["Breakfast", "Lunch", "Dinner"]
            )

            dish_name = st.text_input(
                "Dish Name",
                placeholder="e.g. Shahi Paneer"
            )

            date = st.date_input(
                "Evaluation Date",
                value=datetime.date.today()
            )

        with col2:
            st.markdown("#### Rate your meal from 1 to 5")

            taste = st.slider("😋 Taste", 1.0, 5.0, 3.0, 0.5)
            quantity = st.slider("🍽️ Quantity", 1.0, 5.0, 3.0, 0.5)
            freshness = st.slider("🥬 Freshness", 1.0, 5.0, 3.0, 0.5)
            cleanliness = st.slider(
                "🧼 Cleanliness", 1.0, 5.0, 3.0, 0.5
            )

        submitted = st.form_submit_button(
            "Submit Meal Evaluation",
            use_container_width=True
        )

    if submitted:
        if not dish_name.strip():
            st.warning("Please enter a dish name.")
        else:
            try:
                prediction = predict_rating(
                    taste, quantity, freshness, cleanliness
                )

                record = {
                    "Date": date.isoformat(),
                    "Day": date.strftime("%A"),
                    "Meal_Type": meal_type,
                    "Dish_Name": dish_name.strip(),
                    "Taste_Rating": taste,
                    "Quantity_Rating": quantity,
                    "Freshness_Rating": freshness,
                    "Cleanliness_Rating": cleanliness,
                    "Overall_Rating": round(prediction, 2)
                }

                save_evaluation(record)
                st.success("Your meal evaluation was saved successfully!")
                st.metric(
                    "Predicted Overall Rating",
                    f"{prediction:.2f} / 5"
                )

                st.rerun()

            except Exception as e:
                st.error(f"Could not submit evaluation: {e}")

# =====================================================
# 6. DASHBOARD PAGE
# =====================================================
if page == "🏠 Dashboard":
    show_hero(
        "Discover meal quality, understand student feedback, "
        "and help make every hostel meal better."
    )

    show_metrics(evaluations)

    st.divider()
    st.subheader("📊 Your Hostel Food Insights")
    show_charts(evaluations)

    if not evaluations.empty:
        st.subheader("💡 Quick Insights")

        dish_avg = (
            evaluations.dropna(
                subset=["Dish_Name", "Overall_Rating"]
            )
            .groupby("Dish_Name")["Overall_Rating"]
            .mean()
        )

        if not dish_avg.empty:
            best_name = dish_avg.idxmax()
            low_name = dish_avg.idxmin()

            a, b = st.columns(2)

            with a:
                st.markdown(
                    f'<div class="insight">🏆 <b>{best_name}</b> '
                    f'is currently the highest-rated dish '
                    f'({dish_avg.max():.2f}/5).</div>',
                    unsafe_allow_html=True
                )

            with b:
                st.markdown(
                    f'<div class="insight">🔎 <b>{low_name}</b> '
                    f'may need attention '
                    f'({dish_avg.min():.2f}/5).</div>',
                    unsafe_allow_html=True
                )

# =====================================================
# 7. RATE A MEAL PAGE
# =====================================================
elif page == "⭐ Rate a Meal":
    show_hero(
        "Tell us how your meal was. Every rating helps "
        "identify what is working and what can improve."
    )
    show_rating_form()

# =====================================================
# 8. EVALUATIONS PAGE
# =====================================================
elif page == "📋 Evaluations":
    show_hero("Review and explore submitted meal evaluations.")

    if not evaluations.empty:
        col1, col2 = st.columns(2)

        with col1:
            selected_meal = st.selectbox(
                "Filter by meal",
                ["All"] + sorted(
                    evaluations["Meal_Type"].dropna().unique().tolist()
                )
            )

        with col2:
            search = st.text_input(
                "Search dish",
                placeholder="Enter dish name..."
            )

        filtered = evaluations.copy()

        if selected_meal != "All":
            filtered = filtered[
                filtered["Meal_Type"] == selected_meal
            ]

        if search.strip():
            filtered = filtered[
                filtered["Dish_Name"].astype(str).str.contains(
                    search.strip(), case=False, na=False
                )
            ]

        st.caption(f"{len(filtered)} evaluation(s) found.")

        st.dataframe(
            filtered,
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "⬇️ Download Evaluations as CSV",
            data=filtered.to_csv(index=False).encode("utf-8"),
            file_name="meal_evaluations_export.csv",
            mime="text/csv"
        )
    else:
        st.info("No evaluations yet. Submit your first meal rating!")

# =====================================================
# 9. ANALYTICS PAGE
# =====================================================
elif page == "📊 Analytics":
    show_hero("Explore dish performance and meal-quality patterns.")
    show_metrics(evaluations)
    show_charts(evaluations)

    if not evaluations.empty:
        st.subheader("📋 Detailed Dish Rankings")

        ranking = (
            evaluations.dropna(
                subset=["Dish_Name", "Overall_Rating"]
            )
            .groupby("Dish_Name")
            .agg(
                Average_Rating=("Overall_Rating", "mean"),
                Number_of_Evaluations=("Overall_Rating", "count")
            )
            .sort_values("Average_Rating", ascending=False)
            .round(2)
        )

        st.dataframe(
            ranking,
            use_container_width=True
        )

# =====================================================
# 10. ML PREDICTION PAGE
# =====================================================
elif page == "🤖 Rating Prediction":
    show_hero(
        "Estimate an overall meal rating using your trained "
        "machine learning model."
    )

    st.subheader("🤖 Predict Overall Meal Rating")

    st.info(
        "Adjust the four quality factors to estimate an overall "
        "rating. This is a model prediction, not a direct review."
    )

    with st.form("prediction_form"):
        left, right = st.columns(2)

        with left:
            taste = st.slider(
                "😋 Taste Rating", 1.0, 5.0, 3.0, 0.5,
                key="pred_taste"
            )
            quantity = st.slider(
                "🍽️ Quantity Rating", 1.0, 5.0, 3.0, 0.5,
                key="pred_quantity"
            )

        with right:
            freshness = st.slider(
                "🥬 Freshness Rating", 1.0, 5.0, 3.0, 0.5,
                key="pred_freshness"
            )
            cleanliness = st.slider(
                "🧼 Cleanliness Rating", 1.0, 5.0, 3.0, 0.5,
                key="pred_cleanliness"
            )

        predict_button = st.form_submit_button(
            "✨ Predict Overall Rating",
            use_container_width=True
        )

    if predict_button:
        try:
            result = predict_rating(
                taste, quantity, freshness, cleanliness
            )

            st.success("Prediction generated successfully.")

            a, b = st.columns([1, 2])

            with a:
                st.metric("Predicted Rating", f"{result:.2f} / 5")

            with b:
                st.progress(
                    max(0.0, min(1.0, result / 5.0))
                )
                st.caption(
                    "Visual scale of the predicted score; "
                    "the output comes from your trained model."
                )

        except Exception as e:
            st.error(f"Prediction failed: {e}")

# =====================================================
# 11. ABOUT PAGE
# =====================================================
elif page == "ℹ️ About Project":
    show_hero(
        "An AI/ML project designed to analyze hostel meal "
        "feedback and estimate overall meal ratings."
    )

    st.subheader("🎯 Project Objectives")

    st.markdown("""
    - Collect ratings for taste, quantity, freshness and cleanliness.
    - Predict an overall meal rating using a trained ML model.
    - Store and review submitted meal evaluations.
    - Analyze dish performance and meal-type ratings.
    - Identify meals that may need improvement.
    """)

    st.subheader("🛠️ Technologies Used")

    a, b, c = st.columns(3)
    a.info("🐍 **Python**\n\nCore programming language")
    b.info("📊 **Pandas**\n\nData handling and analysis")
    c.info("🤖 **Scikit-learn**\n\nMachine learning model")

    st.info(
        "The model provides estimates based on its training data. "
        "Predictions should not be treated as actual student ratings."
    )

# =====================================================
# 12. FOOTER
# =====================================================
st.divider()

st.markdown(
    """
    <div style="text-align:center;padding:12px;color:#6B8778;">
        🍽️ <b>Hostel Meal Evaluation System</b><br>
        <span style="font-size:13px;">
            AI/ML Project • Better Food Through Better Feedback
        </span>
    </div>
    """,
    unsafe_allow_html=True
)
