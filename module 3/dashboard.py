
"""
MOVENTRA - Module 3: Patient Progress Dashboard

Run from project root:
python -m streamlit run "module 3/dashboard.py"

Software progress-monitoring prototype.
Not a clinical assessment.
"""

from pathlib import Path
from datetime import date

import altair as alt
import pandas as pd
import streamlit as st

try:
    from theme import apply_theme  # shared look and feel (module 3/theme.py)
except Exception:  # the dashboard still works without the theme file
    def apply_theme():
        return None


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="MOVENTRA | Patient Progress",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
CSV_PATH = BASE_DIR / "patient_progress.csv"


# ============================================================
# CSV STRUCTURE
# ============================================================

CSV_COLUMNS = [
    "patient_id", "patient_name", "age", "training_arm",
    "session_number", "session_date",
    "balloon_score", "balloon_accuracy", "balloon_attempts",
    "balloon_successful_targets", "balloon_time_sec",
    "path_score", "path_accuracy", "path_checkpoints_completed",
    "path_time_sec", "path_distance_moved",
    "sorting_score", "sorting_accuracy", "sorting_correct",
    "sorting_wrong", "sorting_targets_completed",
    "sorting_time_sec", "sorting_distance_moved",
    "is_sample_data",
]


GAME_FIELDS = {
    "Balloon Reach": {
        "score": "balloon_score",
        "time": "balloon_time_sec",
        "details": [
            ("Attempts", "balloon_attempts"),
            ("Successful targets", "balloon_successful_targets"),
        ],
        "played_fields": [
            "balloon_score",
            "balloon_accuracy",
            "balloon_attempts",
            "balloon_successful_targets",
            "balloon_time_sec",
        ],
    },

    "Follow the Path": {
        "score": "path_score",
        "time": "path_time_sec",
        "details": [
            ("Checkpoints completed", "path_checkpoints_completed"),
            ("Distance moved", "path_distance_moved"),
        ],
        "played_fields": [
            "path_score",
            "path_accuracy",
            "path_checkpoints_completed",
            "path_time_sec",
            "path_distance_moved",
        ],
    },

    "Object Sorting": {
        "score": "sorting_score",
        "time": "sorting_time_sec",
        "details": [
            ("Correct", "sorting_correct"),
            ("Incorrect", "sorting_wrong"),
            ("Targets completed", "sorting_targets_completed"),
            ("Distance moved", "sorting_distance_moved"),
        ],
        "played_fields": [
            "sorting_score",
            "sorting_accuracy",
            "sorting_correct",
            "sorting_wrong",
            "sorting_targets_completed",
            "sorting_time_sec",
            "sorting_distance_moved",
        ],
    },
}


# ============================================================
# STYLING
# ============================================================

st.markdown("""
<style>

.block-container {
    padding-top: 1.5rem;
    padding-bottom: 2rem;
}

.patient-card {
    background-color: white;
    border: 1px solid #e5e7eb;
    border-radius: 12px;
    padding: 18px;
    margin-bottom: 12px;
}

.insight-card {
    background-color: white;
    border: 1px solid #e5e7eb;
    border-left: 4px solid #6558c8;
    border-radius: 10px;
    padding: 14px 17px;
    margin-bottom: 12px;
}

.game-card {
    background-color: white;
    border: 1px solid #e5e7eb;
    border-radius: 12px;
    padding: 15px;
    min-height: 150px;
}

</style>
""", unsafe_allow_html=True)

apply_theme()


# ============================================================
# DATA MANAGEMENT
# ============================================================

def empty_data():
    return pd.DataFrame(columns=CSV_COLUMNS)


def load_data():

    if not CSV_PATH.exists():
        return empty_data()

    try:
        df = pd.read_csv(CSV_PATH)

        if df.empty:
            return empty_data()

    except pd.errors.EmptyDataError:
        return empty_data()

    except Exception as exc:
        st.error(f"Unable to load patient data: {exc}")
        return empty_data()

    text_columns = [
        "patient_id",
        "patient_name",
        "training_arm",
        "session_date",
        "is_sample_data",
    ]

    for column in CSV_COLUMNS:

        if column not in df.columns:

            if column in text_columns:
                df[column] = ""
            else:
                df[column] = 0

    for column in text_columns:
        df[column] = (
            df[column]
            .fillna("")
            .astype(str)
            .str.strip()
        )

    numeric_columns = [
        column for column in CSV_COLUMNS
        if column not in text_columns
    ]

    for column in numeric_columns:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        ).fillna(0)

    df["patient_id"] = df["patient_id"].str.upper()
    df["is_sample_data"] = df["is_sample_data"].str.upper()

    return df[CSV_COLUMNS]


def save_session(row):

    current_data = load_data()

    new_record = pd.DataFrame(
        [row],
        columns=CSV_COLUMNS
    )

    updated_data = pd.concat(
        [current_data, new_record],
        ignore_index=True
    )

    updated_data.to_csv(
        CSV_PATH,
        index=False
    )


def fmt_num(value, decimals=0):

    try:
        if pd.isna(value):
            return "—"

        return f"{float(value):,.{decimals}f}"

    except (TypeError, ValueError):
        return "—"


def patient_rows_for(df, patient_id):

    rows = df[
        df["patient_id"] == patient_id
    ].copy()

    rows["_session_sort"] = pd.to_numeric(
        rows["session_number"],
        errors="coerce"
    ).fillna(0)

    return rows.sort_values(
        ["_session_sort", "session_date"]
    )


def game_was_played(row, game_name):

    fields = GAME_FIELDS[game_name]["played_fields"]

    for field in fields:

        value = pd.to_numeric(
            row.get(field, 0),
            errors="coerce"
        )

        if pd.notna(value) and abs(float(value)) > 0:
            return True

    return False


def get_previous_game_session(rows, current, game_name):

    current_number = float(
        current["session_number"]
    )

    previous_rows = rows[
        rows["_session_sort"] < current_number
    ].copy()

    previous_rows = previous_rows[
        previous_rows.apply(
            lambda row: game_was_played(
                row,
                game_name
            ),
            axis=1
        )
    ]

    if previous_rows.empty:
        return None

    return previous_rows.iloc[-1]


def patient_label(row):

    name = row["patient_name"] or "Unnamed Patient"

    return f'{row["patient_id"]} — {name}'


# ============================================================
# PROGRESS GRAPH HELPERS (Patient Feedback page)
# ============================================================

# Colour-blind-friendly palette; each game also has its own marker shape
# so the graphs do not depend on colour alone.
GAME_STYLE = {
    "Balloon Reach": {"color": "#0072B2", "shape": "circle"},
    "Follow the Path": {"color": "#D55E00", "shape": "square"},
    "Object Sorting": {"color": "#009E73", "shape": "triangle-up"},
}

GAME_ACCURACY_FIELD = {
    "Balloon Reach": "balloon_accuracy",
    "Follow the Path": "path_accuracy",
    "Object Sorting": "sorting_accuracy",
}


def build_progress_frame(rows):
    """
    One row per (session, game) where that game was actually played.
    Sessions where a game has no recorded activity are left out, so
    they appear as gaps instead of misleading zero values.
    """

    rows = rows.reset_index(drop=True)

    # Session numbers are normally unique per patient. If they are not
    # (for example mixed test data), fall back to the order recorded.
    numbers_are_unique = rows["session_number"].is_unique

    x_title = "Session number" if numbers_are_unique else "Session (order recorded)"

    records = []

    for position, (_, row) in enumerate(rows.iterrows(), start=1):

        session_label = (
            int(row["session_number"])
            if numbers_are_unique
            else position
        )

        for game_name, cfg in GAME_FIELDS.items():

            if not game_was_played(row, game_name):
                continue

            records.append({
                "session": session_label,
                "date": row["session_date"] or "Not recorded",
                "game": game_name,
                "score": float(row[cfg["score"]]),
                "accuracy": float(row[GAME_ACCURACY_FIELD[game_name]]),
                "time_sec": float(row[cfg["time"]]),
            })

    return pd.DataFrame(records), x_title


def progress_chart(df, y_field, y_title, x_title, games, height=280, domain=None):
    """Line chart with markers (and value labels when there are few sessions)."""

    color_scale = alt.Scale(
        domain=list(games),
        range=[GAME_STYLE[name]["color"] for name in games],
    )

    shape_scale = alt.Scale(
        domain=list(games),
        range=[GAME_STYLE[name]["shape"] for name in games],
    )

    y_scale = alt.Scale(domain=domain) if domain else alt.Scale(zero=True)

    base = alt.Chart(df).encode(
        x=alt.X(
            "session:O",
            title=x_title,
            axis=alt.Axis(labelAngle=0),
        ),
        y=alt.Y(
            f"{y_field}:Q",
            title=y_title,
            scale=y_scale,
        ),
        color=alt.Color(
            "game:N",
            scale=color_scale,
            legend=(
                alt.Legend(title="Game", orient="bottom")
                if len(games) > 1
                else None
            ),
        ),
        tooltip=[
            alt.Tooltip("game:N", title="Game"),
            alt.Tooltip("session:O", title="Session"),
            alt.Tooltip("date:N", title="Date"),
            alt.Tooltip(f"{y_field}:Q", title=y_title, format=",.1f"),
        ],
    )

    line = base.mark_line(strokeWidth=3)

    points = base.mark_point(filled=True, size=110).encode(
        shape=alt.Shape("game:N", scale=shape_scale, legend=None)
    )

    layers = [line, points]

    # Value labels only for single-game graphs; with three overlapping
    # lines they would hide each other (tooltips show every value).
    if len(games) == 1 and df["session"].nunique() <= 12:
        layers.append(
            base.mark_text(dy=-14, fontSize=12, fontWeight="bold").encode(
                text=alt.Text(f"{y_field}:Q", format=",.0f")
            )
        )

    return (
        alt.layer(*layers)
        .properties(height=height)
        .configure_axis(labelFontSize=12, titleFontSize=13)
        .configure_legend(labelFontSize=12, titleFontSize=13)
    )


def change_text(first_value, last_value, unit=""):
    """Plain description of the change between two recorded values."""

    difference = last_value - first_value

    if difference > 0:
        return f"up by {fmt_num(difference, 1)}{unit}"

    if difference < 0:
        return f"down by {fmt_num(abs(difference), 1)}{unit}"

    return "unchanged"


def render_progress_graphs(rows):
    """Patient-level graphs across all sessions and all three games."""

    st.markdown("### Performance Across Sessions")

    st.caption(
        "Each point is one recorded session. Sessions where a game was "
        "not played are left out rather than shown as zero."
    )

    frame, x_title = build_progress_frame(rows)

    if frame.empty:
        st.info("No game activity has been recorded for this patient yet.")
        return

    played_games = [
        name for name in GAME_FIELDS
        if (frame["game"] == name).any()
    ]

    if frame["session"].nunique() < 2:
        st.info(
            "Only one session is recorded so far. "
            "Trends will appear after more sessions are saved."
        )

    tab_names = ["All Games"] + list(GAME_FIELDS)

    tabs = st.tabs(tab_names)

    # ---------------- ALL GAMES TAB ----------------

    with tabs[0]:

        st.markdown("#### Score by game")

        st.caption(
            "Games use different scoring scales, so each game has its own graph."
        )

        score_columns = st.columns(3)

        for column, game_name in zip(score_columns, GAME_FIELDS):

            with column:

                st.markdown(f"**{game_name}**")

                game_df = frame[frame["game"] == game_name]

                if game_df.empty:
                    st.info("Not played yet.")
                else:
                    st.altair_chart(
                        progress_chart(
                            game_df, "score", "Score", x_title,
                            [game_name], height=240,
                        ),
                        use_container_width=True,
                    )

        st.markdown("#### Accuracy comparison (all games)")

        st.altair_chart(
            progress_chart(
                frame, "accuracy", "Accuracy (%)", x_title,
                played_games, height=300, domain=[0, 100],
            ),
            use_container_width=True,
        )

        st.markdown("#### Game summary")

        summary = []

        for game_name in played_games:

            game_df = frame[frame["game"] == game_name]

            summary.append({
                "Game": game_name,
                "Sessions played": len(game_df),
                "Best score": game_df["score"].max(),
                "Average score": round(game_df["score"].mean(), 1),
                "Latest score": game_df["score"].iloc[-1],
                "Latest accuracy (%)": round(game_df["accuracy"].iloc[-1], 1),
                "Score change since first session": (
                    game_df["score"].iloc[-1] - game_df["score"].iloc[0]
                ),
            })

        st.dataframe(
            pd.DataFrame(summary),
            use_container_width=True,
            hide_index=True,
        )

    # ---------------- ONE TAB PER GAME ----------------

    for tab, game_name in zip(tabs[1:], GAME_FIELDS):

        with tab:

            game_df = frame[frame["game"] == game_name]

            if game_df.empty:
                st.info(f"No {game_name} activity has been recorded yet.")
                continue

            first = game_df.iloc[0]
            last = game_df.iloc[-1]

            m1, m2, m3, m4 = st.columns(4)

            m1.metric("Sessions played", len(game_df))
            m2.metric("Best score", fmt_num(game_df["score"].max(), 1))
            m3.metric("Latest score", fmt_num(last["score"], 1))
            m4.metric(
                "Latest accuracy",
                f"{fmt_num(last['accuracy'], 1)}%",
            )

            if len(game_df) >= 2:

                st.markdown(
                    f"""
                    <div class="insight-card">
                        <b>Change since first recorded session</b><br>
                        Score {change_text(first["score"], last["score"])},
                        accuracy {change_text(first["accuracy"], last["accuracy"], " percentage points")}.
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            g1, g2, g3 = st.columns(3)

            with g1:
                st.markdown("**Score**")
                st.altair_chart(
                    progress_chart(
                        game_df, "score", "Score", x_title,
                        [game_name], height=250,
                    ),
                    use_container_width=True,
                )

            with g2:
                st.markdown("**Accuracy**")
                st.altair_chart(
                    progress_chart(
                        game_df, "accuracy", "Accuracy (%)", x_title,
                        [game_name], height=250, domain=[0, 100],
                    ),
                    use_container_width=True,
                )

            with g3:
                st.markdown("**Activity time**")
                st.altair_chart(
                    progress_chart(
                        game_df, "time_sec", "Time (seconds)", x_title,
                        [game_name], height=250,
                    ),
                    use_container_width=True,
                )

    st.caption(
        "Graphs show saved software data only. They are not a clinical "
        "assessment or treatment recommendation."
    )


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.title("🧠 MOVENTRA")

st.sidebar.caption(
    "Patient Progress Dashboard"
)

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Session History",
        "Patient Feedback",
        "Add Session",
    ],
)

st.sidebar.divider()

st.sidebar.caption(
    "Rehabilitation progress monitoring system"
)

st.sidebar.caption(
    "Software-generated summaries are not clinical assessments."
)


# ============================================================
# HEADER
# ============================================================

st.title("MOVENTRA")

st.subheader(
    "Stroke Rehabilitation Progress Dashboard"
)

st.caption(
    "Balloon Reach  •  Follow the Path  •  Object Sorting"
)

data = load_data()

valid_data = data[
    data["patient_id"] != ""
]


# ============================================================
# PATIENT SELECTION
# ============================================================

selected_id = None
selected_label = None

if not valid_data.empty and page != "Add Session":

    options_df = (
        valid_data[
            ["patient_id", "patient_name"]
        ]
        .drop_duplicates()
        .sort_values("patient_id")
    )

    option_map = {
        patient_label(row): row["patient_id"]
        for _, row in options_df.iterrows()
    }

    if page == "Dashboard":

        selected_label = st.selectbox(
            "Select Patient",
            list(option_map),
            key="dashboard_patient"
        )

    elif page == "Session History":

        selected_label = st.selectbox(
            "Select Patient",
            list(option_map),
            key="history_patient"
        )

    elif page == "Patient Feedback":

        selected_label = st.selectbox(
            "Select Patient",
            list(option_map),
            key="feedback_patient"
        )

    selected_id = option_map[selected_label]


# ============================================================
# DASHBOARD PAGE
# ============================================================

if page == "Dashboard":

    st.markdown("## Patient Overview")

    if selected_id is None:

        st.info(
            "No patient records are available yet. "
            "Use Add Session to enter patient session details."
        )

    else:

        rows = patient_rows_for(
            data,
            selected_id
        )

        latest = rows.iloc[-1]

        # PATIENT INFORMATION

        st.markdown("### Patient Information")

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Patient ID",
            selected_id
        )

        c2.metric(
            "Patient Name",
            latest["patient_name"] or "—"
        )

        c3.metric(
            "Age",
            fmt_num(latest["age"]) if latest["age"] else "—"
        )

        c4.metric(
            "Training Arm",
            latest["training_arm"] or "Not specified"
        )

        st.divider()

        # SESSION INFORMATION

        st.markdown("### Latest Recorded Session")

        a, b, c = st.columns(3)

        a.metric(
            "Session Number",
            fmt_num(latest["session_number"])
        )

        b.metric(
            "Session Date",
            latest["session_date"] or "Not recorded"
        )

        c.metric(
            "Total Sessions",
            len(rows)
        )

        st.divider()

        # GAME INFORMATION

        st.markdown("### Rehabilitation Activities")

        game_columns = st.columns(3)

        for column, game_name in zip(
            game_columns,
            GAME_FIELDS
        ):

            cfg = GAME_FIELDS[game_name]

            with column:

                st.markdown(
                    f"#### {game_name}"
                )

                if game_was_played(
                    latest,
                    game_name
                ):

                    st.metric(
                        "Recorded Score",
                        fmt_num(
                            latest[cfg["score"]],
                            1
                        )
                    )

                    for label, field in cfg["details"]:

                        st.write(
                            f"**{label}:** "
                            f"{fmt_num(latest[field], 1)}"
                        )

                    elapsed = latest[cfg["time"]]

                    if elapsed > 0:

                        st.write(
                            f"**Duration:** "
                            f"{fmt_num(elapsed, 1)} seconds"
                        )

                else:

                    st.info(
                        "No activity recorded in this session."
                    )

        st.divider()

        # SESSION INSIGHTS

        st.markdown("### Rehabilitation Session Insights")

        played_games = [
            game_name
            for game_name in GAME_FIELDS
            if game_was_played(
                latest,
                game_name
            )
        ]

        st.markdown(
            f"""
            <div class="insight-card">
                <b>Session Activity</b><br>
                The patient has recorded activity in
                <b>{len(played_games)} out of 3 rehabilitation games</b>
                during the latest session.
            </div>
            """,
            unsafe_allow_html=True
        )

        if played_games:

            for game_name in played_games:

                cfg = GAME_FIELDS[game_name]

                score = latest[cfg["score"]]

                st.markdown(
                    f"""
                    <div class="insight-card">
                        <b>{game_name}</b><br>
                        Recorded score: {fmt_num(score, 1)}
                    </div>
                    """,
                    unsafe_allow_html=True
                )

        else:

            st.info(
                "No rehabilitation game activity was recorded."
            )

        # SESSION SUMMARY

        st.markdown("### Session Summary")

        s1, s2, s3 = st.columns(3)

        s1.metric(
            "Total Sessions",
            len(rows)
        )

        s2.metric(
            "Games Played",
            f"{len(played_games)} / 3"
        )

        s3.metric(
            "Training Arm",
            latest["training_arm"] or "Not specified"
        )

        st.divider()

        # RECENT ACTIVITY

        st.markdown("### Recent Session Activity")

        recent = rows.tail(5).copy()

        recent_display = recent[
            [
                "session_number",
                "session_date",
                "training_arm",
            ]
        ].rename(
            columns={
                "session_number": "Session",
                "session_date": "Date",
                "training_arm": "Training Arm",
            }
        )

        st.dataframe(
            recent_display,
            use_container_width=True,
            hide_index=True
        )


# ============================================================
# SESSION HISTORY PAGE
# ============================================================

elif page == "Session History":

    st.markdown("## Session History")

    if selected_id is None:

        st.info("No patient records are available.")

    else:

        rows = patient_rows_for(
            data,
            selected_id
        )

        st.write(
            f"Showing **{len(rows)} sessions** "
            f"for **{selected_label}**."
        )

        display_columns = [
            "session_number",
            "session_date",
            "training_arm",
            "balloon_score",
            "balloon_successful_targets",
            "balloon_time_sec",
            "path_score",
            "path_checkpoints_completed",
            "path_time_sec",
            "sorting_score",
            "sorting_correct",
            "sorting_wrong",
            "sorting_time_sec",
        ]

        display = rows[
            display_columns
        ].rename(
            columns={
                "session_number": "Session",
                "session_date": "Date",
                "training_arm": "Training Arm",
                "balloon_score": "Balloon Score",
                "balloon_successful_targets": "Balloon Targets",
                "balloon_time_sec": "Balloon Time (sec)",
                "path_score": "Path Score",
                "path_checkpoints_completed": "Path Checkpoints",
                "path_time_sec": "Path Time (sec)",
                "sorting_score": "Sorting Score",
                "sorting_correct": "Sorting Correct",
                "sorting_wrong": "Sorting Incorrect",
                "sorting_time_sec": "Sorting Time (sec)",
            }
        )

        st.dataframe(
            display,
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "Download Session History",
            rows.to_csv(index=False).encode("utf-8"),
            file_name=f"{selected_id}_session_history.csv",
            mime="text/csv",
        )


# ============================================================
# PATIENT FEEDBACK PAGE
# ============================================================

elif page == "Patient Feedback":

    st.markdown("## Patient Feedback")

    st.caption(
        "Review the recorded results after a rehabilitation session."
    )

    if selected_id is None:

        st.info(
            "No patient session records are available."
        )

    else:

        rows = patient_rows_for(
            data,
            selected_id
        )

        render_progress_graphs(rows)

        st.divider()

        st.markdown("### Review a Single Session")

        session_options = []

        for index, row in rows.iterrows():

            session_date = (
                row["session_date"]
                if row["session_date"]
                else "Date not recorded"
            )

            label = (
                f"Session {fmt_num(row['session_number'])}"
                f" — {session_date}"
            )

            session_options.append(
                (index, label)
            )

        selected_session = st.selectbox(
            "Select Session",
            session_options,
            format_func=lambda item: item[1],
            key=f"feedback_session_{selected_id}"
        )

        current = rows.loc[
            selected_session[0]
        ]

        st.divider()

        # PATIENT DETAILS

        st.markdown("### Patient Session Details")

        p1, p2, p3 = st.columns(3)

        p1.metric(
            "Patient",
            current["patient_name"] or selected_id
        )

        p2.metric(
            "Session Number",
            fmt_num(current["session_number"])
        )

        p3.metric(
            "Session Date",
            current["session_date"] or "Not recorded"
        )

        st.divider()

        # GAME SELECTION

        available_games = [
            game_name
            for game_name in GAME_FIELDS
            if game_was_played(
                current,
                game_name
            )
        ]

        if not available_games:

            st.warning(
                "No game activity was recorded in this session."
            )

        else:

            st.markdown("### Rehabilitation Activity Review")

            selected_game = st.selectbox(
                "Select Game",
                available_games,
                key=f"feedback_game_{selected_id}_{selected_session[0]}"
            )

            cfg = GAME_FIELDS[selected_game]

            st.divider()

            st.markdown(
                f"### {selected_game}"
            )

            # GAME METRICS

            m1, m2, m3 = st.columns(3)

            m1.metric(
                "Recorded Score",
                fmt_num(
                    current[cfg["score"]],
                    1
                )
            )

            m2.metric(
                "Recorded Accuracy",
                f"{fmt_num(current.get(
                    'balloon_accuracy' if selected_game == 'Balloon Reach'
                    else 'path_accuracy' if selected_game == 'Follow the Path'
                    else 'sorting_accuracy'
                ), 1)}%"
            )

            m3.metric(
                "Activity Time",
                f"{fmt_num(current[cfg['time']], 1)} sec"
            )

            st.divider()

            # GAME DETAILS

            st.markdown("### Recorded Activity Details")

            for label, field in cfg["details"]:

                st.write(
                    f"**{label}:** "
                    f"{fmt_num(current[field], 1)}"
                )

            st.divider()

            # WRITTEN OBSERVATIONS

            st.markdown("### Session Observations")

            st.write(
                f"The patient completed the recorded "
                f"**{selected_game}** activity."
            )

            st.write(
                f"The recorded game score was "
                f"**{fmt_num(current[cfg['score']], 1)}**."
            )

            for label, field in cfg["details"]:

                st.write(
                    f"- {label}: {fmt_num(current[field], 1)}"
                )

            elapsed = current[cfg["time"]]

            if elapsed > 0:

                st.write(
                    f"The recorded activity duration was "
                    f"**{fmt_num(elapsed, 1)} seconds**."
                )

            # PREVIOUS SESSION COMPARISON

            st.markdown("### Previous Session Comparison")

            previous = get_previous_game_session(
                rows,
                current,
                selected_game
            )

            if previous is not None:

                old_score = float(
                    previous[cfg["score"]]
                )

                new_score = float(
                    current[cfg["score"]]
                )

                difference = new_score - old_score

                st.write(
                    f"Previous recorded score: **{fmt_num(old_score, 1)}**"
                )

                st.write(
                    f"Current recorded score: **{fmt_num(new_score, 1)}**"
                )

                if difference > 0:

                    st.success(
                        f"The recorded score increased by "
                        f"{fmt_num(difference, 1)} points."
                    )

                elif difference < 0:

                    st.info(
                        f"The recorded score decreased by "
                        f"{fmt_num(abs(difference), 1)} points."
                    )

                else:

                    st.info(
                        "The recorded score remained unchanged."
                    )

            else:

                st.info(
                    "No earlier recorded result is available "
                    "for comparison in this game."
                )

        st.divider()

        # OVERALL SUMMARY

        st.markdown("### Overall Session Summary")

        played_games = [
            game_name
            for game_name in GAME_FIELDS
            if game_was_played(
                current,
                game_name
            )
        ]

        st.markdown(
            f"""
            <div class="insight-card">
                <b>Session Completion</b><br>
                Recorded activity in
                <b>{len(played_games)} out of 3 games</b>.
            </div>
            """,
            unsafe_allow_html=True
        )

        if played_games:

            st.write("Games recorded:")

            for game_name in played_games:
                st.write(f"- {game_name}")

        else:

            st.info(
                "No rehabilitation activity is available."
            )

        st.caption(
            "These observations describe saved software data only. "
            "They are not a clinical assessment or treatment recommendation."
        )


# ============================================================
# ADD SESSION PAGE
# ============================================================

elif page == "Add Session":

    st.markdown("## Add Patient Session")

    st.caption(
        "Enter the results recorded by the rehabilitation games."
    )

    with st.form("moventra_add_session"):

        # PATIENT DETAILS

        st.markdown("### Patient Information")

        left, right = st.columns(2)

        with left:

            patient_id = st.text_input(
                "Patient ID",
                placeholder="e.g. P003"
            )

            patient_name = st.text_input(
                "Patient Name"
            )

            age = st.number_input(
                "Age",
                min_value=0,
                max_value=120,
                value=0
            )

        with right:

            training_arm = st.selectbox(
                "Training Arm",
                [
                    "Not specified",
                    "Left",
                    "Right",
                ]
            )

            session_date = st.date_input(
                "Session Date",
                value=date.today()
            )

        st.divider()

        # BALLOON REACH

        st.markdown("### Balloon Reach")

        b1, b2, b3 = st.columns(3)

        balloon_score = b1.number_input(
            "Score",
            min_value=0.0,
            key="b_score"
        )

        balloon_accuracy = b2.number_input(
            "Accuracy (%)",
            min_value=0.0,
            max_value=100.0,
            key="b_accuracy"
        )

        balloon_time = b3.number_input(
            "Time (sec)",
            min_value=0.0,
            key="b_time"
        )

        b4, b5 = st.columns(2)

        balloon_attempts = b4.number_input(
            "Attempts",
            min_value=0,
            step=1
        )

        balloon_success = b5.number_input(
            "Successful Targets",
            min_value=0,
            step=1
        )

        st.divider()

        # FOLLOW THE PATH

        st.markdown("### Follow the Path")

        p1, p2, p3 = st.columns(3)

        path_score = p1.number_input(
            "Score",
            min_value=0.0,
            key="p_score"
        )

        path_accuracy = p2.number_input(
            "Accuracy (%)",
            min_value=0.0,
            max_value=100.0,
            key="p_accuracy"
        )

        path_time = p3.number_input(
            "Time (sec)",
            min_value=0.0,
            key="p_time"
        )

        path_checkpoints = st.number_input(
            "Checkpoints Completed",
            min_value=0,
            step=1
        )

        path_distance = st.number_input(
            "Distance Moved",
            min_value=0.0,
            key="p_distance"
        )

        st.divider()

        # OBJECT SORTING

        st.markdown("### Object Sorting")

        s1, s2, s3 = st.columns(3)

        sorting_score = s1.number_input(
            "Score",
            min_value=0.0,
            key="s_score"
        )

        sorting_accuracy = s2.number_input(
            "Accuracy (%)",
            min_value=0.0,
            max_value=100.0,
            key="s_accuracy"
        )

        sorting_time = s3.number_input(
            "Time (sec)",
            min_value=0.0,
            key="s_time"
        )

        s4, s5, s6, s7 = st.columns(4)

        sorting_correct = s4.number_input(
            "Correct",
            min_value=0,
            step=1
        )

        sorting_wrong = s5.number_input(
            "Incorrect",
            min_value=0,
            step=1
        )

        sorting_targets = s6.number_input(
            "Targets Completed",
            min_value=0,
            step=1
        )

        sorting_distance = s7.number_input(
            "Distance Moved",
            min_value=0.0,
            key="s_distance"
        )

        st.divider()

        submitted = st.form_submit_button(
            "Save Session",
            type="primary"
        )

    # SAVE RECORD

    if submitted:

        if not patient_id.strip() or not patient_name.strip():

            st.error(
                "Please enter both Patient ID and Patient Name."
            )

        else:

            normalized_id = patient_id.strip().upper()

            existing = data[
                data["patient_id"] == normalized_id
            ]

            next_number = (
                int(existing["session_number"].max()) + 1
                if not existing.empty
                else 1
            )

            row = {

                "patient_id": normalized_id,
                "patient_name": patient_name.strip(),
                "age": age,

                "training_arm": (
                    ""
                    if training_arm == "Not specified"
                    else training_arm
                ),

                "session_number": next_number,
                "session_date": str(session_date),

                "balloon_score": balloon_score,
                "balloon_accuracy": balloon_accuracy,
                "balloon_attempts": balloon_attempts,
                "balloon_successful_targets": balloon_success,
                "balloon_time_sec": balloon_time,

                "path_score": path_score,
                "path_accuracy": path_accuracy,
                "path_checkpoints_completed": path_checkpoints,
                "path_time_sec": path_time,
                "path_distance_moved": path_distance,

                "sorting_score": sorting_score,
                "sorting_accuracy": sorting_accuracy,
                "sorting_correct": sorting_correct,
                "sorting_wrong": sorting_wrong,
                "sorting_targets_completed": sorting_targets,
                "sorting_time_sec": sorting_time,
                "sorting_distance_moved": sorting_distance,

                "is_sample_data": "NO",
            }

            try:

                save_session(row)

                st.success(
                    f"Session {next_number} saved successfully "
                    f"for {patient_name}."
                )

                st.info(
                    "Open Dashboard, Session History or "
                    "Patient Feedback to review the saved session."
                )

            except Exception as exc:

                st.error(
                    f"Unable to save session: {exc}"
                )
