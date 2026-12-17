"""
MOVENTRA - Physiotherapist Consultation

Patients can view physiotherapist details and send an appointment request.
Patient IDs are checked against the existing patient profile CSV
(module 1/patient_profiles.csv) and the progress CSV
(module 3/patient_progress.csv), so the same Patient ID is used everywhere.

Software prototype: a request is saved for the clinic to review.
It is not a confirmed booking and not medical advice.
"""

from datetime import date, datetime, timedelta
from pathlib import Path
import re
import sys

import pandas as pd
import streamlit as st

# Make the shared theme (module 3/theme.py) importable from this page.
MODULE3_DIR = Path(__file__).resolve().parents[1]
if str(MODULE3_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE3_DIR))

try:
    from theme import apply_theme
except Exception:  # theme is optional; the page still works without it
    def apply_theme():
        return None


# ============================================================
# PAGE CONFIGURATION AND FILE LOCATIONS
# ============================================================

st.set_page_config(
    page_title="MOVENTRA | Physiotherapist Consultation",
    page_icon="🩺",
    layout="wide",
)

apply_theme()

PROJECT_ROOT = MODULE3_DIR.parent

PHYSIO_FILE = MODULE3_DIR / "physiotherapists.csv"
REQUEST_FILE = MODULE3_DIR / "appointment_requests.csv"
PROFILE_FILE = PROJECT_ROOT / "module 1" / "patient_profiles.csv"
PROGRESS_FILE = MODULE3_DIR / "patient_progress.csv"

PHYSIO_COLUMNS = [
    "physio_id", "name", "qualification", "specialization",
    "experience_years", "languages", "location", "consultation_mode",
    "available_days", "time_slots", "contact_email", "about",
    "is_sample_data",
]

REQUEST_COLUMNS = [
    "request_id", "patient_id", "patient_name", "physio_id",
    "physio_name", "preferred_date", "preferred_time",
    "consultation_mode", "reason", "contact", "status", "requested_at",
]

WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
MAX_BOOKING_DAYS = 60


# ============================================================
# DATA HELPERS
# ============================================================

def split_list(value):
    """Turn 'Mon; Wed; Fri' into ['Mon', 'Wed', 'Fri']."""
    return [item.strip() for item in str(value).split(";") if item.strip()]


def read_csv_safe(path, columns):
    """Read a CSV as text; return an empty table if missing or unreadable."""
    try:
        if not path.exists():
            return pd.DataFrame(columns=columns)

        data = pd.read_csv(path, dtype=str).fillna("")

        for column in columns:
            if column not in data.columns:
                data[column] = ""

        return data
    except pd.errors.EmptyDataError:
        return pd.DataFrame(columns=columns)
    except Exception as error:
        st.error(f"Unable to read {path.name}: {error}")
        return pd.DataFrame(columns=columns)


def load_physios():
    data = read_csv_safe(PHYSIO_FILE, PHYSIO_COLUMNS)
    return data[data["physio_id"].str.strip() != ""].reset_index(drop=True)


def load_requests():
    return read_csv_safe(REQUEST_FILE, REQUEST_COLUMNS)[REQUEST_COLUMNS]


def save_request(record):
    existing = load_requests()
    new_row = pd.DataFrame([record], columns=REQUEST_COLUMNS)
    updated = pd.concat([existing, new_row], ignore_index=True)
    updated.to_csv(REQUEST_FILE, index=False)


def next_request_id(requests):
    numbers = []

    for value in requests["request_id"].astype(str):
        match = re.fullmatch(r"REQ-(\d+)", value.strip())
        if match:
            numbers.append(int(match.group(1)))

    return f"REQ-{max(numbers, default=0) + 1:04d}"


def find_patient(patient_id):
    """
    Look up a Patient ID in the registration profiles first, then in the
    progress CSV. Returns a dict (name, contact) or None if not found.
    """
    wanted = patient_id.strip().upper()

    if not wanted:
        return None

    profiles = read_csv_safe(
        PROFILE_FILE,
        ["patient_id", "patient_name", "phone", "email"],
    )

    match = profiles[profiles["patient_id"].str.strip().str.upper() == wanted]

    if not match.empty:
        row = match.iloc[0]
        contact = row["phone"].strip() or row["email"].strip()
        return {
            "patient_id": row["patient_id"].strip(),
            "name": row["patient_name"].strip(),
            "contact": contact,
        }

    progress = read_csv_safe(PROGRESS_FILE, ["patient_id", "patient_name"])

    match = progress[progress["patient_id"].str.strip().str.upper() == wanted]

    if not match.empty:
        row = match.iloc[-1]
        return {
            "patient_id": wanted,
            "name": row["patient_name"].strip(),
            "contact": "",
        }

    return None


# ============================================================
# HEADER
# ============================================================

st.title("MOVENTRA")
st.subheader("Physiotherapist Consultation")
st.caption(
    "View physiotherapist details and request an appointment. "
    "Your request is sent to the clinic for review."
)

physios = load_physios()

directory_tab, request_tab, status_tab = st.tabs(
    ["Our Physiotherapists", "Request Appointment", "My Requests"]
)


# ============================================================
# TAB 1 - PHYSIOTHERAPIST DIRECTORY
# ============================================================

with directory_tab:

    st.markdown("### Meet the Physiotherapists")

    if physios.empty:
        st.info(
            "No physiotherapist details are available yet. "
            "Add them to physiotherapists.csv in the module 3 folder."
        )

    else:
        if (physios["is_sample_data"].str.upper() == "YES").any():
            st.info(
                "These are sample physiotherapist profiles for the project "
                "prototype. Replace them with real details in "
                "physiotherapists.csv."
            )

        modes = sorted({
            mode
            for value in physios["consultation_mode"]
            for mode in split_list(value)
        })

        mode_filter = st.selectbox(
            "Show consultations",
            ["All"] + modes,
            key="physio_mode_filter",
        )

        shown = physios

        if mode_filter != "All":
            shown = physios[
                physios["consultation_mode"].apply(
                    lambda value: mode_filter in split_list(value)
                )
            ]

        columns = st.columns(2)

        for position, (_, physio) in enumerate(shown.iterrows()):

            with columns[position % 2]:

                with st.container(border=True):

                    st.markdown(f"#### {physio['name']}")
                    st.write(f"**{physio['specialization']}**")

                    st.write(f"**Qualification:** {physio['qualification']}")
                    st.write(
                        f"**Experience:** {physio['experience_years']} years"
                    )
                    st.write(f"**Languages:** {physio['languages']}")
                    st.write(f"**Location:** {physio['location']}")
                    st.write(
                        f"**Consultation:** "
                        f"{', '.join(split_list(physio['consultation_mode']))}"
                    )
                    st.write(
                        f"**Available days:** "
                        f"{', '.join(split_list(physio['available_days']))}"
                    )
                    st.write(
                        f"**Time slots:** "
                        f"{', '.join(split_list(physio['time_slots']))}"
                    )

                    if physio["about"]:
                        st.caption(physio["about"])

                    if physio["contact_email"]:
                        st.write(f"**Email:** {physio['contact_email']}")

        if shown.empty:
            st.warning("No physiotherapist offers this consultation type.")

        st.caption("Use the Request Appointment tab to send a request.")


# ============================================================
# TAB 2 - REQUEST APPOINTMENT
# ============================================================

with request_tab:

    st.markdown("### Request an Appointment")

    if physios.empty:
        st.info("Appointments cannot be requested until physiotherapist "
                "details are added.")

    else:
        physio_names = {
            f"{row['name']} — {row['specialization']}": row["physio_id"]
            for _, row in physios.iterrows()
        }

        # Choosing the physiotherapist is outside the form so the day,
        # time and consultation-type options update immediately.
        chosen_label = st.selectbox(
            "Physiotherapist",
            list(physio_names),
            key="request_physio",
        )

        chosen = physios[
            physios["physio_id"] == physio_names[chosen_label]
        ].iloc[0]

        available_days = split_list(chosen["available_days"])
        time_slots = split_list(chosen["time_slots"])
        modes = split_list(chosen["consultation_mode"]) or ["In-person"]

        st.write(
            f"**Available days:** {', '.join(available_days) or 'Not listed'}"
        )

        with st.form("appointment_request_form", clear_on_submit=False):

            patient_id_input = st.text_input(
                "Patient ID",
                placeholder="Example: MOV-0001",
                help="Use the Patient ID you received at registration.",
            )

            c1, c2 = st.columns(2)

            with c1:
                preferred_date = st.date_input(
                    "Preferred Date",
                    value=date.today() + timedelta(days=1),
                    min_value=date.today(),
                    max_value=date.today() + timedelta(days=MAX_BOOKING_DAYS),
                )

            with c2:
                preferred_time = st.selectbox(
                    "Preferred Time",
                    time_slots or ["Not listed"],
                )

            consultation_mode = st.radio(
                "Consultation Type",
                modes,
                horizontal=True,
            )

            reason = st.text_area(
                "Reason for consultation",
                max_chars=300,
                placeholder="Briefly describe what you would like help with.",
            )

            contact_override = st.text_input(
                "Contact phone or email (optional)",
                placeholder="Leave blank to use your registered contact",
            )

            submitted = st.form_submit_button(
                "Send Appointment Request",
                type="primary",
                use_container_width=True,
            )

        if submitted:

            patient = find_patient(patient_id_input)
            weekday = WEEKDAYS[preferred_date.weekday()]
            requests = load_requests()

            if not patient_id_input.strip():
                st.error("Please enter your Patient ID.")

            elif patient is None:
                st.error(
                    "Patient ID not found. Please check it, or register "
                    "first using the Patient Registration page."
                )

            elif not time_slots:
                st.error("This physiotherapist has no time slots listed.")

            elif weekday not in available_days:
                st.error(
                    f"{chosen['name']} is not available on "
                    f"{preferred_date.strftime('%A')}. "
                    f"Please choose one of: {', '.join(available_days)}."
                )

            elif not reason.strip():
                st.error("Please describe the reason for the consultation.")

            elif (
                (requests["patient_id"].str.upper() == patient["patient_id"].upper())
                & (requests["physio_id"] == chosen["physio_id"])
                & (requests["preferred_date"] == str(preferred_date))
                & (requests["preferred_time"] == preferred_time)
                & (requests["status"] == "Pending")
            ).any():
                st.warning(
                    "You already have a pending request for this "
                    "physiotherapist, date and time."
                )

            else:
                contact = contact_override.strip() or patient["contact"]

                record = {
                    "request_id": next_request_id(requests),
                    "patient_id": patient["patient_id"],
                    "patient_name": patient["name"],
                    "physio_id": chosen["physio_id"],
                    "physio_name": chosen["name"],
                    "preferred_date": str(preferred_date),
                    "preferred_time": preferred_time,
                    "consultation_mode": consultation_mode,
                    "reason": reason.strip(),
                    "contact": contact,
                    "status": "Pending",
                    "requested_at": datetime.now().strftime(
                        "%Y-%m-%d %H:%M:%S"
                    ),
                }

                try:
                    save_request(record)

                    st.success(
                        f"Request {record['request_id']} sent to "
                        f"{chosen['name']}."
                    )
                    st.info(
                        "This is a request, not a confirmed booking. "
                        "The clinic will contact you to confirm."
                    )

                    if not contact:
                        st.warning(
                            "No contact details are saved for this Patient ID, "
                            "so the clinic may not be able to reach you. "
                            "Please send another request with a phone number "
                            "or email."
                        )

                except Exception as error:
                    st.error(f"Unable to save your request: {error}")


# ============================================================
# TAB 3 - MY REQUESTS
# ============================================================

with status_tab:

    st.markdown("### Check My Requests")

    lookup_id = st.text_input(
        "Patient ID",
        placeholder="Example: MOV-0001",
        key="status_patient_id",
    )

    if st.button("Show My Requests", type="primary", key="status_button"):

        if not lookup_id.strip():
            st.warning("Please enter your Patient ID.")

        else:
            requests = load_requests()

            mine = requests[
                requests["patient_id"].str.strip().str.upper()
                == lookup_id.strip().upper()
            ]

            if mine.empty:
                st.info("No appointment requests found for this Patient ID.")

            else:
                st.write(f"Found **{len(mine)}** request(s).")

                st.dataframe(
                    mine[
                        [
                            "request_id", "physio_name", "preferred_date",
                            "preferred_time", "consultation_mode", "status",
                            "requested_at",
                        ]
                    ].rename(columns={
                        "request_id": "Request",
                        "physio_name": "Physiotherapist",
                        "preferred_date": "Date",
                        "preferred_time": "Time",
                        "consultation_mode": "Type",
                        "status": "Status",
                        "requested_at": "Requested On",
                    }),
                    use_container_width=True,
                    hide_index=True,
                )

                st.caption(
                    "Status stays 'Pending' until the clinic updates it."
                )


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption("MOVENTRA | Physiotherapist Consultation")
st.caption(
    "This software prototype does not provide medical diagnosis. "
    "For urgent symptoms, contact a doctor or emergency services."
)
