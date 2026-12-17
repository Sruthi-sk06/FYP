
from pathlib import Path
from datetime import datetime
import re

import pandas as pd
import streamlit as st
import sys

# Shared look and feel (module 3/theme.py)
_MODULE3_DIR = Path(__file__).resolve().parents[1]
if str(_MODULE3_DIR) not in sys.path:
    sys.path.insert(0, str(_MODULE3_DIR))

try:
    from theme import apply_theme
except Exception:  # the page still works without the theme file
    def apply_theme():
        return None


# ============================================================
# MOVENTRA - PATIENT REGISTRATION AND PROFILE
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROFILE_FOLDER = PROJECT_ROOT / "module 1"
PROFILE_FOLDER.mkdir(parents=True, exist_ok=True)

PROFILE_FILE = PROFILE_FOLDER / "patient_profiles.csv"

PROFILE_COLUMNS = [
    "patient_id",
    "patient_name",
    "age",
    "phone",
    "email",
    "affected_arm",
    "registration_date"
]


# ============================================================
# DATA MANAGEMENT
# ============================================================

def create_profile_file():
    if not PROFILE_FILE.exists():
        pd.DataFrame(columns=PROFILE_COLUMNS).to_csv(
            PROFILE_FILE, index=False
        )


def load_profiles():
    create_profile_file()

    try:
        data = pd.read_csv(PROFILE_FILE, dtype=str)
        data = data.fillna("")

        for column in PROFILE_COLUMNS:
            if column not in data.columns:
                data[column] = ""

        return data[PROFILE_COLUMNS]

    except Exception as error:
        st.error(f"Unable to load patient profiles: {error}")
        return pd.DataFrame(columns=PROFILE_COLUMNS)


def save_profile(profile):
    data = load_profiles()

    new_profile = pd.DataFrame(
        [profile],
        columns=PROFILE_COLUMNS
    )

    updated_data = pd.concat(
        [data, new_profile],
        ignore_index=True
    )

    updated_data.to_csv(PROFILE_FILE, index=False)


# ============================================================
# PATIENT ID GENERATION
# ============================================================

def generate_patient_id(data):
    existing_ids = data["patient_id"].astype(str).tolist()

    numbers = []

    for patient_id in existing_ids:
        match = re.fullmatch(r"MOV-(\d+)", patient_id.strip())

        if match:
            numbers.append(int(match.group(1)))

    next_number = max(numbers, default=0) + 1

    return f"MOV-{next_number:04d}"


# ============================================================
# VALIDATION
# ============================================================

def validate_contact(phone, email):
    phone = phone.strip()
    email = email.strip()

    if not phone and not email:
        return "Please provide at least a phone number or email address."

    if phone:
        digits = re.sub(r"\D", "", phone)

        if not 10 <= len(digits) <= 15:
            return "Enter a valid phone number containing 10–15 digits."

    if email:
        email_pattern = r"^[^@\s]+@[^@\s]+\.[^@\s]+$"

        if not re.fullmatch(email_pattern, email):
            return "Please enter a valid email address."

    return None


def check_duplicate(data, phone, email):
    if phone.strip():
        phone_digits = re.sub(r"\D", "", phone)

        for existing_phone in data["phone"]:
            existing_digits = re.sub(r"\D", "", str(existing_phone))

            if existing_digits and existing_digits == phone_digits:
                return "This phone number is already registered."

    if email.strip():
        existing_emails = data["email"].str.strip().str.lower()

        if email.strip().lower() in existing_emails.values:
            return "This email address is already registered."

    return None


# ============================================================
# PAGE STYLING
# ============================================================

st.markdown("""
<style>
.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

.patient-card {
    background-color: white;
    border: 1px solid #e5e7eb;
    border-radius: 12px;
    padding: 20px;
    margin-bottom: 15px;
}

.section-heading {
    font-size: 22px;
    font-weight: 600;
    margin-bottom: 8px;
}
</style>
""", unsafe_allow_html=True)

apply_theme()


# ============================================================
# HEADER
# ============================================================

st.title("MOVENTRA")
st.subheader("Patient Registration and Profile")

st.caption(
    "Create and access your personal rehabilitation profile."
)

st.divider()

profiles = load_profiles()


# ============================================================
# REGISTRATION AND PROFILE TABS
# ============================================================

registration_tab, profile_tab = st.tabs(
    ["Patient Registration", "View Patient Profile"]
)


# ============================================================
# TAB 1 - PATIENT REGISTRATION
# ============================================================

with registration_tab:

    st.markdown("### Create Your Patient Profile")

    st.write(
        "Enter your details below to register with MOVENTRA."
    )

    with st.form("patient_registration_form"):

        patient_name = st.text_input(
            "Full Name",
            placeholder="Enter your full name"
        )

        age = st.number_input(
            "Age",
            min_value=1,
            max_value=120,
            value=21,
            step=1
        )

        col1, col2 = st.columns(2)

        with col1:
            phone = st.text_input(
                "Phone Number",
                placeholder="Enter phone number"
            )

        with col2:
            email = st.text_input(
                "Email Address",
                placeholder="Enter email address"
            )

        affected_arm = st.selectbox(
            "Affected Arm",
            [
                "Select affected arm",
                "Left",
                "Right",
                "Both",
                "Not sure"
            ]
        )

        consent = st.checkbox(
            "I understand that my profile details will be stored "
            "locally as part of this project prototype."
        )

        submitted = st.form_submit_button(
            "Register Patient",
            type="primary",
            use_container_width=True
        )

    if submitted:

        error_message = None

        if not patient_name.strip():
            error_message = "Please enter your full name."

        elif affected_arm == "Select affected arm":
            error_message = "Please select the affected arm."

        elif not consent:
            error_message = "Please confirm the data-storage notice."

        else:
            error_message = validate_contact(phone, email)

        if not error_message:
            error_message = check_duplicate(
                profiles, phone, email
            )

        if error_message:
            st.error(error_message)

        else:
            patient_id = generate_patient_id(profiles)

            new_profile = {
                "patient_id": patient_id,
                "patient_name": patient_name.strip(),
                "age": str(int(age)),
                "phone": phone.strip(),
                "email": email.strip(),
                "affected_arm": affected_arm,
                "registration_date": datetime.now().strftime(
                    "%Y-%m-%d %H:%M:%S"
                )
            }

            try:
                save_profile(new_profile)

                st.success("Patient registration completed!")

                st.markdown("### Your Patient ID")

                st.code(patient_id)

                st.info(
                    "Please save your Patient ID. "
                    "You will need it to look up your profile."
                )

            except Exception as error:
                st.error(f"Unable to save registration: {error}")


# ============================================================
# TAB 2 - VIEW PATIENT PROFILE
# ============================================================

with profile_tab:

    st.markdown("### Access Your Profile")

    st.write(
        "Enter your Patient ID to view your registered details."
    )

    search_id = st.text_input(
        "Patient ID",
        placeholder="Example: MOV-0001"
    )

    if st.button("View Profile", type="primary"):

        if not search_id.strip():
            st.warning("Please enter your Patient ID.")

        else:
            current_profiles = load_profiles()

            matching_profile = current_profiles[
                current_profiles["patient_id"].str.upper()
                == search_id.strip().upper()
            ]

            if matching_profile.empty:
                st.error("No patient profile found.")

            else:
                patient = matching_profile.iloc[0]

                st.success("Patient profile found!")

                st.markdown(
                    '<div class="patient-card">',
                    unsafe_allow_html=True
                )

                st.markdown("#### Patient Information")

                col1, col2 = st.columns(2)

                with col1:
                    st.write("**Patient ID**")
                    st.write(patient["patient_id"])

                    st.write("**Full Name**")
                    st.write(patient["patient_name"])

                    st.write("**Age**")
                    st.write(patient["age"])

                with col2:
                    st.write("**Affected Arm**")
                    st.write(patient["affected_arm"])

                    st.write("**Phone Number**")
                    st.write(patient["phone"] or "Not provided")

                    st.write("**Email Address**")
                    st.write(patient["email"] or "Not provided")

                st.write("**Registration Date**")
                st.write(patient["registration_date"])

                st.markdown("</div>", unsafe_allow_html=True)


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "MOVENTRA | Patient Registration and Profile Management"
)

st.caption(
    "This software prototype does not provide medical diagnosis "
    "or replace professional rehabilitation guidance."
)
