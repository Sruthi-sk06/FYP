
import cv2
import mediapipe as mp
import math
import csv
import time
import numpy as np

from pathlib import Path
from datetime import datetime
from collections import deque
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# ============================================================
# PATHS
# ============================================================

MODULE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = MODULE_DIR.parent

PROFILE_FILE = MODULE_DIR / "patient_profiles.csv"
CALIBRATION_FILE = MODULE_DIR / "calibration_results.csv"

MODEL_PATH = PROJECT_DIR / "models" / "pose_landmarker_full.task"


# ============================================================
# SETTINGS
# ============================================================

CALIBRATION_REPS = 5
REQUIRED_FRAMES = 4
VISIBILITY_THRESHOLD = 0.5

BENT_THRESHOLD = 90
STRAIGHT_THRESHOLD = 140

# These are prototype movement-detection thresholds,
# not medically prescribed exercise limits.


# ============================================================
# PATIENT PROFILE
# ============================================================

def load_patient():

    if not PROFILE_FILE.exists():
        print("Patient profiles not found.")
        print("Please register a patient first.")
        return None

    with open(PROFILE_FILE, "r", newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        patients = list(reader)

    if not patients:
        print("No registered patients found.")
        return None

    print("\n========== REGISTERED PATIENTS ==========")

    for patient in patients:
        print(
            f"ID: {patient['patient_id']} | "
            f"Name: {patient['patient_name']}"
        )

    patient_id = input("\nEnter Patient ID: ").strip()

    for patient in patients:
        if patient["patient_id"].strip() == patient_id:
            return patient

    print("Patient ID not found.")
    return None


# ============================================================
# SAVE CALIBRATION
# ============================================================

def save_calibration(patient, arm, min_angle, max_angle, rom):

    file_exists = CALIBRATION_FILE.exists()

    columns = [
        "patient_id",
        "patient_name",
        "training_arm",
        "minimum_angle",
        "maximum_angle",
        "personal_rom",
        "calibration_date",
        "completed_repetitions"
    ]

    with open(
        CALIBRATION_FILE,
        "a",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(file, fieldnames=columns)

        if not file_exists:
            writer.writeheader()

        writer.writerow({
            "patient_id": patient["patient_id"],
            "patient_name": patient["patient_name"],
            "training_arm": arm,
            "minimum_angle": round(min_angle, 2),
            "maximum_angle": round(max_angle, 2),
            "personal_rom": round(rom, 2),
            "calibration_date": datetime.now().isoformat(
                timespec="seconds"
            ),
            "completed_repetitions": CALIBRATION_REPS
        })

    print("\nCalibration results saved successfully.")
    print(f"File: {CALIBRATION_FILE}")


# ============================================================
# ANGLE CALCULATION
# ============================================================

def calculate_angle(point1, point2, point3):

    angle = math.degrees(
        math.atan2(
            point3[1] - point2[1],
            point3[0] - point2[0]
        )
        -
        math.atan2(
            point1[1] - point2[1],
            point1[0] - point2[0]
        )
    )

    angle = abs(angle)

    if angle > 180:
        angle = 360 - angle

    return angle


# ============================================================
# PATIENT SELECTION
# ============================================================

patient = load_patient()

if patient is None:
    raise SystemExit

registered_arm = patient.get("affected_arm", "Not sure")

if registered_arm in ("Left", "Left Arm"):
    selected_arm = "Left Arm"

elif registered_arm in ("Right", "Right Arm"):
    selected_arm = "Right Arm"

else:
    print("\nSelect the arm to calibrate:")
    print("1. Left Arm")
    print("2. Right Arm")

    choice = input("Enter 1 or 2: ").strip()

    if choice not in ("1", "2"):
        print("Invalid selection.")
        raise SystemExit

    selected_arm = "Left Arm" if choice == "1" else "Right Arm"


# ============================================================
# MEDIAPIPE MODEL
# ============================================================

if not MODEL_PATH.exists():
    print(f"Pose model not found: {MODEL_PATH}")
    raise SystemExit

base_options = python.BaseOptions(
    model_asset_path=str(MODEL_PATH)
)

options = vision.PoseLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_poses=1
)

pose_landmarker = vision.PoseLandmarker.create_from_options(
    options
)


# ============================================================
# CALIBRATION VARIABLES
# ============================================================

angle_history = deque(maxlen=7)
calibration_angles = []

calibration_mode = False
calibration_complete = False

calibration_stage = "START"

bent_frames = 0
straight_frames = 0

completed_reps = 0

timestamp = 0

min_angle = None
max_angle = None
personal_rom = None


# ============================================================
# CAMERA
# ============================================================

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Could not access webcam.")
    pose_landmarker.close()
    raise SystemExit

window_name = "MOVENTRA - Patient Calibration"

cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
cv2.resizeWindow(window_name, 1000, 700)


print("\n========================================")
print("          MOVENTRA CALIBRATION")
print("========================================")
print(f"Patient: {patient['patient_name']}")
print(f"Patient ID: {patient['patient_id']}")
print(f"Training Arm: {selected_arm}")
print("----------------------------------------")
print("Position yourself comfortably in front")
print("of the camera.")
print("Press C to begin calibration.")
print("Press R to reset.")
print("Press Q to quit.")
print("----------------------------------------")
print("Perform only comfortable movements.")
print("Stop if you experience pain or discomfort.")
print("========================================")


# ============================================================
# MAIN LOOP
# ============================================================

try:

    while True:

        ret, frame = cap.read()

        if not ret:
            print("Could not read webcam frame.")
            break

        rgb_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )

        timestamp += 33

        results = pose_landmarker.detect_for_video(
            mp_image,
            timestamp
        )

        display_message = "Position your upper body inside the frame."

        if results.pose_landmarks:

            landmarks = results.pose_landmarks[0]

            if selected_arm == "Left Arm":
                shoulder_index = 11
                elbow_index = 13
                wrist_index = 15
            else:
                shoulder_index = 12
                elbow_index = 14
                wrist_index = 16

            shoulder = landmarks[shoulder_index]
            elbow = landmarks[elbow_index]
            wrist = landmarks[wrist_index]

            required_landmarks = [
                shoulder,
                elbow,
                wrist
            ]

            visible = all(
                landmark.visibility >= VISIBILITY_THRESHOLD
                for landmark in required_landmarks
            )

            if visible:

                h, w, _ = frame.shape

                shoulder_point = (
                    int(shoulder.x * w),
                    int(shoulder.y * h)
                )

                elbow_point = (
                    int(elbow.x * w),
                    int(elbow.y * h)
                )

                wrist_point = (
                    int(wrist.x * w),
                    int(wrist.y * h)
                )

                angle = calculate_angle(
                    shoulder_point,
                    elbow_point,
                    wrist_point
                )

                angle_history.append(angle)

                smooth_angle = (
                    sum(angle_history) / len(angle_history)
                )

                # Draw selected arm

                cv2.line(
                    frame,
                    shoulder_point,
                    elbow_point,
                    (0, 255, 0),
                    4
                )

                cv2.line(
                    frame,
                    elbow_point,
                    wrist_point,
                    (0, 255, 0),
                    4
                )

                for point in [
                    shoulder_point,
                    elbow_point,
                    wrist_point
                ]:
                    cv2.circle(
                        frame,
                        point,
                        8,
                        (0, 255, 255),
                        -1
                    )

                cv2.putText(
                    frame,
                    f"Elbow Angle: {smooth_angle:.1f} deg",
                    (30, 100),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0),
                    2
                )

                # ============================================
                # CALIBRATION
                # ============================================

                if calibration_mode:

                    display_message = (
                        "Move within your comfortable range."
                    )

                    if smooth_angle < BENT_THRESHOLD:

                        bent_frames += 1
                        straight_frames = 0

                        if bent_frames >= REQUIRED_FRAMES:

                            if calibration_stage in (
                                "START",
                                "STRAIGHT"
                            ):

                                calibration_stage = "BENT"
                                calibration_angles.append(
                                    smooth_angle
                                )

                    elif smooth_angle > STRAIGHT_THRESHOLD:

                        straight_frames += 1
                        bent_frames = 0

                        if straight_frames >= REQUIRED_FRAMES:

                            if calibration_stage == "BENT":

                                calibration_stage = "STRAIGHT"
                                calibration_angles.append(
                                    smooth_angle
                                )

                                completed_reps += 1

                                print(
                                    f"Completed movement: "
                                    f"{completed_reps}/{CALIBRATION_REPS}"
                                )

                                if completed_reps >= CALIBRATION_REPS:

                                    calibration_mode = False
                                    calibration_complete = True

                                    min_angle = min(calibration_angles)
                                    max_angle = max(calibration_angles)

                                    personal_rom = (
                                        max_angle - min_angle
                                    )

                                    save_calibration(
                                        patient,
                                        selected_arm,
                                        min_angle,
                                        max_angle,
                                        personal_rom
                                    )

                                    display_message = (
                                        "Calibration completed and saved."
                                    )

                    else:

                        bent_frames = 0
                        straight_frames = 0

                elif calibration_complete:

                    display_message = (
                        "Calibration completed successfully."
                    )

                else:

                    display_message = (
                        "Press C to start calibration."
                    )

            else:

                display_message = (
                    "Keep your shoulder, elbow and wrist visible."
                )

        else:

            display_message = (
                "No person detected. Adjust camera position."
            )

        # ================================================
        # SCREEN INFORMATION
        # ================================================

        cv2.putText(
            frame,
            "MOVENTRA - PATIENT CALIBRATION",
            (30, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (255, 255, 255),
            2
        )

        cv2.putText(
            frame,
            f"Patient: {patient['patient_name']}",
            (30, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2
        )

        cv2.putText(
            frame,
            f"Training Arm: {selected_arm}",
            (30, 135),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2
        )

        cv2.putText(
            frame,
            display_message,
            (30, 190),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 255),
            2
        )

        if calibration_mode:

            cv2.putText(
                frame,
                f"Movements: {completed_reps}/{CALIBRATION_REPS}",
                (30, 240),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 255),
                2
            )

        if calibration_complete:

            cv2.putText(
                frame,
                f"Minimum Angle: {min_angle:.1f}",
                (30, 240),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                f"Maximum Angle: {max_angle:.1f}",
                (30, 275),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                f"Personal ROM: {personal_rom:.1f} degrees",
                (30, 310),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 255),
                2
            )

        cv2.putText(
            frame,
            "C: Start Calibration | R: Reset | Q: Quit",
            (30, frame.shape[0] - 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2
        )

        cv2.imshow(window_name, frame)

        key = cv2.waitKey(1) & 0xFF

        # ================================================
        # START CALIBRATION
        # ================================================

        if key == ord("c") and not calibration_complete:

            calibration_mode = True
            calibration_angles = []
            angle_history.clear()

            calibration_stage = "START"

            bent_frames = 0
            straight_frames = 0

            completed_reps = 0

            print("\nCalibration started.")
            print("Perform five comfortable movements.")

        # ================================================
        # RESET
        # ================================================

        elif key == ord("r"):

            calibration_mode = False
            calibration_complete = False

            calibration_angles = []
            angle_history.clear()

            calibration_stage = "START"

            bent_frames = 0
            straight_frames = 0

            completed_reps = 0

            min_angle = None
            max_angle = None
            personal_rom = None

            print("\nCalibration reset.")

        # ================================================
        # QUIT
        # ================================================

        elif key == ord("q"):
            break

finally:

    cap.release()
    pose_landmarker.close()
    cv2.destroyAllWindows()

print("\nMOVENTRA calibration window closed.")
