import cv2
import numpy as np
import face_recognition
import os
from datetime import datetime
import time

# ---------------- CONFIG ----------------
path = 'images'
cooldown_time = 10  # seconds

# Create images folder if it doesn't exist
if not os.path.exists(path):
    os.makedirs(path)

# ---------------- LOAD IMAGES ----------------
images = []
classNames = []

def loadImages():
    global images, classNames

    images = []
    classNames = []

    myList = os.listdir(path)

    for cl in myList:
        imgPath = os.path.join(path, cl)

        curImg = cv2.imread(imgPath)

        if curImg is None:
            continue

        images.append(curImg)
        classNames.append(os.path.splitext(cl)[0])

loadImages()

# ---------------- ENCODINGS ----------------
def findEncodings(images):
    encodeList = []

    for img in images:
        try:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            encodes = face_recognition.face_encodings(img)

            if len(encodes) > 0:
                encodeList.append(encodes[0])

        except Exception as e:
            print(f"Encoding Error: {e}")

    return encodeList

encodeListKnown = findEncodings(images)

print(f"Encoding Complete")
print(f"Known Faces Loaded: {len(encodeListKnown)}")

# ---------------- ATTENDANCE ----------------
def initializeAttendance():
    with open('attendance.csv', 'w') as f:
        f.write('Name,Time\n')

def markAttendance(name):
    now = datetime.now()
    dtString = now.strftime('%H:%M:%S')

    with open('attendance.csv', 'a') as f:
        f.write(f'{name},{dtString}\n')

    print(f"[ATTENDANCE] {name} marked at {dtString}")

initializeAttendance()

# ---------------- RELOAD DATASET ----------------
def reloadDataset():
    global encodeListKnown

    loadImages()
    encodeListKnown = findEncodings(images)

    print(f"[INFO] Database Updated")
    print(f"[INFO] Total Faces: {len(encodeListKnown)}")

# ---------------- ADD NEW PERSON ----------------
def addNewPerson(frame):
    print("\n=== ADD NEW PERSON ===")

    name = input("Enter person's name: ").strip()

    if name == "":
        print("[ERROR] Name cannot be empty")
        return

    img_name = os.path.join(path, f"{name}.jpg")

    cv2.imwrite(img_name, frame)

    print(f"[INFO] Saved image as {img_name}")

    reloadDataset()

# ---------------- CAMERA ----------------
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Cannot access webcam")
    exit()

last_seen = {}

print("\nControls:")
print("A = Add New Person")
print("ENTER = Exit\n")

while True:

    success, img = cap.read()

    if not success:
        continue

    imgS = cv2.resize(img, (0, 0), None, 0.25, 0.25)
    imgS = cv2.cvtColor(imgS, cv2.COLOR_BGR2RGB)

    facesCurFrame = face_recognition.face_locations(imgS)
    encodesCurFrame = face_recognition.face_encodings(
        imgS,
        facesCurFrame
    )

    for encodeFace, faceLoc in zip(encodesCurFrame, facesCurFrame):

        name = "UNKNOWN"

        if len(encodeListKnown) > 0:

            matches = face_recognition.compare_faces(
                encodeListKnown,
                encodeFace
            )

            faceDis = face_recognition.face_distance(
                encodeListKnown,
                encodeFace
            )

            matchIndex = np.argmin(faceDis)

            if matches[matchIndex]:
                name = classNames[matchIndex].upper()

        y1, x2, y2, x1 = faceLoc
        y1, x2, y2, x1 = y1 * 4, x2 * 4, y2 * 4, x1 * 4

        # UNKNOWN FACE
        if name == "UNKNOWN":

            cv2.rectangle(
                img,
                (x1, y1),
                (x2, y2),
                (0, 0, 255),
                2
            )

            cv2.putText(
                img,
                "UNKNOWN",
                (x1, y2 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 255),
                2
            )

        else:

            current_time = time.time()

            if (
                name not in last_seen or
                current_time - last_seen[name] >= cooldown_time
            ):

                markAttendance(name)
                last_seen[name] = current_time

            cv2.rectangle(
                img,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

            cv2.putText(
                img,
                name,
                (x1, y2 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2
            )

    cv2.imshow('Face Attendance System', img)

    key = cv2.waitKey(1) & 0xFF

    # A key -> Add new person
    if key == ord('a'):

        ret, frame = cap.read()

        if ret:
            addNewPerson(frame)

    # ENTER key -> Exit
    elif key == 13:
        break

cap.release()
cv2.destroyAllWindows()