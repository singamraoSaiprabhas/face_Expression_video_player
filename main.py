import cv2
import numpy as np
import onnxruntime as ort
from moviepy import VideoFileClip

# -----------------------------
# Load emotion model
# -----------------------------
session = ort.InferenceSession("emotion_model.onnx", providers=["CPUExecutionProvider"])
input_name = session.get_inputs()[0].name
output_name = session.get_outputs()[0].name

EMOTIONS = [
    "neutral",
    "happy",
    "sad",
    "surprise",
    "fear",
    "disgust",
    "anger",
]

# -----------------------------
# Face detector (more reliable)
# -----------------------------
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

cap = cv2.VideoCapture(0)
current_emotion = "neutral"

print("📷 Camera started. Look straight at the camera. Press Q to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("❌ Camera frame not received")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.2,
        minNeighbors=5,
        minSize=(60, 60),
    )

    # DEBUG: show face count
    cv2.putText(
        frame,
        f"Faces: {len(faces)}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2,
    )

    for (x, y, w, h) in faces:
        face = frame[y:y+h, x:x+w]

        # Convert BGR → RGB
        face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)

        # Resize EXACTLY to model input
        face = cv2.resize(face, (112, 112))

        # Normalize
        face = face.astype(np.float32) / 255.0

        # NCHW
        face = np.transpose(face, (2, 0, 1))
        face = np.expand_dims(face, axis=0)

        preds = session.run([output_name], {input_name: face})[0]
        emotion_index = int(np.argmax(preds))
        current_emotion = EMOTIONS[emotion_index]

        # Draw box + emotion
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        cv2.putText(
            frame,
            current_emotion,
            (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2,
        )

    cv2.imshow("Emotion Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()

print("✅ Final detected emotion:", current_emotion)

# -----------------------------
# Play emotion-based video
# -----------------------------
video_map = {
    "happy": "videos/happy.mp4",
    "sad": "videos/sad.mp4",
    "anger": "videos/anger.mp4",
    "surprise": "videos/surprise.mp4",
    "fear": "videos/fear.mp4",
    "disgust": "videos/disgust.mp4",
    "neutral": "videos/neutral.mp4",
}

if current_emotion in video_map:
    clip = VideoFileClip(video_map[current_emotion])
    clip.preview()



