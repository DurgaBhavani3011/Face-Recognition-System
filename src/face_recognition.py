
import cv2
import numpy as np
from deepface import DeepFace
from sklearn.metrics.pairwise import cosine_similarity

from src.database import initialize_database, get_all_embeddings

# Load registered face data
def load_registered_faces():
    records = get_all_embeddings()

    if not records:
        print("No registered people found. Register someone first.")
        return None, None

    names = []
    embeddings = []

    for name, embedding in records:
        names.append(name)
        embeddings.append(embedding)

    return names, np.array(embeddings, dtype=np.float32)


def recognize_faces():
    initialize_database()

    names, stored_embeddings = load_registered_faces()

    if names is None:
        return

    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        print("Unable to access camera.")
        return

    print("Face recognition started!")
    print("Press Q to stop.")

    cascade_path = (
        cv2.data.haarcascades
        + "haarcascade_frontalface_default.xml"
    )

    detector = cv2.CascadeClassifier(cascade_path)

    try:
        while True:
            success, frame = camera.read()

            if not success:
                print("Unable to read camera.")
                break

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            faces = detector.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(80, 80)
            )

            for (x, y, width, height) in faces:

                face_crop = frame[
                    y:y + height,
                    x:x + width
                ]

                try:
                    result = DeepFace.represent(
                        img_path=face_crop,
                        model_name="Facenet512",
                        detector_backend="skip",
                        enforce_detection=False
                    )

                    live_embedding = np.array(
                        result[0]["embedding"],
                        dtype=np.float32
                    ).reshape(1, -1)

                    similarities = cosine_similarity(
                        live_embedding,
                        stored_embeddings
                    )[0]

                    best_match_index = np.argmax(similarities)
                    best_similarity = similarities[best_match_index]

                    # Initial matching threshold; calibrate with testing
                    if best_similarity >= 0.40:
                        person_name = names[best_match_index]
                        color = (0, 255, 0)
                    else:
                        person_name = "Unknown"
                        color = (0, 0, 255)

                except Exception as error:
                    person_name = "Processing..."
                    color = (0, 165, 255)
                    print("Recognition error:", error)

                cv2.rectangle(
                    frame,
                    (x, y),
                    (x + width, y + height),
                    color,
                    2
                )

                cv2.putText(
                    frame,
                    person_name,
                    (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    color,
                    2
                )

            cv2.imshow("Real-Time Face Recognition", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        camera.release()
        cv2.destroyAllWindows()
        print("Face recognition stopped.")


if __name__ == "__main__":
    recognize_faces()
