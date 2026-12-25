
import cv2
from deepface import DeepFace

from src.database import (
    initialize_database,
    person_exists,
    save_embeddings
)


SAMPLES_REQUIRED = 5


def register_person():
    """Capture and register a person's facial embeddings."""

    initialize_database()

    person_name = input("Enter person's name: ").strip()

    if not person_name:
        print("Name cannot be empty.")
        return

    if person_exists(person_name):
        print(f"{person_name} is already registered.")
        return

    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        print("Unable to access camera.")
        return

    cascade_path = (
        cv2.data.haarcascades
        + "haarcascade_frontalface_default.xml"
    )

    face_detector = cv2.CascadeClassifier(cascade_path)

    embeddings = []

    print("\nRegistration started!")
    print("Show your face clearly.")
    print("Press SPACE to capture a sample.")
    print("Press Q to cancel.")

    try:
        while len(embeddings) < SAMPLES_REQUIRED:

            success, frame = camera.read()

            if not success:
                print("Unable to capture camera frame.")
                break

            gray_frame = cv2.cvtColor(
                frame, cv2.COLOR_BGR2GRAY
            )

            faces = face_detector.detectMultiScale(
                gray_frame,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(80, 80)
            )

            # Draw face bounding boxes
            for (x, y, width, height) in faces:
                cv2.rectangle(
                    frame,
                    (x, y),
                    (x + width, y + height),
                    (0, 255, 0),
                    2
                )

            status = (
                f"Samples: {len(embeddings)}/{SAMPLES_REQUIRED}"
            )

            cv2.putText(
                frame,
                status,
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                "SPACE: Capture | Q: Cancel",
                (20, 70),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2
            )

            cv2.imshow("Face Registration", frame)

            key = cv2.waitKey(1) & 0xFF

            if key == ord('q'):
                print("Registration cancelled.")
                break

            if key == 32:  # SPACE key

                if len(faces) != 1:
                    print(
                        "Please ensure exactly one face is visible."
                    )
                    continue

                try:
                    result = DeepFace.represent(
                        img_path=frame,
                        model_name="Facenet512",
                        detector_backend="opencv",
                        enforce_detection=True
                    )

                    if len(result) != 1:
                        print("Exactly one face is required.")
                        continue

                    embedding = result[0]["embedding"]
                    embeddings.append(embedding)

                    print(
                        f"Captured sample "
                        f"{len(embeddings)}/{SAMPLES_REQUIRED}"
                    )

                except Exception as error:
                    print("Face processing failed:", error)

        if len(embeddings) == SAMPLES_REQUIRED:

            save_embeddings(person_name, embeddings)

            print("\nRegistration successful!")
            print("Registered person:", person_name)
            print("Total samples saved:", len(embeddings))

        else:
            print("Registration incomplete. No samples saved.")

    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    register_person()
