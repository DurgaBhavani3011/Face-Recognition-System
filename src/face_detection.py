
import cv2


def detect_faces():
    """Detect multiple faces using OpenCV."""

    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        print("Unable to access camera.")
        return

    # Load Haar Cascade face detector
    cascade_path = (
        cv2.data.haarcascades
        + "haarcascade_frontalface_default.xml"
    )

    face_detector = cv2.CascadeClassifier(cascade_path)

    if face_detector.empty():
        print("Unable to load face detection model.")
        camera.release()
        return

    print("Face detection started!")
    print("Press Q to exit.")

    try:
        while True:
            success, frame = camera.read()

            if not success:
                print("Unable to capture frame.")
                break

            # Convert frame to grayscale
            gray_frame = cv2.cvtColor(
                frame, cv2.COLOR_BGR2GRAY
            )

            # Detect faces
            faces = face_detector.detectMultiScale(
                gray_frame,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(50, 50)
            )

            # Draw rectangles around detected faces
            for (x, y, width, height) in faces:

                cv2.rectangle(
                    frame,
                    (x, y),
                    (x + width, y + height),
                    (0, 255, 0),
                    2
                )

                cv2.putText(
                    frame,
                    "Face Detected",
                    (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2
                )

            # Display face count
            cv2.putText(
                frame,
                f"Faces Detected: {len(faces)}",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 0, 0),
                2
            )

            cv2.imshow("Real-Time Face Detection", frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    finally:
        camera.release()
        cv2.destroyAllWindows()
        print("Face detection stopped.")


if __name__ == "__main__":
    detect_faces()
