
import cv2


def test_camera():
    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        print("Unable to access laptop camera.")
        return

    print("Laptop camera opened successfully!")
    print("Press Q to close the camera.")

    try:
        while True:
            success, frame = camera.read()

            if not success:
                print("Unable to capture frame.")
                break

            cv2.imshow("Laptop Webcam Test", frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    finally:
        camera.release()
        cv2.destroyAllWindows()
        print("Camera closed successfully.")


if __name__ == "__main__":
    test_camera()
