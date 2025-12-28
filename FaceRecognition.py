import cv2

# Path to the pre-trained Haar Cascade classifier for face detection.
# You can use the default file provided by OpenCV.
CASCADE_PATH = "haarcascade_frontalface_default.xml"

def main():
    # Load the Haar Cascade classifier
    face_cascade = cv2.CascadeClassifier(CASCADE_PATH)

    if face_cascade.empty():
        print("Error: Failed to load the face cascade classifier.")
        return

    # Option 1: Use the webcam (0 = default camera)
    # cap = cv2.VideoCapture(0)

    # Option 2: Use a video file instead of the camera
    video_path = "259189_small.mp4"
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print("Error: Unable to open the video stream.")
        return

    while True:
        # Read the next frame from the video stream
        ret, frame = cap.read()
        if not ret:
            # End of video or reading error
            break

        # Convert the frame to grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Detect faces in the grayscale frame
        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.3,    # Scale factor between image scans
            minNeighbors=5,     # Number of neighbors required to confirm a region as a face
            minSize=(30, 30)    # Minimum size for detected faces
        )

        # Draw rectangles around the detected faces
        for (x, y, w, h) in faces:
            cv2.rectangle(
                frame,
                (x, y),
                (x + w, y + h),
                (0, 255, 0),   # Green rectangle
                2              # Thickness of rectangle border
            )

        # Display the processed frame
        cv2.imshow("Face Detection", frame)

        # Exit the loop when 'q' is pressed
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # Release the video capture and close all OpenCV windows
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
