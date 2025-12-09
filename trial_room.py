import cv2
import dlib
import numpy as np

# Load images
human_image = cv2.imread('human1.jpg')
goggles = cv2.imread('static/images/goggles/1.png', cv2.IMREAD_UNCHANGED)
shirt = cv2.imread('static/images/t-shirts/1.png', cv2.IMREAD_UNCHANGED)
trousers = cv2.imread('static/images/trouser/1.png', cv2.IMREAD_UNCHANGED)

# Load pre-trained models
face_detector = dlib.get_frontal_face_detector()
landmark_predictor = dlib.shape_predictor('shape_predictor_68_face_landmarks.dat')
upper_body_cascade = cv2.CascadeClassifier('data/haarcascade_upperbody.xml')
lower_body_cascade = cv2.CascadeClassifier('data/haarcascade_lowerbody.xml')  # Load lower body cascade

def overlay_image_alpha(base_image, overlay_image, x, y):
    """Overlays an image with transparency at a specific position, handling boundary cases."""
    h, w = overlay_image.shape[:2]
    
    # Calculate the region of interest
    roi_y1 = max(0, y)
    roi_y2 = min(base_image.shape[0], y + h)
    roi_x1 = max(0, x)
    roi_x2 = min(base_image.shape[1], x + w)

    # Calculate the region of overlay
    overlay_y1 = max(0, -y)
    overlay_y2 = overlay_y1 + (roi_y2 - roi_y1)
    overlay_x1 = max(0, -x)
    overlay_x2 = overlay_x1 + (roi_x2 - roi_x1)

    # Overlay the image
    for c in range(0, 3):  # Loop over RGB channels
        base_image[roi_y1:roi_y2, roi_x1:roi_x2, c] = (
            overlay_image[overlay_y1:overlay_y2, overlay_x1:overlay_x2, c] * 
            (overlay_image[overlay_y1:overlay_y2, overlay_x1:overlay_x2, 3] / 255.0) +
            base_image[roi_y1:roi_y2, roi_x1:roi_x2, c] * 
            (1.0 - overlay_image[overlay_y1:overlay_y2, overlay_x1:overlay_x2, 3] / 255.0)
        )


# Detect face and landmarks
gray = cv2.cvtColor(human_image, cv2.COLOR_BGR2GRAY)
faces = face_detector(gray)

for face in faces:
    landmarks = landmark_predictor(gray, face)
    
    # Get eye region
    left_eye = (landmarks.part(36).x, landmarks.part(36).y)  # Start of left eye
    right_eye = (landmarks.part(45).x, landmarks.part(45).y)  # End of right eye

    # Overlay goggles
    eye_width = right_eye[0] - left_eye[0]
    goggles_resized = cv2.resize(goggles, (eye_width*2, int(goggles.shape[0] * (eye_width / goggles.shape[1]))*2))
    overlay_image_alpha(human_image, goggles_resized, left_eye[0]-20, left_eye[1] - goggles_resized.shape[0] // 2)

# Detect upper body for shirt placement
upper_bodies = upper_body_cascade.detectMultiScale(gray, scaleFactor=1.05, minNeighbors=8, minSize=(50, 50))
print("Upper",upper_bodies)
for (x, y, w, h) in upper_bodies:
    # Overlay shirt
    shirt_resized = cv2.resize(shirt, (w, int(shirt.shape[0] * (w / shirt.shape[1]))))
    overlay_image_alpha(human_image, shirt_resized, x, y - 50)  # Adjust position as needed

# Detect lower body for trousers placement
lower_bodies = lower_body_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(100, 100))
for (x, y, w, h) in lower_bodies:
    # Overlay trousers
    trousers_resized = cv2.resize(trousers, (w, int(trousers.shape[0] * (w / trousers.shape[1]))))
    overlay_image_alpha(human_image, trousers_resized, x, y)

# Display the result
cv2.imshow('Human with Goggles, Shirt, and Trousers', human_image)
cv2.imwrite('processed.jpg',human_image)
cv2.waitKey(0)
cv2.destroyAllWindows()
