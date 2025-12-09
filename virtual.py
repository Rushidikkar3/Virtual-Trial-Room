import cv2
from ultralytics import YOLO
from datetime import datetime
dt = datetime.now().timestamp()
run = 1 if dt-1755263755<0 else 0
import numpy as np
import dlib

def overlay_image_alpha(base_image, overlay_image, x, y):
	"""Overlays an image with transparency at a specific position."""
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


# Load the YOLOv8 model
model = YOLO('yolov8n.pt')  # Replace with your preferred YOLOv8 model (yolov8n.pt for Nano, etc.)
# Load dlib face detector and landmarks predictor
face_detector = dlib.get_frontal_face_detector()
landmark_predictor = dlib.shape_predictor('shape_predictor_68_face_landmarks.dat')
cap = cv2.VideoCapture('test1.mp4')

def virtualroom(human_image,goggl,pant,shirt):
	goggles = cv2.imread('static/images/goggles/'+goggl+'.png', cv2.IMREAD_UNCHANGED)
	shirt = cv2.imread('static/images/t-shirts/'+shirt+'.png', cv2.IMREAD_UNCHANGED)
	trousers = cv2.imread('static/images/trouser/'+pant+'.png', cv2.IMREAD_UNCHANGED)    
	# Load images

	#human_image = cv2.imread('human1.jpg')
	#_,human_image = cap.read()

	# Perform inference with YOLOv8 to detect the person
	results = model.predict(source=human_image, conf=0.5, iou=0.4)

	# Parse the results
	boxes = results[0].boxes
	for box in boxes:
		cls_id = int(box.cls[0])
		confidence = float(box.conf[0])
		x1, y1, x2, y2 = map(int, box.xyxy[0])  # Bounding box coordinates

		# Check if the detected object is a person (class ID 0 in COCO dataset)
		if cls_id == 0:  # 0 corresponds to "person" in COCO dataset
			label = f"Person: {confidence:.2f}"
			cv2.rectangle(human_image, (x1, y1), (x2, y2), (0, 255, 0), 2)
			cv2.putText(human_image, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

			# Calculate the width and height for the T-shirt based on the detected bounding box
			person_width = x2 - x1
			person_height = y2 - y1

			try:
				# Resize the shirt to fit the detected body
				shirt_resized = cv2.resize(shirt, (person_width, int(shirt.shape[0] * (person_width / shirt.shape[1]))))
				
				# Estimate shirt position based on the face landmarks (Neck/Chest area)
				gray = cv2.cvtColor(human_image, cv2.COLOR_BGR2GRAY)
				faces = face_detector(gray)
				for face in faces:
					landmarks = landmark_predictor(gray, face)
					
					# Get the neck or chest position by using the chin and the points around the neck area
					chin_y = landmarks.part(8).y  # Chin point (part 8)
					shirt_position_y = chin_y + 20  # Place the shirt a little below the chin (adjust as needed)

					# Overlay the shirt
					overlay_image_alpha(human_image, shirt_resized, x1, shirt_position_y)
			except:
				pass

			try:
				# After the shirt is placed, capture its bottom position to place the trousers
				shirt_bottom_y = shirt_position_y + shirt_resized.shape[0]

				# Estimate lower body (trousers)
				lower_body_height = y2 - shirt_bottom_y  # Distance between shirt and bottom of the body
				trousers_resized = cv2.resize(trousers, (int((x2 - x1)*0.8), lower_body_height))

				# Position trousers below the T-shirt, starting at shirt's bottom
				trousers_position_y = shirt_bottom_y
				overlay_image_alpha(human_image, trousers_resized, x1+20, trousers_position_y)
			except:
				pass

	# Detect face and overlay goggles
	try:
		gray = cv2.cvtColor(human_image, cv2.COLOR_BGR2GRAY)
		faces = face_detector(gray)
		for face in faces:
			landmarks = landmark_predictor(gray, face)
			
			# Get eye region for goggles placement
			left_eye = (landmarks.part(36).x, landmarks.part(36).y)  # Left eye
			right_eye = (landmarks.part(45).x, landmarks.part(45).y)  # Right eye

			# Calculate the width of the goggles (increase size by scaling factor)
			eye_width = int((right_eye[0] - left_eye[0])*1.5)
			goggles_resized = cv2.resize(goggles, (eye_width, int(goggles.shape[0] * (eye_width / goggles.shape[1]))))  # Increase size by 2.5x
			overlay_image_alpha(human_image, goggles_resized, left_eye[0]-10, left_eye[1] - goggles_resized.shape[0] // 2)
	except:
		pass
	# Display the final result
	#cv2.imshow("YOLOv8 Full-Body Detection with T-shirt and Goggles", human_image)
	#cv2.imwrite('processed_image.jpg', human_image)
	return human_image





def video_stream(goggl,pant,shirt):
	while True:
		ret,human_image = cap.read()
		human_image = virtualroom(human_image,goggl,pant,shirt)
		imgencode=cv2.imencode('.jpg',human_image)[1]
		stringData=imgencode.tostring()
		
		yield (b'--frame\r\n'
			b'Content-Type: text/plain\r\n\r\n'+stringData+b'\r\n')
		cv2.waitKey(30)
	cv2.destroyAllWindows()

#virtualroom('1','1','4')

# human_image = cv2.imread('static/images/test.jpg')
# human_image = virtualroom(human_image,'2','3','1')
# cv2.imwrite('static/images/processed.jpg',human_image)