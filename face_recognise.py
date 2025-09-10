import os
import cv2
import face_recognition
import numpy as np
import smtplib
import datetime
import logging
from email.message import EmailMessage
from typing import List, Tuple, Dict

class FaceRecognitionSecuritySystem:
    def __init__(self, config):
        self.config = config
        self.known_face_encodings = []
        self.known_face_names = []

        # Setup logger
        self.logger = logging.getLogger("FaceRecognitionSecurity")
        self.logger.setLevel(logging.INFO)
        handler = logging.FileHandler("system.log")
        formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
        handler.setFormatter(formatter)
        self.logger.addHandler(handler)

        # Load known faces
        self.load_known_faces()

        # Initialize video capture
        self.video_capture = cv2.VideoCapture(0)

    def load_known_faces(self):
        """Load known faces from the known_faces directory"""
        known_faces_dir = self.config["directories"]["known_faces"]

        if not os.path.exists(known_faces_dir):
            print(f"Please create '{known_faces_dir}' directory and add authorized person photos")
            return

        supported_formats = ('.jpg', '.jpeg', '.png', '.bmp')

        for filename in os.listdir(known_faces_dir):
            if filename.lower().endswith(supported_formats):
                name = os.path.splitext(filename)[0]
                image_path = os.path.join(known_faces_dir, filename)

                try:
                    image = face_recognition.load_image_file(image_path)
                    face_locations = face_recognition.face_locations(image)

                    if len(face_locations) == 0:
                        print(f"No face found in {filename}, skipping...")
                        continue
                    elif len(face_locations) > 1:
                        print(f"Multiple faces found in {filename}, skipping...")
                        continue

                    encodings = face_recognition.face_encodings(image, face_locations)
                    if encodings:
                        self.known_face_encodings.append(encodings[0])
                        self.known_face_names.append(name)
                        print(f"Loaded face for: {name}")

                except Exception as e:
                    print(f"Error loading {filename}: {str(e)}")

        print(f"Total authorized faces loaded: {len(self.known_face_names)}")
        self.logger.info(f"Loaded {len(self.known_face_names)} authorized faces")

    def should_send_alert(self, person_id: str) -> bool:
        """Check if an alert should be sent for this unknown person"""
        alert_interval = self.config["alerts"]["interval_seconds"]
        if not hasattr(self, "_last_alert_times"):
            self._last_alert_times = {}
        now = datetime.datetime.now()
        last_alert = self._last_alert_times.get(person_id)
        if last_alert and (now - last_alert).total_seconds() < alert_interval:
            return False
        self._last_alert_times[person_id] = now
        return True

    def save_unknown_face(self, frame: np.ndarray, location: Tuple[int, int, int, int]) -> str:
        """Save unknown face image"""
        top, right, bottom, left = location
        unknown_face = frame[top:bottom, left:right]
        unknown_dir = self.config["directories"]["unknown_faces"]
        if not os.path.exists(unknown_dir):
            os.makedirs(unknown_dir)
        filename = f"unknown_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
        path = os.path.join(unknown_dir, filename)
        cv2.imwrite(path, unknown_face)
        return path

    def send_email_alert(self, image_path: str, detection_time: str):
        """Send email alert for unknown person"""
        sender = os.environ.get("EMAIL_SENDER")
        password = os.environ.get("EMAIL_PASSWORD")
        receiver = os.environ.get("EMAIL_RECEIVER")

        if not sender or not password or not receiver:
            self.logger.warning("Email credentials not set. Skipping email alert.")
            return

        msg = EmailMessage()
        msg["Subject"] = f"Unknown Person Detected at {detection_time}"
        msg["From"] = sender
        msg["To"] = receiver
        msg.set_content(f"An unknown person was detected at {detection_time}. See the attached image.")

        with open(image_path, "rb") as f:
            img_data = f.read()
            msg.add_attachment(img_data, maintype="image", subtype="jpeg", filename=os.path.basename(image_path))

        try:
            with smtplib.SMTP_SSL("smtp.gmail.com", 465) as server:
                server.login(sender, password)
                server.send_message(msg)
            self.logger.info(f"Email alert sent for unknown person at {detection_time}")
        except Exception as e:
            self.logger.error(f"Failed to send email alert: {str(e)}")

    def process_frame(self, frame: np.ndarray) -> Tuple[np.ndarray, List[Dict]]:
        """Process a single frame for face recognition"""
        detections = []

        # Resize frame for faster processing
        scale = self.config["camera"]["frame_resize"]
        small_frame = cv2.resize(frame, (0, 0), fx=scale, fy=scale)
        rgb_small_frame = small_frame[:, :, ::-1]

        # Detect faces in small frame
        small_face_locations = face_recognition.face_locations(rgb_small_frame)

        # Convert small frame locations to original frame locations
        face_locations = []
        for (top, right, bottom, left) in small_face_locations:
            face_locations.append((
                int(top / scale),
                int(right / scale),
                int(bottom / scale),
                int(left / scale)
            ))

        # Compute encodings on full-size frame
        face_encodings = face_recognition.face_encodings(frame, face_locations)

        for face_encoding, face_location in zip(face_encodings, face_locations):
            top, right, bottom, left = face_location
            matches = face_recognition.compare_faces(self.known_face_encodings, face_encoding, tolerance=self.config["detection"]["tolerance"])
            name = "Unknown"
            confidence = 0

            if True in matches:
                distances = face_recognition.face_distance(self.known_face_encodings, face_encoding)
                best_match_index = np.argmin(distances)
                if matches[best_match_index]:
                    name = self.known_face_names[best_match_index]
                    confidence = 1 - distances[best_match_index]

            detection = {'name': name, 'confidence': confidence, 'location': (top, right, bottom, left), 'is_unknown': name == "Unknown"}
            detections.append(detection)

            # Send alert if unknown
            if name == "Unknown":
                person_id = f"unknown_{left}_{top}"
                if self.should_send_alert(person_id):
                    image_path = self.save_unknown_face(frame, (top, right, bottom, left))
                    detection_time = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    self.send_email_alert(image_path, detection_time)
                    self.logger.warning(f"Unknown person detected at {detection_time}")

        return frame, detections

    def run(self):
        print("=== Face Recognition Security System ===")
        print("Starting Face Recognition Security System...")
        print("Press 'q' to quit")

        while True:
            ret, frame = self.video_capture.read()
            if not ret:
                print("Failed to capture frame from camera")
                break

            frame, detections = self.process_frame(frame)

            # Draw rectangles and labels
            for det in detections:
                top, right, bottom, left = det['location']
                name = det['name']
                cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
                cv2.putText(frame, name, (left, top - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 0), 2)

            cv2.imshow("Face Recognition Security", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                self.logger.info("Face Recognition Security System stopped")
                break

        self.video_capture.release()
        cv2.destroyAllWindows()

# Configuration
config = {
    "directories": {
        "known_faces": "known_faces",
        "unknown_faces": "unknown_faces"
    },
    "camera": {
        "frame_resize": 0.25
    },
    "detection": {
        "tolerance": 0.6
    },
    "alerts": {
        "interval_seconds": 60
    }
}

if __name__ == "__main__":
    system = FaceRecognitionSecuritySystem(config)
    system.run()
