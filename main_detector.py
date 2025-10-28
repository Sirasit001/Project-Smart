import cv2
import mediapipe as mp
import numpy as np
import pickle
import time
import requests  

# --- ส่วนการโหลดโมเดล ---
model_file_name = 'custom_hand_model.pkl'
try:
    with open(model_file_name, 'rb') as f:
        model = pickle.load(f)
except FileNotFoundError:
    print(f"ไม่พบไฟล์โมเดล {model_file_name}")
    print("โปรดรัน train_model.py เพื่อสร้างโมเดลก่อน")
    exit()

print(f"โหลดโมเดล {model_file_name} เรียบร้อยแล้ว")

# --- ตั้งค่า MediaPipe ---
mp_pose = mp.solutions.pose
pose = mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5)

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(min_detection_confidence=0.7,
                       min_tracking_confidence=0.7, 
                       max_num_hands=1)

mp_drawing = mp.solutions.drawing_utils

# --- ตั้งค่าตัวแปรสำหรับจับเวลา ---
help_symbol_start_time = None
ALERT_DURATION_THRESHOLD = 5  # วินาที

# --- 2. เพิ่มตรงนี้: ตั้งค่าสำหรับเว็บเซิร์ฟเวอร์ ---
FLASK_SERVER_URL = 'http://127.0.0.1:5000/trigger-alert' # URL ของเซิร์ฟเวอร์
notification_sent = False # ตัวแปรป้องกันการส่งซ้ำ
# ----------------------------------------------------

# เปิดกล้อง
cap = cv2.VideoCapture(0)

print("--- เริ่มต้นการตรวจจับผู้ป่วย (เวอร์ชัน 5 วินาที + Web Alert) ---")
print("กด 'q' เพื่อออก")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    image_rgb.flags.writeable = False
    
    results_pose = pose.process(image_rgb)
    results_hands = hands.process(image_rgb)
    
    image_rgb.flags.writeable = True
    
    # วาดร่างกาย
    if results_pose.pose_landmarks:
        mp_drawing.draw_landmarks(
            frame,
            results_pose.pose_landmarks,
            mp_pose.POSE_CONNECTIONS,
            landmark_drawing_spec=mp_drawing.DrawingSpec(color=(245,117,66), thickness=2, circle_radius=2),
            connection_drawing_spec=mp_drawing.DrawingSpec(color=(245,66,230), thickness=2, circle_radius=2)
            )

    alert_triggered = False
    current_gesture = "No Hand"
    is_help_gesture_detected = False

    # วาดมือ และ ทำนายท่าทาง
    if results_hands.multi_hand_landmarks:
        for hand_landmarks in results_hands.multi_hand_landmarks:
            mp_drawing.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS)
            
            try:
                hand_data = []
                for landmark in hand_landmarks.landmark:
                    hand_data.extend([landmark.x, landmark.y, landmark.z])
                
                data_row = np.array(hand_data).reshape(1, -1)
                
                prediction = model.predict(data_row)
                confidence = model.predict_proba(data_row)
                
                current_gesture = prediction[0]
                gesture_confidence = np.max(confidence)
                
                if current_gesture == 'help_symbol' and gesture_confidence > 0.75:
                    is_help_gesture_detected = True

            except Exception as e:
                pass 

    # --- ตรรกะการจับเวลา ---
    if is_help_gesture_detected:
        if help_symbol_start_time is None:
            help_symbol_start_time = time.time()
            print("Timer started for help symbol...")
        else:
            elapsed_time = time.time() - help_symbol_start_time
            timer_text = f"Holding: {elapsed_time:.1f}s / {ALERT_DURATION_THRESHOLD}s"
            cv2.putText(frame, timer_text, (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 165, 0), 2)

            if elapsed_time >= ALERT_DURATION_THRESHOLD:
                alert_triggered = True
    else:
        if help_symbol_start_time is not None:
            print("Timer reset.")
        help_symbol_start_time = None 

    # --- แสดงผลการแจ้งเตือน ---
    if alert_triggered:
        cv2.putText(frame, "HELP REQUESTED!", (50, 120),
                    cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 4, cv2.LINE_AA)
        print("ALERT: ตรวจพบสัญลักษณ์ 'help_symbol' ค้างไว้ 5 วินาที!")

        # --- 3. เพิ่มตรงนี้: ส่วนส่ง Request ไปยังเซิร์ฟเวอร์ ---
        if not notification_sent:
            try:
                # ส่ง POST request ไปยัง Flask server
                response = requests.post(FLASK_SERVER_URL)
                if response.status_code == 200:
                    print("Successfully sent alert to web server.")
                else:
                    print(f"Failed to send alert. Server responded with {response.status_code}")
                notification_sent = True # ตั้งค่าว่าส่งแล้ว จะไม่ส่งซ้ำในรอบนี้
            except requests.exceptions.RequestException as e:
                print(f"Could not connect to web server at {FLASK_SERVER_URL}. Is it running?")
    else:
        # รีเซ็ตสถานะการส่งเมื่อไม่มีการแจ้งเตือน
        if notification_sent:
            print("Alert condition ended. Ready for next event.")
        notification_sent = False # <-- เพิ่มตรงนี้
        
        # ถ้ายังไม่แจ้งเตือน ให้แสดงท่าทางปัจจุบัน
        cv2.putText(frame, f"Gesture: {current_gesture}", (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)


    cv2.imshow('Bedridden Patient Detector (5 Sec Delay + Web)', frame)

    if cv2.waitKey(5) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
pose.close()
hands.close()