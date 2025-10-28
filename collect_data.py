import cv2
import mediapipe as mp
import numpy as np
import csv
import os

# ตั้งค่า MediaPipe Hands
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,  # ตรวจจับเพียง 1 มือ เพื่อความง่ายในการเก็บข้อมูล
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5)
mp_drawing = mp.solutions.drawing_utils

# ชื่อไฟล์ CSV
csv_file_name = 'hand_data.csv'

# ป้ายกำกับ (Label) ที่เราจะเก็บ เช่น 'open_hand'
# คุณสามารถเปลี่ยนค่านี้ในโค้ดก่อนกด 's' เพื่อเก็บท่าทางอื่นๆ ได้
current_label = 'help_symbol'

# ตรวจสอบว่าไฟล์ CSV มีอยู่หรือยัง ถ้ายัง ให้สร้าง Header
file_exists = os.path.isfile(csv_file_name)
if not file_exists:
    # สร้าง Header (มี 21 landmarks, แต่ละอันมี x, y, z = 63 + 1 (label) = 64 คอลัมน์)
    header = ['label']
    for i in range(21):
        header += [f'x{i}', f'y{i}', f'z{i}']
    
    with open(csv_file_name, mode='w', newline='') as f:
        csv_writer = csv.writer(f)
        csv_writer.writerow(header)

# เปิดกล้อง
cap = cv2.VideoCapture(0)

print("--- เริ่มต้นการเก็บข้อมูล ---")
print(f"จะบันทึกข้อมูลด้วยป้ายกำกับ (Label): {current_label}")
print("กด 's' เพื่อบันทึกข้อมูลมือที่เห็น")
print("กด 'q' เพื่อออก")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # พลิกภาพ (Selfie view) และแปลงสี
    frame = cv2.flip(frame, 1)
    image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    # ประมวลผลภาพเพื่อหา landmarks
    results = hands.process(image_rgb)

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            # วาดเส้นเชื่อมและจุดข้อนิ้ว
            mp_drawing.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS)
            
            # --- ส่วนการเตรียมข้อมูลเพื่อบันทึก ---
            key = cv2.waitKey(10) & 0xFF

            if key == ord('s'):
                # รวบรวมข้อมูล landmark (x, y, z) ทั้ง 21 จุด
                # เราจะทำให้เป็นแถวเดียว (flatten)
                hand_data = []
                for landmark in hand_landmarks.landmark:
                    hand_data.extend([landmark.x, landmark.y, landmark.z])
                
                # เพิ่ม label ด้านหน้า
                row = [current_label] + hand_data
                
                # บันทึกลงไฟล์ CSV
                with open(csv_file_name, mode='a', newline='') as f:
                    csv_writer = csv.writer(f)
                    csv_writer.writerow(row)
                
                print(f"บันทึกข้อมูล {current_label} เรียบร้อย!")

            elif key == ord('q'):
                print("กำลังออกจากโปรแกรม...")
                cap.release()
                cv2.destroyAllWindows()
                exit() # ออกจากโปรแกรมทันที

    # แสดงผล
    cv2.putText(frame, "Press 's' to Save, 'q' to Quit", (10, 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.imshow('Data Collection (เก็บข้อมูล)', frame)

    # กด 'q' อีกครั้ง (กรณีไม่เจอมือ)
    if cv2.waitKey(5) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
hands.close()