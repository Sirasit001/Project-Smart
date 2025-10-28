import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import pickle

# 1. โหลดข้อมูล
csv_file_name = 'hand_data.csv'
try:
    data = pd.read_csv(csv_file_name)
except FileNotFoundError:
    print(f"ไม่พบไฟล์ {csv_file_name}, โปรดรัน collect_data.py ก่อน")
    exit()

if data.shape[0] < 20:
    print("ข้อมูลน้อยเกินไป โปรดเก็บข้อมูลเพิ่ม (แนะนำอย่างน้อย 100 แถว)")
    exit()

# 2. แยกข้อมูล (Features) และ ป้ายกำกับ (Labels)
X = data.drop('label', axis=1) # X คือข้อมูล x,y,z ของ 21 landmarks
y = data['label']             # y คือ 'help_symbol' หรือ 'other'

# 3. แบ่งข้อมูลสำหรับเทรนและทดสอบ
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# 4. สร้างและเทรนโมเดล (ใช้ RandomForest)
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# 5. ทดสอบความแม่นยำ
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"--- การเทรนเสร็จสิ้น ---")
print(f"ความแม่นยำของโมเดล: {acc * 100:.2f}%")
print("------------------------")

# 6. บันทึกโมเดล
model_file_name = 'custom_hand_model.pkl'
with open(model_file_name, 'wb') as f:
    pickle.dump(model, f)

print(f"โมเดลถูกบันทึกเรียบร้อยในชื่อ: {model_file_name}")