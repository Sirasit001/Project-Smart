from flask import Flask, render_template
from flask_socketio import SocketIO, emit

app = Flask(__name__)
# การตั้งค่า Secret Key เป็นสิ่งจำเป็นสำหรับ SocketIO
app.config['SECRET_KEY'] = 'your_very_secret_key_123!' 
socketio = SocketIO(app)

print("Flask server is setting up...")

# Route หลักสำหรับแสดงหน้าเว็บ
@app.route('/')
def index():
    print("Web page requested. Serving index.html")
    return render_template('index.html')

# Route สำหรับรับการแจ้งเตือนจากสคริปต์ Detector
@app.route('/trigger-alert', methods=['POST'])
def trigger_alert():
    print("Received alert from detector script!")
    # ส่ง event ชื่อ 'new_alert' ไปยัง client (หน้าเว็บ) ทุกคนที่เชื่อมต่ออยู่
    socketio.emit('new_alert', {'message': 'EMERGENCY: HELP REQUESTED!'})
    return 'Alert successfully triggered and sent to web clients.', 200

@socketio.on('connect')
def handle_connect():
    print('Web client connected!')

@socketio.on('disconnect')
def handle_disconnect():
    print('Web client disconnected.')

if __name__ == '__main__':
    print("Starting Flask-SocketIO server on http://127.0.0.1:5000")
    # ใช้ allow_unsafe_werkzeug=True สำหรับเวอร์ชันใหม่ๆ เพื่อให้ทำงานได้ปกติในโหมด debug
    socketio.run(app, debug=True, allow_unsafe_werkzeug=True)