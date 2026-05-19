from flask import Flask, render_template
from flask_socketio import SocketIO
import base64
import cv2
from ultralytics import YOLO
from collections import Counter
import threading

app = Flask(__name__)
socketio = SocketIO(app)
model = YOLO('best.pt')

pricebook = {
    "croissant": 55,
    "horn": 35,
    "pipeapple": 32,
    "porkfloss": 49,
    "toast": 36
}

def detect_and_emit():
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)  # 對 MSMF 錯誤做修正
    if not cap.isOpened():
        print("無法啟動攝影機")
        return

    print("請按下 's' 拍照進行辨識，或按 'q' 離開")
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        cv2.imshow("Camera - Press 's' to Scan", frame)
        key = cv2.waitKey(1)

        if key == ord('s'):
            img_path = 'bread_photo.jpg'
            cv2.imwrite(img_path, frame)
            print("照片已拍下，開始辨識...")

            results = model(img_path)[0]
            names = model.names
            detected_classes = []
            if results.boxes.cls is not None:
                detected_classes = [names[int(cls)] for cls in results.boxes.cls]

            counts = Counter(detected_classes)
            total_price = sum(pricebook.get(bread, 0) * count for bread, count in counts.items())
            total_count = sum(counts.values())

            annotated = results.plot()
            _, buffer = cv2.imencode('.jpg', annotated)
            img_base64 = base64.b64encode(buffer).decode('utf-8')

            socketio.emit('detection_result', {
                'counts': counts,
                'total_price': total_price,
                'total_count': total_count,
                'image': img_base64
            })

        elif key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


@app.route('/')
def index():
    return render_template("index.html")


if __name__ == '__main__':
    thread = threading.Thread(target=detect_and_emit)
    thread.start()
    socketio.run(app, debug=True)
