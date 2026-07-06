import os
import json
import cv2
import numpy as np
from datetime import datetime
import re
import time
from flask import Flask, render_template, request, send_file, jsonify
from ultralytics import YOLO
from PIL import Image as PILImage
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import ImageReader
from reportlab.lib import colors
import io

app = Flask(__name__)
UPLOAD_FOLDER = 'static'
HISTORY_FILE = 'history.json'
MAX_VIDEO_DURATION_SEC = 5.0

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Инициализация модели (критическая часть)
model = YOLO('yolov8n.pt')
cup_class_id = next((k for k, v in model.names.items() if v.lower() in ['cup', 'mug']), None)
if not cup_class_id:
    raise RuntimeError("В модели не найдены классы 'cup' или 'mug'. Работа невозможна.")

def load_history():
    try:
        with open(HISTORY_FILE, 'r', encoding='utf-8') as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return []

def save_history(entry):
    history = load_history()
    history.append(entry)
    with open(HISTORY_FILE, 'w', encoding='utf-8') as f:
        json.dump(history[-100:], f, ensure_ascii=False, indent=4)


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/process', methods=['POST'])
def process_file():
    file = request.files.get('file')
    if not file or not file.filename:
        return jsonify({'error': 'Файл не выбран'}), 400

    # --- Логика наименования: код очищает имя файла от спецсимволов, добавляет дату и префиксы (raw_ и processed_).
    original_name = os.path.splitext(file.filename)[0]
    ext = os.path.splitext(file.filename)[1].lower() or '.png'
    date_time_str = datetime.now().strftime("%Y%m%d_%H%M")

    safe_name = re.sub(r'[^\w\-_\.]', '_', original_name)
    safe_name = re.sub(r'_+', '_', safe_name).strip('._-')
    if not safe_name:
        safe_name = "file"

    input_filename = f"raw_{safe_name}_{date_time_str}{ext}"
    output_filename = f"processed_{safe_name}_{date_time_str}.png"

    input_path = os.path.join(UPLOAD_FOLDER, input_filename)
    output_path = os.path.join(UPLOAD_FOLDER, output_filename)

    file.save(input_path)
    start_time = time.time()

    is_video = ext in ['.mp4', '.avi', '.mov', '.webm']
    frame_count_list = []
    result_img_array = None

    try:
        if is_video:
            cap = cv2.VideoCapture(input_path)
            fps = cap.get(cv2.CAP_PROP_FPS)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            duration = total_frames / fps if fps > 0 else 0

            if duration > MAX_VIDEO_DURATION_SEC:
                cap.release()
                return jsonify({'error': f'Видео слишком длинное ({duration:.1f} сек)'}), 400

            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                results = model(frame, classes=[cup_class_id], conf=0.7, verbose=False)
                count_in_frame = int(results[0].boxes.shape[0])
                frame_count_list.append(count_in_frame)
                if result_img_array is None:
                    result_img_array = results[0].plot()
            cap.release()
            final_count = round(sum(frame_count_list) / len(frame_count_list)) if frame_count_list else 0
        else:
            img = cv2.imread(input_path)
            if img is None:
                img = np.array(PILImage.open(input_path))
                if len(img.shape) == 2:
                    img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
                elif len(img.shape) == 3 and img.shape[2] == 4:
                    img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR)
                else:
                    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

            results = model(img, classes=[cup_class_id], conf=0.7, verbose=False)
            final_count = int(results[0].boxes.shape[0])
            result_img_array = results[0].plot()

        # Сохранение результата
        result_img_rgb = cv2.cvtColor(result_img_array, cv2.COLOR_BGR2RGB)
        PILImage.fromarray(result_img_rgb).save(output_path)

        processing_time = round(time.time() - start_time, 2)

        stats = {
            "filename": file.filename,
            "file_type": "video" if is_video else "image",
            "count": final_count,
            "processing_time_sec": processing_time,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "details": {
                "is_video": is_video,
                "total_frames_processed": len(frame_count_list) if is_video else 1,
                "counts_per_frame": frame_count_list if is_video else []
            }
        }

        save_history(stats)

        return jsonify({
            "status": "success",
            "image_url": f"/static/{output_filename}",
            "stats": stats
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/delete-file', methods=['POST'])
def delete_file():
    filename = request.json.get('filename')
    if not filename:
        return jsonify({'success': False, 'message': 'Имя файла не указано'}), 400

    base_name = os.path.basename(filename).split('.')[0]
    # Удаляем и raw, и processed
    paths_to_delete = [
        os.path.join(UPLOAD_FOLDER, filename),
        os.path.join(UPLOAD_FOLDER, f"processed_{base_name}.png")
    ]

    deleted_count = 0
    for path in paths_to_delete:
        if os.path.exists(path):
            os.remove(path)
            deleted_count += 1

    return jsonify({'success': True, 'deleted_count': deleted_count})

@app.route('/download-pdf')
def download_pdf():
    buffer = io.BytesIO()
    c = canvas.Canvas(buffer, pagesize=A4)
    width, height = A4
    y_position = height - 60

    c.setFont("Helvetica-Bold", 20)
    c.drawCentredString(width / 2, y_position, "IMAGE PROCESSING REPORT")
    y_position -= 40

    files = [f for f in os.listdir(UPLOAD_FOLDER) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]

    if files:
        files.sort(key=lambda x: os.path.getmtime(os.path.join(UPLOAD_FOLDER, x)), reverse=True)
        latest_file = files[0]
        full_path = os.path.join(UPLOAD_FOLDER, latest_file)
        date_str = time.strftime("%d.%m.%Y %H:%M:%S", time.localtime(os.path.getmtime(full_path)))

        c.setFont("Helvetica-Bold", 14)
        c.drawString(50, y_position, "Processed Image Name:")
        y_position -= 15
        c.setFont("Helvetica", 12)
        c.drawString(70, y_position, latest_file)
        y_position -= 25

        c.setFont("Helvetica-Bold", 14)
        c.drawString(50, y_position, "Processing Date & Time:")
        y_position -= 15
        c.setFont("Helvetica", 12)
        c.drawString(70, y_position, date_str)
        y_position -= 30

        c.line(50, y_position, width - 50, y_position)
        y_position -= 20

        try:
            with PILImage.open(full_path) as img:
                orig_width, orig_height = img.size

            available_space = y_position - 50
            max_width = width - 100

            scale = 1.0
            if orig_height > available_space or orig_width > max_width:
                scale = min(available_space / orig_height, max_width / orig_width)

            img_width = int(orig_width * scale)
            img_height = int(orig_height * scale)
            x_pos = (width - img_width) / 2
            y_pos = y_position - img_height

            c.drawImage(ImageReader(full_path), x_pos, y_pos, width=img_width, height=img_height)
        except Exception as e:
            c.setFillColor(colors.red)
            c.setFont("Helvetica-Bold", 12)
            c.drawString(50, y_position, f"Error: {str(e)}")
            c.setFillColor(colors.black)

    else:
        c.setFont("Helvetica-Bold", 16)
        c.drawCentredString(width / 2, y_position, "NO REPORT DATA AVAILABLE")

    c.save()
    buffer.seek(0)
    return send_file(buffer, mimetype='application/pdf', as_attachment=True, download_name="report.pdf")


@app.route('/clear-all', methods=['POST'])
def clear_all():
    try:
        with open(HISTORY_FILE, 'w', encoding='utf-8') as f:
            json.dump([], f, ensure_ascii=False, indent=4)

        for filename in os.listdir(UPLOAD_FOLDER):
            path = os.path.join(UPLOAD_FOLDER, filename)
            if os.path.isfile(path):
                os.remove(path)

        return jsonify({'success': True, 'message': 'История и файлы очищены!'})
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)}), 500


if __name__ == '__main__':
    print("Сервер запущен: http://127.0.0.1:5000")
    # app.run(debug=True)
    app.run(debug=False, host='127.0.0.1', port=5000)