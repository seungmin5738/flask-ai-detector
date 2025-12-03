import os
from flask import Flask, render_template, request, jsonify
import tensorflow as tf
import numpy as np
import cv2
from werkzeug.utils import secure_filename

# Flask 앱 생성
app = Flask(__name__)

# 업로드 폴더 설정
UPLOAD_FOLDER = 'static/uploads'
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# 모델 로드 (전역 변수로 한 번만 로드)
MODEL_PATH = 'model_final_v1_5.h5' # 파일 이름 확인하세요!
model = None

def load_model():
    global model
    if model is None:
        try:
            print("Loading model...")
            model = tf.keras.models.load_model(MODEL_PATH)
            print("Model loaded successfully.")
        except Exception as e:
            print(f"Error loading model: {e}")

# 이미지 전처리 및 예측 함수
def predict_image(image_path):
    try:
        # 이미지 읽기 (OpenCV)
        img = cv2.imread(image_path)
        if img is None:
            return None, "이미지를 읽을 수 없습니다."

        # BGR을 RGB로 변환 (OpenCV는 BGR, 모델은 RGB 사용)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # 32x32 크기로 리사이징
        img_resized = cv2.resize(img, (32, 32))

        # 배치 차원 추가 (1, 32, 32, 3)
        # (모델 훈련 시 Rescaling 레이어가 포함되어 있으므로 0-255 값 그대로 사용)
        img_batch = np.expand_dims(img_resized, axis=0)

        # 예측 실행
        prediction = model.predict(img_batch)
        score = float(prediction[0][0]) # 0.0 ~ 1.0

        return score, None
    except Exception as e:
        return None, str(e)

# 메인 페이지 라우트
@app.route('/', methods=['GET', 'POST'])
def index():
    load_model() # 요청 시 모델 로드 확인
    
    if request.method == 'POST':
        # 파일이 없는 경우
        if 'file' not in request.files:
            return jsonify({'error': '파일이 없습니다.'})
        
        file = request.files['file']
        
        # 파일 이름이 없는 경우
        if file.filename == '':
            return jsonify({'error': '파일을 선택하지 않았습니다.'})
            
        if file:
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)
            
            # 예측 실행
            if model:
                score, error = predict_image(filepath)
                
                # 예측 후 파일 삭제 (서버 용량 관리)
                # os.remove(filepath) 
                
                if error:
                    return jsonify({'error': error})
                
                # 결과 반환
                result = {
                    'score': score,
                    'is_real': score > 0.5, # 0.5 기준
                    'confidence_real': score * 100,
                    'confidence_fake': (1 - score) * 100,
                    'image_path': filepath # 결과 페이지에 이미지 표시용
                }
                return jsonify(result)
            else:
                return jsonify({'error': '모델이 로드되지 않았습니다.'})

    return render_template('index.html')

# 실행 (로컬 테스트용)
if __name__ == '__main__':
    load_model()
    # Render에서는 포트가 환경변수로 제공됨
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port)
    