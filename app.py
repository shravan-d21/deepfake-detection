from pyngrok import ngrok
import os
import uuid
from flask import Flask, request, redirect, url_for, render_template, flash
from werkzeug.utils import secure_filename
import torch
import torch.nn as nn
import timm
from PIL import Image
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torchvision.transforms as transforms
import cv2
import mediapipe as mp

from models import ConvNeXtClassifier
from utils import explain_with_lime

# Grad-CAM imports are needed in this file
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pytorch_grad_cam.utils.image import show_cam_on_image

# --- Configuration ---
UPLOAD_FOLDER = 'static/uploads/'
ALLOWED_EXTENSIONS = {'mp4', 'mov', 'avi', 'mkv', 'png', 'jpg', 'jpeg'}
MODEL_PATH = 'convnext_deepfake_detector.pth'
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['SECRET_KEY'] = 'supersecretkey'
app.config['MAX_CONTENT_LENGTH'] = 100 * 1024 * 1024

# --- Model Loading ---
model = ConvNeXtClassifier(num_classes=2, pretrained=False)
state_dict = torch.load(MODEL_PATH, map_location=DEVICE)
if 'module.' in list(state_dict.keys())[0]:
    state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
model.load_state_dict(state_dict)
model.to(DEVICE)
model.eval()
print("Model loaded successfully.")

# --- Helper Functions ---
def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

def generate_grad_cam_image(model, image_tensor):
    """Generates a single Grad-CAM image overlay."""
    target_layer = [model.backbone.stages[-1].blocks[-1]]
    cam_tool = GradCAM(model=model, target_layers=target_layer)
    grayscale_cam = cam_tool(input_tensor=image_tensor.unsqueeze(0), targets=[ClassifierOutputTarget(1)])[0, :]
    
    img_np = image_tensor.cpu().numpy().transpose(1, 2, 0)
    mean, std = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])
    img_np = np.clip(std * img_np + mean, 0, 1)
    
    cam_image = show_cam_on_image(img_np, grayscale_cam, use_rgb=True)
    return (cam_image * 255).astype(np.uint8)

# --- Routes ---
@app.route('/', methods=['GET'])
def index():
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload_file():
    if 'file' not in request.files:
        flash('No file part'); return redirect(request.url)
    file = request.files['file']
    if file.filename == '':
        flash('No selected file'); return redirect(request.url)

    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        input_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(input_path)
        
        unique_id = os.path.splitext(filename)[0]
        ext = filename.rsplit('.', 1)[1].lower()
        file_type = 'image' if ext in ['png', 'jpg', 'jpeg'] else 'video'

        # Initialize result variables
        results_data = {}
        is_video_result = False
        gradcam_output_file = None
        lime_output_file = None
        
        try:
            # --- FIX: RESTORE SEPARATE LOGIC FOR IMAGES AND VIDEOS ---
            if file_type == 'image':
                is_video_result = False
                print("Processing as an image...")
                
                original_pil = Image.open(input_path).convert('RGB')
                input_tensor = transform(original_pil).unsqueeze(0).to(DEVICE)
                
                with torch.no_grad():
                    output = model(input_tensor)
                    probs = torch.nn.functional.softmax(output, dim=1)[0]
                    conf, pred_idx = torch.max(probs, 0)
                
                results_data['overall_prediction'] = 'Fake' if pred_idx == 1 else 'Real'
                results_data['confidence'] = f"{conf.item():.2%}"
                
                # Generate XAI
                gradcam_viz = generate_grad_cam_image(model, input_tensor[0])
                lime_viz = explain_with_lime(model, original_pil, transform, DEVICE)

                # Save XAI images and prepare paths for template
                gradcam_output_file = f'gradcam_{unique_id}.png'
                lime_output_file = f'lime_{unique_id}.png'
                Image.fromarray(gradcam_viz).save(os.path.join(app.config['UPLOAD_FOLDER'], gradcam_output_file))
                Image.fromarray(lime_viz).save(os.path.join(app.config['UPLOAD_FOLDER'], lime_output_file))

            elif file_type == 'video':
                is_video_result = True
                print("Processing as a video...")
                
                gradcam_output_file = f'processed_{unique_id}.mp4'
                gradcam_video_path = os.path.join(app.config['UPLOAD_FOLDER'], gradcam_output_file)
                results_data, representative_face = process_video(input_path, gradcam_video_path, model)
                
                if results_data is None:
                    flash("No faces detected in the video.")
                    return redirect(url_for('index'))

                if representative_face:
                    lime_output_file = f'lime_{unique_id}.png'
                    lime_image_path = os.path.join(app.config['UPLOAD_FOLDER'], lime_output_file)
                    lime_viz = explain_with_lime(model, representative_face, transform, DEVICE)
                    Image.fromarray(lime_viz).save(lime_image_path)
                print(gradcam_output_file)
            return render_template('result.html',
                                   is_video=is_video_result,
                                   results=results_data,
                                   gradcam_file='uploads/' + gradcam_output_file if gradcam_output_file else None,
                                   lime_file='uploads/' + lime_output_file if lime_output_file else None)

        except Exception as e:
            flash(f"An error occurred: {e}")
            print(f"Error: {e}")
            return redirect(url_for('index'))
    else:
        flash('Invalid file type.'); return redirect(request.url)

def process_video(input_path, output_path, model):
    """Processes video, generates Grad-CAM video, returns results."""
    mp_face = mp.solutions.face_detection
    face_detection = mp_face.FaceDetection(model_selection=1, min_detection_confidence=0.5)

    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened(): return None, None

    fps = int(cap.get(cv2.CAP_PROP_FPS)) or 24
    out = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*'avc1'), fps, (448, 224))

    predictions, detected_faces = [], []
    frame_count = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break
        frame_count += 1
        print(f"Processing frame {frame_count}...")
        
        output_frame = cv2.resize(frame, (224, 224))
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_detection.process(rgb_frame)
        
        grad_cam_viz = np.zeros((224, 224, 3), dtype=np.uint8)

        if results.detections:
            detection = results.detections[0]
            box = detection.location_data.relative_bounding_box
            h, w, _ = frame.shape
            x, y, box_w, box_h = int(box.xmin * w), int(box.ymin * h), int(box.width * w), int(box.height * h)
            
            if box_w > 0 and box_h > 0:
                cropped_face = rgb_frame[y:y+box_h, x:x+box_w]
                pil_image = Image.fromarray(cropped_face)
                detected_faces.append(pil_image)
                
                input_tensor = transform(pil_image).unsqueeze(0).to(DEVICE)
                with torch.no_grad():
                    output = model(input_tensor)
                    probs = torch.nn.functional.softmax(output, dim=1)[0]
                    conf, pred = torch.max(probs, 0)
                predictions.append(pred.item())
                class_name = 'Fake' if pred.item() == 1 else 'Real'
                
                grad_cam_image = generate_grad_cam_image(model, input_tensor[0])
                text_color = (0, 0, 255) if class_name == 'Fake' else (0, 255, 0)
                cv2.putText(grad_cam_image, f"{class_name} ({conf.item():.2f})", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, text_color, 2)
                grad_cam_viz = grad_cam_image
        else:
            cv2.putText(output_frame, "No Face Detected", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        final_frame = np.concatenate((output_frame, grad_cam_viz), axis=1)
        out.write(cv2.cvtColor(final_frame, cv2.COLOR_RGB2BGR))

    cap.release(); out.release(); face_detection.close()

    if not predictions: return None, None

    fake_prob = np.mean(predictions)
    overall_prediction = "Fake" if fake_prob >= 0.5 else "Real"
    confidence = f"{fake_prob:.2%}" if overall_prediction == "Fake" else f"{1-fake_prob:.2%}"
    
    rep_face = detected_faces[len(detected_faces)//2] if detected_faces else None
    return {'overall_prediction': overall_prediction, 'confidence': confidence}, rep_face

if __name__ == '__main__':
    os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

    # Open ngrok tunnel
    public_url = ngrok.connect(5000)
    print(" * ngrok tunnel URL:", public_url)

    # Start Flask app
    app.run(host='0.0.0.0', port=5000)