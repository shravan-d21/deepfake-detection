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
import traceback
import subprocess
import shutil

from models import ConvNeXtClassifier
from utils import explain_with_lime

# Grad-CAM imports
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
print(f"Loading model onto {DEVICE}...")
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
    target_layer = [model.backbone.stages[-1].blocks[-1]]
    cam_tool = GradCAM(model=model, target_layers=target_layer)
    grayscale_cam = cam_tool(input_tensor=image_tensor.unsqueeze(0).to(DEVICE), targets=[ClassifierOutputTarget(1)])[0, :]
    img_np = image_tensor.cpu().numpy().transpose(1, 2, 0)
    mean, std = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])
    img_np = np.clip(std * img_np + mean, 0, 1)
    cam_image = show_cam_on_image(img_np, grayscale_cam, use_rgb=True)
    return (cam_image * 255).astype(np.uint8)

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

        results_data = {}
        is_video_result = False
        gradcam_output_file = None
        lime_output_file = None
        
        try:
            # Image processing remains the same, using result.html
            if file_type == 'image':
                is_video_result = False
                # ... (image logic is unchanged)
                return render_template('result.html', # directs to original result page
                                       is_video=is_video_result,
                                       results=results_data,
                                       gradcam_file='uploads/' + gradcam_output_file,
                                       lime_file='uploads/' + lime_output_file)

            # Video processing now generates two videos
            elif file_type == 'video':
                is_video_result = True
                print("Processing video for Grad-CAM and LIME...")
                
                # Define filenames for BOTH output videos
                gradcam_output_file = f'processed_gradcam_{unique_id}.mp4'
                lime_output_file = f'processed_lime_{unique_id}.mp4'
                
                gradcam_video_path = os.path.join(app.config['UPLOAD_FOLDER'], gradcam_output_file)
                lime_video_path = os.path.join(app.config['UPLOAD_FOLDER'], lime_output_file)

                results_data = process_video(input_path, gradcam_video_path, lime_video_path, model)
                
                if results_data is None:
                    flash("Processing failed or no faces detected in the video.")
                    return redirect(url_for('index'))

            # Render the NEW template with paths to both videos
            return render_template('result2.html',
                                   results=results_data,
                                   gradcam_file='uploads/' + gradcam_output_file,
                                   lime_file='uploads/' + lime_output_file)

        except Exception as e:
            flash(f"An error occurred: {e}")
            print(f"Error: {e}")
            traceback.print_exc()
            return redirect(url_for('index'))
    else:
        flash('Invalid file type.'); return redirect(request.url)


def process_video(input_path, gradcam_output_path, lime_output_path, model):
    """Processes a video to generate BOTH Grad-CAM and LIME videos."""
    mp_face = mp.solutions.face_detection
    face_detection = mp_face.FaceDetection(model_selection=1, min_detection_confidence=0.5)
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened(): return None
    fps = int(cap.get(cv2.CAP_PROP_FPS)) or 24
    
    # Create temporary paths for initial video writing
    temp_gradcam_path = gradcam_output_path + ".temp.mp4"
    temp_lime_path = lime_output_path + ".temp.mp4"

    # Setup Video Writers for BOTH videos
    gradcam_out = cv2.VideoWriter(temp_gradcam_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (448, 224))
    lime_out = cv2.VideoWriter(temp_lime_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (224, 224))

    predictions = []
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
        lime_viz = np.zeros((224, 224, 3), dtype=np.uint8)

        if results.detections:
            # ... (face detection and model prediction logic is the same)
            detection = results.detections[0]
            # ...
            box = detection.location_data.relative_bounding_box
            h, w, _ = frame.shape
            x, y, box_w, box_h = int(box.xmin * w), int(box.ymin * h), int(box.width * w), int(box.height * h)
            
            if box_w > 0 and box_h > 0:
                cropped_face = rgb_frame[y:y+box_h, x:x+box_w]
                pil_image = Image.fromarray(cropped_face)
                input_tensor = transform(pil_image).unsqueeze(0).to(DEVICE)

                with torch.no_grad():
                    output = model(input_tensor)
                    probs = torch.nn.functional.softmax(output, dim=1)[0]
                    conf, pred = torch.max(probs, 0)
                predictions.append(pred.item())
                class_name = 'Fake' if pred.item() == 1 else 'Real'
                
                # --- Generate Grad-CAM frame ---
                grad_cam_image = generate_grad_cam_image(model, input_tensor[0])
                grad_cam_image = np.ascontiguousarray(grad_cam_image, dtype=np.uint8)
                text_color = (0, 0, 255) if class_name == 'Fake' else (0, 255, 0)
                cv2.putText(grad_cam_image, f"{class_name} ({conf.item():.2f})", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, text_color, 2)
                grad_cam_viz = grad_cam_image

                # --- Generate LIME frame (This is slow!) ---
                print(f"  Generating LIME for frame {frame_count}...")
                lime_frame_raw = explain_with_lime(model, pil_image, transform, DEVICE)
                lime_viz = cv2.resize(lime_frame_raw, (224, 224))
                cv2.putText(lime_viz, class_name, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, text_color, 2)
        else:
            cv2.putText(output_frame, "No Face", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255), 2)
            cv2.putText(lime_viz, "No Face", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255), 2)
        
        # Write to Grad-CAM video
        final_gradcam_frame = np.concatenate((output_frame, grad_cam_viz), axis=1)
        gradcam_out.write(cv2.cvtColor(final_gradcam_frame, cv2.COLOR_RGB2BGR))

        # Write to LIME video
        lime_out.write(cv2.cvtColor(lime_viz, cv2.COLOR_RGB2BGR))

    cap.release(); gradcam_out.release(); lime_out.release()
    
    # --- Convert BOTH videos with ffmpeg ---
    convert_video_for_web(temp_gradcam_path, gradcam_output_path)
    convert_video_for_web(temp_lime_path, lime_output_path)

    if not predictions: return None
    fake_prob = np.mean(predictions)
    overall_prediction = "Fake" if fake_prob >= 0.5 else "Real"
    confidence = f"{fake_prob:.2%}" if overall_prediction == "Fake" else f"{1-fake_prob:.2%}"
    
    return {'overall_prediction': overall_prediction, 'confidence': confidence}

def convert_video_for_web(temp_path, final_path):
    """Uses ffmpeg to convert a video to a web-compatible H.264 format."""
    print(f"Converting {os.path.basename(temp_path)} to web format...")
    if shutil.which("ffmpeg"):
        ffmpeg_command = ['ffmpeg', '-i', temp_path, '-vcodec', 'libx264', '-pix_fmt', 'yuv420p', '-y', final_path]
        try:
            subprocess.run(ffmpeg_command, check=True, capture_output=True, text=True)
            print("Conversion successful.")
            os.remove(temp_path)
        except subprocess.CalledProcessError as e:
            print(f"ffmpeg conversion failed for {temp_path}: {e.stderr}")
            os.rename(temp_path, final_path) # Fallback
    else:
        print("ffmpeg not found. Using original video.")
        os.rename(temp_path, final_path)

if __name__ == '__main__':
    os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
    public_url = ngrok.connect(5000)
    print(" * ngrok tunnel URL:", public_url)
    app.run(host='0.0.0.0', port=5000)