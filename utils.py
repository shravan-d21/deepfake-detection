import torch
import numpy as np
from PIL import Image
from lime import lime_image
from skimage.segmentation import mark_boundaries

def lime_predict_wrapper(model, transform, device):
    """Wrapper to make a PyTorch model compatible with LIME."""
    def wrapper(numpy_images):
        # LIME provides numpy arrays, convert them for the model
        pil_images = [Image.fromarray(img.astype(np.uint8)) for img in numpy_images]
        tensors = torch.stack([transform(img) for img in pil_images]).to(device)
        with torch.no_grad():
            outputs = model(tensors)
            probabilities = torch.nn.functional.softmax(outputs, dim=1)
        return probabilities.cpu().numpy()
    return wrapper

def explain_with_lime(model, image_pil, transform, device):
    """Generates a LIME explanation overlayed on the original image."""
    image_np = np.array(image_pil.resize((224, 224)))
    explainer = lime_image.LimeImageExplainer()
    lime_predictor = lime_predict_wrapper(model, transform, device)
    
    print("Generating LIME explanation (this can be slow on CPU)...")
    explanation = explainer.explain_instance(image_np, lime_predictor, top_labels=2, num_samples=150)
    
    # Overlay the mask on the original image, not the grayed-out one
    temp, mask = explanation.get_image_and_mask(1, positive_only=True, num_features=5, hide_rest=False)
    lime_visualization = mark_boundaries(temp, mask)
    
    # Convert from float [0,1] to uint8 [0,255] for saving
    return (lime_visualization * 255).astype(np.uint8)