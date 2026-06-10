# %%
#If working locally, download the .py file and execute the following command in cmd to install required libraries
#pip install torch torchvision pillow opencv-python numpy

# %%
import torch
from torchvision import models, transforms
from PIL import Image
import cv2
import numpy as np
import urllib.request
import time
import os

# %%
import ssl
ssl._create_default_https_context = ssl._create_unverified_context

# %%
# Ensure that you have the provided images in the same directory as the code
if not os.path.exists("aquarium.jpg"):
    raise FileNotFoundError(
        "\nPlease make sure you have the required input in this directory."
    )

if not os.path.exists("imagenet_classes.txt"):
    print("Downloading class labels...")
    urllib.request.urlretrieve(
        "https://raw.githubusercontent.com/pytorch/hub/master/imagenet_classes.txt",
        "imagenet_classes.txt"
    )

with open("imagenet_classes.txt", "r") as f:
    categories = [s.strip() for s in f.readlines()]

# %%
#MODEL SETUP
print("Loading pre-trained ResNet18 model...")
model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
model.eval()

transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

def predict(image_path):

    img = Image.open(image_path).convert("RGB")
    input_tensor = transform(img).unsqueeze(0)

    # TODO 4: Add timing logic here to measure inference latency (in milliseconds)
    # Start timer
    start_time = time.time()
    with torch.no_grad():
        output = model(input_tensor)
    # End timer
    end_time = time.time()

    #Uncomment the below line and update it with your calculated latency
    latency_ms = (end_time - start_time) * 1000

    probs = torch.nn.functional.softmax(output[0], dim=0)
    confidence, predicted_idx = torch.max(probs, 0)

    return categories[predicted_idx.item()], confidence.item(), latency_ms


# %% [markdown]
# Implement the following functions:

# %%
def simulate_turbidity(img_array):
    """
    Simulate murky water (blur/haze).
    Input: OpenCV image array (BGR)
    Output: Modified OpenCV image array
    """
    # TODO 1: Implement blur or haze using cv2 or numpy
    # Apply a simple averaging blur to the image
    # The kernel size determines the amount of blur. Larger values create more blur.
    kernel_size = (15, 15)
    blurred_image = cv2.blur(img_array, kernel_size)
    return blurred_image

# %%
def simulate_color_shift(img_array):
    """
    Simulate depth color loss (attenuate the red channel).
    Input: OpenCV image array (BGR)
    Output: Modified OpenCV image array
    """
    # TODO 2: Implement red channel attenuation
    # Make a copy to avoid modifying the original array
    shifted_img = img_array.copy()
    
    # Attenuate the red channel (channel 2 in BGR) by 50%
    # We convert to float to do the multiplication and then back to uint8
    shifted_img[:, :, 2] = (shifted_img[:, :, 2] * 0.5).astype(np.uint8)
    
    return shifted_img


# %%
def simulate_sensor_noise(img_array):
    """
    Simulate low-light digital camera noise.
    Input: OpenCV image array (BGR)
    Output: Modified OpenCV image array
    """
    # TODO 3: Add Gaussian noise to the image
    # Define noise parameters: mean and standard deviation
    mean = 0
    std_dev = 25  # Adjust this value to increase/decrease noise

    # Generate Gaussian noise
    noise = np.random.normal(mean, std_dev, img_array.shape).astype('uint8')

    # Add noise to the image, clipping values to stay within the 0-255 range
    noisy_image = cv2.add(img_array, noise)
    
    return noisy_image

# %%
if __name__ == "__main__":

    #change the base image address as required to test for all images
    base_image = "aquarium.jpg"
    img = cv2.imread(base_image)


    cv2.imwrite("test_turbid.jpg", simulate_turbidity(img.copy()))
    cv2.imwrite("test_colorshift.jpg", simulate_color_shift(img.copy()))
    cv2.imwrite("test_noise.jpg", simulate_sensor_noise(img.copy()))

    images_to_test = [
        ("Baseline (Clean)", base_image),
        ("Turbidity", "test_turbid.jpg"),
        ("Color Shift", "test_colorshift.jpg"),
        ("Sensor Noise", "test_noise.jpg")
    ]

    print("\nRUNNING VISION DIAGNOSTICS")

    for condition_name, file_path in images_to_test:
        label, conf, latency = predict(file_path)
        print(f"Condition : {condition_name}")
        print(f"Prediction: {label}")
        print(f"Confidence: {conf:.4f}")
        print(f"Latency   : {latency:.2f} ms")
        print("-" * 30)

# %%
import glob
import os

if __name__ == "__main__":
    
    INPUT_DIR = "input_images"
    OUTPUT_DIR = "output_images"

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    image_extensions = ('*.jpg', '*.jpeg', '*.png')
    all_base_image_paths = []
    for ext in image_extensions:
        all_base_image_paths.extend(glob.glob(os.path.join(INPUT_DIR, ext)))
    
    print(f"Found {len(all_base_image_paths)} images to test in '{INPUT_DIR}/'")

    for base_image_path in all_base_image_paths:
        
        base_filename = os.path.basename(base_image_path)
        
        print(f"\n\n{'='*40}")
        print(f"STARTING DIAGNOSTICS FOR: {base_filename}")
        print(f"{'='*40}")

        img = cv2.imread(base_image_path)
        
        if img is None:
            print(f"--> ERROR: Could not read image '{base_image_path}'. Skipping.")
            continue

        # --- Generate output filenames inside the output directory ---
        base_name_only = os.path.splitext(base_filename)[0]
        turbid_filename = os.path.join(OUTPUT_DIR, f"test_turbid_{base_name_only}.jpg")
        colorshift_filename = os.path.join(OUTPUT_DIR, f"test_colorshift_{base_name_only}.jpg")
        noise_filename = os.path.join(OUTPUT_DIR, f"test_noise_{base_name_only}.jpg")

        cv2.imwrite(turbid_filename, simulate_turbidity(img.copy()))
        cv2.imwrite(colorshift_filename, simulate_color_shift(img.copy()))
        cv2.imwrite(noise_filename, simulate_sensor_noise(img.copy()))

        images_to_test = [
            ("Baseline (Clean)", base_image_path),
            ("Turbidity", turbid_filename),
            ("Color Shift", colorshift_filename),
            ("Sensor Noise", noise_filename)
        ]

        print("\nRUNNING VISION DIAGNOSTICS")

        for condition_name, file_path in images_to_test:
            try:
                label, conf, latency = predict(file_path)
                print(f"Condition : {condition_name}")
                print(f"Prediction: {label}")
                print(f"Confidence: {conf:.4f}")
                print(f"Latency   : {latency:.2f} ms")
                print("-" * 30)
            except Exception as e:
                print(f"Could not process {file_path}. Error: {e}")


# %%
# --- MobileNetV2: Model Setup ---

print("Loading pre-trained MobileNetV2 model...")
mobilenet_model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)
mobilenet_model.eval()

# This transform is identical to the one used for ResNet
mobilenet_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

def predict_mobilenet(image_path):
    """A separate predict function that only uses the MobileNetV2 model."""
    img = Image.open(image_path).convert("RGB")
    input_tensor = mobilenet_transform(img).unsqueeze(0)

    # Start timer
    start_time = time.time()
    with torch.no_grad():
        output = mobilenet_model(input_tensor)
    # End timer
    end_time = time.time()

    latency_ms = (end_time - start_time) * 1000

    probs = torch.nn.functional.softmax(output[0], dim=0)
    confidence, predicted_idx = torch.max(probs, 0)

    return categories[predicted_idx.item()], confidence.item(), latency_ms

print("MobileNetV2 model and predict_mobilenet function are ready.")

# %%
# --- MobileNetV2: Run Diagnostics on all images ---
import glob
import os

if __name__ == "__main__":
    
    INPUT_DIR = "input_images"
    OUTPUT_DIR = "output_images"
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    image_extensions = ('*.jpg', '*.jpeg', '*.png')
    all_base_image_paths = []
    for ext in image_extensions:
        all_base_image_paths.extend(glob.glob(os.path.join(INPUT_DIR, ext)))
    
    print(f"Found {len(all_base_image_paths)} images to test in '{INPUT_DIR}/'")

    for base_image_path in all_base_image_paths:
        base_filename = os.path.basename(base_image_path)
        
        print(f"\n\n{'='*40}")
        print(f"MobileNetV2 | STARTING DIAGNOSTICS FOR: {base_filename}")
        print(f"{'='*40}")

        img = cv2.imread(base_image_path)
        if img is None:
            print(f"--> ERROR: Could not read image '{base_image_path}'. Skipping.")
            continue

        base_name_only = os.path.splitext(base_filename)[0]
        turbid_filename = os.path.join(OUTPUT_DIR, f"test_turbid_{base_name_only}_mobilenet.jpg")
        colorshift_filename = os.path.join(OUTPUT_DIR, f"test_colorshift_{base_name_only}_mobilenet.jpg")
        noise_filename = os.path.join(OUTPUT_DIR, f"test_noise_{base_name_only}_mobilenet.jpg")

        cv2.imwrite(turbid_filename, simulate_turbidity(img.copy()))
        cv2.imwrite(colorshift_filename, simulate_color_shift(img.copy()))
        cv2.imwrite(noise_filename, simulate_sensor_noise(img.copy()))

        images_to_test = [
            ("Baseline (Clean)", base_image_path),
            ("Turbidity", turbid_filename),
            ("Color Shift", colorshift_filename),
            ("Sensor Noise", noise_filename)
        ]

        print("\nRUNNING VISION DIAGNOSTICS (MobileNetV2)")

        for condition_name, file_path in images_to_test:
            try:
                label, conf, latency = predict_mobilenet(file_path)
                print(f"Condition : {condition_name}")
                print(f"Prediction: {label}")
                print(f"Confidence: {conf:.4f}")
                print(f"Latency   : {latency:.2f} ms")
                print("-" * 30)
            except Exception as e:
                print(f"Could not process {file_path}. Error: {e}")


