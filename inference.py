import cv2
import numpy as np
from tkinter import messagebox
import sys
import cvzone
import re
import os
from tkinter import *
from tkinter import ttk, filedialog
from PIL import Image, ImageTk,ImageEnhance
import threading
from datetime import datetime
import tkinter as tk
import csv
import shutil
from model_inference import Age_And_Gen_Model
import torchvision.transforms as transforms
from ultralight import UltraLightDetector
from sort import *

# Initialize the UltraLight detector
detector = UltraLightDetector(size=640, providers=['TensorrtExecutionProvider'])

# Initialize the Age and Gender Prediction Model
age_gender_model = Age_And_Gen_Model(
            ckpt_path= "age_gender_model.pth.tar",
            device="cpu",
            half=True,
            use_persons=False,
            disable_faces=False,
            verbose=True,
        )

# Global variables
running = False
video_capture = None

age_gender_rows = []

# create a new folder for store face image
if not os.path.exists("face_image"):
    os.mkdir("face_image")

# Function to save data as CSV
def save_as_csv(data, headers, filename_suggestion):
    file_path = filedialog.asksaveasfilename(
        defaultextension=".csv",
        filetypes=[("CSV files", "*.csv"), ("All files", "*.*")],
        initialfile=filename_suggestion
    )
    if not file_path:
        return  # If the user cancels the save dialog

    # Write data to CSV
    try:
        with open(file_path, mode='w', newline='', encoding='utf-8') as file:
            writer = csv.writer(file)
            writer.writerow(headers)  # Write headers
            for row in data:
                writer.writerow(row)  # Write data rows
        messagebox.showinfo("Success", f"Data saved as {file_path}")
    except Exception as e:
        messagebox.showerror("Error", f"Failed to save CSV: {e}")

age_gender_data = set()  

# Define preprocessing transformations
transform = transforms.Compose([
    transforms.ToPILImage(),               # Convert OpenCV image to PIL format
    transforms.Resize((224, 224)),         # Resize to 224x224
    transforms.ToTensor(),                 # Convert to Tensor (HWC → CHW)
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])  # Normalize
])

def video_stream():
    global age_gender_rows,age_gender_data,video_capture

    # Initialize SORT tracker
    tracker = Sort(max_age=100, min_hits=5, iou_threshold=0.6)

    # Define the original region of interest (polygon region)
    original_frame_width = int(video_capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    original_frame_height = int(video_capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    count = 0

    # Padding value (20 pixels)
    padding = 20

    while running:
        ret, frame = video_capture.read()
        if not ret:
            break

        # Resize the frame for display in Tkinter
        display_width, display_height = 800, 450
        frame = cv2.resize(frame, (display_width, display_height))

        # Detect faces using UltraLight
        boxes, scores = detector.detect_one(frame)

        face_boxes = np.empty((0, 5))
        
        # Draw bounding boxes around detected faces with padding
        for i, box in enumerate(boxes):
            x1, y1, x2, y2 = map(int, box[:4])  # Convert box coordinates to integers
            
            # Apply padding: extend the bounding box
            x1 = max(0, x1 - padding)  # Ensure the coordinates don't go negative
            y1 = max(0, y1 - padding)
            x2 = min(frame.shape[1], x2 + padding)  # Ensure the coordinates don't exceed frame width/height
            y2 = min(frame.shape[0], y2 + padding)
        
            # Crop the face region with padding
            cropped_face = frame[y1:y2, x1:x2]

            # Display confidence score (assuming scores are normalized between 0 and 1)
            confidence_score = scores[i] * 100  # Convert to percentage
            confidence_text = f"{confidence_score:.2f}%"  # Format as percentage with 2 decimals

            # Convert BGR to RGB (OpenCV loads images in BGR by default)
            mg = cv2.cvtColor(cropped_face, cv2.COLOR_BGR2RGB)

            # Apply transformations
            model_input = transform(mg).unsqueeze(0)  # Add batch dimension

            print("model_input shape:", model_input.shape)  # Should be [1, 3, 224, 224]
            age,gender,gender_score = age_gender_model.predict(model_input)
            print(age,gender,gender_score)

            if confidence_score > 70:  # Confidence threshold
                face_boxes = np.vstack((face_boxes, [x1,y1, x2,y2, confidence_score]))

        # Update car tracker
        tracked_face = tracker.update(face_boxes)

        for face in tracked_face:
            x1, y1, x2, y2, face_id= map(int, face)
            
            # Draw the mask bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.putText(frame, f"Age: {age} Gender {gender} Face ID: {face_id}", (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

            if face_id not in age_gender_data:
                age_gender_data.add(face_id)
                
                # Convert the OpenCV image (BGR) to a Pillow image (RGB)
                face_op_image = Image.fromarray(cv2.cvtColor(cropped_face, cv2.COLOR_BGR2RGB))
                
                # 1. Enhance brightness
                brightness_enhancer = ImageEnhance.Brightness(face_op_image)
                face_op_image = brightness_enhancer.enhance(1.2)  # Increase brightness by 20%

                # 2. Enhance contrast
                contrast_enhancer = ImageEnhance.Contrast(face_op_image)
                face_op_image = contrast_enhancer.enhance(1.4)  # Increase contrast by 30%

                # 3. Enhance sharpness
                sharpness_enhancer = ImageEnhance.Sharpness(face_op_image)
                face_op_image = sharpness_enhancer.enhance(2.5)  # Double the sharpness

                # save image using pillow
                face_op_image.save(f"face_image/face_img_{face_id}_{count}.png")
                current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

                image_path = f"face_image/face_img_{face_id}_{count}.png"

                age_gen_detection(
                    face_id,
                    current_time,
                    age,
                    gender,
                    image_path
                )
                age_gender_rows.append([face_id,
                    current_time,
                    age,
                    gender,
                    image_path])


        # Convert frame to ImageTk format for Tkinter
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(frame)
        try:

            imgtk = ImageTk.PhotoImage(image=img)

            video_label.imgtk = imgtk
            video_label.configure(image=imgtk)
            root.update()
        except:
            pass

    # destroy all windows
    try:
        video_capture.release()
        cv2.destroyAllWindows()
    except:
        pass

# Function to start age and gender detection (Live Camera)
def start_age_gender_detection():
    global running, video_capture
    running = True
    video_capture = cv2.VideoCapture(0)  # Open the default webcam
    threading.Thread(target=video_stream, daemon=True).start()  # Start video stream thread

# Function to stop age and gender detection
def stop_detection():
    global running, video_capture
    running = False
    if video_capture:
        video_capture.release()  # Release the camera
    sys.exit(1)

# Function to load and resize images
def load_image(img_path, size=(50,50)):
    img = Image.open(img_path)
    img = img.resize(size)
    return ImageTk.PhotoImage(img)

# Function to download an image
def download_image(image_path):
    save_path = filedialog.asksaveasfilename(
        defaultextension=".png",
        filetypes=[("PNG files", "*.png"), ("JPEG files", "*.jpg"), ("All files", "*.*")],
    )
    if save_path:
        shutil.copy(image_path, save_path)
        print(f"Image saved to: {save_path}")

# Function to save log as CSV
def save_as_csv(rows, headers, file_name):
    save_path = filedialog.asksaveasfilename(
        defaultextension=".csv",
        filetypes=[("CSV files", "*.csv"), ("All files", "*.*")],
    )
    if save_path:
        with open(save_path, "w", newline="") as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow(headers)
            writer.writerows(rows)
        print(f"Log saved to: {save_path}")
# Function to populate the table
def age_gen_detection(obj_id, date_time_info,age,gender,face_image_path):
    # Add text information to the Treeview
    row_id = intrusion_list.insert("", "end", values=(obj_id, date_time_info,age,gender,face_image_path))
    
    # Add the image to the Image column
    photo = load_image(face_image_path)
    image_refs[row_id] = photo  # Store reference to prevent garbage collection
    Label(image_frame, image=photo, bg="white").grid(row=len(image_refs), column=0, padx=5, pady=5)
    
    # Add a download button for the image with row-specific path
    Button(
        image_frame,
        text="Download",
        command=lambda path=gender: download_image(path)
    ).grid(row=len(image_refs), column=1, padx=5, pady=5)

# Tkinter window setup
root = Tk()
root.title("Age And Gender Detection System")
root.geometry("1000x600")
root.resizable(True, True)

# Style configuration
style = ttk.Style()
style.configure("TNotebook.Tab", font=("Arial", 12))
style.configure("Treeview.Heading", font=("Arial", 10, "bold"))
style.configure("Treeview", font=("Arial", 10))

# Tabbed interface
notebook = ttk.Notebook(root)
notebook.pack(fill="both", expand=True)

# Video tab
video_frame = Frame(notebook, bg="black")
notebook.add(video_frame, text="Live Video")

# Age and Gender Log tab
log_frame = Frame(notebook)
notebook.add(log_frame, text="Age and Gender Detection Log")

# Image and button frame
image_frame = Frame(log_frame, bg="white")
image_frame.pack(fill="y", side="right")

# Store references to prevent garbage collection
image_refs = {}

# Video frame setup
Label(
    video_frame,
    text="AI Powered Age and Gender Detection",
    font=("Arial", 18, "bold"),
    bg="black", fg="white"
).pack(fill="x", pady=10)

video_label = Label(video_frame, bg="black")
video_label.pack(fill="both", expand=True, padx=10, pady=10)

# Log table setup
columns = ("Object ID", "Date & Time", "Age","Gender", "Face Image Path")
intrusion_list = ttk.Treeview(log_frame, columns=columns, show="headings", height=15)

for col in columns:
    intrusion_list.heading(col, text=col)
    intrusion_list.column(col, width=150)

intrusion_list.pack(fill="both", expand=True, padx=10, pady=10)

# Download log button
Button(
    log_frame, text="Download Age and Gender Detection Log as CSV",
    command=lambda: save_as_csv([], columns, "Age_Gender_Log.csv")
).pack(pady=10)

# Buttons for controlling the video
button_frame = Frame(root)
button_frame.pack(fill="x", pady=5)

Button(
    button_frame, text="Start Camera",
    command=start_age_gender_detection, font=("Arial", 12), bg="green", fg="white"
).pack(side="left", padx=10)

Button(
    button_frame, text="Stop Camera",
    command=stop_detection, font=("Arial", 12), bg="red", fg="white"
).pack(side="left", padx=10)

# Start Tkinter main loop
root.mainloop()
