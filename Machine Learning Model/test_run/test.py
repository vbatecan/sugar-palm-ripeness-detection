import cv2
import os

from tqdm import tqdm
from ultralytics import YOLO

# Load the model
model = YOLO('best2.pt')

# Path to the folder containing images
# image_folder = '/home/nytri/Downloads/KAONG IMAGES'  # Update this path
output_folder = 'predictions\\tests'  # Update this path

# Create output folder if it doesn't exist
os.makedirs(output_folder, exist_ok=True)

def annotate_image(image, results):
    annotated_img = image.copy()
    # Filter results based on confidence
    for result in results:
        for box in result.boxes:
            confidence = box.conf[0].item()
            class_name = result.names[int(box.cls)]
            if confidence >= 0.50:  # Check if confidence is at least 50%
                # Set colors
                if class_name == "ripe":
                    color = (255, 0, 255)
                elif class_name == "rotten":
                    color = (0, 0, 255)
                else:
                    color = (0, 255, 0)
                x1, y1, x2, y2 = box.xyxy[0]  # Get box coordinates
                label = f"{class_name} {confidence:.2f}"  # Class and confidence
                cv2.rectangle(annotated_img, (int(x1), int(y1)), (int(x2), int(y2)), color, 4)
    return annotated_img

def directory_input(directory):
    print("Processing images in", directory)
    for image_name in tqdm(os.listdir(directory)):
        if image_name.endswith(('.png', '.jpg', '.jpeg')):  # Check for image file types
            image_path = os.path.join(directory, image_name)
            img = cv2.imread(image_path)

            # Perform prediction
            results = model(img)

            annotated_img_original_res = annotate_image(img, results)

            # Save the annotated image
            output_path = os.path.join(output_folder, image_name)
            print(f"Saving {output_path}")
            cv2.imwrite(output_path, annotated_img_original_res)


def manual_input():
    while True:
        image_path = input("Enter image path: ")
        img = cv2.imread(image_path)

        # Perform prediction
        results = model(img)

        annotated_img_original_res = annotate_image(img, results)

        # Save the annotated image
        output_path = os.path.join(output_folder, "".join(image_path.split("/")[-1].split(".")[:-1]) + "_annotated." +
                                   image_path.split("/")[-1].split(".")[-1])
        cv2.imwrite(output_path, annotated_img_original_res)


if __name__ == '__main__':
    match input("Enter 'd' for directory input or 'm' for manual input: "):
        case 'd':
            image_folder = input("Enter image folder path: ")
            directory_input(image_folder)
        case 'm':
            manual_input()
