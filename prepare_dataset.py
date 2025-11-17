import os
import shutil
import cv2

# 🗂️ Source folders — update these paths based on where your dataset was extracted
SOURCE_REAL = r"C:\Users\A.S.Bharanidharan\Downloads\real_and_fake_face\training_real"
SOURCE_FAKE = r"C:\Users\A.S.Bharanidharan\Downloads\real_and_fake_face\training_fake"

# 🗂️ Destination folders inside your project
DEST_REAL = r"C:\Users\A.S.Bharanidharan\OneDrive\Desktop\autoencoder_app\data\real"
DEST_FAKE = r"C:\Users\A.S.Bharanidharan\OneDrive\Desktop\autoencoder_app\data\fake"

# 📏 Image resize size
IMG_SIZE = (128, 128)

def prepare_images(source_folder, dest_folder, limit=None):
    if not os.path.exists(dest_folder):
        os.makedirs(dest_folder)

    count = 0
    for filename in os.listdir(source_folder):
        if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
            img_path = os.path.join(source_folder, filename)
            img = cv2.imread(img_path)
            if img is None:
                continue
            img = cv2.resize(img, IMG_SIZE)
            save_path = os.path.join(dest_folder, filename)
            cv2.imwrite(save_path, img)
            count += 1
            if limit and count >= limit:
                break

    print(f"✅ Copied and resized {count} images to {dest_folder}")

def main():
    print("Preparing real images...")
    prepare_images(SOURCE_REAL, DEST_REAL, limit=500)  # copy up to 500
    print("Preparing fake images...")
    prepare_images(SOURCE_FAKE, DEST_FAKE, limit=500)
    print("🎯 Dataset preparation complete!")

if __name__ == "__main__":
    main()
