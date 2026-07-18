import os.path
import pickle
import random
import shutil

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from dotenv import load_dotenv
from matplotlib import pyplot as plt
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.svm import SVC
from torch import nn
from torch.utils.data import DataLoader, ConcatDataset
from torchvision import transforms, datasets, models
from tqdm import tqdm

load_dotenv()

TRAIN_RATIO = float(os.getenv('TRAIN_RATIO', 0.7))
VALIDATION_RATIO = float(os.getenv('VALIDATION_RATIO', 0.15))
TEST_RATIO = float(os.getenv('TEST_RATIO', 0.15))
RANDOM_SEED = int(os.getenv('RANDOM_SEED', 42))
FINETUNING_PATH = os.getenv('MODEL_PATH', 'models/finetuning.pth')
FEATURE_EXTRACTION_PATH = os.getenv('MODEL_FEATURE_EXTRACTION_PATH', 'models/feature_extraction.pkl')

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")

if torch.cuda.is_available():
    torch.cuda.manual_seed(RANDOM_SEED)

print(f"Using device: {device}")

def move_aksara():
    src_dirs = [
        "data/aksara/AKSARA SWALALITA ALL",
        "data/aksara/AKSARA WYAJANA ALL"
    ]

    base_dst = "data/structured"

    # buat folder split
    for split in ["train", "val", "test"]:
        os.makedirs(os.path.join(base_dst, split), exist_ok=True)

    for src in src_dirs:
        for class_name in os.listdir(src):
            class_path = os.path.join(src, class_name)

            if not os.path.isdir(class_path):
                continue

            images = os.listdir(class_path)
            random.shuffle(images)

            total = len(images)
            train_end = int(TRAIN_RATIO * total)
            val_end = train_end + int(VALIDATION_RATIO * total)

            splits = {
                "train": images[:train_end],
                "val": images[train_end:val_end],
                "test": images[val_end:]
            }

            for split_name, split_images in splits.items():
                dst_class_dir = os.path.join(base_dst, split_name, class_name)
                os.makedirs(dst_class_dir, exist_ok=True)

                for img in split_images:
                    src_file = os.path.join(class_path, img)
                    dst_file = os.path.join(dst_class_dir, img)

                    shutil.copy2(src_file, dst_file)

if not os.path.exists('data/structured') or len(os.listdir('data/structured')) == 0:
    print("Ensuring data/structured exists.")
    os.makedirs('data/structured', exist_ok=True)
    print("Moving Aksara datasets...")
    move_aksara()
    print("Done.")

print("Load dataset...")
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

train_dataset = datasets.ImageFolder("data/structured/train", transform=transform)
val_dataset   = datasets.ImageFolder("data/structured/val", transform=transform)
test_dataset  = datasets.ImageFolder("data/structured/test", transform=transform)

print(f"Train size: {len(train_dataset)}")
print(f"Val size: {len(val_dataset)}")
print(f"Test size: {len(test_dataset)}")
print(f"Classes: {train_dataset.classes}")

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=32)
test_loader = DataLoader(test_dataset, batch_size=32)

fine_tuning_model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)
fine_tuning_model.to(device)
print(f"Using model for fine tuning : {fine_tuning_model.__class__.__name__}")

feature_extraction_model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)
feature_extraction_model.to(device)
print(f"Using model for feature extraction : {feature_extraction_model.__class__.__name__}")

feature_extraction_model.classifier = torch.nn.Identity()
feature_extraction_model.eval()

def fine_tuning():
    global fine_tuning_model

    all_predictions = []
    all_labels = []

    def training():

        best_val_acc = 0
        epochs = 15

        total_losses = []
        train_accuracies = []
        val_losses = []
        val_accuracies = []

        for epoch in range(epochs):
            fine_tuning_model.train()

            total_loss = 0
            correct = 0
            total = 0

            loop = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{epochs}", leave=True, total=len(train_loader))

            for images, labels in loop:
                images = images.to(device)
                labels = labels.to(device)

                optimizer.zero_grad()

                outputs = fine_tuning_model(images)
                loss = criterion(outputs, labels)

                loss.backward()
                optimizer.step()

                total_loss += loss.item()

                _, preds = torch.max(outputs, 1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)

                acc = correct / total

                loop.set_postfix(loss=loss.item())

            train_acc = correct / total

            fine_tuning_model.eval()
            val_loss = 0
            val_correct = 0
            val_total = 0

            with torch.no_grad():
                for images, labels in val_loader:
                    images = images.to(device)
                    labels = labels.to(device)

                    outputs = fine_tuning_model(images)
                    loss = criterion(outputs, labels)

                    val_loss += loss.item()

                    _, preds = torch.max(outputs, 1)
                    val_correct += (preds == labels).sum().item()
                    val_total += labels.size(0)

            val_acc = val_correct / val_total

            print(f"Epoch {epoch+1}")
            print(f"Train Loss: {total_loss:.4f}, Train Acc: {train_acc:.4f}")
            print(f"Val   Loss: {val_loss:.4f}, Val   Acc: {val_acc:.4f}")

            avg_train_loss = total_loss / len(train_loader)
            avg_val_loss = val_loss / len(val_loader)

            total_losses.append(avg_train_loss)
            train_accuracies.append(train_acc)
            val_losses.append(avg_val_loss)
            val_accuracies.append(val_acc)

            scheduler.step(val_acc)

            print(f"Current LR : {optimizer.param_groups[0]['lr']}")

            if val_acc > best_val_acc:
                best_val_acc = val_acc
                torch.save(fine_tuning_model.state_dict(), f"{FINETUNING_PATH}")
                print(f"Best model saved in epoch {epoch+1}.")

        data = {
            "Epoch": range(1, epochs+1),
            "Train Loss": total_losses,
            "Train Acc": train_accuracies,
            "Val Loss": val_losses,
            "Val Acc": val_accuracies
        }

        print(f"Saving training results to {FINETUNING_PATH}.csv")
        df = pd.DataFrame(data)
        df.to_csv(f"{FINETUNING_PATH}.csv", index=False)

    if os.path.exists(f"{FINETUNING_PATH}"):
        print("Loading best model...")
        fine_tuning_model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)
        fine_tuning_model.classifier[1] = nn.Linear(
            fine_tuning_model.classifier[1].in_features,
            len(train_dataset.classes)
        )
        fine_tuning_model.load_state_dict(torch.load(f"{FINETUNING_PATH}"))
        fine_tuning_model.to(device)
    else:
        # Freeze all layers
        # print("Freezing all layers...")
        # for param in model.parameters():
        #     param.requires_grad = False

        # Replace the last layer
        print("Replacing the last layer...")
        fine_tuning_model.classifier[1] = nn.Linear(
            fine_tuning_model.classifier[1].in_features,
            len(train_dataset.classes)
        )
        fine_tuning_model.to(device)

        print("Setting up optimizer...")
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(fine_tuning_model.parameters(), lr=1e-4)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', patience=2, factor=0.5)
        print("Training...")
        training()
        fine_tuning_model.load_state_dict(torch.load(f"{FINETUNING_PATH}", map_location=device))

    print("Evaluating...")
    fine_tuning_model.eval()

    print("Making predictions...")
    with torch.no_grad():
        loop = tqdm(test_loader, desc=f"Predicting ...", leave=True, total=len(test_loader))

        for images, labels in loop:
            images = images.to(device)
            labels = labels.to(device)

            outputs = fine_tuning_model(images)
            preds = torch.argmax(outputs, dim=1)

            all_predictions.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    return all_predictions, all_labels

def draw_loss_and_acc_plot():

    folder = "analysis"

    df = pd.read_csv(f"{FINETUNING_PATH}.csv")

    os.makedirs(f"{folder}", exist_ok=True)

    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.plot(df["Epoch"], df["Train Loss"], 'b--', label="Train Loss")
    plt.plot(df["Epoch"], df["Val Loss"], 'b--', label="Val Loss")
    plt.title("Loss Graph")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True)

    plt.subplot(1, 2, 2)
    plt.plot(df["Epoch"], df["Train Acc"], 'r--', label="Train Acc")
    plt.plot(df["Epoch"], df["Val Acc"], 'r--', label="Val Acc")
    plt.title("Accuracy Graph")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.savefig(f"{folder}/Graph.png")

def feature_extraction(dataset):
    global feature_extraction_model

    all_features = []
    all_labels = []

    loader = DataLoader(dataset, batch_size=32, shuffle=False)

    with torch.no_grad():
        for images, labels in tqdm(loader, desc=f"Extracting features ...", leave=True, total=len(loader)):
            images = images.to(device)

            features = feature_extraction_model(images)

            all_features.append(features.cpu().numpy())
            all_labels.append(labels.numpy())

    return np.vstack(all_features), np.concatenate(all_labels)

def print_metrics(all_labels, all_predictions, type='fine-tuning'):

    cm = confusion_matrix(all_labels, all_predictions)

    classes = train_dataset.classes

    plt.figure(figsize=(12, 10))
    plt.imshow(cm, interpolation='nearest')
    plt.title(f"Confusion Matrix of {type}")
    plt.colorbar()

    tick_marks = np.arange(len(classes))
    plt.xticks(tick_marks, classes, rotation=90)
    plt.yticks(tick_marks, classes)

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(
                j, i, cm[i, j],
                ha="center", va="center",
                color="white" if cm[i, j] > cm.max() / 2 else "black"
            )

    plt.xlabel('Predicted')
    plt.ylabel('True')

    plt.tight_layout()
    plt.savefig(f"{type}_confusion_matrix.png")

    print(classification_report(
        all_labels,
        all_predictions,
        target_names=train_dataset.classes
    ))

all_predictions, all_labels = fine_tuning()
draw_loss_and_acc_plot()
print_metrics(all_labels, all_predictions)

if not os.path.exists(f"{FEATURE_EXTRACTION_PATH}"):

    print(f"Training feature extraction model...")
    train_datasets = ConcatDataset([train_dataset, val_dataset])
    # train_datasets = ConcatDataset([train_dataset])

    x_train, y_train = feature_extraction(train_datasets)
    x_test, y_test = feature_extraction(test_dataset)

    svm = SVC(kernel='rbf', C=1, gamma='scale')
    svm.fit(x_train, y_train)

    y_pred = svm.predict(x_test)

    with open(f"{FEATURE_EXTRACTION_PATH}", "wb") as f:
        pickle.dump(svm, f)

else:
    with open(f"{FEATURE_EXTRACTION_PATH}", "rb") as f:
        svm = pickle.load(f)

    print(f"Predict feature extraction model...")
    x_test, y_test = feature_extraction(test_dataset)
    y_pred = svm.predict(x_test)

print_metrics(y_test, y_pred, type='feature-extraction')

def generate_grad_cam(image_path, model, output_path):
    target_layers = [model.features[18]]

    img_path = image_path

    rgb_img = cv2.imread(img_path)
    rgb_img = cv2.cvtColor(rgb_img, cv2.COLOR_BGR2RGB)

    rgb_img = cv2.resize(
        rgb_img,
        (224, 224)
    )

    rgb_img_float = np.float32(rgb_img) / 255.0

    input_tensor = transform(
        Image.fromarray(rgb_img)
    ).unsqueeze(0).to(device)

    cam = GradCAM(
        model=model,
        target_layers=target_layers
    )

    grayscale_cam = cam(
        input_tensor=input_tensor
    )[0]

    visualization = show_cam_on_image(
        rgb_img_float,
        grayscale_cam,
        use_rgb=True
    )

    os.makedirs(
        os.path.dirname(output_path),
        exist_ok=True
    )

    cv2.imwrite(
        output_path,
        cv2.cvtColor(
            visualization,
            cv2.COLOR_RGB2BGR
        )
    )

# generate_grad_cam(f"data/structured/test/aksara swalalita narambat/884.jpg", fine_tuning_model, f"grad_cam/aksara swalalita narambat/884_gradcam.jpg")
# generate_grad_cam(f"data/structured/test/aksara wyajana sa/1699.jpg", fine_tuning_model, f"grad_cam/aksara wyajana sa/1699_gradcam.jpg")