"""
task2_mnist_cnn_pytorch.py
Train a small CNN on MNIST using PyTorch.
Aims to achieve >95% test accuracy with a straightforward architecture.
Saves the trained model as `mnist_cnn.pth`.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
import numpy as np
import os
import random


# ---------------------------
# 1. CNN Model Definition
# ---------------------------
class CNN(nn.Module):
    def __init__(self, num_classes=10):
        super(CNN, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout(0.25)
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


# ---------------------------
# 2. Training & Evaluation
# ---------------------------
def train_model(model, train_loader, val_loader, device, epochs=10, lr=0.001):
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    train_acc_hist, val_acc_hist = [], []
    train_loss_hist, val_loss_hist = [], []

    for epoch in range(epochs):
        model.train()
        running_loss, correct, total = 0.0, 0, 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            _, preds = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (preds == labels).sum().item()

        train_acc = 100 * correct / total
        train_loss = running_loss / len(train_loader)
        train_acc_hist.append(train_acc)
        train_loss_hist.append(train_loss)

        # Validation
        val_acc, val_loss = evaluate(model, val_loader, device, criterion)
        val_acc_hist.append(val_acc)
        val_loss_hist.append(val_loss)

        print(f"Epoch [{epoch+1}/{epochs}] "
              f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}% "
              f"| Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")

    return train_acc_hist, val_acc_hist, train_loss_hist, val_loss_hist


def evaluate(model, loader, device, criterion):
    model.eval()
    loss_total, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss_total += loss.item()
            _, preds = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (preds == labels).sum().item()
    acc = 100 * correct / total
    avg_loss = loss_total / len(loader)
    return acc, avg_loss


# ---------------------------
# 3. Plotting Function
# ---------------------------
def plot_history(train_acc, val_acc, train_loss, val_loss, out_dir="assets"):
    os.makedirs(out_dir, exist_ok=True)
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(train_acc, label="Train Acc")
    plt.plot(val_acc, label="Val Acc")
    plt.title("Accuracy")
    plt.legend()
    plt.subplot(1, 2, 2)
    plt.plot(train_loss, label="Train Loss")
    plt.plot(val_loss, label="Val Loss")
    plt.title("Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "training_history.png"))
    plt.show()


# ---------------------------
# 4. Main
# ---------------------------
def main(epochs=10, batch_size=128):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Data loading and preprocessing
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])

    train_dataset = datasets.MNIST(root="./data", train=True, transform=transform, download=True)
    test_dataset = datasets.MNIST(root="./data", train=False, transform=transform, download=True)

    # Split validation
    train_set, val_set = torch.utils.data.random_split(train_dataset, [54000, 6000])
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    # Model
    model = CNN().to(device)
    print(model)

    # Train
    train_acc, val_acc, train_loss, val_loss = train_model(model, train_loader, val_loader, device, epochs=epochs)

    # Save model
    torch.save(model.state_dict(), "mnist_cnn.pth")
    print("✅ Saved trained model as mnist_cnn.pth")

    # Plot history
    plot_history(train_acc, val_acc, train_loss, val_loss)

    # Test evaluation
    test_acc, test_loss = evaluate(model, test_loader, device, nn.CrossEntropyLoss())
    print(f"\n🎯 Test Accuracy: {test_acc:.2f}% | Test Loss: {test_loss:.4f}")

    # Visualize sample predictions
    show_sample_predictions(model, test_loader, device)


# ---------------------------
# 5. Visualization
# ---------------------------
def show_sample_predictions(model, loader, device):
    model.eval()
    data_iter = iter(loader)
    images, labels = next(data_iter)
    images, labels = images.to(device), labels.to(device)

    outputs = model(images)
    _, preds = torch.max(outputs, 1)

    plt.figure(figsize=(10, 2))
    for i in range(5):
        plt.subplot(1, 5, i + 1)
        plt.imshow(images[i].cpu().squeeze(), cmap="gray")
        plt.title(f"P:{preds[i].item()} / T:{labels[i].item()}")
        plt.axis("off")
    plt.suptitle("Sample Predictions")
    plt.show()


if __name__ == "__main__":
    main(epochs=8)


