"""
buggy_torch_fixed.py
PyTorch equivalent of 'buggy_tf_fixed.py'
Demonstrates correct handling of:
- Input tensor shapes
- Appropriate loss for multi-class classification
- Correct label encoding and model output dimensions
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

def main():
    # Transform: normalize pixel values to [0,1]
    transform = transforms.Compose([
        transforms.ToTensor()
    ])

    # Load MNIST dataset
    train_dataset = datasets.MNIST(root="data", train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST(root="data", train=False, download=True, transform=transform)

    train_loader = DataLoader(train_dataset, batch_size=256, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=256, shuffle=False)

    # Define simple CNN model
    class SmallCNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(1, 8, kernel_size=3)
            self.pool = nn.MaxPool2d(2, 2)
            self.flatten = nn.Flatten()
            self.fc = nn.Linear(8 * 13 * 13, 10)  # after conv + pool

        def forward(self, x):
            x = torch.relu(self.conv(x))
            x = self.pool(x)
            x = self.flatten(x)
            x = self.fc(x)
            return x

    model = SmallCNN()
    print(model)

    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()  # correct for multi-class classification
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    # Training loop
    for epoch in range(3):
        model.train()
        total_loss = 0
        for images, labels in train_loader:
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        print(f"Epoch {epoch+1}: Avg training loss = {total_loss/len(train_loader):.4f}")

    # Evaluation
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in test_loader:
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    print(f"✅ Test Accuracy: {100 * correct / total:.2f}%")

if __name__ == "__main__":
    main()


