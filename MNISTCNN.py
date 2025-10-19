import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt

# --- 1. Data Loading and Preparation ---

# Define the transformation to convert images to PyTorch Tensors
transform = transforms.ToTensor()

# Download and load the training data
train_data = datasets.MNIST(root='./Data', train=True, download=True, transform=transform)
# Download and load the test data
test_data = datasets.MNIST(root='./Data', train=False, download=True, transform=transform)

# Set a manual seed for reproducibility
torch.manual_seed(101)

# Create a DataLoader for the training set
train_loader = DataLoader(train_data, batch_size=100, shuffle=True)
# Create a DataLoader for the test set
test_loader = DataLoader(test_data, batch_size=500, shuffle=False)

# --- 2. Visualize a Batch of Data ---
from torchvision.utils import make_grid
np.set_printoptions(formatter=dict(int=lambda x: f'{x:4}'))

# Get the first batch of images and labels from the DataLoader
images, labels = next(iter(train_loader))

print('Labels: ', labels[:12].numpy())

# Create a grid of images for visualization
image_grid = make_grid(images[:12], nrow=12)
plt.figure(figsize=(10, 4))
# Display the images; transpose dimensions for matplotlib's expected format (H, W, C)
plt.imshow(np.transpose(image_grid.numpy(), (1, 2, 0)))
plt.title("First 12 Images in First Batch")
plt.axis('off')
# plt.show() # Use plt.show() to display the plot in a standard Python script

# --- 3. Model Definition ---
class MultilayerPerceptron(nn.Module):
    # Initialize the layers of the neural network
    def __init__(self, in_sz=784, out_sz=10, layers=[120, 84]):
        # Call the constructor of the parent class (nn.Module)
        super().__init__()
        self.fc1 = nn.Linear(in_sz, layers[0])
        self.fc2 = nn.Linear(layers[0], layers[1])
        self.fc3 = nn.Linear(layers[1], out_sz)

    # Define the forward pass
    def forward(self, X):
        X = F.relu(self.fc1(X))
        X = F.relu(self.fc2(X))
        X = self.fc3(X)
        # Return the raw output (logits) since nn.CrossEntropyLoss includes softmax
        return X

# Set a seed for reproducible model weights
torch.manual_seed(101)
# Create an instance of the model
model = MultilayerPerceptron()

# Helper function to count the model's trainable parameters
def count_parameters(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)

print(f'Total trainable parameters: {count_parameters(model):,}')

# --- 4. Define Loss, Optimizer, and Training Parameters ---
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
epochs = 10

# --- 5. Training and Validation Loop ---
import time
start_time = time.time()

# Lists to store metrics for plotting
train_losses = []
test_losses = []
train_correct_per_epoch = []
test_correct_per_epoch = []

for i in range(epochs):
    trn_corr = 0
    tst_corr = 0
    
    # --- Training Phase ---
    # Set the model to training mode
    model.train() 
    for b, (X_train, y_train) in enumerate(train_loader):
        # Reshape the image tensor from (batch_size, 1, 28, 28) to (batch_size, 784)
        y_pred = model(X_train.view(len(X_train), -1))
        loss = criterion(y_pred, y_train)
        
        # Tally the number of correct predictions
        predicted = torch.max(y_pred, 1)[1]
        trn_corr += (predicted == y_train).sum().item()
        
        # Update parameters
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    
    # Calculate and store loss and accuracy for the epoch
    epoch_loss = loss.item() 
    epoch_acc = trn_corr / len(train_data)
    train_losses.append(epoch_loss)
    train_correct_per_epoch.append(epoch_acc)
    
    print(f'Epoch {i+1}/{epochs} | Train Loss: {epoch_loss:.4f} | Train Acc: {epoch_acc*100:.2f}%')
    
    # --- Validation Phase ---
    # Set the model to evaluation mode (disables things like dropout)
    model.eval() 
    # Disable gradient calculation for efficiency
    with torch.no_grad():
        batch_val_loss = 0.0
        for b, (X_test, y_test) in enumerate(test_loader):
            # Flatten the images
            y_val = model(X_test.view(len(X_test), -1))
            
            # Tally the number of correct predictions
            predicted = torch.max(y_val, 1)[1]
            tst_corr += (predicted == y_test).sum().item()

            # Calculate validation loss for the batch and accumulate
            loss = criterion(y_val, y_test)
            batch_val_loss += loss.item()
            
    # Calculate the average validation loss and accuracy for the entire epoch
    epoch_val_loss = batch_val_loss / len(test_loader)
    epoch_val_acc = tst_corr / len(test_data)
    test_losses.append(epoch_val_loss)
    test_correct_per_epoch.append(epoch_val_acc)
    print(f'          | Val Loss:   {epoch_val_loss:.4f} | Val Acc:   {epoch_val_acc*100:.2f}%')

# Calculate total training time
total_time = time.time() - start_time
print(f'\nTraining Duration: {total_time/60:.2f} mins')

# --- 6. Plot Loss and Accuracy ---
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.plot(train_losses, label='Training Loss')
plt.plot(test_losses, label='Validation Loss')
plt.title("Loss per Epoch")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(train_correct_per_epoch, label='Training Accuracy')
plt.plot(test_correct_per_epoch, label='Validation Accuracy')
plt.title("Accuracy per Epoch")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.tight_layout()
# plt.show()

# --- 7. Final Evaluation on Test Set ---
model.eval()
y_true = []
y_pred = []
with torch.no_grad():
    for X_test, y_test in test_loader:
        # Make predictions on a batch of test data
        outputs = model(X_test.view(len(X_test), -1))
        _, predicted = torch.max(outputs, 1)
        # Store predictions and true labels to evaluate the entire dataset at once
        y_pred.extend(predicted.numpy())
        y_true.extend(y_test.numpy())

print("\n--- Final Test Set Performance ---")

# Generate and print the confusion matrix and classification report
print("Confusion Matrix:")
print(confusion_matrix(y_true, y_pred))
print("\nClassification Report:")
print(classification_report(y_true, y_pred))

```
