import torch
import torch.nn as nn
from torch.utils.data import random_split
from torchvision import datasets, transforms

def get_datasets(name="mnist",data_dir="data",seed=0):
    transform = transforms.ToTensor()
    if name == "mnist":
        dataset_cls = datasets.MNIST
    elif name == "fashion":
        dataset_cls = datasets.FashionMNIST
    else :
        raise ValueError("Unknown dataset name")
    full_train_dataset = dataset_cls(
        root= data_dir,
        transform=transform,
        train= True,
        download=True
    )
    test_dataset = dataset_cls(
        root=data_dir,
        train= False,
        download=True,
        transform=transform
    )
    train_dataset, val_dataset = random_split(
        full_train_dataset,[55000,5000],generator=torch.Generator().manual_seed(0)
    )
    return train_dataset,val_dataset,test_dataset


def get_mnist_datasets(data_dir="data",seed=0):
    a , b , c = get_datasets(name="mnist")
    return a, b, c

class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Flatten(),
            nn.Linear(784, 128),
            nn.ReLU(),
            nn.Linear(128, 10),
        )

    def forward(self, x):
        return self.layers(x)

def evaluate(model, loader, loss_fn):
    """Return sample-weighted average loss and accuracy for a dataset."""
    model.eval()

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    with torch.no_grad():
        for batch_images, batch_labels in loader:
            batch_logits = model(batch_images)
            batch_loss = loss_fn(batch_logits, batch_labels)

            batch_size = batch_labels.size(0)
            total_loss += batch_loss.item() * batch_size
            total_correct += (
                batch_logits.argmax(dim=1) == batch_labels
            ).sum().item()
            total_samples += batch_size

    average_loss = total_loss / total_samples
    accuracy = total_correct / total_samples
    return average_loss, accuracy

def train_one_epoch(model, loader, loss_fn, optimizer):
    """Train for one epoch and return the sample-weighted average loss."""
    model.train()

    total_loss = 0.0
    total_samples = 0

    for batch_images, batch_labels in loader:
        batch_logits = model(batch_images)
        batch_loss = loss_fn(batch_logits, batch_labels)

        optimizer.zero_grad()
        batch_loss.backward()
        optimizer.step()

        batch_size = batch_labels.size(0)
        total_loss += batch_loss.item() * batch_size
        total_samples += batch_size

    return total_loss / total_samples

class SmallCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(1,16,kernel_size=3,padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16,32,kernel_size=3,padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(1568, 10),
        )

    def forward(self, x):
        return self.layers(x)