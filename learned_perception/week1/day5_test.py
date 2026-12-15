#predictions : around 99 percent accuracy
import torch
import torch.nn as nn
from torch.utils.data import DataLoader , random_split
from torchvision import datasets , transforms
from pathlib import Path

SEED = 0
BATCH_SIZE = 64
LR = 0.1
EPOCHS = 3

transform = transforms.ToTensor()
train_dataset = datasets.MNIST(
    root="data",
    transform = transform,
    train = True,
    download=True
)
train_ds , val_ds = random_split(train_dataset,[55000,5000],generator=torch.Generator().manual_seed(SEED))
test_ds = datasets.MNIST(
    root="data",
    transform=transform,
    download=True,
    train=False
)
train_loader = DataLoader(train_ds,batch_size=BATCH_SIZE,shuffle=True)
val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE,shuffle=False)
test_loader = DataLoader(test_ds , batch_size=BATCH_SIZE,shuffle=False)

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
    def forward(self,x):
        return self.layers(x)

def evaluate(model, loader,loss_fn):
    model.eval()
    total_loss =0
    total_samples =0
    total_accuracy =0
    with torch.no_grad():
        for batch_images , batch_labels in loader:
            logits = model(batch_images)
            loss = loss_fn(logits,batch_labels)

            batch_size= batch_labels.size(0)
            total_loss += loss.item() * batch_size
            total_samples += batch_size
            total_accuracy += (logits.argmax(dim=1) == batch_labels).sum().item()

        avg_loss = total_loss/total_samples
        accuracy = total_accuracy / total_samples
        return avg_loss, accuracy

def train_one_epoch(model,loader,loss_fn,optimizer):
    model.train()
    total_loss =0
    total_samples =0
    for batch_images , batch_labels in loader:
        logits = model(batch_images)
        loss = loss_fn(logits,batch_labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        batch_size= batch_labels.size(0)
        total_loss += loss.item() * batch_size
        total_samples += batch_size
    return total_loss/total_samples

torch.manual_seed(SEED)
model = SmallCNN()
optimizer = torch.optim.SGD(model.parameters(),lr=LR)
loss_fn = nn.CrossEntropyLoss()

for i in range(1,4):
    train_loss = train_one_epoch(model,train_loader,loss_fn,optimizer)
    val_loss , val_acc = evaluate(model,val_loader,loss_fn)
    print(f"train loss:{train_loss},val loss :{val_loss}, val acc :{val_acc}")

test_loss , test_acc = evaluate(model , test_loader,loss_fn)
print(f"test loss :{test_loss}, test acc:{test_acc}")

ckpt_dir = Path("learned_perception/week1/checkpoints")
ckpt_dir.mkdir(parents=True, exist_ok=True)
ckpt_path = ckpt_dir / "day7_cnn.pt"

torch.save({
    "model_state": model.state_dict(),          # the learned weights
    "optimizer_state": optimizer.state_dict(),  # the optimizer's memory
    "epoch": EPOCHS,
    "lr": LR,
}, ckpt_path)

ckpt = torch.load(ckpt_path)
reloaded = SmallCNN()                           # fresh, untrained weights
reloaded.load_state_dict(ckpt["model_state"])  # now it has the trained ones

orig_loss, orig_acc = evaluate(model, val_loader, loss_fn)
new_loss, new_acc = evaluate(reloaded, val_loader, loss_fn)
print(f"original: loss {orig_loss:.6f}, acc {orig_acc*100:.2f}%")
print(f"reloaded: loss {new_loss:.6f}, acc {new_acc*100:.2f}%")
print("exact match:", orig_loss == new_loss and orig_acc == new_acc)