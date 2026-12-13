from common import MLP, train_one_epoch , evaluate,get_mnist_datasets
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split,Subset
from torchvision import datasets, transforms
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

train_ds, val_ds,test_ds = get_mnist_datasets()
val_loader = DataLoader(val_ds,batch_size=256)
print(f"training ds length : {len(train_ds)} and val ds length is : {len(val_ds)}")

tiny_ds =Subset(train_ds, range(50))
tiny_loader = DataLoader(tiny_ds,batch_size=10,shuffle=True)
torch.manual_seed(0)
model = MLP()
loss_fn = nn.CrossEntropyLoss()
optimizer= torch.optim.SGD(model.parameters(),lr=0.1)

# PREDICTIONS (before running):
# tiny loss  ~ 0.01
# tiny acc   = 98%
# val acc    ~ 50%

for i in range(1,201):
    train_loss =  train_one_epoch(model , tiny_loader, loss_fn,optimizer)
    if i%20==0:
        tiny_loss , tiny_accuracy = evaluate(model,tiny_loader,loss_fn)
        print(f"epoch no. :{i}, loss :{tiny_loss} , accuracy :{tiny_accuracy}")

val_loss , val_acc = evaluate(model,val_loader, loss_fn)
print(f"loss :{val_loss} , accuracy :{val_acc}")


def train_one_epoch_logged(model,loader,loss_fn,optimizer,log_every=50):
    model.train()
    
    total_loss = 0.0
    total_samples = 0
    i =0
    batch_loss_list = []
    for batch_images, batch_labels in loader:
            batch_logits = model(batch_images)
            batch_loss = loss_fn(batch_logits, batch_labels)
    
            optimizer.zero_grad()
            batch_loss.backward()
            optimizer.step()
    
            batch_size = batch_labels.size(0)
            i=i+1
            if i%log_every==0:
                 batch_loss_list.append(batch_loss.item())
                 
    return batch_loss_list

train_loader = DataLoader(train_ds,batch_size=64,shuffle=True)
results={}
for lr in [0.001, 0.1, 1.0]:
    torch.manual_seed(0)
    new_model = MLP()
    optimizer= torch.optim.SGD(new_model.parameters(),lr)
    train_logged_loss_list =[]
    for i in range(1,4):
        train_logged_loss = train_one_epoch_logged(new_model,train_loader, loss_fn, optimizer)
        train_logged_loss_list.extend(train_logged_loss)
    _,val_acc = evaluate(new_model,val_loader,loss_fn)
    results[lr] = {
    "losses": train_logged_loss_list,
    "val_acc": val_acc,
    "model": new_model,
    "optimizer": optimizer,   # Stage 3 needs the lr=0.1 model and optimizer
    }
    print(f"lr={lr}: val accuracy {val_acc*100:.2f}%")

fig, ax = plt.subplots(figsize=(8, 5))
for lr, r in results.items():
    x = [(k + 1) * 50 for k in range(len(r["losses"]))]
    ax.plot(x, r["losses"], label=f"lr={lr} (val acc {r['val_acc']*100:.1f}%)")
ax.set_xlabel("Batch number")
ax.set_ylabel("Training loss (single batch)")
ax.set_yscale("log")
ax.set_title("Learning-rate sweep: MNIST MLP, SGD, 3 epochs")
ax.legend()
ax.grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig("learned_perception/week1/day3_lr_sweep.png", dpi=150)
plt.close(fig)
    #do the plotting urself my dear claude pretty please
    #predictions
    #0.1 then 0.001 then 1.0 as i think smaller lr then takes more iterations , and if too big then oscillates
    #nosiisest dunno maybe 0.001, 1.0will blow up definitely 
    
best = results[0.1]
model_01, opt_01 = best["model"], best["optimizer"]
ckpt_dir = Path("learned_perception/week1/checkpoints")
ckpt_dir.mkdir(parents=True,exist_ok=True)
ckpt_path = ckpt_dir/ "mlp_lr0.1.pt"
torch.save({"model_state" : model_01.state_dict(),"optimizer_state": opt_01.state_dict(),"epoch":3,"lr":0.1},ckpt_path)
ckpt = torch.load(ckpt_path)
reloaded = MLP()
reloaded.load_state_dict(ckpt["model_state"])

val_loss_1 , val_acc_1 = evaluate(model_01,val_loader, loss_fn)
print(f"for model01 loss :{val_loss_1} , accuracy :{val_acc_1}")
val_loss_2 , val_acc_2 = evaluate(reloaded,val_loader, loss_fn)
print(f"for reloaded loss :{val_loss_2} , accuracy :{val_acc_2}")
print(f"accuracy equal or not : {val_acc_1==val_acc_2}")
print(f"loss equal or not : {val_loss_1==val_loss_2}")