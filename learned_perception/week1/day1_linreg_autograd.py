import torch
import numpy as np

torch.manual_seed(0)
x_data = torch.rand(100,1) * 2 - 1
x = torch.tensor(x_data)
noise = torch.randn(100,1)
y = 3 * x + 2 + 0.3 * noise
w = torch.randn(size=(1,),requires_grad=True)
b = torch.randn(size=(1,),requires_grad=True)

# ---- Part D: check autograd's gradients against the hand-derived ones ----
y_pred = x * w + b
loss = ((y_pred - y) ** 2).mean()
loss.backward()                      # autograd fills w.grad and b.grad

with torch.no_grad():
    err = y_pred - y                 # shape (100, 1)
    dw_manual = 2 * (err * x).mean() # dL/dw = (2/N) * sum(err * x)
    db_manual = 2 * err.mean()       # dL/db = (2/N) * sum(err)

print("dw  autograd:", w.grad.item(), "| manual:", dw_manual.item())
print("db  autograd:", b.grad.item(), "| manual:", db_manual.item())
print("match:", torch.allclose(dw_manual, w.grad), torch.allclose(db_manual, b.grad))

w.grad.zero_()                       # reset so this check doesn't leak into training
b.grad.zero_()

lr = 0.1
steps = 200
for i in range(steps):
    y_pred = x * w + b 
    loss = ((y_pred - y) ** 2).mean()
    loss.backward()
    with torch.no_grad() :
        w -= lr * w.grad
        b -= lr * b.grad
        w.grad.zero_()
        b.grad.zero_()
        if (i+1)%20 == 0 :
            print(f"step no. : {i+1} , loss : {loss.item()} , w : {w.item()} , b : {b.item()}")