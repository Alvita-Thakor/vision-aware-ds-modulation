import sys
import torch, torchvision
print("Python running from:", sys.prefix)
print("torch", torch.__version__, "| torchvision", torchvision.__version__)
print("CUDA available:", torch.cuda.is_available())

x = torch.tensor(3.0, requires_grad=True)
y = x**2 + 2*x
y.backward()
print("dy/dx at x=3:", x.grad.item())   # should be 8.0