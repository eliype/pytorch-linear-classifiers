import torch

# Check if GPU is available
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

x = torch.arange(10)
print("Tensor x:", x)
print("Tensor x Device (CPU):", x.device)

# Move the model and tensors to GPU if available
x = x.to(device)

print("Tensor x Device (GPU):", x.device)
