import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import math
import matplotlib.pyplot as plt
import argparse
import os

# Part 1: The "Prunable" Linear Layer
class PrunableLinear(nn.Module):
    def __init__(self, in_features, out_features):
        super(PrunableLinear, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        
        # Standard weight and bias
        self.weight = nn.Parameter(torch.Tensor(out_features, in_features))
        self.bias = nn.Parameter(torch.Tensor(out_features))
        
        # Gate scores
        self.gate_scores = nn.Parameter(torch.Tensor(out_features, in_features))
        
        self.reset_parameters()
        
    def reset_parameters(self):
        # Kaiming initialization for weights
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
            nn.init.uniform_(self.bias, -bound, bound)
            
        # Initialize gate_scores closer to 0 (sigmoid of -2.0 is ~0.11)
        # This dramatically cuts the gradient distance required to prune!
        nn.init.normal_(self.gate_scores, mean=-2.0, std=0.1)
        
    def forward(self, input):
        # Apply sigmoid to get gates between 0 and 1
        gates = torch.sigmoid(self.gate_scores)
        
        # Pruned weights via element-wise multiplication
        pruned_weights = self.weight * gates
        
        # Perform linear layer operation
        return F.linear(input, pruned_weights, self.bias)

# Feed-forward neural network
class SelfPruningNet(nn.Module):
    def __init__(self):
        super(SelfPruningNet, self).__init__()
        self.flatten = nn.Flatten()
        # CIFAR-10 images are 3x32x32 = 3072 features
        self.fc1 = PrunableLinear(3072, 512)
        self.fc2 = PrunableLinear(512, 256)
        self.fc3 = PrunableLinear(256, 10)
        
    def forward(self, x):
        x = self.flatten(x)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x

# Part 2: The Sparsity Regularization Loss
def calculate_sparsity_loss(model):
    all_gates = []
    for module in model.modules():
        if isinstance(module, PrunableLinear):
            gates = torch.sigmoid(module.gate_scores)
            all_gates.append(gates.view(-1))
    
    if not all_gates:
        return 0.0
        
    gates = torch.cat(all_gates)
    sparsity_loss = torch.mean(gates)
    return sparsity_loss

def calculate_sparsity_level(model, threshold=0.1):
    all_gates = []
    for module in model.modules():
        if isinstance(module, PrunableLinear):
            gates = torch.sigmoid(module.gate_scores)
            all_gates.append(gates.view(-1))
            
    if not all_gates:
        return 0.0
        
    gates = torch.cat(all_gates)
    sparsity = (gates < threshold).float().mean() * 100
    return sparsity.item()

def train_and_eval(lambda_val, epochs=5, device="cpu"):
    print(f"--- Training with lambda: {lambda_val} ---")
    
    # Load CIFAR-10
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])
    
    # Download locally
    trainset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transform)
    trainloader = torch.utils.data.DataLoader(trainset, batch_size=64, shuffle=True, num_workers=2)
    
    testset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform)
    testloader = torch.utils.data.DataLoader(testset, batch_size=64, shuffle=False, num_workers=2)

    model = SelfPruningNet().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)

    model.train()
    for epoch in range(epochs):
        running_loss = 0.0
        for i, data in enumerate(trainloader, 0):
            inputs, labels = data
            inputs, labels = inputs.to(device), labels.to(device)
            
            optimizer.zero_grad()
            
            outputs = model(inputs)
            cls_loss = criterion(outputs, labels)
            
            # Custom sparsity loss
            sparsity_loss = calculate_sparsity_loss(model)
            
            total_loss = cls_loss + lambda_val * sparsity_loss
            
            total_loss.backward()
            optimizer.step()
            
            running_loss += total_loss.item()
            
        print(f"Epoch {epoch+1}/{epochs}, Loss: {running_loss / len(trainloader):.4f}")

    # Evaluation
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for data in testloader:
            inputs, labels = data
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
    accuracy = 100 * correct / total
    sparsity_level = calculate_sparsity_level(model)
    
    print(f"Final Test Accuracy: {accuracy:.2f}%")
    print(f"Sparsity Level: {sparsity_level:.2f}%\n")
    
    return model, accuracy, sparsity_level

def plot_gates_distribution(model, save_path="gates_distribution.png"):
    all_gates = []
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, PrunableLinear):
                gates = torch.sigmoid(module.gate_scores).cpu().view(-1).numpy()
                all_gates.extend(gates)
                
    plt.figure(figsize=(10, 6))
    plt.hist(all_gates, bins=50, alpha=0.75, color='b')
    plt.title('Distribution of Final Gate Values')
    plt.xlabel('Gate Value (after Sigmoid)')
    plt.ylabel('Frequency')
    plt.grid(True)
    plt.savefig(save_path)
    print(f"Gate distribution plot saved to {save_path}")

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)
    
    # Using significantly higher lambdas directly forces the optimizer to prioritize sparsity loss
    lambdas = [1.0, 5.0, 10.0]
    results = []
    
    best_model = None
    best_lambda = None
    highest_sparsity_above_threshold = -1
    
    for l in lambdas:
        # Run fewer epochs for quick demonstration, use more for better results
        model, acc, sparsity = train_and_eval(l, epochs=5, device=device)
        results.append((l, acc, sparsity))
        
        # Track the "best" model, e.g. one with high sparsity without killing accuracy completely
        if sparsity > highest_sparsity_above_threshold and acc > 40.0:
            highest_sparsity_above_threshold = sparsity
            best_model = model
            best_lambda = l

    # If no model met criteria, fallback
    if best_model is None:
        best_model = model
        best_lambda = l

    print("--- Summary of Results ---")
    print("Lambda\tTest Acc\tSparsity (%)")
    for res in results:
        print(f"{res[0]:.5f}\t{res[1]:.2f}%\t\t{res[2]:.2f}%")
        
    print(f"Plotting gate distribution for best model (Lambda: {best_lambda})")
    plot_gates_distribution(best_model)

if __name__ == "__main__":
    main()
