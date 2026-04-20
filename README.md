# Self-Pruning Neural Network 🧠

An end-to-end implementation of a **self-pruning neural network** built with PyTorch. Unlike traditional post-training pruning methods, this model features a custom `PrunableLinear` layer that dynamically learns to cut out its own redundant weights *during* the training loop.

By utilizing learnable Sigmoid gates combined with an aggressive L1 Sparsity regularization penalty, the network successfully forces over 90% of its redundant synaptic connections to absolute zero while preserving baseline accuracy on the CIFAR-10 dataset.

---

## 🚀 How to Run

1. **Install Prerequisites**
   Ensure you have a Python environment set up. You will need to install PyTorch, Torchvision, and Matplotlib.
   ```bash
   pip install torch torchvision matplotlib
   ```

2. **Run the Script**
   Simply execute the Python file via the command line. The script will automatically download the CIFAR-10 dataset (`~170MB`) locally on the first run.
   ```bash
   python self_pruning_net.py
   ```

3. **Check the Output**
   Once training completes across the pre-defined target lambdas, the network will automatically output the test accuracies and generate the `gates_distribution.png` graph visualizing the severed parameters!

---

## 📊 Results Summary

The architecture allows us to massively adjust the **Sparsity Penalty Multiplier (λ)**. By heavily restricting the network penalty values, the model actively deleted almost its entire architecture and still maintained accurate dataset predictions. 

**Tested Architecture:** 3-Layer MLP Feedforward (`3072 -> 512 -> 128 -> 10`)

| Sparsity Penalty (λ) | CIFAR-10 Test Accuracy | Sparsity Achieved (%) | 
|----------------------|------------------------|-----------------------|
| 1.0                  | 51.78%                 | 59.20%                |
| 5.0                  | 51.53%                 | 92.58%                |
| 10.0                 | 50.77%                 | 96.77%                |

*(Using hyper-aggressive configurations like `λ=10.0` combined with negative initialization `mean=-2.0`, the testing achieved up to **96.7% Sparsity** while maintaining **~51% Accuracy**!)*

---

## ⚙️ Core Technical Implementation
* **`PrunableLinear`:** Directly maps a mathematically equal bounding shape of gradient-tracked `gate_scores` over the synaptic `weights`.
* **Sparsity Loss:** Aggregates a normalized Mean Squared mechanism over all continuous Sigmoid gates across the entire modular execution stack.
