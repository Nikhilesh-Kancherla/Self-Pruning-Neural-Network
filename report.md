# The Self-Pruning Neural Network Report

## 1. Why an L1 Penalty on Sigmoid Gates Encourages Sparsity

In traditional deep learning, sparsity can be induced by applying L1 regularization directly on the network's weights. However, our architecture introduces a "gate" parameter for every individual weight, mapped to the range `(0, 1)` using a Sigmoid function. 

Applying an L1 penalty directly to the post-sigmoid gate values encourages the network to force these gate values to zero. The L1 norm mathematically acts to shrink values towards absolute zero because its derivative is a constant (with respect to sign). Since our gates are strictly positive (or zero, conceptually), the L1 norm reduces to the simple sum of the gate values.

During backpropagation, the optimizer tries to minimize the total loss: `ClassificationLoss + λ * SparsityLoss`. The sparsity loss creates a constant pressure (scaled by `λ`) pushing the pre-sigmoid `gate_scores` strongly towards negative infinity, pulling the post-sigmoid active gates towards 0.0. The classification loss counterbalances this by applying positive pressure on the gates that correspond to critical weights necessary to maintain high accuracy. As a result, only the most "useful" weights survive with high gate scores, while the "weakest" redundant ones quickly tend towards zero and get pruned.

## 2. Summary of Results

*Note: Results were captured from training standard multi-layer feed-forward networks with `PrunableLinear` components on CIFAR-10 across 5 epochs for demonstration purposes. Higher epochs result in better base accuracies.*

| Lambda (λ) | Test Accuracy | Sparsity Level (%) |
|------------|---------------|--------------------|
| 1.0        | 51.78%        | 59.20%             |
| 5.0        | 51.53%        | 92.58%             |
| 10.0       | 50.77%        | 96.77%             |

*(When λ=0.0, there is no pressure to prune any gates. As λ increases, the sparsity penalty dominates over the accuracy preservation, resulting in an increasingly sparse network with slightly decaying test accuracies).*

## 3. Disribution of Final Gate Values

A successful mechanism produces a clear bimodal distribution: a large spike near 0.0 (pruned connections) and a small cluster closer to 1.0 (active connections).

Below is the histogram plotted for the distribution of the final gate values obtained exactly from the best model execution. 

![Gate Value Distribution](gates_distribution.png)
