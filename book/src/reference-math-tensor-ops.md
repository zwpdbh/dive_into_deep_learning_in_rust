# Reference: Math Notation ↔ Tensor Ops

Shared reference for all chapters — how the math in d2l.ai maps to Burn tensor
operations, and where in the training pipeline each op appears. Linked from the
chapter notes whenever a formula shows up.


The recurring confusion when reading the code: math is written **with indices
per element**, tensor ops act on **whole arrays**. The translation rule:

> Every index ↔ a tensor dimension. An index that disappears in the result
> (summed/maxed over) ↔ a reduction on that dim. An index shared by two
> tensors that contracts ↔ `matmul`:
>
> $$o_{ij} = \sum_k x_{ik}\, w_{kj} \quad\Longleftrightarrow\quad \texttt{x.matmul(w)}$$

Almost every op belongs to one of four families:

| family | math look | Burn ops | shape |
|---|---|---|---|
| elementwise (1-to-1) | \\(e^x\\), \\(\log x\\), \\(\max(x,0)\\) | `.exp()` `.log()` `.clamp_min(0.0)` `+` `*` | unchanged |
| reduction (index disappears) | \\(\sum_k\\), \\(\max_k\\), mean | `.sum_dim(1)` `.max_dim(1)` `.mean()` | that dim → 1 |
| contraction (shared index cancels) | \\(\sum_k x_{ik} w_{kj}\\) | `.matmul(..)` | (n,k)·(k,m)→(n,m) |
| movement (no arithmetic) | flatten, pick entry \\(y_i\\) | `.reshape(..)` `.gather(..)` `.narrow(..)` | rearranged |

The dictionary below is organized by **where in the training pipeline** each
op lives — that's the fastest way to recognize them in the wild.

### In `forward` — turning a batch of images into class scores

| math | what it means here | Burn |
|---|---|---|
| flatten (n,1,28,28)→(n,784) | a linear layer needs a matrix, not images | `x.reshape([n, NUM_FEATURES])` — first line of every `forward` |
| \\(o_{ij} = \sum_k x_{ik} w_{kj}\\), i.e. \\(O = XW\\) | the layer itself; the pixel index \\(k\\) contracts | `x.matmul(self.w.val())` (scratch) or `self.net.forward(x)` (concise) |
| \\(O + b\\) | same bias row added to every sample | `+ self.b.val()` — broadcasting (n,10)+(1,10) |
| \\(\max(x, 0)\\) | ReLU activation (chapter 5) | `x.clamp_min(0.0)` or `burn::tensor::activation::relu(..)` |
| \\(\mathbb{1}[u > p]\\), \\(u \sim U(0,1)\\) | dropout mask: keep each unit w.p. \\(1-p\\) (§5.6) | `Tensor::random_like(&x, Distribution::Uniform(0.0,1.0)).greater_elem(p).float()` |
| \\(x \cdot \text{mask} / (1-p)\\) | dropout rescale, keeping \\(E[h'] = h\\) | `x * mask / (1.0 - dropout as f32)` |
| \\(e^x\\) on shifted logits | inside softmax (§4.4's `forward`) | `shifted.exp()` then `exp.clone() / exp.sum_dim(1)` |

### In `loss` — comparing scores with the true labels

| math | what it means here | Burn |
|---|---|---|
| \\(m_i = \max_k o_{ik}\\) | per-row max, the log-sum-exp stability shift | `logits.max_dim(1)` → (n,1) |
| \\(\log \sum_k e^{o_k - m}\\) | softmax normalizer, in log-space | `shifted.exp().sum_dim(1).log()` |
| pick \\(o_{i,\,y_i}\\) / \\(\hat{y}_{i,\,y_i}\\) | the TRUE class's entry, per sample | `.gather(1, y.reshape([n, 1]))` |
| \\(-\log \hat{y}_{y_i}\\) | cross-entropy, per sample | `-p_true.log()` (ch44) / `lse - o_true` (ch52) |
| \\(\frac{1}{n} \sum_i l_i\\) | average over the batch → scalar | `.mean()` — last step of every `loss()` |

### In evaluation — predictions and accuracy (`Trainer::accuracy`)

| math | what it means here | Burn |
|---|---|---|
| \\(\arg\max_k o_{ik}\\) | predicted class = highest score | `logits.argmax(1)` |
| \\([\hat{y}_i = y_i]\\) | 1 if prediction matches, else 0 | `.equal(y.reshape([n, 1]))` |
| \\(\frac{1}{n}\sum_i [\hat{y}_i = y_i]\\) | accuracy = fraction correct | `.float().mean()` (or `.sum()` when counting hits per chunk) |

### In the data pipeline — before the model sees anything

| math | what it means here | Burn |
|---|---|---|
| slice rows \\(i \in [s, s+L)\\) | carve one minibatch / eval chunk | `t.narrow(0, start, len)` (eval), `SelectRows::select_rows` (shuffled batches) |
| \\(x / 255\\) | scale pixels to [0, 1] at load time | inside `fashion_mnist::load` |

So when you meet a formula: find its indices, ask *which survive / reduce /
contract*, then ask *which phase am I in* — and the tensor op is determined.
