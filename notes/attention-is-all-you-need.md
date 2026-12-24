# Attention Is All You Need

Vaswani et al., 2017. [Paper](https://arxiv.org/abs/1706.03762)

## What the paper does

Earlier translation models read a sentence one word at a time using recurrence. This paper removes recurrence and uses only attention. Each token can look directly at every other token, and training can run in parallel.

The model has an encoder that reads the input and a decoder that generates the output. Each has 6 layers.

## How attention works

Each token is turned into three vectors:

- Query: what this token is looking for
- Key: what this token offers for matching
- Value: the information it passes on

$$Attention(Q,K,V) = softmax\left(\frac{QK^T}{\sqrt{d_k}}\right)V$$

The query is compared with all the keys, softmax turns the scores into weights, and the output is a weighted sum of the values.

We divide by √dₖ because dot products get larger as the dimension grows. Large scores make softmax too sharp, and the gradients become very small.

Multi-head attention runs this 8 times in parallel with 64 dimensions each, so different heads can learn different relationships.

## Where it is used

| Type | Query from | Key and value from |
|---|---|---|
| Encoder self-attention | Encoder | Encoder |
| Masked decoder self-attention | Decoder | Decoder |
| Cross-attention | Decoder | Encoder |

The decoder is masked so it can't see future tokens during training.

## Other parts

- Feed-forward network: 512 → 2048 → 512, applied to each token separately. Attention mixes tokens, this layer doesn't.
- Residual connections and LayerNorm: keep training stable.
- Positional encoding: added because attention doesn't know the order of tokens.

## Results

| Model | EN-DE BLEU | EN-FR BLEU |
|---|---:|---:|
| Base | 27.3 | 38.1 |
| Big | 28.4 | 41.8 |

The big model beat the best earlier results on both language pairs.

## Limitations

- Attention cost grows with the square of the sequence length.
- Output is still generated one token at a time.

## Link to multimodal AI

Cross-attention can also connect text and images. With 10 text tokens and 196 image patches, the attention scores have shape (10, 196), so each word can look at every patch.
