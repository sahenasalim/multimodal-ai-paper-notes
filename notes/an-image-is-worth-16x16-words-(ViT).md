# An Image is Worth 16×16 Words (ViT)

Dosovitskiy et al., ICLR 2021. [Paper](https://arxiv.org/abs/2010.11929)

## What the paper does

The authors ask whether a standard Transformer, made for text, can classify images without using convolutions. They split the image into patches and treat each patch like a word.

## How it works

1. Split the image into 16×16 patches. A 224×224 image gives 196 patches.
2. Flatten each patch (16 × 16 × 3 = 768 values) and pass it through a linear layer.
3. Add a learnable CLS token at the start.
4. Add learnable position embeddings, so the model knows where each patch was.
5. Pass everything through a Transformer encoder.
6. Use the final CLS token to predict the class.

Two differences from the original Transformer: LayerNorm comes before each sublayer, and the MLP uses GELU instead of ReLU.

## CNN vs ViT

CNNs are built to look at nearby pixels first, which helps when there is little data. ViT has very little of this built in, so it has to learn spatial relationships from the data. That is why it needs large-scale pre-training.

## Results

| Model | Pre-trained on | ImageNet accuracy |
|---|---|---:|
| ViT-H/14 | JFT-300M | 88.55% |
| ViT-L/16 | JFT-300M | 87.76% |
| BiT-L (ResNet) | JFT-300M | 87.54% |
| ViT-L/16 | ImageNet-21k | 85.30% |

- With smaller pre-training data (ImageNet-1k), large ViTs did worse than ResNets. With JFT-300M they did better.
- The position embeddings learned the 2D layout of the image without being told about it.
- Some heads look across the whole image even in the first layers, while others stay local.

## Limitations

- It needs a lot of pre-training data.
- The paper only tests classification, not detection or segmentation.
- Self-supervised pre-training was still about 4% behind supervised.

## What I found interesting

The model learns meaningful spatial relationships even though the architecture doesn't strongly impose them.

## Link to multimodal AI

Once an image is a sequence of tokens, it can be processed much like text. Many vision-language models use a ViT to read the image.
