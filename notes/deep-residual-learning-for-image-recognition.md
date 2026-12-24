# Deep Residual Learning for Image Recognition (ResNet)

He et al., CVPR 2016. [Paper](https://arxiv.org/abs/1512.03385)

## What the paper does

Deeper networks should do better, but in practice simply adding more layers made the results worse. This paper adds skip connections, which make very deep networks much easier to train.

## The problem

A 34-layer plain network had a higher training error than an 18-layer one. This is not overfitting, because an overfitted model would have a low training error. The authors call it the degradation problem.

They also think vanishing gradients are unlikely to be the cause, because the networks already use batch normalization.

## How it works

Instead of learning the full output H(x), a block learns only the change from its input, F(x) = H(x) - x. The input is then added back:

$$y = F(x) + x$$

If a block isn't needed, it can push F(x) towards zero and pass its input through. This is easier than learning to copy the input from scratch.

- Basic block: two 3×3 convolutions. Used in ResNet-18 and 34.
- Bottleneck block: 1×1, 3×3, 1×1 convolutions. The first 1×1 reduces the channels and the last one restores them, which saves computation. Used in ResNet-50, 101 and 152.
- When the input and output sizes differ, the skip connection uses zero-padding or a 1×1 convolution to match them.

## Results

ImageNet top-1 validation error (lower is better):

| Layers | Plain | ResNet |
|---|---:|---:|
| 18 | 27.94% | 27.88% |
| 34 | 28.54% | 25.03% |

- Without skip connections, going deeper made the error worse. With them, it got better.
- ResNet-152 has more layers than VGG-16 but needs less computation (11.3 vs 15.3 billion FLOPs).
- A combination of ResNets reached 3.57% top-5 test error and won the ILSVRC 2015 classification task.

## Limitations

- More depth doesn't always help. On CIFAR-10, the 1202-layer model did worse than the 110-layer one (7.93% vs 6.43% error), which the authors put down to overfitting.
- The paper doesn't fully explain why deep plain networks are hard to train.

## Link to multimodal AI

Transformers use the same idea: there is a skip connection around every attention and MLP layer. ResNet is also the main CNN baseline in the ViT paper, and CLIP tested both ResNet and ViT as image encoders.
