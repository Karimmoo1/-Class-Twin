# Plant disease detection (AgriVision)

- Model: MobileNetV2, using transfer learning from pretrained ImageNet weights.
- Data: the PlantVillage dataset (leaf images of healthy and diseased plants).
- Preprocessing: resize images to the input size of the model, normalize pixel values, and split into train / validation / test.
- Output: healthy or diseased (and the disease class), plus a confidence score.

Why MobileNetV2: it is lightweight and fast because it uses depthwise separable convolutions, so it fits a mobile-app use case better than a heavy model.

Confidence score: it comes from the softmax output. It is useful, but it can be overconfident, so I do not treat it as a guarantee. A low confidence should lead to "retake the photo" instead of a firm answer.

Known limitation: PlantVillage images are clean lab-style photos. Real field photos (messy background, bad light) are harder, so accuracy in the field can be lower than on the dataset.
