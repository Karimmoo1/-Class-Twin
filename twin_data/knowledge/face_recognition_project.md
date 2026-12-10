# Real-time face detection and recognition

- Detection: MTCNN finds faces and draws the bounding box.
- Embeddings: a pretrained FaceNet model (InceptionResnetV1, trained on VGGFace2) turns each face into an embedding vector.
- Matching: cosine similarity against a personal face-embedding database, with a threshold of 0.65 to decide whether it is a known person.
- Output: real-time webcam recognition with bounding boxes, identity labels, and similarity scores.
- Speed: PyTorch with GPU acceleration.

Threshold tradeoff: a low threshold accepts wrong people (false accepts), a high threshold rejects the right person (false rejects). I picked 0.65 by testing.
