# AgriVision AI - overview (my graduation project)

AgriVision AI is an intelligent agriculture management and decision-support system focused on agriculture in Egypt. It was a team project. My part was the AI/ML components. The Flutter mobile app and the ASP.NET Core backend were built by my teammates, not by me.

My AI/ML components:
1. Plant disease detection with MobileNetV2 (image classification, with a confidence score).
2. A disease-information RAG system (FAISS + Sentence Transformers + Llama 3.1 through the Groq API).
3. Crop recommendation with a calibrated Random Forest, with explainability.

The goal was not only to predict, but to make the result usable for a farmer: a confidence score, an explanation, and structured guidance on what to do next.
