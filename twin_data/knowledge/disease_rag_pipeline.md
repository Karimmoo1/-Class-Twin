# Disease-information RAG pipeline (AgriVision)

Purpose: after a disease is detected, give the user structured guidance: symptoms, causes, prevention, and management.

Components:
- Embeddings: Sentence Transformers, model all-MiniLM-L6-v2.
- Vector search: FAISS (runs locally, fast similarity search over embeddings).
- LLM: Llama 3.1 through the Groq API.

Flow: the detected disease name becomes the query -> embed it -> FAISS returns the closest text chunks -> the chunks go into the prompt -> the LLM writes a structured answer from those chunks only.

Why RAG and not fine-tuning here: the disease information can be updated and I wanted answers grounded in real text with sources. Fine-tuning would be more work and would not give sources.

How I reduce hallucination: the prompt tells the model to answer only from the retrieved context and to say when the information is missing; low temperature; the sources are shown with the answer.
