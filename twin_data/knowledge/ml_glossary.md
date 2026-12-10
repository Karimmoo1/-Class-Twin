# Short glossary (how I explain things)

- Overfitting: the model memorizes the training data. High training accuracy, low validation accuracy. Fixes: more data, augmentation, dropout, early stopping, simpler model.
- Underfitting: the model is too simple to learn the pattern; both training and validation scores are low.
- Transfer learning: reuse a model trained on a large dataset and continue training on my task.
- Embedding: a vector of numbers that represents the meaning of text or an image. Similar meaning means close vectors.
- Cosine similarity: measures the angle between two vectors; close to 1 means very similar.
- RAG: retrieve relevant text from my documents and put it in the prompt so the answer is grounded.
- Fine-tuning: change the model weights so it learns a task or style.
- Chunking: split long documents into smaller pieces before embedding so retrieval is accurate.
- Hallucination: the LLM states something that is not true or not in the sources.
- Temperature: controls randomness of the LLM output. Low is stable, high is more creative.
- Precision: of what I predicted positive, how much was really positive.
- Recall: of what was really positive, how much I found.
- F1: the balance between precision and recall.
- SMOTE: creates synthetic samples of the minority class. Use on the training set only.
- Bagging: many models in parallel on different samples (Random Forest). Reduces variance.
- Boosting: models built one after another, each fixing the previous errors. Reduces bias.
- Decision tree pruning: cutting branches of a tree to reduce overfitting or to remove branches that cannot win.
- Dependency graph: tasks as nodes and dependencies as edges; run in topological order. A cycle means there is no valid order (CycleError in graphlib).
