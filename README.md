# Brain Scan Classification with CNNs (Group 11, Computer Vision practical)

Five CNNs in TensorFlow / Keras that classify 2D brain CT and MRI slices.
Trained on Google Colab (T4 GPU).

- Live slides: https://claude.ai/artifact/J4btP2d3GSuLgX4QbVveKW
- Colab notebook (executed copy): https://colab.research.google.com/drive/19fjVE_O_9eXe8ZCsLZDQGCG9AbI1VvfC
- Original team notebook: https://colab.research.google.com/drive/1lC3Tz_MLTeQYws2g6s-IppJDmsx6DfY_
- Dataset: Kaggle `murtozalikhon/brain-tumor-multimodal-image-ct-and-mri` (downloaded by `kagglehub` inside the notebook)

## Folder

| Path | What |
|---|---|
| `slides/` | The deck as PDF (best quality) and editable PowerPoint |
| `notebook/… (executed on Colab T4).ipynb` | The notebook with every output: training logs, curves, confusion matrices, reports, visualizations |
| `notebook/… (original, team).ipynb` | The team notebook before our run (no visualization cells) |
| `results/metrics.json` | Test accuracy and macro-F1 for all models |
| `results/training_history.json` | Per-epoch loss / accuracy used for the curves |
| `results/model_summaries.json` | Layer shapes and parameter counts (`model.summary()`) |
| `results/figures/` | Curves, confusion matrices, comparison bar chart, cascade grid, class counts, samples, training-log screenshot |
| `results/slide-figures/` | Teaching figures drawn for the slides (convolution demo, preprocessing) |
| `deck-source/` | Slide sources (HTML/CSS) and the Python scripts that built them. Reference copy; paths inside point at the original build folder |
| `assets/` | Cover artwork: Google DeepMind, Unsplash License (free to use) |

## Results (test set, 1,933 images)

| Task | Separate acc | Separate macro-F1 | Shared acc | Shared macro-F1 |
|---|---|---|---|---|
| Modality (CT / MRI) | 99.3% | 0.993 | 99.6% | 0.996 |
| CT tumor | 91.1% | 0.911 | 97.8% | 0.978 |
| MRI tumor | 89.2% | 0.884 | 97.4% | 0.973 |
| MRI subtype | 85.6% | 0.853 | 90.4% | 0.907 |

One shared CNN with four heads beat four separate CNNs on every task.

## Team

| # | Member | Part |
|---|---|---|
| 1 | Khaled Ghoneim | Setup, dataset and labels |
| 2 | Omar Ali | Preprocessing, split, evaluation |
| 3 | Ahmed Faraj | How a CNN works, modality model |
| 4 | Ahmed Abdallah | CT tumor model |
| 5 | Ahmed Essam | MRI tumor model |
| 6 | Bassem Essam | MRI subtype model |
| 7 | Mohamed Adel | Shared multi-task model |
| 8 | Mostafa El-Bashir | Comparison, cascade, conclusion |
