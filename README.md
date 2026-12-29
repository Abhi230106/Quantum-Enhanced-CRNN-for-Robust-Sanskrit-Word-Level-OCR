# Sanskrit word-level OCR with a CRNN

Code and results for our paper on recognizing Sanskrit words in Devanagari script, published in Procedia Computer Science (Elsevier) and presented at FTNCT'08 in December 2025.

Printed Sanskrit is hard to read automatically. Conjunct consonants stack and merge, vowel marks sit above and below the line, and old scans add blur, noise and skew on top. Most public OCR datasets work at the character or line level. We built one at the word level, with both clean images and realistically damaged ones, and trained a model on it.

## Dataset

- 32,084 word images
- 12,526 unique words
- Clean versions rendered from the word list, plus distorted copies with blur, noise and other degradations

Source pages came from a scanned Mahabharata PDF (`CodeForOCRDataset(DL).ipynb`), and the distortions are generated in `Dataset_with_Distrotions.ipynb`. The unique word list is in `unique_words.xlsx`.

## Model

A CRNN: convolutional layers pull features from the word image, two bidirectional LSTM layers read them left to right and back, and CTC loss lets the model learn without character-level alignment.

We also tried a hybrid version that feeds part of the CNN features through a small quantum circuit built with PennyLane (9 qubits, 3 entangling layers) and joins its output to the LSTM input. That code is in `qcrnn_train.py`.

## Results

| Test set | Character error rate |
|---|---|
| Clean images | about 1% |
| Distorted images | about 4.5% |

Per-word results and an error breakdown by character type are in `evaluation_results.xlsx`, `OCR_Results_Analysis.xlsx` and `error_analysis_character_types_with_CER.xlsx`.

## Running the training code

`qcrnn_train.py` was written for Google Colab with a GPU. Install the dependencies, point the dataset paths at your image and label folders, and run it, or paste it into a notebook:

```bash
pip install torch torchvision pennylane pillow numpy matplotlib
```

## Files

| File | What it is |
|---|---|
| `CodeForOCRDataset(DL).ipynb` | Turns scanned PDF pages into images |
| `Dataset_with_Distrotions.ipynb` | Renders words and adds distortions |
| `qcrnn_train.py` | Model and training code |
| `unique_words.xlsx` | The word list |
| `evaluation_results.xlsx` and the other spreadsheets | Results and error analysis |

## Authors

Abhiram Y and co-authors, Amrita Vishwa Vidyapeetham. If you use this work, please cite the paper.

## License

All rights reserved. You're welcome to read the code here, but please ask us before you use, copy or change any of it. The details are in [LICENSE](LICENSE).
