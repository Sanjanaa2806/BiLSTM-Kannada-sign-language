# Kannada Sign Language — BiLSTM Edition

## Folder Structure

```
project/
├── config.py                        # All settings & labels
├── utils.py                         # Shared helpers & plotting
├── dataset.py                       # Dataset builders (images + LOSO)
├── train_swaragalu_bilstm.py        # Train Swaragalu (vowels) BiLSTM
├── train_vyanjanagalu_bilstm.py     # Train Vyanjanagalu (consonants) BiLSTM
├── random_split_eval_bilstm.py      # 70:30 / 80:20 / 60:40 evaluation
├── loso_eval_bilstm.py              # LOSO evaluation (ds_vow)
├── predict_bilstm.py                # Prediction pipeline + webcam
├── requirements.txt
│
├── dataset_vowels/                  # Swaragalu images (13 classes)
├── dataset_consonants/              # Vyanjanagalu images (34 classes)
├── ds_vow/                          # LOSO dataset (P1/P2/P3/P4)
├── assets/
│   └── NotoSansKannada-Regular.ttf
│
├── models/
│   └── bilstm_results/              # All trained models & results
│       ├── swaragalu_bilstm.h5
│       ├── vyanjanagalu_bilstm.h5
│       ├── random_split/            # Per-split results
│       └── loso/                    # Per-subject LOSO results
│
└── knn_project/
    └── frontend/
        ├── bilstm_app.py            # Flask BiLSTM app
        ├── templates/               # (reuse existing HTML templates)
        └── static/
```

## Step-by-Step Usage

### 1. Install requirements
```bash
pip install -r requirements.txt
```

### 2. Train Swaragalu (vowels) model
```bash
python train_swaragalu_bilstm.py
```

### 3. Train Vyanjanagalu (consonants) model
```bash
python train_vyanjanagalu_bilstm.py
```

### 4. Random split evaluation (70:30 / 80:20 / 60:40)
```bash
python random_split_eval_bilstm.py
```
Results saved to: `models/bilstm_results/random_split/`

### 5. LOSO evaluation
```bash
python loso_eval_bilstm.py
```
Results saved to: `models/bilstm_results/loso/`

### 6. Live webcam prediction
```bash
python predict_bilstm.py
```

### 7. Flask web app
```bash
cd knn_project/frontend
python bilstm_app.py
# Open http://localhost:5005
```

## Model Details

| Setting         | Value              |
|---|---|
| Optimizer       | RMSprop (rho=0.9)  |
| Activation      | LeakyReLU (α=0.1)  |
| Loss            | CategoricalCrossentropy (label_smoothing=0.1) |
| Sequence length | 20 frames          |
| Augmentation    | 15 copies per image |
| LSTM units      | 128 → 64 (BiDirectional) |
| Regularization  | L2 (1e-5) + Dropout (0.25–0.35) |

## Results Storage

All results saved under `models/bilstm_results/`:

```
random_split/
  swaragalu/
    70_30/  confusion.png  confusion_norm.png  pr_curve.png  history.png  report.json
    80_20/  ...
    60_40/  ...
    summary_table.png
  vyanjanagalu/
    ...

loso/
  P1/  confusion.png  confusion_norm.png  pr_curve.png  history.png  report.json
  P2/  ...
  loso_summary_table.png
  loso_accuracy_bar.png
  loso_summary.json
```
