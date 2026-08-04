# Project 1: Heat Transfer Surrogate using Fourier Neural Operator (FNO)

## What this project does
Solves the 2D heat equation using a neural network instead of a traditional numerical solver.
Given temperatures on the 4 edges of a plate, the FNO predicts the temperature everywhere inside —
much faster than iterative solvers once trained.

This is directly relevant to thermal analysis in gas/diesel engines (Rolls-Royce MTU context).

---

## Files
```
project1_fno/
├── fno_heat.py       ← main script (run this)
├── requirements.txt
├── README.md
└── outputs/          ← created automatically when you run
    ├── fno_model.pth
    ├── fno_predictions.png
    ├── fno_training_curve.png
    └── fno_mode_ablation.png
```

---

## How to run

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run
python fno_heat.py
```

Training takes ~3–5 minutes on CPU. On a GPU it's under 1 minute.

---

## What each plot shows
| File | What it shows |
|------|--------------|
| `fno_predictions.png` | Ground truth vs FNO prediction vs error heatmap for 4 test samples |
| `fno_training_curve.png` | Loss going down + relative L2 error over epochs |
| `fno_mode_ablation.png` | How accuracy changes when you keep fewer Fourier modes |

---
