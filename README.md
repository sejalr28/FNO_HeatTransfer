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

## Key concepts (simple explanation)

**Why FNO instead of a regular neural network?**
A regular CNN slides a small kernel across the image — it only sees local patches.
The FNO transforms the entire field to frequency space (like audio FFT), applies learnable
weights to the most important frequency components, then transforms back.
This means it captures global patterns (how heat diffuses across the whole plate) efficiently.

**What is relative L2 error?**
It's how different our prediction is from the true solution, as a percentage.
10% means our predicted temperature field is 10% off from the numerical solution on average.
Anything below 15% is considered good for a surrogate model.

**What is Fourier mode count?**
After the FFT, we have many frequency components. We only keep the first `MODES` of them
(low-frequency, smooth components). High-frequency components are often noise.
The ablation plot shows what happens when you keep fewer — accuracy drops.

---

## How to talk about this in an interview
- "I built a data-driven surrogate that replaces a numerical PDE solver"
- "The FNO learns operators between function spaces, not just fixed-dimension inputs"
- "I ran an ablation on the number of Fourier modes to understand the speed-accuracy trade-off"
- "Inference is ~100× faster than the iterative solver once the model is trained"
