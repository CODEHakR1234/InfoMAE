# InfoMAE - Clean Project Structure

## 📂 Final Structure

```
InfoMAE/
├── README.md                       # Main documentation (Quick Start + Installation)
├── FINETUNE_GUIDE.md               # Detailed training guide
├── requirements.txt                # Python dependencies
├── .gitignore                      # Git ignore rules
│
├── config/
│   └── finetune_config.yaml        # Training configuration
│
├── models/                         # Core model components
│   ├── __init__.py
│   ├── infomae_finetune.py         # Main InfoMAE model
│   ├── surprisal_module.py         # Surprisal computation
│   ├── swa_attention.py            # Surprisal-Weighted Attention
│   ├── adaptive_masking.py         # Adaptive masking strategy
│   └── info_bottleneck.py          # Information Bottleneck regularization
│
├── data/                           # Data loading & augmentation
│   ├── __init__.py
│   ├── video_dataset.py            # UCF-101 dataset loader
│   └── transforms.py               # Video transformations
│
├── utils/                          # Training utilities
│   ├── __init__.py
│   ├── freeze_utils.py             # Freezing policies (Bias+LN, partial unfreeze)
│   ├── schedulers.py               # Parameter schedulers (λ, γ, β warm-up)
│   ├── training_utils.py           # Training helpers
│   └── visualization.py            # Attention/surprisal visualization
│
├── train_finetune.py               # Main training script
├── eval_linear_probe.py            # Evaluation: linear probe
├── eval_saliency.py                # Evaluation: saliency prediction
├── eval_anomaly.py                 # Evaluation: anomaly detection
│
└── scripts/                        # Automation scripts
    ├── setup_venv.sh               # Environment setup
    ├── run_finetune_all_stages.sh  # Run all stages (0→1→2→3)
    └── run_single_stage.sh         # Run specific stage
```

## 📊 File Count Summary

**Before cleanup**: ~35 files (2300+ lines of docs)  
**After cleanup**: **24 files** (core only)

### Breakdown

| Category | Files | Description |
|----------|-------|-------------|
| Documentation | 2 | README.md, FINETUNE_GUIDE.md |
| Configuration | 1 | finetune_config.yaml |
| Models | 6 | Core InfoMAE components |
| Data | 3 | Dataset & transforms |
| Utils | 5 | Training utilities |
| Training | 1 | train_finetune.py |
| Evaluation | 3 | Linear probe, saliency, anomaly |
| Scripts | 3 | Setup & automation |

## ✅ What We Removed

### Documents (5 files, ~1900 lines)
- ❌ INSTALLATION.md → Integrated into README
- ❌ DATA_DOWNLOAD.md → Integrated into README
- ❌ EXPERIMENT_GUIDE.md → Too lengthy, redundant
- ❌ docs/PAPER_TEMPLATE.md → Can add later when writing paper
- ❌ docs/RELATED_WORK.md → Can add later when writing paper
- ❌ .github/README_KR.md → Redundant Korean doc

### Scripts (2 files)
- ❌ scripts/quick_start_a100.sh → setup_venv.sh is sufficient
- ❌ scripts/download_ucf101.sh → Simple commands in README

### Folders
- ❌ docs/ → Removed entirely
- ❌ .github/ → Removed entirely

## 🎯 What's Essential

### Core Execution (4 files)
```
train_finetune.py           # Main training
eval_linear_probe.py        # Evaluation
eval_saliency.py
eval_anomaly.py
```

### Models (6 files)
```
models/infomae_finetune.py  # Main model
models/surprisal_module.py  # Surprisal
models/swa_attention.py     # SWA
models/adaptive_masking.py  # Adaptive masking
models/info_bottleneck.py   # IB regularization
models/__init__.py
```

### Data & Utils (8 files)
```
data/video_dataset.py       # Dataset
data/transforms.py          # Augmentation
data/__init__.py

utils/freeze_utils.py       # Freezing
utils/schedulers.py         # Warm-up
utils/training_utils.py     # Helpers
utils/visualization.py      # Plotting
utils/__init__.py
```

### Configuration & Docs (4 files)
```
config/finetune_config.yaml # Config
README.md                   # Quick start
FINETUNE_GUIDE.md           # Detailed guide
requirements.txt            # Dependencies
```

### Automation (3 files)
```
scripts/setup_venv.sh       # Setup
scripts/run_finetune_all_stages.sh  # Run all
scripts/run_single_stage.sh # Run one stage
```

## 🚀 Quick Start (Simplified)

```bash
# 1. Setup
git clone [your-repo]
cd InfoMAE
bash scripts/setup_venv.sh

# 2. Download data
mkdir -p data/ucf101
wget https://www.crcv.ucf.edu/data/UCF101/UCF101.rar
unrar x UCF101.rar -d data/ucf101/videos

# 3. Train
bash scripts/run_finetune_all_stages.sh

# 4. Evaluate
python eval_linear_probe.py --checkpoint outputs/stage3/best_model.pth
```

## 📝 Git Workflow

```bash
# Initialize (if not already)
git init
git add .
git commit -m "Initial commit: InfoMAE (cleaned)"

# Push to GitHub
git remote add origin https://github.com/your-username/InfoMAE.git
git push -u origin main

# On A100 server
git clone https://github.com/your-username/InfoMAE.git
cd InfoMAE
bash scripts/setup_venv.sh
bash scripts/run_finetune_all_stages.sh
```

## 🔍 What Gets Ignored (.gitignore)

```
venv/           # Virtual environment
data/           # Datasets
outputs/        # Training outputs
*.pth, *.pt     # Model checkpoints
wandb/          # Experiment logs
*.mp4, *.jpg    # Media files
__pycache__/    # Python cache
```

## 💡 Key Points

1. **Minimal but Complete**: Everything needed to reproduce experiments
2. **No Redundancy**: Single source of truth for each concept
3. **Easy to Navigate**: Clear separation (models/ data/ utils/ scripts/)
4. **GitHub Ready**: Clean structure, good .gitignore
5. **Documentation**: Comprehensive README + detailed FINETUNE_GUIDE

---

**Total: 24 essential files for production-ready research code** ✨

