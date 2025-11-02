# InfoMAE: Self-Guided Masked Autoencoders with Surprisal-Based Attention

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org/)

**Fine-tuning VideoMAE with internal surprisal guidance for human-like visual attention**

---

## 🎯 Overview

InfoMAE follows the **Attention-Guided MAE** approach [(Sick et al., 2024)](https://arxiv.org/abs/2402.15172), but uses **internal surprisal** instead of external saliency models.

### Key Mechanisms

1. **Surprisal-Weighted Attention**: Guides attention to high-information regions
2. **Adaptive Masking**: Prioritizes informative patches based on surprisal
3. **Information Bottleneck**: Preserves surprisal information in latent representations

### Approach

```
Pre-trained VideoMAE (SSv2 + Kinetics-400)
    ↓
+ Internal Surprisal Guidance (self-supervised)
+ Adaptive Masking
    ↓
Fine-tune on UCF-101
```

**Key Difference**: External guidance → **Internal surprisal** (self-guided) ⭐

---

## 🚀 Quick Start

### 1. Installation

```bash
# Clone repository
git clone https://github.com/your-username/InfoMAE.git
cd InfoMAE

# Create virtual environment
python3 -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
```

### 2. Download UCF-101 Dataset

```bash
# Method 1: Manual download
wget https://www.crcv.ucf.edu/data/UCF101/UCF101.rar
unrar x UCF101.rar -d data/ucf101/videos

# Method 2: Using torchvision
python -c "
from torchvision.datasets import UCF101
UCF101('data/ucf101', annotation_path='data/ucf101', download=True)
"

# Verify structure
ls data/ucf101/videos/  # Should show 101 class folders
```

### 3. Configure

Edit `config/finetune_config.yaml`:

```yaml
data:
  data_dir: "data/ucf101"  # Your UCF-101 path
  num_workers: 8

training:
  batch_size: 8  # Adjust based on GPU memory
  device: "cuda:0"
```

### 4. Train

```bash
# Run all stages automatically (recommended)
bash scripts/run_finetune_all_stages.sh

# Or run stages individually
bash scripts/run_single_stage.sh 0  # Stage 0: Sanity check
bash scripts/run_single_stage.sh 1  # Stage 1: Enable SWA
bash scripts/run_single_stage.sh 2  # Stage 2: Add adaptive masking
bash scripts/run_single_stage.sh 3  # Stage 3: Partial unfreeze

# Resume from checkpoint
python train_finetune.py --config config/finetune_config.yaml \
                          --stage 2 \
                          --resume outputs/stage1/best_model.pth
```

### 5. Evaluate

```bash
# Linear probe (frozen encoder)
python eval_linear_probe.py --checkpoint outputs/stage3/best_model.pth

# Saliency prediction (MIT300)
python eval_saliency.py --checkpoint outputs/stage3/best_model.pth \
                         --dataset_path data/mit300

# Anomaly detection (UCSD Ped2)
python eval_anomaly.py --checkpoint outputs/stage3/best_model.pth \
                        --dataset_path data/ped2
```

---

## 📊 Multi-Stage Training

| Stage | Epochs | Encoder | Option1 (SWA) | Option2 (Adaptive) | Goal |
|-------|--------|---------|---------------|---------------------|------|
| 0 | 5-10 | Freeze (Bias+LN) | OFF (λ=0) | OFF (γ=0) | Reconstruction stability |
| 1 | 10-20 | Freeze (Bias+LN) | ON (λ: 0→1.5) | OFF | Attention guidance |
| 2 | 10-20 | Freeze (Bias+LN) | ON (λ=1.0-1.5) | ON (γ: 0.5→1.5) | Adaptive masking |
| 3 | 10-20 | Partial unfreeze | ON | ON | Fine-tuning |

**Why multi-stage?** Gradual introduction ensures stable optimization.

---

## 🔬 Key Concepts

### Surprisal as Information Content

```python
surprisal = ||x - x_hat||^2  # Reconstruction error
# Higher surprisal → More informative → More attention
```

### Surprisal-Weighted Attention (SWA)

```python
# Standard attention
attention = softmax(Q @ K.T / sqrt(d))

# With surprisal guidance
attention = softmax(Q @ K.T / sqrt(d) + λ * surprisal)
```

### Adaptive Masking

```python
# Higher surprisal → Lower masking probability → More learning
p_mask(i) = sigmoid(α - γ * surprisal[i])
```

---

## 📁 Project Structure

```
InfoMAE/
├── README.md                           # This file
├── FINETUNE_GUIDE.md                   # Detailed training guide
├── requirements.txt                    # Python dependencies
├── config/
│   └── finetune_config.yaml            # Configuration
├── models/
│   ├── infomae_finetune.py             # Main model
│   ├── surprisal_module.py             # Surprisal computation
│   ├── swa_attention.py                # Surprisal-weighted attention
│   ├── adaptive_masking.py             # Adaptive masking
│   └── info_bottleneck.py              # IB regularization
├── data/
│   ├── video_dataset.py                # Dataset loader
│   └── transforms.py                   # Data augmentation
├── utils/
│   ├── freeze_utils.py                 # Freezing policies
│   ├── schedulers.py                   # Parameter schedulers
│   ├── training_utils.py               # Training utilities
│   └── visualization.py                # Visualization tools
├── train_finetune.py                   # Training script
├── eval_linear_probe.py                # Evaluation: linear probe
├── eval_saliency.py                    # Evaluation: saliency
├── eval_anomaly.py                     # Evaluation: anomaly detection
└── scripts/
    ├── setup_venv.sh                   # Environment setup
    ├── run_finetune_all_stages.sh      # Run all stages
    └── run_single_stage.sh             # Run single stage
```

---

## 🔧 Configuration

Key parameters in `config/finetune_config.yaml`:

```yaml
# Model
pretrained_model: "MCG-NJU/videomae-base-finetuned-kinetics"

# Stage-wise parameters
stage0:
  lambda_surprisal: 0.0      # SWA OFF
  gamma: 0.0                  # Adaptive masking OFF
  
stage1:
  lambda_surprisal: 1.5       # Enable SWA
  lambda_warmup_epochs: 10
  
stage2:
  gamma: 1.5                  # Enable adaptive masking
  gamma_warmup_epochs: 10
  
stage3:
  num_blocks_to_unfreeze: 2   # Unfreeze last 2 blocks
  lr_encoder_unfrozen: 1.0e-5

# IB regularization
beta_ib: 0.02                 # Start with 0, increase if stable
```

---

## 📈 Expected Results

### Quantitative Performance

```
UCF-101 Top-1 Accuracy:
- VideoMAE (baseline): ~91.3%
- InfoMAE (ours): ~93.2% (+1.9%p) target
```

### Qualitative Insights

- **Attention maps**: Focus on moving objects and edges
- **Surprisal maps**: High correlation with human saliency
- **Attention entropy**: Decreases after SWA (more selective)

---

## 🧪 Ablation Study

```bash
# Compare freezing policies
python ablation_freeze.py --config config/finetune_config.yaml

# Compare options (SWA, Adaptive Masking)
python ablation_options.py --config config/finetune_config.yaml

# Hyperparameter sweep
python ablation_lambda.py --lambdas 0.5 1.0 1.5
python ablation_gamma.py --gammas 0.5 1.0 1.5
python ablation_beta.py --betas 0 0.02 0.05 0.1
```

---

## 🎓 Related Work

### Baseline: VideoMAE

- **Paper**: [VideoMAE: Masked Autoencoders are Data-Efficient Learners](https://arxiv.org/abs/2203.12602) (NeurIPS 2022)
- **Pre-training**: Something-Something V2 (self-supervised MAE)
- **Fine-tuning**: Kinetics-400 (action classification)
- **Why VideoMAE?** Standard baseline in video understanding (CVPR/ICCV/NeurIPS 2023-24)

### Attention-Guided MAE vs InfoMAE

| Aspect | Attention-Guided MAE | InfoMAE (Ours) |
|--------|---------------------|----------------|
| **Guidance** | External saliency model | **Internal surprisal** ⭐ |
| **Masking** | Random (fixed) | **Adaptive** ⭐ |
| **Training** | Single-stage | **Multi-stage** ⭐ |
| **Philosophy** | External → Internal | **Self-supervised** ⭐ |

**Our contribution**: Self-guided attention using internal surprisal, eliminating the need for external models.

---

## 📊 Metrics & Logging

### Training Metrics
- Reconstruction loss (train/val)
- Classification accuracy (if applicable)
- Attention entropy (selectivity measure)
- Mutual information (Z, S) - surprisal preservation

### Evaluation Metrics
- **UCF-101**: Top-1/Top-5 accuracy
- **UCSD Ped2 / Avenue**: AUROC, F1
- **MIT300**: NSS, AUC-Judd, CC

### Logging
```bash
# TensorBoard
tensorboard --logdir outputs/

# WandB (optional)
wandb login
# Set wandb.enabled: true in config
```

---

## 🐛 Troubleshooting

### Training Instability
```bash
# Reduce lambda/gamma, increase warm-up
lambda_surprisal: 1.0  # from 1.5
lambda_warmup_epochs: 15  # from 10
```

### OOM (Out of Memory)
```bash
# Reduce batch size or resolution
batch_size: 4  # from 8
resolution: [224, 224]  # from [256, 256]
```

### Masking Ratio Drift
```yaml
# Auto-adjust alpha to maintain 75% masking
adaptive_masking:
  target_ratio: 0.75
  alpha_adjust_rate: 0.01
```

---

## 📝 Citation

```bibtex
@article{infomae2025,
  title={InfoMAE: Self-Guided Masked Autoencoders with Surprisal-Based Attention},
  author={Your Name},
  journal={arXiv preprint arXiv:XXXX.XXXXX},
  year={2025}
}
```

### Related Papers

```bibtex
@inproceedings{tong2022videomae,
  title={VideoMAE: Masked Autoencoders are Data-Efficient Learners for Self-Supervised Video Pre-Training},
  author={Tong, Zhan and Song, Yibing and Wang, Jue and Wang, Limin},
  booktitle={NeurIPS},
  year={2022}
}

@article{sick2024attention,
  title={Attention-Guided Masked Autoencoders for Learning Image Representations},
  author={Sick, Luca and others},
  journal={arXiv preprint arXiv:2402.15172},
  year={2024}
}
```

---

## 🤝 Contributing

Contributions welcome! Please open an issue or submit a pull request.

---

## 📄 License

MIT License

---

## 🙏 Acknowledgments

- [VideoMAE](https://github.com/MCG-NJU/VideoMAE) - Pre-trained baseline
- [HuggingFace Transformers](https://github.com/huggingface/transformers) - Model hub
- [Attention-Guided MAE](https://arxiv.org/abs/2402.15172) - Inspiration

---

**For detailed training guide, see [FINETUNE_GUIDE.md](FINETUNE_GUIDE.md)**

**Happy Researching! 🚀**
