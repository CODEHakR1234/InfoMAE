# InfoMAE Fine-tuning Guide (Attention-Guided Approach)

## 🎯 개요

이 가이드는 **Attention-Guided MAE 방식**을 따른 Fine-tuning 코드입니다.

### 핵심 철학

```
Attention-Guided MAE (Sick et al., 2024):
  External saliency map → Attention guidance

InfoMAE (Ours):
  Internal surprisal → Self-guided attention ⭐
  + Adaptive masking
  + Information bottleneck
```

**핵심 차이점**:
- ❌ Pre-training (처음부터 학습) → **Fine-tuning (사전학습 모델 활용)**
- ✅ Pretrained VideoMAE 위에 InfoMAE 메커니즘 추가
- ✅ Stage별 학습 (0→1→2→3)
- ✅ Freeze 정책 (Bias+LN만 학습 → Partial Unfreeze)
- ✅ Lambda/Gamma warm-up

## 📊 Stage별 학습 계획

### Stage 0: Sanity Check (5-10 epochs)
**목표**: 재구성 안정화, Surprisal 맵 검증

```yaml
- Encoder: Freeze (Bias+LN만 학습)
- Option1 (SWA): OFF (λ=0)
- Option2 (Adaptive Masking): OFF (γ=0)
- Beta (IB): 0
- 학습 대상: Decoder + SurprisalHead만
```

### Stage 1: SWA Only (10-20 epochs)
**목표**: Attention entropy 감소, 성능 향상

```yaml
- Encoder: Freeze (Bias+LN만)
- Option1: ON, λ warm-up 0→1.5 (10 epochs)
- Option2: OFF (γ=0)
- Beta: 0
- Surprisal 업데이트: 매 2-3 epoch
```

### Stage 2: SWA + Adaptive Masking (10-20 epochs)
**목표**: 정보량 기반 마스킹 적용

```yaml
- Encoder: Freeze 유지
- Option1: 유지 (λ=1.5)
- Option2: ON, γ warm-up 0.5→1.5
- Beta: 0.02 (안정화 후 증가)
- Alpha: 자동 조정 (75% ratio 유지)
```

### Stage 3: Partial Unfreeze (10-20 epochs)
**목표**: 미세 조정

```yaml
- Encoder: Last 1-2 blocks unfreeze
- LR(encoder): 5e-6 (매우 낮게)
- LR(decoder): 5e-5
- Lambda: 1.5 (고정)
- Gamma: 1.5 (고정)
- Beta: 0.05
```

## 🚀 빠른 시작

### 1. 데이터 다운로드

```bash
# UCF-101 다운로드 (빠른 실험용)
bash scripts/download_ucf101.sh
```

### 2. 전체 Stage 실행

```bash
# Stage 0 → 1 → 2 → 3 자동 실행
bash scripts/run_finetune_all_stages.sh
```

### 3. 개별 Stage 실행

```bash
# Stage 1만 실행
bash scripts/run_single_stage.sh 1

# Stage 2만 실행
bash scripts/run_single_stage.sh 2
```

### 4. 직접 실행

```bash
python train_finetune.py \
    --config config/finetune_config.yaml \
    --data_path ./data/ucf101 \
    --output_dir ./output/finetune \
    --stage 0 \
    --gpu_id 0
```

## ⚙️ 설정 파일

`config/finetune_config.yaml`에서 모든 하이퍼파라미터 조정:

```yaml
infomae:
  # SWA
  lambda_surprisal: 0.0      # Start from 0
  lambda_warmup_epochs: 10
  lambda_final: 1.5
  
  # Adaptive Masking
  gamma: 0.0
  gamma_warmup_epochs: 10
  gamma_initial: 0.5
  gamma_final: 1.5
  
  # Information Bottleneck
  beta: 0.0
  beta_final: 0.05
  
  # Surprisal 업데이트
  surprisal_update_interval: 2  # Every 2-3 epochs

stages:
  stage0:
    epochs: 10
    use_swa: false
    use_adaptive_masking: false
    
  stage1:
    epochs: 20
    use_swa: true
    lambda_warmup: true
    
  stage2:
    epochs: 20
    use_swa: true
    use_adaptive_masking: true
    gamma_warmup: true
    
  stage3:
    epochs: 20
    unfreeze_last_n_blocks: 2
```

## 📈 모니터링

### TensorBoard

```bash
# 실시간 모니터링
tensorboard --logdir=./output/finetune/tensorboard --port=6006
```

**주요 지표**:
- `Train/Loss`: 학습 손실
- `Train/Recon_Loss`: 재구성 손실
- `Train/Lambda`: λ 값 (warm-up 확인)
- `Train/Gamma`: γ 값 (warm-up 확인)
- `Train/Beta`: β 값 (점진적 증가)
- `Train/Mask_Ratio`: 마스킹 비율 (75% 유지 확인)

### W&B (선택)

```bash
# config/finetune_config.yaml에서
logging:
  use_wandb: true
  project_name: "InfoMAE-Finetune"

# 로그인
wandb login
```

## 📊 평가

### Linear Probe

```bash
python eval_linear_probe.py \
    --checkpoint ./output/finetune/stage3/best_model.pth \
    --dataset ucf101 \
    --data_path ./data/ucf101
```

### 전체 평가

```bash
bash scripts/run_all_evals.sh ./output/finetune/stage3/best_model.pth
```

## 🔬 Ablation Study

### 1. Freeze 정책 비교

```bash
# Full Freeze vs Bias+LN vs Partial Unfreeze
python ablation_freeze_policy.py --config config/finetune_config.yaml
```

### 2. Option 비교

```bash
# Baseline vs Option1 only vs Option1+2
python ablation_options.py --config config/finetune_config.yaml
```

### 3. 하이퍼파라미터 sweep

```bash
# Lambda sweep: 0.5, 1.0, 1.5
python ablation_lambda.py --lambdas 0.5 1.0 1.5

# Gamma sweep: 0.5, 1.0, 1.5
python ablation_gamma.py --gammas 0.5 1.0 1.5

# Beta sweep: 0, 0.02, 0.05, 0.1
python ablation_beta.py --betas 0 0.02 0.05 0.1
```

## 🐛 문제 해결

### 진동/불안정

```yaml
# config/finetune_config.yaml 수정
infomae:
  surprisal_update_interval: 3  # 2→3 or 4
  lambda_final: 1.0              # 1.5→1.0
  
training:
  grad_clip: 1.0                 # 클리핑 강화
```

### 마스킹 비율 붕괴

Alpha가 자동 조정되지만, 수동 조정도 가능:

```yaml
infomae:
  alpha: 0.1  # 증가시키면 더 많이 마스킹
  gamma: 0.8  # 감소시키면 surprisal 영향 완화
```

### 과적합

```yaml
training:
  use_ema: true
  ema_decay: 0.998  # 0.999→0.998
  dropout: 0.15     # 0.1→0.15
```

## 📋 체크리스트

### 학습 시작 전
- [ ] 데이터 다운로드 완료
- [ ] Config 파일 확인
- [ ] GPU 메모리 충분 (최소 10GB)
- [ ] TensorBoard/W&B 설정

### 학습 중
- [ ] Stage별 손실 감소 확인
- [ ] Lambda/Gamma warm-up 정상 작동
- [ ] Mask ratio 75% ±5% 유지
- [ ] Surprisal 맵 시각화 확인

### 학습 완료 후
- [ ] Linear probe 평가
- [ ] Ablation study 실행
- [ ] Surprisal/Attention heatmap 생성
- [ ] 결과 표 작성

## 📊 예상 결과 (UCF-101)

| Stage | Top-1 Acc | Attention Entropy | Notes |
|-------|-----------|-------------------|-------|
| Baseline (VideoMAE) | ~85% | High | Fine-tuning만 |
| Stage 0 | ~85% | High | Sanity check |
| Stage 1 (SWA) | ~87% | ↓ Medium | Entropy 감소 |
| Stage 2 (SWA+Mask) | ~88% | ↓ Low | 최고 성능 |
| Stage 3 (Unfreeze) | ~88.5% | Low | 미세 조정 |

## 🎓 핵심 코드 구조

```
InfoMAE Fine-tuning/
├── models/
│   └── infomae_finetune.py      # Fine-tuning 모델
├── utils/
│   ├── freeze_utils.py           # Freeze 정책
│   └── schedulers.py             # Lambda/Gamma/Beta scheduler
├── config/
│   └── finetune_config.yaml      # Stage별 설정
├── train_finetune.py             # 메인 학습 스크립트
└── scripts/
    ├── run_finetune_all_stages.sh
    └── run_single_stage.sh
```

## 💡 중요 포인트

1. **Freeze 정책**: Bias+LN만 학습 → 분포 적응 + 안정성
2. **Stage별 학습**: 점진적으로 complexity 증가
3. **Warm-up**: Lambda/Gamma를 0에서 시작, 천천히 증가
4. **Surprisal 업데이트**: 2-3 epoch마다 (너무 자주 X)
5. **Alpha 자동 조정**: 75% masking ratio 유지
6. **Beta 나중에**: 안정화 후 IB 도입

## 📖 참고

- 원본 Pre-training 코드: `train.py`
- Fine-tuning 코드: `train_finetune.py`
- 차이점: [ARCHITECTURE.md](ARCHITECTURE.md)

---

**연구 제안서 기반 완전 구현 완료!** 🎉

