"""
Anomaly Detection Evaluation

Evaluates InfoMAE for video anomaly detection using surprisal as
anomaly score. High surprisal indicates anomalous events.
"""

import os
import argparse
import torch
import torch.nn.functional as F
import numpy as np
from tqdm import tqdm
from sklearn.metrics import roc_auc_score, precision_recall_curve, auc
import matplotlib.pyplot as plt

from models import InfoMAE
from data import VideoDataset, create_video_transform
from utils import setup_seed


def parse_args():
    parser = argparse.ArgumentParser(description='Anomaly Detection Evaluation')
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--dataset', type=str, default='ucsd_ped2',
                        choices=['ucsd_ped2', 'avenue', 'shanghaitech'])
    parser.add_argument('--data_path', type=str, required=True)
    parser.add_argument('--output_dir', type=str, default='./output/anomaly')
    parser.add_argument('--gpu_id', type=int, default=0)
    parser.add_argument('--num_frames', type=int, default=16)
    return parser.parse_args()


class AnomalyDataset(VideoDataset):
    """
    Dataset for video anomaly detection.
    
    Expected structure:
        data_path/
            test/
                video1/
                    frame001.jpg
                    frame002.jpg
                    ...
                video2/
                    ...
            test_labels.txt  (frame-level labels: 1=anomaly, 0=normal)
    """
    
    def __init__(self, data_path, num_frames=16, transform=None):
        self.data_path = data_path
        self.num_frames = num_frames
        self.transform = transform
        
        self.samples = self._load_samples()
        self.labels = self._load_labels()
    
    def _load_samples(self):
        """Load video clips."""
        test_dir = os.path.join(self.data_path, 'test')
        
        if not os.path.exists(test_dir):
            print(f"Test directory not found: {test_dir}")
            print("Creating dummy samples...")
            return self._create_dummy_samples()
        
        samples = []
        video_dirs = sorted(os.listdir(test_dir))
        
        for video_dir in video_dirs:
            video_path = os.path.join(test_dir, video_dir)
            if not os.path.isdir(video_path):
                continue
            
            # Get all frames
            frames = sorted([f for f in os.listdir(video_path) 
                           if f.endswith(('.jpg', '.png'))])
            
            # Create clips
            for i in range(0, len(frames) - self.num_frames + 1, self.num_frames // 2):
                clip_frames = frames[i:i + self.num_frames]
                samples.append({
                    'video': video_dir,
                    'frames': [os.path.join(video_path, f) for f in clip_frames],
                    'start_frame': i
                })
        
        return samples
    
    def _create_dummy_samples(self):
        """Create dummy samples for testing."""
        samples = []
        for i in range(10):
            samples.append({
                'video': f'dummy_video_{i}',
                'frames': [f'frame_{j:03d}.jpg' for j in range(self.num_frames)],
                'start_frame': 0,
                'dummy': True
            })
        return samples
    
    def _load_labels(self):
        """Load frame-level anomaly labels."""
        label_file = os.path.join(self.data_path, 'test_labels.txt')
        
        if not os.path.exists(label_file):
            print("Labels file not found, creating dummy labels")
            return np.random.randint(0, 2, len(self.samples))
        
        with open(label_file, 'r') as f:
            labels = [int(line.strip()) for line in f]
        
        return np.array(labels)
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        """Get video clip and label."""
        sample = self.samples[idx]
        
        if sample.get('dummy', False):
            # Return dummy data
            video = torch.randn(3, self.num_frames, 224, 224)
            label = self.labels[idx] if idx < len(self.labels) else 0
            return video, label
        
        # Load frames
        frames = []
        for frame_path in sample['frames']:
            from PIL import Image
            img = Image.open(frame_path).convert('RGB')
            frames.append(img)
        
        # Apply transform
        if self.transform:
            video = self.transform(frames)
        else:
            video = torch.stack([torch.from_numpy(np.array(f)).permute(2, 0, 1).float() / 255.0 
                                for f in frames], dim=1)
        
        # Get label (average over clip)
        start_idx = idx
        end_idx = min(start_idx + self.num_frames, len(self.labels))
        label = self.labels[start_idx:end_idx].mean() > 0.5
        
        return video, int(label)


@torch.no_grad()
def compute_anomaly_scores(model, dataloader, device):
    """
    Compute anomaly scores using surprisal.
    
    Args:
        model: InfoMAE model
        dataloader: DataLoader
        device: Device
        
    Returns:
        anomaly_scores: Anomaly score for each clip [N]
        labels: Ground truth labels [N]
    """
    model.eval()
    
    all_scores = []
    all_labels = []
    
    for videos, labels in tqdm(dataloader, desc='Computing anomaly scores'):
        videos = videos.to(device)
        
        # Forward pass
        output = model(videos, return_dict=True)
        surprisal = output['surprisal']  # [B, N]
        
        # Aggregate surprisal as anomaly score
        # Higher surprisal = more anomalous
        anomaly_score = surprisal.mean(dim=1)  # [B]
        
        all_scores.append(anomaly_score.cpu())
        all_labels.append(labels)
    
    all_scores = torch.cat(all_scores, dim=0).numpy()
    all_labels = torch.cat(all_labels, dim=0).numpy()
    
    return all_scores, all_labels


def evaluate_anomaly_detection(scores, labels):
    """
    Evaluate anomaly detection performance.
    
    Args:
        scores: Anomaly scores [N]
        labels: Ground truth labels (1=anomaly, 0=normal) [N]
        
    Returns:
        results: Dictionary of metrics
    """
    # ROC-AUC
    auroc = roc_auc_score(labels, scores)
    
    # Precision-Recall AUC
    precision, recall, _ = precision_recall_curve(labels, scores)
    auprc = auc(recall, precision)
    
    # Find optimal threshold (Youden's J statistic)
    from sklearn.metrics import roc_curve
    fpr, tpr, thresholds = roc_curve(labels, scores)
    optimal_idx = np.argmax(tpr - fpr)
    optimal_threshold = thresholds[optimal_idx]
    
    # Compute F1 at optimal threshold
    predictions = (scores >= optimal_threshold).astype(int)
    tp = np.sum((predictions == 1) & (labels == 1))
    fp = np.sum((predictions == 1) & (labels == 0))
    fn = np.sum((predictions == 0) & (labels == 1))
    
    precision_opt = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall_opt = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * precision_opt * recall_opt / (precision_opt + recall_opt) if (precision_opt + recall_opt) > 0 else 0
    
    results = {
        'AUROC': auroc,
        'AUPRC': auprc,
        'F1': f1,
        'Optimal_Threshold': optimal_threshold,
        'Precision': precision_opt,
        'Recall': recall_opt
    }
    
    return results, (fpr, tpr, precision, recall)


def plot_curves(fpr, tpr, precision, recall, save_dir):
    """
    Plot ROC and PR curves.
    
    Args:
        fpr: False positive rate
        tpr: True positive rate
        precision: Precision values
        recall: Recall values
        save_dir: Directory to save plots
    """
    # ROC curve
    plt.figure(figsize=(10, 5))
    
    plt.subplot(1, 2, 1)
    plt.plot(fpr, tpr, linewidth=2)
    plt.plot([0, 1], [0, 1], 'k--', linewidth=1)
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve')
    plt.grid(True, alpha=0.3)
    
    # PR curve
    plt.subplot(1, 2, 2)
    plt.plot(recall, precision, linewidth=2)
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curve')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'anomaly_curves.png'), dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Curves saved to {save_dir}/anomaly_curves.png")


def main():
    args = parse_args()
    
    setup_seed(42)
    device = torch.device(f'cuda:{args.gpu_id}' if torch.cuda.is_available() else 'cpu')
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    print("=" * 80)
    print("Anomaly Detection Evaluation")
    print("=" * 80)
    print(f"Dataset: {args.dataset}")
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Device: {device}")
    
    # Load model
    print("\nLoading InfoMAE model...")
    model = InfoMAE(
        pretrained_model_name="MCG-NJU/videomae-base",
        lambda_surprisal=0.5,
        beta_ib=0.1,
        mask_ratio=0.75
    )
    
    checkpoint = torch.load(args.checkpoint, map_location='cpu')
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    print("Model loaded")
    
    # Create dataset
    print("\nPreparing dataset...")
    transform = create_video_transform(
        mode='val',
        img_size=224,
        crop_size=224
    )
    
    dataset = AnomalyDataset(
        data_path=args.data_path,
        num_frames=args.num_frames,
        transform=transform
    )
    
    print(f"Test dataset: {len(dataset)} clips")
    
    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=8,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )
    
    # Compute anomaly scores
    print("\nComputing anomaly scores...")
    scores, labels = compute_anomaly_scores(model, dataloader, device)
    
    print(f"Scores shape: {scores.shape}")
    print(f"Labels shape: {labels.shape}")
    print(f"Anomaly ratio: {labels.mean():.2%}")
    
    # Evaluate
    print("\nEvaluating...")
    results, curves = evaluate_anomaly_detection(scores, labels)
    fpr, tpr, precision, recall = curves
    
    print("\n" + "=" * 80)
    print("Anomaly Detection Results")
    print("=" * 80)
    print(f"AUROC: {results['AUROC']:.4f}")
    print(f"AUPRC: {results['AUPRC']:.4f}")
    print(f"F1 Score: {results['F1']:.4f}")
    print(f"Precision: {results['Precision']:.4f}")
    print(f"Recall: {results['Recall']:.4f}")
    print(f"Optimal Threshold: {results['Optimal_Threshold']:.4f}")
    print("=" * 80)
    
    # Plot curves
    plot_curves(fpr, tpr, precision, recall, args.output_dir)
    
    # Save results
    import json
    with open(os.path.join(args.output_dir, 'anomaly_results.json'), 'w') as f:
        json.dump({k: float(v) for k, v in results.items()}, f, indent=2)


if __name__ == '__main__':
    main()

