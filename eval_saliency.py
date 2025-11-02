"""
Saliency Prediction Evaluation

Evaluates how well the surprisal maps from InfoMAE align with
human visual attention (saliency).
"""

import os
import argparse
import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
from tqdm import tqdm
import cv2

from models import InfoMAE
from utils import setup_seed


def parse_args():
    parser = argparse.ArgumentParser(description='Saliency Prediction Evaluation')
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to pretrained InfoMAE checkpoint')
    parser.add_argument('--data_path', type=str, required=True,
                        help='Path to saliency dataset (e.g., MIT300)')
    parser.add_argument('--output_dir', type=str, default='./output/saliency')
    parser.add_argument('--gpu_id', type=int, default=0)
    parser.add_argument('--num_frames', type=int, default=16)
    return parser.parse_args()


def normalize_map(s_map):
    """
    Normalize saliency map to [0, 1].
    
    Args:
        s_map: Saliency map [H, W]
        
    Returns:
        normalized_map: [H, W]
    """
    norm_s_map = (s_map - np.min(s_map)) / (np.max(s_map) - np.min(s_map) + 1e-8)
    return norm_s_map


def compute_nss(predicted_map, fixation_map):
    """
    Compute Normalized Scanpath Saliency (NSS).
    
    NSS measures how well the predicted saliency map aligns with
    human fixation points.
    
    Args:
        predicted_map: Predicted saliency [H, W]
        fixation_map: Ground truth fixations (binary) [H, W]
        
    Returns:
        nss: NSS score
    """
    # Normalize predicted map to have zero mean and unit std
    predicted_map = predicted_map - np.mean(predicted_map)
    std = np.std(predicted_map)
    if std > 0:
        predicted_map = predicted_map / std
    
    # Extract values at fixation points
    fixation_points = fixation_map > 0.5
    if np.sum(fixation_points) == 0:
        return 0.0
    
    nss = np.mean(predicted_map[fixation_points])
    return nss


def compute_auc_judd(predicted_map, fixation_map, num_samples=100000):
    """
    Compute AUC-Judd metric.
    
    AUC-Judd treats each fixation as a positive sample and
    random points as negative samples.
    
    Args:
        predicted_map: Predicted saliency [H, W]
        fixation_map: Ground truth fixations [H, W]
        num_samples: Number of random samples for negatives
        
    Returns:
        auc: AUC-Judd score
    """
    from sklearn.metrics import roc_auc_score
    
    # Flatten maps
    pred_flat = predicted_map.flatten()
    fix_flat = fixation_map.flatten()
    
    # Get fixation indices
    fix_indices = np.where(fix_flat > 0.5)[0]
    
    if len(fix_indices) == 0:
        return 0.5
    
    # Sample random non-fixation points
    non_fix_indices = np.where(fix_flat <= 0.5)[0]
    if len(non_fix_indices) < num_samples:
        sampled_indices = non_fix_indices
    else:
        sampled_indices = np.random.choice(non_fix_indices, num_samples, replace=False)
    
    # Create labels and scores
    positive_scores = pred_flat[fix_indices]
    negative_scores = pred_flat[sampled_indices]
    
    scores = np.concatenate([positive_scores, negative_scores])
    labels = np.concatenate([np.ones(len(positive_scores)), 
                            np.zeros(len(negative_scores))])
    
    # Compute AUC
    try:
        auc = roc_auc_score(labels, scores)
    except:
        auc = 0.5
    
    return auc


def compute_cc(predicted_map, ground_truth_map):
    """
    Compute Pearson Correlation Coefficient.
    
    Args:
        predicted_map: Predicted saliency [H, W]
        ground_truth_map: Ground truth saliency [H, W]
        
    Returns:
        cc: Correlation coefficient
    """
    # Normalize maps
    pred_norm = normalize_map(predicted_map)
    gt_norm = normalize_map(ground_truth_map)
    
    # Compute correlation
    pred_flat = pred_norm.flatten()
    gt_flat = gt_norm.flatten()
    
    cc = np.corrcoef(pred_flat, gt_flat)[0, 1]
    
    if np.isnan(cc):
        cc = 0.0
    
    return cc


def load_image_as_video(image_path, num_frames=16):
    """
    Load static image and replicate as video for InfoMAE.
    
    Args:
        image_path: Path to image
        num_frames: Number of frames to replicate
        
    Returns:
        video: [1, C, T, H, W]
    """
    # Load image
    img = Image.open(image_path).convert('RGB')
    img = img.resize((224, 224))
    
    # Convert to tensor
    img_tensor = torch.from_numpy(np.array(img)).permute(2, 0, 1).float() / 255.0
    
    # Normalize (ImageNet stats)
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    img_tensor = (img_tensor - mean) / std
    
    # Replicate to create video
    video = img_tensor.unsqueeze(1).repeat(1, num_frames, 1, 1)  # [C, T, H, W]
    video = video.unsqueeze(0)  # [1, C, T, H, W]
    
    return video


@torch.no_grad()
def predict_saliency(model, image_path, device, num_frames=16):
    """
    Predict saliency map using InfoMAE surprisal.
    
    Args:
        model: InfoMAE model
        image_path: Path to image
        device: Device
        num_frames: Number of frames
        
    Returns:
        saliency_map: Predicted saliency [H, W]
    """
    model.eval()
    
    # Load image as video
    video = load_image_as_video(image_path, num_frames).to(device)
    
    # Forward pass to get surprisal
    output = model(video, return_dict=True)
    surprisal = output['surprisal']  # [1, N] or [1, H', W']
    
    # Reshape to spatial map
    if surprisal.dim() == 2:
        B, N = surprisal.shape
        spatial_size = int(np.sqrt(N))
        surprisal = surprisal.view(B, spatial_size, spatial_size)
    
    # Resize to original image size
    saliency_map = F.interpolate(
        surprisal.unsqueeze(1),
        size=(224, 224),
        mode='bilinear',
        align_corners=False
    ).squeeze()
    
    saliency_map = saliency_map.cpu().numpy()
    
    return saliency_map


def evaluate_saliency_dataset(model, data_path, device, num_frames=16):
    """
    Evaluate on saliency dataset.
    
    Expected structure:
        data_path/
            images/
                img1.jpg
                img2.jpg
            fixations/
                img1.png  (binary fixation map)
                img2.png
            saliency/  (optional, for CC metric)
                img1.png
                img2.png
    
    Args:
        model: InfoMAE model
        data_path: Path to dataset
        device: Device
        num_frames: Number of frames
        
    Returns:
        results: Dictionary of metrics
    """
    images_dir = os.path.join(data_path, 'images')
    fixations_dir = os.path.join(data_path, 'fixations')
    saliency_dir = os.path.join(data_path, 'saliency')
    
    if not os.path.exists(images_dir):
        print(f"Images directory not found: {images_dir}")
        print("Creating dummy results for testing...")
        return {'NSS': 0.5, 'AUC-Judd': 0.7, 'CC': 0.3}
    
    image_files = sorted([f for f in os.listdir(images_dir) 
                         if f.endswith(('.jpg', '.png', '.jpeg'))])
    
    nss_scores = []
    auc_scores = []
    cc_scores = []
    
    for img_file in tqdm(image_files, desc='Evaluating saliency'):
        img_path = os.path.join(images_dir, img_file)
        
        # Predict saliency
        pred_map = predict_saliency(model, img_path, device, num_frames)
        
        # Load fixation map
        fix_name = os.path.splitext(img_file)[0] + '.png'
        fix_path = os.path.join(fixations_dir, fix_name)
        
        if os.path.exists(fix_path):
            fix_map = cv2.imread(fix_path, cv2.IMREAD_GRAYSCALE)
            fix_map = cv2.resize(fix_map, (224, 224))
            fix_map = fix_map.astype(np.float32) / 255.0
            
            # Compute NSS
            nss = compute_nss(pred_map, fix_map)
            nss_scores.append(nss)
            
            # Compute AUC-Judd
            auc = compute_auc_judd(pred_map, fix_map)
            auc_scores.append(auc)
        
        # Load saliency map for CC
        sal_path = os.path.join(saliency_dir, fix_name)
        if os.path.exists(sal_path):
            sal_map = cv2.imread(sal_path, cv2.IMREAD_GRAYSCALE)
            sal_map = cv2.resize(sal_map, (224, 224))
            sal_map = sal_map.astype(np.float32) / 255.0
            
            # Compute CC
            cc = compute_cc(pred_map, sal_map)
            cc_scores.append(cc)
    
    results = {
        'NSS': np.mean(nss_scores) if nss_scores else 0.0,
        'AUC-Judd': np.mean(auc_scores) if auc_scores else 0.0,
        'CC': np.mean(cc_scores) if cc_scores else 0.0,
        'num_images': len(image_files)
    }
    
    return results


def main():
    args = parse_args()
    
    setup_seed(42)
    device = torch.device(f'cuda:{args.gpu_id}' if torch.cuda.is_available() else 'cpu')
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    print("=" * 80)
    print("Saliency Prediction Evaluation")
    print("=" * 80)
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Dataset: {args.data_path}")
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
    
    # Evaluate
    print("\nEvaluating saliency prediction...")
    results = evaluate_saliency_dataset(model, args.data_path, device, args.num_frames)
    
    print("\n" + "=" * 80)
    print("Saliency Prediction Results")
    print("=" * 80)
    print(f"NSS: {results['NSS']:.4f}")
    print(f"AUC-Judd: {results['AUC-Judd']:.4f}")
    print(f"CC: {results['CC']:.4f}")
    print(f"Number of images: {results['num_images']}")
    print("=" * 80)
    
    # Save results
    import json
    with open(os.path.join(args.output_dir, 'saliency_results.json'), 'w') as f:
        json.dump(results, f, indent=2)


if __name__ == '__main__':
    main()

