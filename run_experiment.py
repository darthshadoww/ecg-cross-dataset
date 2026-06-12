import os
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from tqdm import tqdm
import torchvision.models as models
from sklearn.metrics import roc_auc_score, f1_score, accuracy_score

# Import actual project modules
from data.loaders import make_loaders
from models.backbones import InceptionTime1D
from training.trainer import train_epoch
from evaluation.threshold import find_optimal_thresholds

# Simple 2D Wrapper for ResNet
class ResNet2D(nn.Module):
    def __init__(self, num_classes=5):
        super().__init__()
        self.backbone = models.resnet18(weights=None)
        # Modify input channels to 12 (for 12-lead CWT)
        self.backbone.conv1 = nn.Conv2d(12, 64, kernel_size=(7, 7), stride=(2, 2), padding=(3, 3), bias=False)
        self.backbone.fc = nn.Linear(self.backbone.fc.in_features, num_classes)

    def forward(self, x):
        return self.backbone(x)

# Quick on-the-fly pseudo-CWT transform for 1D -> 2D (to avoid needing pre-saved CWT files for this quick test)
def apply_pseudo_cwt(x_1d, size=224):
    batch_size, channels, seq_len = x_1d.shape
    # Resize 1D sequence to match 224x224 shape requirements via interpolation
    x_1d = torch.nn.functional.interpolate(x_1d.unsqueeze(2), size=(size, size), mode='bilinear', align_corners=False)
    return x_1d.squeeze(2)

def get_predictions(model, loader, device, is_2d=False):
    model.eval()
    all_preds, all_targets = [], []
    with torch.no_grad():
        for batch in loader:
            xb, yb = batch[0].to(device), batch[1].to(device)
            if is_2d:
                xb = apply_pseudo_cwt(xb)
            logits = model(xb)
            probs = torch.sigmoid(logits)
            all_preds.append(probs.cpu().numpy())
            all_targets.append(yb.cpu().numpy())
    return np.concatenate(all_preds), np.concatenate(all_targets)

def train_model(model, train_loader, val_loader, epochs, device, classes, is_2d=False):
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    scaler = torch.amp.GradScaler('cuda') if torch.cuda.is_available() else None

    for ep in range(1, epochs + 1):
        model.train()
        total_loss = 0
        for batch in tqdm(train_loader, desc=f"Ep {ep}", leave=False):
            xb, yb = batch[0].to(device), batch[1].to(device)
            if is_2d:
                xb = apply_pseudo_cwt(xb)
            
            optimizer.zero_grad()
            with torch.amp.autocast('cuda', enabled=(scaler is not None)):
                logits = model(xb)
                loss = criterion(logits, yb)
            
            if scaler:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()
            total_loss += loss.item()
        print(f"Epoch {ep} Loss: {total_loss / len(train_loader):.4f}")

    val_probs, val_true = get_predictions(model, val_loader, device, is_2d)
    val_probs = np.nan_to_num(val_probs)
    val_true = np.nan_to_num(val_true)
    optimal_t = find_optimal_thresholds(val_true, val_probs, num_classes=len(classes))
    return optimal_t

def expected_calibration_error(y_true, y_prob, bins=10):
    ece = 0.0
    for c in range(y_true.shape[1]):
        bin_boundaries = np.linspace(0, 1, bins + 1)
        bin_lowers = bin_boundaries[:-1]
        bin_uppers = bin_boundaries[1:]
        for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
            in_bin = (y_prob[:, c] > bin_lower) & (y_prob[:, c] <= bin_upper)
            prop_in_bin = in_bin.mean()
            if prop_in_bin > 0:
                accuracy_in_bin = y_true[in_bin, c].mean()
                avg_confidence_in_bin = y_prob[in_bin, c].mean()
                ece += np.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin
    return ece / y_true.shape[1]

def run_experiment():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    n_folds = 5
    epochs = 3

    ptb_cv_dir = "/content/local_data/ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3/cv"
    ptb_npy_dir = "/content/local_data/ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3/npy"
    china_cv_dir = "/content/local_data/ecg_arrhythmia_dataset/cv"
    china_npy_dir = "/content/local_data/ecg_arrhythmia_dataset/npy"

    print("Initializing Cross-Dataset ECG Pipeline (PTB-XL -> China Dataset)...")

    all_thresh_1d = []
    all_thresh_2d = []

    # Only create one model of each type and train them across folds, or re-initialize. We'll re-initialize per fold to follow standard CV, but aggregate thresholds.
    model_1d = None
    model_2d = None
    
    for fold in range(1, n_folds + 1):
        print(f"\n--- Fold {fold}/{n_folds} [PTB-XL] ---")
        try:
            train_loader, val_loader, test_loader, classes = make_loaders(
                cv_dir=ptb_cv_dir, npy_dir=ptb_npy_dir, fold=fold, batch_size=64, num_workers=2, sr=500, normalize=True
            )
        except Exception as e:
            print(f"Warning: Could not load PTB-XL data. Error: {e}")
            return

        print("\nTraining InceptionTime1D (1D Model) ...")
        model_1d = InceptionTime1D(num_classes=len(classes)).to(device)
        thresh_1d = train_model(model_1d, train_loader, val_loader, epochs, device, classes, is_2d=False)
        all_thresh_1d.append(thresh_1d)

        print("\nTraining ResNet2D (2D CWT Model) ...")
        model_2d = ResNet2D(num_classes=len(classes)).to(device)
        thresh_2d = train_model(model_2d, train_loader, val_loader, epochs, device, classes, is_2d=True)
        all_thresh_2d.append(thresh_2d)

    print("\n====================================================")
    print("Cross-Dataset Evaluation: China 12-Lead ECG Dataset")
    print("====================================================")
    
    avg_thresh_1d = np.mean(all_thresh_1d, axis=0)
    avg_thresh_2d = np.mean(all_thresh_2d, axis=0)
    
    try:
        _, _, china_test_loader, china_classes = make_loaders(
            cv_dir=china_cv_dir, npy_dir=china_npy_dir, fold=1, batch_size=64, num_workers=2, sr=500, normalize=True
        )
    except Exception as e:
        print(f"Warning: Could not load China data. Error: {e}")
        return

    def evaluate_model(model, thresh, is_2d):
        probs, true = get_predictions(model, china_test_loader, device, is_2d)
        probs = np.nan_to_num(probs)
        true = np.nan_to_num(true)
        min_classes = min(probs.shape[1], len(thresh))
        probs, true, thresh_matched = probs[:, :min_classes], true[:, :min_classes], thresh[:min_classes]
        
        preds = (probs >= thresh_matched).astype(int)
        auc = roc_auc_score(true, probs, average='macro')
        f1 = f1_score(true, preds, average='macro', zero_division=0)
        acc = accuracy_score(true, preds)
        ece = expected_calibration_error(true, probs)
        return auc, f1, acc, ece

    auc_1d, f1_1d, acc_1d, ece_1d = evaluate_model(model_1d, avg_thresh_1d, is_2d=False)
    auc_2d, f1_2d, acc_2d, ece_2d = evaluate_model(model_2d, avg_thresh_2d, is_2d=True)

    print(f"\n| {'Metric':<20} | {'InceptionTime1D':<15} | {'ResNet2D (CWT)':<15} |")
    print(f"|{'-'*22}|{'-'*17}|{'-'*17}|")
    print(f"| {'Macro AUROC':<20} | {auc_1d:<15.4f} | {auc_2d:<15.4f} |")
    print(f"| {'Macro F1':<20} | {f1_1d:<15.4f} | {f1_2d:<15.4f} |")
    print(f"| {'Subset Accuracy':<20} | {acc_1d:<15.4f} | {acc_2d:<15.4f} |")
    print(f"| {'ECE':<20} | {ece_1d:<15.4f} | {ece_2d:<15.4f} |\n")

if __name__ == '__main__':
    run_experiment()
