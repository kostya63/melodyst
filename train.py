import os
import random
import time

import numpy as np
import pandas as pd
import torch
from pytorch_metric_learning import distances, losses, miners, reducers, regularizers
from torch.utils.data import DataLoader, random_split

import my_net as mn
import my_sampler as ms

# -- Константы для работы кастомного датасета по фрагментам песен
# PROJECT = 'melodyst'
# ANNOTATIONS_FILE = '/mnt/sdb1/projects/dl3/data/melodyst/train/labels.csv'
# SOUND_DIR = '/mnt/sdb1/projects/dl3/data/melodyst/train'
# NOISE_ANNOTATION = '/mnt/sdb1/projects/dl3/data/noise/free-sound/ANNOTATIONS'
# NOISE_DIR = '/mnt/sdb1/projects/dl3/data/noise/free-sound'
# LMDB_AUDIO_PATH = '/mnt/sdb1/projects/dl3/data/melodyst/cache/train_audio_cache.lmdb'
# LMDB_NOISE_PATH = '/mnt/sdb1/projects/dl3/data/cache/noise_cache.lmdb'
# MAP_SIZE = 53687091200

# -- Константы для работы кастомного датасета по 8instruments
PROJECT = 'Medley-solos-DB'
ANNOTATIONS_FILE = '/mnt/sdb1/datasets/8instruments/Medley-solos-DB_metadata.csv'
SOUND_DIR = '/mnt/sdb1/datasets/8instruments/Medley-solos-DB'
NOISE_ANNOTATION = '/mnt/sdb1/datasets/noise/free-sound/ANNOTATIONS'
NOISE_DIR = '/mnt/sdb1/datasets/noise/free-sound'
LMDB_AUDIO_PATH = '/mnt/sdb1/datasets/8instruments/cache/train_audio_cache.lmdb'
LMDB_NOISE_PATH = '/mnt/sdb1/datasets/cache/noise_cache.lmdb'
MAP_SIZE = 53687091200
# ------------------------------------------

batch_size = 18
learning_rate = 0.000001
scheduler_step_size = 25
scheduler_gamma = 0.5
use_scheduling = True

# for triangle learning scheduling
min_lr = 0.000001
max_lr = 0.00001
step_size_up = 135
w_decay = 1e-7
test_batch_size = 6
saved_epoch = 30
epochs = 15
FIRST_RUN = True
saved_path = "melodyst-w5-emb1024-15.pth"
path = "melodyst-w5-emb1024-15.pth"
knear = 4

inner_dim = 2048
embedding_dim = 1024
sound_len = 1  # Medley-solos-DB clips are ~1s; 20s pads ~95% with silence
target_tensor_size = 544

n_mels = 128
n_mfcc = 32
resample_rate = 24000
n_fft = 2048
hop_length = 512

w_factor = 2
L1 = int(8 * w_factor)
L2 = int(32 * w_factor)
L3 = int(128 * w_factor)
L4 = int(512 * w_factor)
L5 = int(1024 * w_factor)

MEDLEY_CLASSES = [
    "clarinet",
    "distorted electric guitar",
    "female singer",
    "flute",
    "piano",
    "tenor saxophone",
    "trumpet",
    "violin",
]


def set_seed(seed=0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def count_parameters(model):
    total_params = 0
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        params = parameter.numel()
        total_params += params
        print(f"{name}\t{params}")
    print(f"Total Trainable Params: {total_params}")
    return total_params


def train_epoch(model, device, dataloader, optimizer, loss_fn, miner):
    train_loss = 0.0
    n_batches = 0

    model.train()
    for X, y in dataloader:
        X = X.to(device)
        y = y.to(device)

        optimizer.zero_grad(set_to_none=True)
        embeddings = model(X)
        pairs = miner(embeddings, y)
        loss = loss_fn(embeddings, y, pairs)

        loss.backward()
        optimizer.step()

        train_loss += loss.item()
        n_batches += 1

    return train_loss / max(n_batches, 1)


@torch.no_grad()
def collect_embeddings(model, device, dataloader):
    model.eval()
    all_embeddings = []
    all_labels = []
    for X, y in dataloader:
        X = X.to(device)
        embeddings = model(X)
        all_embeddings.append(embeddings.detach().cpu().to(torch.float32))
        all_labels.append(y.detach().cpu().long())
    if not all_embeddings:
        return torch.empty((0, embedding_dim), dtype=torch.float32), torch.empty((0,), dtype=torch.long)
    return torch.cat(all_embeddings, dim=0), torch.cat(all_labels, dim=0)


@torch.no_grad()
def evaluate_loss(model, device, dataloader, loss_fn, miner):
    model.eval()
    total_loss = 0.0
    n_batches = 0
    for X, y in dataloader:
        X = X.to(device)
        y = y.to(device)
        embeddings = model(X)
        pairs = miner(embeddings, y)
        loss = loss_fn(embeddings, y, pairs)
        total_loss += loss.item()
        n_batches += 1
    return total_loss / max(n_batches, 1)


def knn_predict(gallery_embeddings, gallery_labels, query_embeddings, k):
    if gallery_embeddings.numel() == 0 or query_embeddings.numel() == 0:
        return torch.empty((0,), dtype=torch.long)
    k = min(k, gallery_embeddings.size(0))
    preds = []
    # Chunked to keep memory bounded on large test sets.
    for start in range(0, query_embeddings.size(0), 256):
        chunk = query_embeddings[start:start + 256]
        distances = torch.cdist(chunk, gallery_embeddings, p=2)
        nearest = distances.topk(k, largest=False).indices
        nearest_labels = gallery_labels[nearest]
        # majority vote per query
        chunk_preds = []
        for row in nearest_labels:
            counts = torch.bincount(row)
            chunk_preds.append(torch.argmax(counts))
        preds.append(torch.stack(chunk_preds))
    return torch.cat(preds, dim=0)


def knn_accuracy(gallery_embeddings, gallery_labels, query_embeddings, query_labels, k):
    preds = knn_predict(gallery_embeddings, gallery_labels, query_embeddings, k)
    if preds.numel() == 0:
        return 0.0
    return (preds == query_labels).float().mean().item()


def per_class_accuracy(preds, labels, n_classes):
    stats = []
    for cls in range(n_classes):
        mask = labels == cls
        total = int(mask.sum().item())
        correct = int((preds[mask] == labels[mask]).sum().item()) if total else 0
        acc = (correct / total) if total else 0.0
        stats.append((cls, correct, total, acc))
    return stats


def print_per_class(stats, class_names=None):
    for cls, correct, total, acc in stats:
        name = class_names[cls] if class_names and cls < len(class_names) else str(cls)
        print(f"  [{cls}] {name}: {correct}/{total} ({acc:.2%})")


def make_dataloaders():
    train_dataset = ms.YesDataset(
        dataset_type='training',
        annotations_file=ANNOTATIONS_FILE,
        sound_dir=SOUND_DIR,
        noise_annotation=NOISE_ANNOTATION,
        noise_dir=NOISE_DIR,
        lmdb_audio_path=LMDB_AUDIO_PATH,
        lmdb_noise_path=LMDB_NOISE_PATH,
        map_size=MAP_SIZE,
        sample_rate=resample_rate,
        sound_len=sound_len,
        n_mels=n_mels,
        n_mfcc=n_mfcc,
        USE_AGUMENTATION=False,
        project=PROJECT,
    )

    test_dataset = ms.YesDataset(
        dataset_type='test',
        annotations_file=ANNOTATIONS_FILE,
        sound_dir=SOUND_DIR,
        noise_annotation=NOISE_ANNOTATION,
        noise_dir=NOISE_DIR,
        lmdb_audio_path=LMDB_AUDIO_PATH,
        lmdb_noise_path=LMDB_NOISE_PATH,
        map_size=MAP_SIZE,
        sample_rate=resample_rate,
        sound_len=sound_len,
        n_mels=n_mels,
        n_mfcc=n_mfcc,
        USE_AGUMENTATION=False,
        project=PROJECT,
    )

    m = len(train_dataset)
    val_size = int(m * 0.2)
    train_size = m - val_size
    split_generator = torch.Generator().manual_seed(0)
    train_data, val_data = random_split(train_dataset, [train_size, val_size], generator=split_generator)

    train_dataloader = DataLoader(train_data, batch_size=batch_size, shuffle=True, drop_last=True)
    val_dataloader = DataLoader(val_data, batch_size=test_batch_size, shuffle=False)
    gallery_dataloader = DataLoader(train_data, batch_size=test_batch_size, shuffle=False)
    test_dataloader = DataLoader(test_dataset, batch_size=test_batch_size, shuffle=False)
    return train_dataloader, val_dataloader, gallery_dataloader, test_dataloader


def build_model(device):
    model = mn.wrn_nn(L1=L1, L2=L2, L3=L3, L4=L4, L5=L5, inner_dim=inner_dim, embedding_dim=embedding_dim)
    return model.to(device)


def main():
    set_seed(0)
    torch.set_float32_matmul_precision('high')

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using {device} device")

    train_dataloader, val_dataloader, gallery_dataloader, test_dataloader = make_dataloaders()
    print('train batches:', len(train_dataloader))

    model = build_model(device)
    count_parameters(model)

    distance = distances.LpDistance(p=2, power=1, normalize_embeddings=False)
    reducer = reducers.MeanReducer()
    regularizer = regularizers.LpRegularizer()
    loss_fn = losses.TripletMarginLoss(margin=0.2, distance=distance, reducer=reducer, embedding_regularizer=regularizer).to(device)
    miner = miners.TripletMarginMiner(margin=0.2, distance=distance, type_of_triplets="semihard")
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=w_decay)

    scheduler = None
    if use_scheduling:
        scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[10, 20], gamma=0.1)

    start_epoch = 0
    if not FIRST_RUN:
        checkpoint = torch.load(saved_path, map_location='cpu', weights_only=False)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        if scheduler is not None and checkpoint.get('lr') is not None:
            scheduler.load_state_dict(checkpoint['lr'])
        start_epoch = checkpoint.get('epochs', 0)

    print(f"Lets get ready for the rumble with {epochs - start_epoch} epochs!")

    for t in range(start_epoch, epochs):
        train_loss = train_epoch(model=model, device=device, dataloader=train_dataloader, optimizer=optimizer, loss_fn=loss_fn, miner=miner)

        gallery_embeddings, gallery_labels = collect_embeddings(model, device, gallery_dataloader)
        val_embeddings, val_labels = collect_embeddings(model, device, val_dataloader)
        val_loss = evaluate_loss(model, device, val_dataloader, loss_fn, miner)
        val_accuracy = knn_accuracy(gallery_embeddings, gallery_labels, val_embeddings, val_labels, knear)

        print(
            f"\n EPOCH {t + 1}/{epochs} \t train loss {train_loss:.6f} \t "
            f"val loss {val_loss:.6f} \t val knn@{knear} {val_accuracy:.4f}"
        )

        if scheduler is not None:
            scheduler.step()

    print("Done!")

    # Final evaluation on held-out test split using train split as gallery.
    gallery_embeddings, gallery_labels = collect_embeddings(model, device, gallery_dataloader)
    test_embeddings, test_labels = collect_embeddings(model, device, test_dataloader)
    test_preds = knn_predict(gallery_embeddings, gallery_labels, test_embeddings, knear)
    test_accuracy = (test_preds == test_labels).float().mean().item() if test_preds.numel() else 0.0
    print(f"Test knn@{knear} accuracy: {test_accuracy:.4f} ({int((test_preds == test_labels).sum())}/{len(test_labels)})")
    print("Per-class test accuracy:")
    print_per_class(per_class_accuracy(test_preds, test_labels, len(MEDLEY_CLASSES)), MEDLEY_CLASSES)

    torch.save({
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'epochs': epochs,
        'lr': scheduler.state_dict() if scheduler is not None else None,
        'config': {
            'project': PROJECT,
            'sound_len': sound_len,
            'sample_rate': resample_rate,
            'n_mels': n_mels,
            'n_fft': n_fft,
            'hop_length': hop_length,
            'embedding_dim': embedding_dim,
            'inner_dim': inner_dim,
            'w_factor': w_factor,
            'knear': knear,
        },
    }, path)

    print(f"Saved PyTorch Model State to  {path}")


if __name__ == '__main__':
    main()
