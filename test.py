import os
import pandas as pd
import torch
from torch.utils.data import DataLoader
from sklearn.manifold import TSNE
import plotly.express as px

import my_net as mn
import my_sampler as ms

# ------------------------------------------
ANNOTATIONS_FILE = '/mnt/sdb1/datasets/8instruments/Medley-solos-DB_metadata.csv'
SOUND_DIR = '/mnt/sdb1/datasets/8instruments/Medley-solos-DB'
NOISE_ANNOTATION = '/mnt/sdb1/datasets/noise/free-sound/ANNOTATIONS'
NOISE_DIR = '/mnt/sdb1/datasets/noise/free-sound'
LMDB_AUDIO_PATH = '/mnt/sdb1/datasets/8instruments/cache/test_audio_cache.lmdb'
LMDB_NOISE_PATH = '/mnt/sdb1/datasets/cache/noise_cache.lmdb'
MAP_SIZE = 53687091200

batch_size = 1
path = "melodyst-w5-emb1024-15.pth"
inner_dim = 2048
embedding_dim = 1024
sound_len = 1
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

classes = [
    "clarinet",
    "distorted electric guitar",
    "female singer",
    "flute",
    "piano",
    "tenor saxophone",
    "trumpet",
    "violin",
]


def main():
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
        project='Medley-solos-DB',
        n_fft=n_fft,
        hop_length=hop_length,
    )

    test_loader = DataLoader(test_dataset, batch_size=batch_size)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using {device} device")

    model = mn.wrn_nn(L1=L1, L2=L2, L3=L3, L4=L4, L5=L5, inner_dim=inner_dim, embedding_dim=embedding_dim).to(device)
    checkpoint = torch.load(path, map_location='cpu', weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    encoded_samples = []
    for a, b in test_loader:
        a = a.to(device)
        with torch.no_grad():
            encoded_img = model(a)
        encoded_img = encoded_img.flatten().cpu().numpy()
        encoded_sample = {f"Enc. Variable {i}": enc for i, enc in enumerate(encoded_img)}
        label = int(b.item()) if torch.is_tensor(b) else int(b)
        encoded_sample['label'] = classes[label] if label < len(classes) else str(label)
        encoded_samples.append(encoded_sample)

    encoded_samples = pd.DataFrame(encoded_samples)
    tsne = TSNE(n_components=2, init='pca', learning_rate='auto')
    tsne_results = tsne.fit_transform(encoded_samples.drop(['label'], axis=1))
    fig = px.scatter(tsne_results, x=0, y=1, color=encoded_samples.label.astype(str), labels={'0': 'tsne-2d-one', '1': 'tsne-2d-two'})
    fig.show()


if __name__ == '__main__':
    main()
