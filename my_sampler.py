import torch
from torch import nn
from torch.utils.data import Dataset
import torch.nn.functional as F
from torchaudio.transforms import MelSpectrogram, AmplitudeToDB, MFCC
import pandas as pd
import os
import hashlib
import random
import pathlib
import matplotlib.pyplot as plt
import numpy as np
import librosa
import lmdb
import msgpack
import msgpack_numpy as m

m.patch() # Патчим msgpack для поддержки numpy

# Один LMDB-env на файл на процесс: train/test могут указывать на один кэш,
# а открывать одну LMDB дважды в процессе не рекомендуется.
_LMDB_ENVS = {}


def open_lmdb(path, map_size):
	key = os.path.abspath(path)
	env = _LMDB_ENVS.get(key)
	if env is None:
		env = lmdb.open(path, map_size=map_size, readonly=False, lock=False)
		_LMDB_ENVS[key] = env
	return env


def plot_spectrogram(spec, title=None, ylabel='freq_bin', aspect='auto', xmax=None):
	fig, axs = plt.subplots(1, 1)
	axs.set_title(title or 'Spectrogram (db)')
	axs.set_ylabel(ylabel)
	axs.set_xlabel('frame')
	im = axs.imshow(spec, origin='lower', aspect=aspect)
	if xmax:
		axs.set_xlim((0, xmax))
	fig.colorbar(im, ax=axs)
	plt.show(block=False)


class RandomSpeedChange:
	def __init__(self, sample_rate):
		self.sample_rate = sample_rate

	def __call__(self, audio_data):
		speed_factor = random.choice([0.9, 0.95, 1.05, 1.1])
		# change speed and resample to original rate
		transformed_audio = librosa.effects.time_stretch(y=audio_data, rate=speed_factor)
		return transformed_audio


class RandomBackgroundNoise:
	def __init__(self, sample_rate, min_snr_db=10, max_snr_db=15):
		self.sample_rate = sample_rate
		self.min_snr_db = min_snr_db
		self.max_snr_db = max_snr_db

	def __call__(self, main_audio, noise_audio):
		# 2. Приводим к ОДНОЙ длине (обрезаем или дополняем нулями более короткий сигнал)
		#  Выравниваем по длине основного трека
		if len(noise_audio) > len(main_audio):
			# Если наложение длиннее - обрезаем его
			noise_audio = noise_audio[:len(main_audio)]
		else:
			# Если наложение короче - дополняем нулями (паузами) до нужной длины
			padding = len(main_audio) - len(noise_audio)
			noise_audio = np.pad(noise_audio, (0, padding), mode='constant')

		# 3. Смешиваем с регулировкой громкости (чтобы не было клиппинга)
		# Можно задать весовые коэффициенты для каждого сигнала
		main_gain = 0.9   # Громкость основного трека (90%)
		noise_gain = 0.1 # Громкость накладываемого трека (10%)
		mixed_audio = (main_gain * main_audio) + (noise_gain * noise_audio)

		# 4. НОРМАЛИЗАЦИЯ: Предотвращаем возможное превышение амплитуды (>1.0 или <-1.0)
		# Это критически важно для сохранения без искажений
		peak = np.max(np.abs(mixed_audio))
		if peak > 1.0:
			mixed_audio = mixed_audio / peak

		return mixed_audio


class YesDataset(Dataset):
	def __init__(self, dataset_type, annotations_file, sound_dir, noise_annotation, noise_dir, lmdb_audio_path, lmdb_noise_path, map_size, sample_rate, sound_len, n_mels, n_mfcc, USE_AGUMENTATION, project, n_fft=2048, hop_length=512, transform=None, target_transform=None, feature='MelSpectrogram'):
		self.dataset_type = dataset_type
		self.sound_labels = pd.read_csv(annotations_file)
		self.sound_dir = sound_dir
		self.noise_files = pd.read_csv(noise_annotation)
		self.noise_dir = noise_dir
		self.lmdb_audio_path = lmdb_audio_path
		self.lmdb_noise_path = lmdb_noise_path
		self.map_size = map_size
		self.transform = transform
		self.target_transform = target_transform
		self.resample_rate = sample_rate
		self.tensor_size = sound_len * sample_rate
		self.USE_AGUMENTATION = USE_AGUMENTATION
		self.n_mfcc = n_mfcc
		self.n_mels = n_mels
		self.n_fft = n_fft
		self.hop_length = hop_length
		self.feature = feature
		self.rate = sample_rate
		self.project = project

		self.audio_env = open_lmdb(self.lmdb_audio_path, map_size)
		self.noise_env = None
		self.noise_paths = None
		self._fill_database()

	def _sound_path(self, i):
		if self.project == "Medley-solos-DB":
			row = self.sound_labels.iloc[i]
			return os.path.join(self.sound_dir, "Medley-solos-DB_" + str(row['subset']) + "-" + str(row['instrument_id']) + "_" + str(row['uuid4']) + ".wav")
		return os.path.join(self.sound_dir, str(self.sound_labels.iloc[i, 0]))

	@staticmethod
	def _cache_key(kind, sound_path):
		# Ключ по абсолютному пути файла, а не по индексу строки CSV.
		# Индексный ключ смешивал аудио train/test, когда оба сплита
		# использовали один LMDB, и ломался при переупорядочивании CSV.
		digest = hashlib.sha1(os.path.abspath(sound_path).encode('utf-8')).hexdigest()
		return (kind + ':' + digest).encode('ascii')

	def _load_if_missing(self, txn, key, sound_path):
		if txn.get(key) is not None:
			return
		sound, sr = librosa.load(sound_path, sr=self.rate, mono=True)
		data = {'sound': sound.astype(np.float32), 'sample_rate': sr, 'source': sound_path}
		txn.put(key, msgpack.packb(data))

	def _read_cached(self, txn, key, sound_path):
		raw = txn.get(key)
		if raw is None:
			raise KeyError(f"Аудио не найдено в LMDB-кэше: {sound_path}")
		return msgpack.unpackb(raw)

	def _ensure_noise_ready(self):
		if self.noise_paths is not None:
			return
		# Supports both legacy 2-column noise CSV and Medley-style metadata CSV
		# with a single `Background noises:` column containing file stems.
		if 'subset' in self.noise_files.columns and 'uuid4' in self.noise_files.columns:
			paths = [os.path.join(self.noise_dir, "Medley-solos-DB_" + str(row['subset']) + "-" + str(row['instrument_id']) + "_" + str(row['uuid4']) + ".wav") for _, row in self.noise_files.iterrows()]
		else:
			col = self.noise_files.columns[0]
			paths = []
			for value in self.noise_files[col].dropna().astype(str):
				value = value.strip()
				if not value or value.lower() == col.strip().lower():
					continue
				if not os.path.splitext(value)[1]:
					value = value + '.wav'
				paths.append(os.path.join(self.noise_dir, value))
		self.noise_paths = paths
		self.noise_env = open_lmdb(self.lmdb_noise_path, self.map_size)
		with self.noise_env.begin(write=True) as txn:
			for sound_path in self.noise_paths:
				self._load_if_missing(txn, self._cache_key('noise', sound_path), sound_path)

	def _fill_database(self):
		if self.project == "Medley-solos-DB":
			self.sound_labels = self.sound_labels[self.sound_labels.iloc[:, 0] == self.dataset_type].reset_index(drop=True)

		with self.audio_env.begin(write=True) as txn:
			for i in range(len(self.sound_labels)):
				sound_path = self._sound_path(i)
				self._load_if_missing(txn, self._cache_key('audio', sound_path), sound_path)

		# Noise cache is only needed when augmentation is enabled.
		if self.USE_AGUMENTATION:
			self._ensure_noise_ready()

	def __len__(self):
		return len(self.sound_labels)

	def __getitem__(self, idx):
		sound_path = self._sound_path(idx)
		with self.audio_env.begin() as txn:
			data = self._read_cached(txn, self._cache_key('audio', sound_path), sound_path)
			sound = np.array(data['sound'], dtype=np.float32, copy=True)

		if self.project == "Medley-solos-DB":
			label = int(self.sound_labels.iloc[idx]['instrument_id'])
		else:
			label = int(self.sound_labels.iloc[idx, 1])

		# source sound agumentation
		if self.USE_AGUMENTATION:
			agumentation = random.choice(['nothing', 'speed', 'noise', 'speed + noise'])
		else:
			agumentation = 'nothing'

		if agumentation == 'speed':
			speed_transform = RandomSpeedChange(self.resample_rate)
			sound = speed_transform(sound)
		elif agumentation == 'noise':
			self._ensure_noise_ready()
			noise_idx = random.randint(0, len(self.noise_paths) - 1)
			noise_path = self.noise_paths[noise_idx]
			with self.noise_env.begin() as txn:
				noise = self._read_cached(txn, self._cache_key('noise', noise_path), noise_path)['sound']
			noise_transform = RandomBackgroundNoise(self.resample_rate)
			sound = noise_transform(sound, noise)
		elif agumentation == 'speed + noise':
			speed_transform = RandomSpeedChange(self.resample_rate)
			sound = speed_transform(sound)
			self._ensure_noise_ready()
			noise_idx = random.randint(0, len(self.noise_paths) - 1)
			noise_path = self.noise_paths[noise_idx]
			with self.noise_env.begin() as txn:
				noise = self._read_cached(txn, self._cache_key('noise', noise_path), noise_path)['sound']
			noise_transform = RandomBackgroundNoise(self.resample_rate)
			sound = noise_transform(sound, noise)

		# apply lenght
		sound = torch.as_tensor(sound, dtype=torch.float32)
		if sound.size(0) < self.tensor_size:
			sound = F.pad(sound, (0, self.tensor_size - sound.size(0)))
		elif sound.size(0) > self.tensor_size:
			sound = sound[:self.tensor_size]

		# convert to spectrogram
		sound = sound.unsqueeze(0)

		if self.feature == 'MelSpectrogram':
			mspectre = MelSpectrogram(sample_rate=self.resample_rate, n_fft=self.n_fft, hop_length=self.hop_length, center=True, pad_mode="reflect", power=2.0, norm='slaney', n_mels=self.n_mels, mel_scale="htk")
			decibel = AmplitudeToDB(top_db=80)
			return_feature = decibel(mspectre(sound))
		elif self.feature == 'MFCC':
			mfcc_transform = MFCC(sample_rate=self.resample_rate, n_mfcc=self.n_mfcc, melkwargs={"n_fft": self.n_fft, "n_mels": self.n_mels, "hop_length": self.hop_length, "mel_scale": "htk"})
			return_feature = mfcc_transform(sound)
		else:
			raise ValueError(f"Unsupported feature: {self.feature}")

		pad_amount = 1024 - return_feature.size(dim=2)
		if pad_amount > 0:
			return_feature = F.pad(return_feature, (0, pad_amount))
		elif pad_amount < 0:
			return_feature = return_feature[..., :1024]

		if self.transform:
			return_feature = self.transform(return_feature)
		return return_feature, label
