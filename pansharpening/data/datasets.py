from __future__ import annotations
from pathlib import Path
import torch
import torch.utils.data as data
from torch.utils.data import Dataset
import h5py
import numpy as np
import scipy.io as sio
from engine.runtime import public_path

import os
DATA_ROOT = Path(os.environ.get('PAN_DATA_ROOT', './data')).expanduser()

def dataset_path(relative, *alternatives):
    candidates = [DATA_ROOT / name for name in (relative, *alternatives)]
    return next((path for path in candidates if path.exists()), candidates[0])

DATASETS = {
    'QB': {
        'bands': 4,
        'train': dataset_path('qb/train.mat', 'train_qb.h5'),
        'validation': dataset_path('qb/validation.h5', 'validation_qb.h5'),
        'test': dataset_path('qb/test.h5', 'test_qb_multiExm.h5'),
        'full': dataset_path('qb/full.mat', 'test_qb_dual_final.mat', 'test_qb_dual_final.h5', 'test_qb_full.h5'),
        'sensor': 'QB',
        'skip_first': 8,
    },
    'GF': {
        'bands': 4,
        'train': dataset_path('gf/train.mat', 'train_gf.mat'),
        'validation': dataset_path('gf/validation.mat', 'validation_gf.mat'),
        'test': dataset_path('gf/test.mat', 'TestData_GF.mat'),
        'full': dataset_path('gf/full', 'gf_full/test_gf2_full', 'test_gf2_full'),
        'sensor': 'GF2',
        'skip_first': 0,
    },
    'WV3': {
        'bands': 8,
        'train': dataset_path('train.h5', 'wv3/train.h5'),
        'validation': dataset_path('valid.h5', 'wv3/validation.h5'),
        'test': dataset_path('test1_mulExm1258.mat', 'wv3/test.mat'),
        'full': dataset_path('test1_mulExm_OrigScale.mat', 'wv3/full.mat'),
        'sensor': 'WV3',
        'skip_first': 0,
    },
    'WV2': {
        'bands': 8,
        'test': dataset_path('wv2/test.h5', 'test_wv2_multiExm1.h5'),
    },
}

class Dataset_Pro_h5(data.Dataset):

    def __init__(self, file_path, *, patch_lr=0, divisor=None, raw_dn_range=None):
        super(Dataset_Pro_h5, self).__init__()
        file_path = Path(file_path).expanduser()
        if not file_path.is_file():
            raise FileNotFoundError(
                f'Dataset file not found: {file_path}. Set --train_data_path and '
                '--valid_data_path, or set PAN_DATA_ROOT to the dataset root.'
            )
        if h5py.is_hdf5(file_path):
            with h5py.File(file_path, 'r') as source:
                arrays = {'gt': source['gt'][...], 'ms': source['ms'][...], 'lms': source['lms'][...], 'pan': source['pan'][...]}
        else:
            source = sio.loadmat(file_path)
            arrays = {'gt': source['gt'], 'ms': source['ms'], 'lms': source['lms'], 'pan': source['pan']}
        arrays = _normalize_pansharpening_arrays(arrays, file_path, divisor=divisor, raw_dn_range=raw_dn_range)
        self.gt = torch.from_numpy(_to_nchw(arrays['gt']))
        self.ms = torch.from_numpy(_to_nchw(arrays['ms']))
        self.lms = torch.from_numpy(_to_nchw(arrays['lms']))
        self.pan = torch.from_numpy(_to_pan_nchw(arrays['pan']))
        self.patch_lr = int(patch_lr)
        if self.patch_lr < 0:
            raise ValueError('patch_lr must be nonnegative')
        if self.gt.shape != self.lms.shape or self.gt.shape[0] != self.pan.shape[0] or self.gt.shape[-2:] != self.pan.shape[-2:]:
            raise ValueError('GT, LMS and PAN batch/spatial dimensions must match')
        if self.ms.shape[:2] != self.gt.shape[:2]:
            raise ValueError('MS and GT batch/band counts must match')
        h, w = self.ms.shape[-2:]
        hh, ww = self.gt.shape[-2:]
        if hh % h or ww % w or hh // h != ww // w:
            raise ValueError('MS-to-GT scale must be one positive integer ratio')
        self.ratio = hh // h
        if self.patch_lr > min(h, w):
            raise ValueError('patch_lr exceeds native MS dimensions; use --patch-lr 0 for pre-cropped patches')

    def __getitem__(self, index):
        gt, ms, lms, pan = (x[index].float() for x in (self.gt, self.ms, self.lms, self.pan))
        if not self.patch_lr:
            return gt, ms, lms, pan
        height, width = ms.shape[-2:]
        top = int(torch.randint(height - self.patch_lr + 1, ()).item())
        left = int(torch.randint(width - self.patch_lr + 1, ()).item())
        high, high_top, high_left = self.patch_lr * self.ratio, top * self.ratio, left * self.ratio
        return (gt[:, high_top:high_top + high, high_left:high_left + high],
                ms[:, top:top + self.patch_lr, left:left + self.patch_lr],
                lms[:, high_top:high_top + high, high_left:high_left + high],
                pan[:, high_top:high_top + high, high_left:high_left + high])

    def __len__(self):
        return self.gt.shape[0]

def _to_nchw(array):
    if array.ndim != 4:
        raise ValueError('Expected a 4D array, got shape {}'.format(array.shape))
    if array.shape[1] not in (1, 4, 8) and array.shape[-1] in (1, 4, 8):
        array = np.transpose(array, (0, 3, 1, 2))
    return np.ascontiguousarray(array)

def _to_pan_nchw(array):
    if array.ndim == 3:
        array = np.expand_dims(array, axis=1)
    elif array.ndim == 4 and array.shape[-1] == 1 and (array.shape[1] != 1):
        array = np.transpose(array, (0, 3, 1, 2))
    elif array.ndim != 4:
        raise ValueError('Expected a 3D or 4D PAN array, got shape {}'.format(array.shape))
    return np.ascontiguousarray(array)

def _normalize_pansharpening_arrays(arrays, file_path, *, divisor=None, raw_dn_range=None):
    converted = {name: np.asarray(array, dtype=np.float32) for name, array in arrays.items()}
    extrema = [(float(np.nanmin(array)), float(np.nanmax(array))) for array in converted.values()]
    if not all((np.isfinite(low) and np.isfinite(high) for low, high in extrema)):
        raise ValueError('{} contains NaN or Inf values.'.format(public_path(file_path)))
    max_abs = max((max(abs(low), abs(high)) for low, high in extrema))
    if divisor is not None:
        if not np.isfinite(divisor) or divisor <= 0:
            raise ValueError('divisor must be finite and positive')
        scale = float(divisor)
        source_scale = f'explicit ABFnet-compatible divisor {scale:g}'
    elif max_abs <= 1.5:
        scale = 1.0
        source_scale = 'already unit-normalized'
    elif raw_dn_range is not None:
        scale = float(raw_dn_range)
        if not np.isfinite(scale) or scale <= 0 or max_abs > 1.5 * scale:
            raise ValueError(f'Unexpected raw sensor range for {file_path}: {max_abs}')
        source_scale = f'raw sensor DN divided by {scale:g}'
    elif max_abs <= 2047.0 * 1.5:
        scale = 2047.0
        source_scale = 'raw 11-bit DN with possible interpolation overshoot (divided by 2047)'
    else:
        raise ValueError('Unsupported value range in {}: absolute maximum {:.6g}. Expected unit-normalized values or 11-bit DN values with bounded interpolation overshoot.'.format(public_path(file_path), max_abs))
    print('===> {}: {}'.format(public_path(file_path), source_scale))
    return {name: array / scale for name, array in converted.items()}

def normalise(array: np.ndarray, data_range: float) -> np.ndarray:
    array = np.asarray(array, dtype=np.float32)
    return array / data_range if array.size and np.nanmax(np.abs(array)) > 1.5 else array

def to_chw(array: np.ndarray, is_pan: bool=False) -> np.ndarray:
    array = np.asarray(array, dtype=np.float32)
    if is_pan:
        if array.ndim == 2:
            return array[None]
        if array.ndim == 3 and array.shape[0] == 1:
            return array
        if array.ndim == 3 and array.shape[-1] == 1:
            return array.transpose(2, 0, 1)
        raise ValueError(f'PAN must be HW, 1HW, or HW1; got {array.shape}.')
    if array.ndim != 3:
        raise ValueError(f'MS must be CHW or HWC; got {array.shape}.')
    return array if array.shape[0] in (4, 8) else array.transpose(2, 0, 1)

def pan_sample_axis(shape: tuple[int, ...]) -> int:
    candidates = [(size, axis) for axis, size in enumerate(shape) if size != 1]
    if len(candidates) < 3:
        raise ValueError(f'Cannot infer the sample axis from PAN shape {shape}.')
    return min(candidates)[1]

def matching_sample_axis(shape: tuple[int, ...], sample_count: int, key: str) -> int:
    matches = [axis for axis, size in enumerate(shape) if size == sample_count]
    if len(matches) != 1:
        raise ValueError(f'Cannot uniquely locate the sample axis for {key} with shape {shape}.')
    return matches[0]

def interp23tap(image: np.ndarray, ratio: int) -> np.ndarray:
    from scipy import ndimage
    if 2 ** round(np.log2(ratio)) != ratio:
        raise ValueError('Only power-of-two MS-to-PAN ratios are supported.')
    bands, height, width = image.shape
    cdf23 = 2 * np.array([0.5, 0.305334091185, 0, -0.072698593239, 0, 0.021809577942, 0, -0.005192756653, 0, 0.000807762146, 0, -6.0081482e-05])
    kernel = np.insert(cdf23, 0, cdf23[::-1][:-1])
    first = True
    for level in range(1, int(np.log2(ratio)) + 1):
        output = np.zeros((bands, 2 ** level * height, 2 ** level * width), dtype=image.dtype)
        output[:, 1::2, 1::2] = image if first else 0
        if not first:
            output[:, 0::2, 0::2] = image
        first = False
        for band in range(bands):
            output[band] = ndimage.correlate(output[band], kernel[:, None], mode='wrap')
            output[band] = ndimage.correlate(output[band], kernel[None, :], mode='wrap')
        image = output
    return image

class FullResolutionDataset(Dataset):

    def __init__(self, path: str | Path, skip_first: int | None, data_range: float | None):
        self.path = Path(path).expanduser()
        self.hdf5 = False
        self.handle = None
        self.arrays = None
        self.sample_files: list[Path] | None = None
        if self.path.is_dir():
            self.sample_files = sorted(self.path.glob('*.mat'))
            if not self.sample_files:
                raise FileNotFoundError(f'No .mat files found in {public_path(self.path)}.')
            sample = sio.loadmat(self.sample_files[0])
            if not {'lms', 'pan'}.issubset(sample):
                raise KeyError('Each directory sample must contain lms and pan arrays.')
            self.format = 'mat_directory'
            self.ms_shape = tuple(sample['lms'].shape)
            self.lrms_shape = tuple(sample['ms'].shape) if 'ms' in sample else self.ms_shape
            self.pan_shape = tuple(sample['pan'].shape)
            self.total_length = len(self.sample_files)
            self.data_range = float(data_range) if data_range is not None else 2047.0
        else:
            self.hdf5 = h5py.is_hdf5(self.path)
            if self.hdf5:
                with h5py.File(self.path, 'r') as source:
                    keys = set(source.keys())
                    if {'HRMSS', 'FPANS'}.issubset(keys):
                        self.format = 'author'
                        self.ms_shape = tuple(source['HRMSS'].shape)
                        self.lrms_shape = self.ms_shape
                        self.pan_shape = tuple(source['FPANS'].shape)
                        self.total_length = self.pan_shape[0]
                    elif {'lms', 'pan'}.issubset(keys) or {'LMS', 'PAN'}.issubset(keys):
                        self.format = 'dual'
                        self.lms_key = 'lms' if 'lms' in keys else 'LMS'
                        self.pan_key = 'pan' if 'pan' in keys else 'PAN'
                        self.lrms_key = next((key for key in ('ms', 'MS') if key in keys), None)
                        self.ms_shape = tuple(source[self.lms_key].shape)
                        self.lrms_shape = tuple(source[self.lrms_key].shape) if self.lrms_key else self.ms_shape
                        self.pan_shape = tuple(source[self.pan_key].shape)
                        self.pan_axis = pan_sample_axis(self.pan_shape)
                        self.total_length = self.pan_shape[self.pan_axis]
                        self.ms_axis = matching_sample_axis(self.ms_shape, self.total_length, self.lms_key)
                        self.lrms_axis = matching_sample_axis(self.lrms_shape, self.total_length, self.lrms_key) if self.lrms_key else None
                    else:
                        raise KeyError('Full-resolution H5 data must contain HRMSS/FPANS or lms/pan arrays.')
            else:
                self.arrays = sio.loadmat(self.path)
                keys = set(self.arrays)
                if not ({'lms', 'pan'}.issubset(keys) or {'LMS', 'PAN'}.issubset(keys)):
                    raise KeyError('Full-resolution MAT data must contain lms/LMS and pan/PAN arrays.')
                self.format = 'dual'
                self.lms_key = 'lms' if 'lms' in keys else 'LMS'
                self.pan_key = 'pan' if 'pan' in keys else 'PAN'
                self.lrms_key = next((key for key in ('ms', 'MS') if key in keys), None)
                self.ms_shape = tuple(self.arrays[self.lms_key].shape)
                self.lrms_shape = tuple(self.arrays[self.lrms_key].shape) if self.lrms_key else self.ms_shape
                self.pan_shape = tuple(self.arrays[self.pan_key].shape)
                self.pan_axis = pan_sample_axis(self.pan_shape)
                self.total_length = self.pan_shape[self.pan_axis]
                self.ms_axis = matching_sample_axis(self.ms_shape, self.total_length, self.lms_key)
                self.lrms_axis = matching_sample_axis(self.lrms_shape, self.total_length, self.lrms_key) if self.lrms_key else None
            self.data_range = float(data_range) if data_range is not None else 2047.0
        default_skip = 8 if self.format == 'dual' and self.path.stem.lower() == 'test_qb_dual_final' else 0
        self.skip_first = default_skip if skip_first is None else int(skip_first)
        if not 0 <= self.skip_first < self.total_length:
            raise ValueError(f'skip_first must be in [0, {self.total_length - 1}], got {self.skip_first}.')

    def __len__(self) -> int:
        return self.total_length - self.skip_first

    def _source(self):
        if self.hdf5 and self.handle is None:
            self.handle = h5py.File(self.path, 'r')
        return self.handle if self.hdf5 else self.arrays

    def __getitem__(self, index: int):
        index += self.skip_first
        if self.format == 'mat_directory':
            data = sio.loadmat(self.sample_files[index])
            upms = to_chw(normalise(data['lms'], self.data_range))
            lrms = to_chw(normalise(data['ms'], self.data_range)) if 'ms' in data else upms
            pan = to_chw(normalise(data['pan'], self.data_range), is_pan=True)
        elif self.format == 'author':
            data = self._source()
            lrms = normalise(data['HRMSS'][index], self.data_range)
            pan = to_chw(normalise(data['FPANS'][index], self.data_range), is_pan=True)
            lrms = to_chw(lrms)
            ratio = pan.shape[-1] // lrms.shape[-1]
            upms = interp23tap(lrms, ratio)
        else:
            data = self._source()
            upms = to_chw(normalise(np.take(data[self.lms_key], index, axis=self.ms_axis), self.data_range))
            pan = to_chw(normalise(np.take(data[self.pan_key], index, axis=self.pan_axis), self.data_range), is_pan=True)
            lrms = to_chw(normalise(np.take(data[self.lrms_key], index, axis=self.lrms_axis), self.data_range)) if self.lrms_key else upms
        return (torch.from_numpy(np.ascontiguousarray(upms)), torch.from_numpy(np.ascontiguousarray(pan)), torch.from_numpy(np.ascontiguousarray(lrms)))

    def __getstate__(self):
        state = self.__dict__.copy()
        state['handle'] = None
        return state
