from __future__ import annotations
import torch
import numpy as np
import math
from scipy import ndimage

def _to_numpy_metric(x):
    if torch.is_tensor(x):
        x = x.detach().cpu().numpy()
    return np.asarray(x, dtype=np.float64)

def _to_nhwc(x):
    x = _to_numpy_metric(x)
    if x.ndim == 2:
        return x[None, :, :, None]
    if x.ndim == 3:
        if x.shape[-1] <= min(x.shape[0], x.shape[1]):
            return x[None, :, :, :]
        if x.shape[0] <= min(x.shape[1], x.shape[2]):
            return np.transpose(x, (1, 2, 0))[None, :, :, :]
        raise ValueError('Cannot infer image layout for shape {}'.format(x.shape))
    if x.ndim == 4:
        if x.shape[-1] <= min(x.shape[1], x.shape[2]):
            return x
        if x.shape[1] <= min(x.shape[2], x.shape[3]):
            return np.transpose(x, (0, 2, 3, 1))
        raise ValueError('Cannot infer batch image layout for shape {}'.format(x.shape))
    raise ValueError('Expected 2D/3D/4D image array, got shape {}'.format(x.shape))

RR_PROTOCOL = "dapnet_matlab_global_mse_v1"


def rr_metrics(prediction, target, scale=4):

    x, y = _to_nhwc(prediction), _to_nhwc(target)
    if x.shape != y.shape or not x.size:
        raise ValueError(f"Expected matching nonempty images, got {x.shape} and {y.shape}")
    if scale <= 0:
        raise ValueError("scale must be positive")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Nonfinite metric input")
    squared = (x - y) ** 2
    with np.errstate(divide="ignore", invalid="ignore"):
        psnr = 10 * np.log10(1 / squared.mean(axis=(1, 2, 3)))
        relative = squared.mean(axis=(1, 2)) / y.mean(axis=(1, 2)) ** 2
        ergas = (100 / scale) * np.sqrt(relative.mean(axis=1))
    norm = np.sqrt((x*x).sum(axis=-1) * (y*y).sum(axis=-1))
    dot = (x*y).sum(axis=-1)
    angles = []
    for product, length in zip(dot, norm):
        valid = length != 0
        if valid.any():
            cosine = np.clip(product[valid] / length[valid], -1, 1)
            angles.append(np.rad2deg(np.arccos(cosine).mean()))
        else:
            angles.append(float("nan"))
    return float(psnr.mean()), float(ergas.mean()), float(np.mean(angles))


def cal_psnr(im1, im2):
    return rr_metrics(im1, im2)[0]


def compute_ergas(out, gt, scale=4):
    return rr_metrics(out, gt, scale)[1]


def compute_sam(im1, im2):
    return rr_metrics(im1, im2)[2]


PROTOCOL = 'GRSM_FR_Code/HQNR:D_lambda_F+D_s_Q;S=32;ratio=4;uint8'
_MS_GNYQ = {'QB': (0.34, 0.32, 0.3, 0.22), 'IKONOS': (0.26, 0.28, 0.29, 0.28), 'GEOEYE1': (0.23, 0.23, 0.23, 0.23), 'WV4': (0.23, 0.23, 0.23, 0.23), 'WV2': (0.35, 0.35, 0.35, 0.35, 0.35, 0.35, 0.35, 0.27), 'WV3': (0.325, 0.355, 0.36, 0.35, 0.365, 0.36, 0.335, 0.315)}

def _sensor_key(sensor):
    key = str(sensor).upper().replace('-', '').replace('_', '')
    return {'QUICKBIRD': 'QB', 'GF': 'GF2', 'GEOEYE': 'GEOEYE1'}.get(key, key)

def _as_hwc(value, name):
    value = np.asarray(value)
    if value.ndim != 3:
        raise ValueError(f'{name} must be HxWxC; got {value.shape}')
    return value

def _uint8(value):
    value = np.asarray(value, dtype=np.float64)
    if value.size and np.nanmax(np.abs(value)) <= 1.5:
        value = value * 255.0
    return np.clip(np.floor(value + 0.5), 0, 255).astype(np.uint8)

def _uqi(x, y):
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    mx, my = (x.mean(), y.mean())
    covariance = np.cov(x, y)
    denominator = (covariance[0, 0] + covariance[1, 1]) * (mx * mx + my * my)
    return float('nan') if denominator == 0 else float(4 * covariance[0, 1] * mx * my / denominator)

def _mean_block_uqi(x, y, size):
    if x.shape != y.shape or x.ndim != 2:
        raise ValueError('block UQI inputs must be equal 2-D arrays')
    height, width = x.shape
    if height % size or width % size:
        raise ValueError(f'image size {(height, width)} must be divisible by block_size={size}')
    return float(np.mean([_uqi(x[top:top + size, left:left + size], y[top:top + size, left:left + size]) for top in range(0, height, size) for left in range(0, width, size)]))

def _gaussian2d(size, sigma):
    axis = np.arange(-(size - 1) // 2, (size + 2) // 2, dtype=np.float64)
    yy, xx = np.meshgrid(axis, axis)
    return np.exp(-0.5 * (xx / sigma) ** 2) * np.exp(-0.5 * (yy / sigma) ** 2)

def _kaiser2d(size, beta):
    axis = np.arange(-(size - 1) // 2, (size + 2) // 2) / float(size - 1)
    yy, xx = np.meshgrid(axis, axis)
    radius = np.sqrt(xx * xx + yy * yy)
    result = np.interp(radius, axis, np.kaiser(size, beta))
    result[(radius > axis[-1]) | (radius < axis[0])] = 0
    return result

def _fir_filter_wind(desired, window):
    shifted = np.rot90(np.fft.fftshift(np.rot90(desired, 2)), 2)
    kernel = np.real(np.rot90(np.fft.fftshift(np.fft.ifft2(shifted)), 2) * window)
    return kernel / kernel.sum()

def _mtf_ms(image, sensor, ratio):
    image = _as_hwc(image, 'fused')
    responses = _MS_GNYQ.get(_sensor_key(sensor), (0.3,) * image.shape[2])
    if len(responses) != image.shape[2]:
        raise ValueError(f'sensor {sensor!r} expects {len(responses)} bands, got {image.shape[2]}')
    kernels = []
    for response in responses:
        alpha = math.sqrt((40 * (0.5 / ratio)) ** 2 / (-2 * math.log(response)))
        desired = _gaussian2d(41, alpha)
        kernels.append(_fir_filter_wind(desired / desired.max(), _kaiser2d(41, 0.5)))
    return np.stack([ndimage.correlate(image[..., band].astype(float), kernels[band], mode='nearest') for band in range(image.shape[2])], axis=2)

def _cubic(x):
    absolute, result = (np.abs(x), np.zeros_like(x, dtype=float))
    first, second = (absolute <= 1, (absolute > 1) & (absolute <= 2))
    result[first] = 1.5 * absolute[first] ** 3 - 2.5 * absolute[first] ** 2 + 1
    result[second] = -0.5 * absolute[second] ** 3 + 2.5 * absolute[second] ** 2 - 4 * absolute[second] + 2
    return result

def _resize_weights(length_in, length_out, scale):
    width = 4 / scale if scale < 1 else 4
    output = np.arange(1, length_out + 1, dtype=float)
    source = output / scale + 0.5 * (1 - 1 / scale)
    left = np.floor(source - width / 2)
    indices = left[:, None] + np.arange(int(math.ceil(width)) + 2)[None, :]
    distance = source[:, None] - indices
    weights = scale * _cubic(distance * scale) if scale < 1 else _cubic(distance)
    weights /= weights.sum(axis=1, keepdims=True)
    before, after = (max(0, 1 - int(indices.min())), max(0, int(indices.max()) - length_in))
    reflected = np.pad(np.arange(length_in), (before, after), mode='symmetric')
    mapped = reflected[(indices + before - 1).astype(np.int64)]
    keep = np.any(np.abs(weights) > 1e-14, axis=0)
    return (weights[:, keep], mapped[:, keep])

def _imresize_bicubic(image, scale):
    image = np.asarray(image, dtype=float)
    out_h, out_w = (int(math.ceil(image.shape[0] * scale)), int(math.ceil(image.shape[1] * scale)))
    wh, ih = _resize_weights(image.shape[0], out_h, scale)
    temp = np.sum(image[ih, :] * wh[:, :, None], axis=1)
    ww, iw = _resize_weights(image.shape[1], out_w, scale)
    return np.sum(temp[:, iw] * ww[None, :, :], axis=2)

def _interp23tap(image, ratio):
    if 2 ** round(math.log2(ratio)) != ratio:
        raise ValueError('ratio must be a power of two')
    image = np.asarray(image, dtype=float)
    was_2d = image.ndim == 2
    if was_2d:
        image = image[..., None]
    coeff = 2 * np.asarray([0.5, 0.305334091185, 0, -0.072698593239, 0, 0.021809577942, 0, -0.005192756653, 0, 0.000807762146, 0, -6.0081482e-05])
    kernel = np.concatenate((coeff[:0:-1], coeff))
    rows, cols, bands = image.shape
    for level in range(1, ratio // 2 + 1):
        output = np.zeros((2 ** level * rows, 2 ** level * cols, bands))
        output[1::2, 1::2] = image if level == 1 else 0
        if level != 1:
            output[::2, ::2] = image
        for band in range(bands):
            temp = ndimage.correlate(output[..., band].T, kernel[:, None], mode='wrap')
            output[..., band] = ndimage.correlate(temp.T, kernel[:, None], mode='wrap')
        image = output
    return image[..., 0] if was_2d else image

def _onion_mult(first, second):
    size = first.shape[-1]
    if size == 1:
        return first * second
    half = size // 2
    a, b = (first[..., :half], first[..., half:].copy())
    c, d = (second[..., :half], second[..., half:].copy())
    b[..., 1:] *= -1
    d[..., 1:] *= -1
    if size == 2:
        return np.concatenate((a * c - d * b, a * d + c * b), axis=-1)
    cb, ca = (b.copy(), a.copy())
    cb[..., 1:] *= -1
    ca[..., 1:] *= -1
    return np.concatenate((_onion_mult(a, c) - _onion_mult(d, cb), _onion_mult(ca, d) + _onion_mult(c, b)), axis=-1)

def _onions_quality(reference, fused):
    reference, fused = (reference.astype(float, copy=True), fused.astype(float, copy=True))
    fused[..., 1:] *= -1
    pixels = reference.shape[0] * reference.shape[1]
    for band in range(reference.shape[2]):
        mean, deviation = (reference[..., band].mean(), reference[..., band].std(ddof=1))
        if deviation == 0:
            deviation = np.finfo(float).eps
        reference[..., band] = (reference[..., band] - mean) / deviation + 1
        if band == 0:
            fused[..., band] = fused[..., band] - mean + 1 if mean == 0 else (fused[..., band] - mean) / deviation + 1
        else:
            fused[..., band] = -(-fused[..., band] - mean + 1) if mean == 0 else -((-fused[..., band] - mean) / deviation + 1)
    m1, m2 = (reference.mean((0, 1)), fused.mean((0, 1)))
    mod1, mod2 = (np.linalg.norm(m1), np.linalg.norm(m2))
    mean_bias = 2 * mod1 * mod2 / (mod1 ** 2 + mod2 ** 2)
    correction = pixels / (pixels - 1)
    norm1, norm2 = (np.sum(reference ** 2, axis=2), np.sum(fused ** 2, axis=2))
    denominator = correction * (norm1.mean() + norm2.mean() - mod1 ** 2 - mod2 ** 2)
    if denominator == 0:
        result = np.zeros(reference.shape[2])
        result[-1] = mean_bias
        return result
    covariance = correction * (_onion_mult(reference, fused).mean((0, 1)) - _onion_mult(m1, m2))
    return covariance * mean_bias * 2 / denominator

def q2n(reference, fused, block_size=32):
    reference, fused = (_as_hwc(reference, 'reference'), _as_hwc(fused, 'fused'))
    if reference.shape != fused.shape:
        raise ValueError('Q2n inputs must have identical shapes')
    rows, cols, bands = reference.shape
    pad = ((0, -rows % block_size), (0, -cols % block_size), (0, 2 ** int(math.ceil(math.log2(bands))) - bands))
    reference = np.clip(np.floor(np.pad(reference, pad, mode='symmetric') + 0.5), 0, 65535).astype(np.uint16)
    fused = np.clip(np.floor(np.pad(fused, pad, mode='symmetric') + 0.5), 0, 65535).astype(np.uint16)
    values = []
    for top in range(0, reference.shape[0], block_size):
        for left in range(0, reference.shape[1], block_size):
            quality = _onions_quality(reference[top:top + block_size, left:left + block_size], fused[top:top + block_size, left:left + block_size])
            values.append(np.sqrt(np.sum(quality ** 2)))
    return float(np.mean(values))

def d_lambda(fused, upsampled_ms, sensor, ratio=4, block_size=32, quantize=True):
    fused, upsampled_ms = (_as_hwc(fused, 'fused'), _as_hwc(upsampled_ms, 'upsampled_ms'))
    if fused.shape != upsampled_ms.shape:
        raise ValueError('fused and upsampled_ms must have identical shapes')
    if quantize:
        fused, upsampled_ms = (_uint8(fused), _uint8(upsampled_ms))
    return float(1 - q2n(upsampled_ms, _mtf_ms(fused, sensor, ratio), block_size))

def d_s(fused, upsampled_ms, pan, ratio=4, block_size=32, quantize=True):
    fused, upsampled_ms = (_as_hwc(fused, 'fused'), _as_hwc(upsampled_ms, 'upsampled_ms'))
    pan = np.asarray(pan).squeeze()
    if fused.shape != upsampled_ms.shape or pan.shape != fused.shape[:2]:
        raise ValueError('expected equal HxWxC MS arrays and a matching HxW PAN')
    if quantize:
        fused, upsampled_ms, pan = (_uint8(value) for value in (fused, upsampled_ms, pan))
    reduced_pan = _uint8(_imresize_bicubic(pan, 1 / ratio)) if quantize else _imresize_bicubic(pan, 1 / ratio)
    low_pan = _interp23tap(reduced_pan, ratio)
    return float(np.mean([abs(_mean_block_uqi(fused[..., band], pan, block_size) - _mean_block_uqi(upsampled_ms[..., band], low_pan, block_size)) for band in range(fused.shape[2])]))

def qnr(fused, upsampled_ms, pan, sensor, ratio=4, block_size=32, p=1.0, q=1.0, alpha=1.0, beta=1.0, quantize=True):
    if p != 1 or q != 1:
        raise ValueError('GRSM HQNR requires unitary p and q')
    spectral = d_lambda(fused, upsampled_ms, sensor, ratio, block_size, quantize)
    spatial = d_s(fused, upsampled_ms, pan, ratio, block_size, quantize)
    return (float((1 - spectral) ** alpha * (1 - spatial) ** beta), spectral, spatial)
