import math

import torch
from torch import Tensor


def _spatial_shape(factor: Tensor, length: int) -> tuple[int, ...]:
    # factor: (B, L) for 1d or (B, Ny, Nx) for 2d, where L == Ny * Nx (row-major)
    assert factor.ndim in (2, 3)
    spatial = tuple(int(size) for size in factor.shape[1:])
    assert math.prod(spatial) == length
    return spatial


def _fft_space(x_spatial: Tensor) -> Tensor:
    # x_spatial: (B, C, T, *S); FFT over the spatial axes only
    n_space_dims = x_spatial.ndim - 3
    if n_space_dims == 1:
        return torch.fft.fft(x_spatial, dim=-1, norm="ortho")
    assert n_space_dims == 2
    return torch.fft.fft2(x_spatial, dim=(-2, -1), norm="ortho")


def _ifft_space(x_hat: Tensor) -> Tensor:
    n_space_dims = x_hat.ndim - 3
    if n_space_dims == 1:
        return torch.fft.ifft(x_hat, dim=-1, norm="ortho").real
    assert n_space_dims == 2
    return torch.fft.ifft2(x_hat, dim=(-2, -1), norm="ortho").real


def spectral_weighted_squares(x: Tensor, variance_spectrum: Tensor) -> Tensor:
    # x: (B, C, T, L), real; variance_spectrum: (B, L) or (B, Ny, Nx), positive
    # -> |FFT(x)(k)|^2 / variance_spectrum(k) with shape (B, C, T, *S)
    assert x.ndim == 4
    n_batches, n_channels, n_times, n_spaces = x.shape
    assert variance_spectrum.shape[0] == n_batches
    assert variance_spectrum.dtype == x.dtype
    assert variance_spectrum.device == x.device
    assert torch.all(variance_spectrum > 0.0)
    spatial = _spatial_shape(variance_spectrum, n_spaces)

    x_hat = _fft_space(x.reshape(n_batches, n_channels, n_times, *spatial))
    spectrum = variance_spectrum.reshape(n_batches, 1, 1, *spatial)

    # Orthonormal FFT: a constant spectrum v gives the same sum as x**2 / v
    return (x_hat.real.square() + x_hat.imag.square()) / spectrum


def multiply_in_fourier_space(x: Tensor, factor: Tensor) -> Tensor:
    # x: (B, C, T, L), real; factor: (B, L) or (B, Ny, Nx), real and k <-> -k symmetric
    # -> IFFT(factor * FFT(x)) with shape (B, C, T, L)
    assert x.ndim == 4
    n_batches, n_channels, n_times, n_spaces = x.shape
    assert factor.shape[0] == n_batches
    assert factor.dtype == x.dtype
    assert factor.device == x.device
    spatial = _spatial_shape(factor, n_spaces)

    x_hat = _fft_space(x.reshape(n_batches, n_channels, n_times, *spatial))
    y_hat = factor.reshape(n_batches, 1, 1, *spatial) * x_hat
    y = _ifft_space(y_hat)
    assert y.shape == (n_batches, n_channels, n_times, *spatial)

    return y.reshape(n_batches, n_channels, n_times, n_spaces)
