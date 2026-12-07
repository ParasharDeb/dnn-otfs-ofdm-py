"""Waveform-level transmitter/receiver used by the link-abstraction validation.

Ports of generateOFDM.m, generateOTFS.m, ofdmModulate.m, ofdmDemodulate.m and
the Communications Toolbox functions qammod/qamdemod (Gray mapping, unit
average power, bit input/output).
"""
import math

import numpy as np

from ..config import Struct


# --------------------------------------------------------------------------- QAM
def _gray_pam_levels(m: int) -> np.ndarray:
    """levels[g] = PAM amplitude whose Gray label is g (for m bits per dimension)."""
    L = 2 ** m
    idx = np.arange(L)
    gray = idx ^ (idx >> 1)                  # Gray code of position idx
    levels = np.empty(L)
    levels[gray] = 2 * idx - (L - 1)
    return levels


def _bits_to_int(b: np.ndarray) -> np.ndarray:
    w = 2 ** np.arange(b.shape[1] - 1, -1, -1)
    return b @ w


def qam_mod(bits: np.ndarray, Mq: int) -> np.ndarray:
    """Gray-mapped square M-QAM, unit average power.  bits length must be a multiple of log2(Mq)."""
    k = int(math.log2(Mq))
    m = k // 2
    b = np.asarray(bits, dtype=np.int64).reshape(-1, k)
    lv = _gray_pam_levels(m)
    I = lv[_bits_to_int(b[:, :m])]
    Q = lv[_bits_to_int(b[:, m:])]
    norm = math.sqrt(2 * (Mq - 1) / 3)
    return (I + 1j * Q) / norm


def qam_demod(sym: np.ndarray, Mq: int) -> np.ndarray:
    """Hard-decision Gray demapper (inverse of qam_mod).  Returns a flat bit array."""
    k = int(math.log2(Mq))
    m = k // 2
    L = 2 ** m
    norm = math.sqrt(2 * (Mq - 1) / 3)
    s = np.asarray(sym).ravel() * norm

    def dim(x):
        pos = np.clip(np.round((x + (L - 1)) / 2), 0, L - 1).astype(np.int64)
        g = pos ^ (pos >> 1)
        return ((g[:, None] >> np.arange(m - 1, -1, -1)) & 1)

    return np.hstack([dim(s.real), dim(s.imag)]).ravel()


# --------------------------------------------------------------------------- frames
def generate_ofdm(cfg, nOFDM: int, rng: np.random.Generator) -> Struct:
    """Random QAM data for the OFDM sub-band, placed directly on the TF grid.

    Output: bits, Xtf [K x N] (QAM on subcarriers 0..nOFDM-1), idx.
    """
    K, N, Mq = cfg.sys.N_total, cfg.sys.Nsym, cfg.sys.qamOrder
    kb = int(math.log2(Mq))
    tx = Struct(idx=np.arange(nOFDM))
    tx.bits = rng.integers(0, 2, nOFDM * N * kb)
    tx.Xtf = np.zeros((K, N), dtype=complex)
    if nOFDM > 0:
        tx.Xtf[tx.idx, :] = qam_mod(tx.bits, Mq).reshape(nOFDM, N, order="F")
    return tx


def generate_otfs(cfg, nOFDM: int, rng: np.random.Generator) -> Struct:
    """Random QAM data on a delay-Doppler grid, mapped to the OTFS sub-band via ISFFT.

    M = K - nOFDM delay bins, N Doppler bins.  ISFFT (unitary):
    delay -> frequency: M-point IDFT; Doppler -> time: N-point DFT.
    Output: bits, xdd [M x N], Xtf [K x N], idx.
    """
    K, N, Mq = cfg.sys.N_total, cfg.sys.Nsym, cfg.sys.qamOrder
    kb = int(math.log2(Mq))
    M = K - nOFDM
    tx = Struct(idx=np.arange(nOFDM, K))
    tx.bits = rng.integers(0, 2, M * N * kb)
    tx.Xtf = np.zeros((K, N), dtype=complex)
    tx.xdd = np.zeros((M, N), dtype=complex)
    if M > 0:
        tx.xdd = qam_mod(tx.bits, Mq).reshape(M, N, order="F")
        tx.Xtf[tx.idx, :] = isfft(tx.xdd)
    return tx


def isfft(x: np.ndarray) -> np.ndarray:
    """Unitary inverse symplectic finite Fourier transform (DD -> TF)."""
    M, N = x.shape
    return np.fft.fft(np.fft.ifft(x, axis=0) * np.sqrt(M), axis=1) / np.sqrt(N)


def sfft(X: np.ndarray) -> np.ndarray:
    """Unitary symplectic finite Fourier transform (TF -> DD), inverse of isfft."""
    M, N = X.shape
    return np.fft.ifft(np.fft.fft(X, axis=0) / np.sqrt(M), axis=1) * np.sqrt(N)


def ofdm_modulate(cfg, Xtf: np.ndarray) -> np.ndarray:
    """Shared CP-OFDM modulator: unitary IFFT per symbol + cyclic prefix.

    Xtf : [K x N]  ->  s : [N*(Nfft+Ncp)]
    """
    K, Nfft, Ncp = cfg.sys.N_total, cfg.sys.Nfft, cfg.sys.Ncp
    assert Nfft == K and Xtf.shape[0] == K
    x = np.fft.ifft(Xtf, Nfft, axis=0) * np.sqrt(Nfft)
    x = np.vstack([x[-Ncp:, :], x])
    return x.ravel(order="F")


def ofdm_demodulate(cfg, r: np.ndarray) -> np.ndarray:
    """CP removal + unitary FFT (inverse of ofdm_modulate).  Returns Y : [K x N]."""
    Nfft, Ncp, N = cfg.sys.Nfft, cfg.sys.Ncp, cfg.sys.Nsym
    assert r.size >= N * (Nfft + Ncp), "ofdm_demodulate: received signal too short."
    r = r[: N * (Nfft + Ncp)].reshape(Nfft + Ncp, N, order="F")
    return np.fft.fft(r[Ncp:, :], Nfft, axis=0) / np.sqrt(Nfft)
