import math

import numpy as np

from ..config import Struct
from .qam_ber import qam_ber
from .sensing_metric import sensing_metric


def evaluate_allocation(cfg, H: np.ndarray, noiseVar: float, ch, scene, nOFDM: int) -> Struct:
    """Communication + sensing performance of one OFDM/OTFS split.

    H        : [N x K x K] TF channel incl. ICI (compute_tf_channel)
    noiseVar : noise variance per RE (= 1/SNR, unit-power symbols)
    ch       : channel struct (pilot design: tauMax, nuMax)
    scene    : sensing scene (generate_clutter)
    nOFDM    : number of OFDM subcarriers (0..K)

    Band plan: subcarriers 0..nOFDM-1 -> OFDM, nOFDM..K-1 -> OTFS (M = K-nOFDM).

    Receivers (perfect CSI at the receiver; pilot COST is still accounted for):
    * OFDM: one-tap MMSE equaliser per RE, ICI from all other subcarriers is
      interference:  SINR_kn = |H(k,k,n)|^2 / (sum_{j!=k} |H(k,j,n)|^2 + sigma^2)
    * OTFS: joint LMMSE detection of all M*N DD symbols; leakage from the OFDM
      band is Gaussian interference.  MSE of DD symbol in delay bin l:
          MSE_l = 1 - (1/N) sum_n [ (G_n F^H)^H C_n^{-1} (G_n F^H) ]_{ll}
      with G_n = H[n][otfs, otfs], C_n = H[n][otfs, :] H[n][otfs, :]^H + sigma^2 I.
      Unbiased SINR_l = 1/MSE_l - 1.

    Pilot overheads:
    * OFDM: rectangular pilot lattice (2-D Nyquist, oversampling os):
        Df = floor(1/(os*tauMax*scs)), Dt = floor(1/(2*os*nuMax*Tsym)), ovO = 1/(Df*Dt)
    * OTFS: embedded DD pilot with guard +/- lMax delay bins over the whole
      Doppler axis:  lMax = ceil(tauMax*M*scs), ovT = (2*lMax+1)/M.
    """
    K = cfg.sys.N_total
    N = cfg.sys.Nsym
    scs = cfg.sys.scs
    Mq = cfg.sys.qamOrder
    os_ = cfg.pilot.nyquistOversampling

    assert H.shape == (N, K, K), "evaluate_allocation: H must be N x K x K."
    nOFDM = int(nOFDM)
    assert 0 <= nOFDM <= K, "evaluate_allocation: invalid nOFDM."

    M = K - nOFDM
    tauMx = max(ch.tauMax, 1 / (K * scs))         # at least one sample of delay spread
    nuMx = max(ch.nuMax, 1e-3)

    m = Struct(nOFDM=nOFDM, nOTFS=M)
    seSum = 0.0
    bitErr = 0.0
    nData = 0.0

    # ---------------------------- OFDM sub-band ------------------------------
    if nOFDM > 0:
        Df = max(1, math.floor(1 / (os_ * tauMx * scs)))
        Dt = min(N, max(1, math.floor(1 / (2 * os_ * nuMx * cfg.sys.Tsym))))
        ovO = 1 / (Df * Dt)

        Hb = H[:, :nOFDM, :]                                       # N x nOFDM x K
        pSig = np.abs(np.diagonal(H, axis1=1, axis2=2)[:, :nOFDM]) ** 2   # N x nOFDM
        pTot = np.sum(np.abs(Hb) ** 2, axis=2)                     # desired + ICI
        sinrO = pSig / (pTot - pSig + noiseVar)

        berO = float(np.mean(qam_ber(sinrO, Mq)))
        nDO = nOFDM * N * (1 - ovO)
        seSum += (1 - ovO) * float(np.sum(np.log2(1 + sinrO)))
        bitErr += berO * nDO
        nData += nDO

        m.BER_OFDM = berO
        m.SINR_OFDM_dB = 10 * np.log10(np.mean(sinrO))
        m.overheadOFDM = ovO
    else:
        m.BER_OFDM = m.SINR_OFDM_dB = m.overheadOFDM = np.nan

    # ---------------------------- OTFS sub-band ------------------------------
    if M > 0:
        lMax = math.ceil(tauMx * M * scs)
        ovT = min(1.0, (2 * lMax + 1) / M)

        F = np.fft.fft(np.eye(M)) / np.sqrt(M)                     # unitary DFT
        Hn = H[:, nOFDM:, :]                                       # N x M x K (OTFS rows)
        GF = Hn[:, :, nOFDM:] @ F.conj().T                         # DD(delay) -> received TF
        Cn = Hn @ Hn.conj().transpose(0, 2, 1) + noiseVar * np.eye(M)
        W = np.linalg.solve(Cn, GF)
        mse = np.sum(1 - np.real(np.sum(GF.conj() * W, axis=1)), axis=0)   # M
        mse = np.clip(mse / N, 1e-12, 1)
        sinrT = 1 / mse - 1

        berT = float(np.mean(qam_ber(sinrT, Mq)))
        nDT = M * N * (1 - ovT)
        seSum += (1 - ovT) * N * float(np.sum(np.log2(1 + sinrT)))
        bitErr += berT * nDT
        nData += nDT

        m.BER_OTFS = berT
        m.SINR_OTFS_dB = 10 * np.log10(np.mean(sinrT))
        m.overheadOTFS = ovT
    else:
        m.BER_OTFS = m.SINR_OTFS_dB = m.overheadOTFS = np.nan

    # ---------------------------- totals -------------------------------------
    cpEff = cfg.sys.Nfft / (cfg.sys.Nfft + cfg.sys.Ncp)
    m.SE = cpEff * seSum / (K * N)                                 # bit/s/Hz over the whole band
    m.BER = bitErr / nData if nData > 0 else 0.5

    # ---------------------------- sensing ------------------------------------
    s = sensing_metric(cfg, scene, M)
    m.Pd = s.Pd
    m.sensSINR_dB = s.sinr_dB
    m.rangeRes_m = s.rangeResolution_m
    return m
