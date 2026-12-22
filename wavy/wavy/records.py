"""Records of key-value pairs in a fixed number of real dimensions.

Every record function takes `values` of shape (records, pairs) holding symbol
indices, and returns the clean record of shape (records, dim) together with a
`read` function. `read` takes a (noisy) record of the same shape and returns the
scores of every symbol for every pair, shape (records, pairs, symbols). It
returns None when the record cannot hold that many pairs.
"""

import math

import torch


def _phasors(shape, gen, device):
    angle = 2 * math.pi * torch.rand(shape, generator=gen, device=device)
    return torch.polar(torch.ones_like(angle), angle)


def _signs(shape, gen, device):
    return torch.randint(0, 2, shape, generator=gen, device=device).float() * 2 - 1


def phase(values, dim, symbols, gen):
    """Sum of key phasor times value phasor code; read by the conjugate key."""
    t, k = values.shape
    n = dim // 2
    keys = _phasors((t, k, n), gen, values.device)
    code = _phasors((symbols, n), gen, values.device)
    z = (keys * code[values]).sum(dim=1)

    def read(record):
        r = torch.complex(record[:, :n], record[:, n:])[:, None, :] * keys.conj()
        return (r @ code.conj().T).real

    return torch.cat([z.real, z.imag], dim=-1), read


def frequency(values, dim, symbols, gen):
    """Each key owns a block of frequency bins of a real signal."""
    t, k = values.shape
    block = (dim // 2 - 1) // k
    if block < 1:
        return None
    code = _phasors((symbols, block), gen, values.device)
    spectrum = torch.zeros(t, dim // 2 + 1, dtype=code.dtype, device=values.device)
    spectrum[:, 1 : 1 + k * block] = code[values].reshape(t, k * block)

    def read(record):
        bins = torch.fft.rfft(record, norm="ortho")[:, 1 : 1 + k * block]
        return (bins.reshape(t, k, block) @ code.conj().T).real

    return torch.fft.irfft(spectrum, n=dim, norm="ortho"), read


def bipolar(values, dim, symbols, gen):
    """Sum of a random sign key times a sign value code."""
    t, k = values.shape
    keys = _signs((t, k, dim), gen, values.device)
    code = _signs((symbols, dim), gen, values.device)

    def read(record):
        return (record[:, None, :] * keys) @ code.T

    return (keys * code[values]).sum(dim=1), read


def slots(values, dim, symbols, gen, capacity=None):
    """Plain vector cut into slots, one random unit code per value."""
    t, k = values.shape
    cut = capacity or k
    width = dim // cut
    if k > cut or width < 1:
        return None
    code = torch.randn(symbols, width, generator=gen, device=values.device)
    code = code / code.norm(dim=-1, keepdim=True)
    record = torch.zeros(t, dim, device=values.device)
    record[:, : k * width] = code[values].reshape(t, k * width)

    def read(noisy):
        return noisy[:, : k * width].reshape(t, k, width) @ code.T

    return record, read


def slots64(values, dim, symbols, gen):
    return slots(values, dim, symbols, gen, capacity=64)


RECORDS = {
    "phase": phase,
    "frequency": frequency,
    "bipolar": bipolar,
    "slots": slots,
    "slots64": slots64,
}


def accuracy(name, pairs, sigma, *, dim=512, symbols=16, records=4000, chunk=250, seed=0, device="cpu"):
    """Symbol accuracy of one record kind at one load and one noise level.

    The record is scaled to mean square 1 per real dimension before the noise.
    Returns None when the record cannot hold `pairs` pairs.
    """
    gen = torch.Generator(device=device).manual_seed(seed)
    right = 0
    for _ in range(0, records, chunk):
        values = torch.randint(0, symbols, (chunk, pairs), generator=gen, device=device)
        made = RECORDS[name](values, dim, symbols, gen)
        if made is None:
            return None
        record, read = made
        record = record / record.pow(2).mean(dim=-1, keepdim=True).sqrt()
        noise = torch.randn(record.shape, generator=gen, device=device)
        right += (read(record + sigma * noise).argmax(dim=-1) == values).sum().item()
    return right / (records * pairs)
