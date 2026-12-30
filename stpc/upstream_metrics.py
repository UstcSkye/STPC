"""Compatibility functions for the optional upstream test_model helpers."""


def masked_se2(pred, y, null, mean):
    mask = y != null
    return ((pred - y).square() * mask).sum(), ((mean - y).square() * mask).sum()


def masked_ae2(pred, y, null, mean):
    mask = y != null
    return ((pred - y).abs() * mask).sum(), ((mean - y).abs() * mask).sum()
