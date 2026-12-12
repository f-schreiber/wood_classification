"""Data augmentation for patch tensors of shape (channels, height, width).

Each augmentation is a callable that takes and returns one patch tensor; chain
them with Compose. To add one, write a class with a __call__(patch) method.

Usage:
    from augment import Compose, RandomFlip
    transform = Compose([RandomFlip(horizontal=0.5, vertical=0.5)])
    loaders = make_dataloaders(2, 3, train_transform=transform)
"""

import torch


class Compose:
    """Apply the given augmentations one after another."""

    def __init__(self, augmentations):
        self.augmentations = list(augmentations)

    def __call__(self, patch):
        for augmentation in self.augmentations:
            patch = augmentation(patch)
        return patch


class RandomFlip:
    """Flip left-right with probability horizontal and up-down with probability vertical."""

    def __init__(self, horizontal=0.5, vertical=0.5):
        self.horizontal, self.vertical = horizontal, vertical

    def __call__(self, patch):
        if torch.rand(()).item() < self.horizontal:
            patch = patch.flip(-1)
        if torch.rand(()).item() < self.vertical:
            patch = patch.flip(-2)
        return patch


def default_train_transform():
    """Augmentations used for training unless others are given."""
    return Compose([RandomFlip()])
