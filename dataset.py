"""PyTorch dataset that cuts the preprocessed board images into patches on the fly.

A cell is cell_width pixels along x and cell_height pixels along y. A patch is
x_patch cells along x stitched to y_patch cells along y. Nothing is written to
disk: the images of a split are loaded once and patches are sliced from them.

Usage:
    from dataset import make_dataloaders
    loaders = make_dataloaders(x_patch=2, y_patch=3, batch_size=64)
    for images, labels in loaders["train"]:
        ...

    # Fix some files to a split, the rest are assigned randomly:
    loaders = make_dataloaders(2, 3, assignments={"Eiche2oben_B.jpg": "test"})
"""

import random
import re
from collections import defaultdict
from pathlib import Path

import cv2
import torch
from torch.utils.data import DataLoader, Dataset

from crop import DATA_DIR, IMAGE_SUFFIXES
from profiles import load_image

SPLITS = ("train", "val", "test")
# Board id at the start of a file name, e.g. "Eiche2" for Eiche2oben_B.jpg and
# Eiche2gehobelt_B.jpg; pass as group_pattern to keep the files of one board together.
BOARD_PATTERN = r"^\D+\d+"


def list_images(data_dir=DATA_DIR / "preprocessed_data"):
    """Return all image paths under data_dir, sorted."""
    return sorted(path for path in Path(data_dir).rglob("*")
                  if path.suffix.lower() in IMAGE_SUFFIXES)


def split_files(files, val_fraction=0.2, test_fraction=0.2, assignments=None,
                seed=0, group_pattern=None):
    """Assign each file to "train", "val" or "test"; returns {split: [paths]}.

    assignments maps a file name (e.g. "Eiche2oben_B.jpg") or path to a split
    and fixes that file to it. All other files are split randomly, separately
    per species (parent folder), so every species is spread over the splits
    by the given fractions as far as the number of its files allows.
    By default each file is split on its own, so the two sides of a board can
    end up in different splits. Files whose names share the same match of
    group_pattern always go to the same split; pass BOARD_PATTERN to keep the
    files of one board (e.g. "Eiche2") together.
    """
    assignments = {Path(key).name: split for key, split in (assignments or {}).items()}
    unknown = set(assignments.values()) - set(SPLITS)
    if unknown:
        raise ValueError(f"Unknown split(s) {unknown}, use one of {SPLITS}")

    result = {split: [] for split in SPLITS}
    groups = defaultdict(list)
    for path in map(Path, files):
        if path.name in assignments:
            result[assignments[path.name]].append(path)
            continue
        match = re.match(group_pattern, path.name) if group_pattern else None
        groups[path.parent.name, match.group() if match else path.name].append(path)

    by_species = defaultdict(list)
    for (species, _), paths in sorted(groups.items()):
        by_species[species].append(paths)
    rng = random.Random(seed)
    for species, species_groups in sorted(by_species.items()):
        rng.shuffle(species_groups)
        n = len(species_groups)
        n_test, n_val = round(n * test_fraction), round(n * val_fraction)
        for i, paths in enumerate(species_groups):
            split = "test" if i < n_test else "val" if i < n_test + n_val else "train"
            result[split].extend(paths)
    return {split: sorted(paths) for split, paths in result.items()}


class WoodPatchDataset(Dataset):
    """Patches of x_patch x y_patch cells from a list of board images.

    The cell grid starts at the top-left corner of each image; leftover pixels
    at the right and bottom that do not fill a whole cell are ignored. The
    patch window moves x_stride cells along x and y_stride cells along y, so
    with the default stride of 1 neighbouring patches overlap.

    The label of an image is its parent folder (the species), indexed by
    class_to_idx; pass the same class_to_idx to all splits. transform is
    called on each patch, a float tensor (3, height, width) in RGB with
    values in [0, 1]; see augment.py.
    Items are (patch, label); self.locations[i] gives (path, row, col) of
    item i, row and col being the cell indices of the patch's top-left corner.
    """

    def __init__(self, files, class_to_idx, x_patch=1, y_patch=1, x_stride=1,
                 y_stride=1, transform=None, cell_width=37, cell_height=90):
        self.files = [Path(path) for path in files]
        self.class_to_idx = class_to_idx
        self.width, self.height = x_patch * cell_width, y_patch * cell_height
        self.cell_width, self.cell_height = cell_width, cell_height
        self.transform = transform

        self.images, self.labels, self.index = [], [], []
        for image_id, path in enumerate(self.files):
            image = cv2.cvtColor(load_image(path), cv2.COLOR_BGR2RGB)
            self.images.append(image)
            self.labels.append(class_to_idx[path.parent.name])
            n_x, n_y = image.shape[1] // cell_width, image.shape[0] // cell_height
            self.index.extend((image_id, row, col)
                              for row in range(0, n_y - y_patch + 1, y_stride)
                              for col in range(0, n_x - x_patch + 1, x_stride))

    @property
    def locations(self):
        return [(self.files[image_id], row, col) for image_id, row, col in self.index]

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        image_id, row, col = self.index[i]
        y0, x0 = row * self.cell_height, col * self.cell_width
        patch = self.images[image_id][y0:y0 + self.height, x0:x0 + self.width]
        patch = torch.from_numpy(patch).permute(2, 0, 1).float() / 255
        if self.transform is not None:
            patch = self.transform(patch)
        return patch, self.labels[image_id]


def make_dataloaders(x_patch=1, y_patch=1, batch_size=64, data_dir=DATA_DIR / "preprocessed_data",
                     val_fraction=0.15, test_fraction=0.15, assignments=None, seed=0,
                     group_pattern=None, train_transform=None, eval_stride=1,
                     num_workers=0):
    """Split the images under data_dir and return {split: DataLoader}.

    See split_files for the split arguments. train_transform is applied to
    training patches only. Training patches use stride 1 and are shuffled;
    val/test patches use eval_stride cells in both directions (e.g.
    eval_stride=x_patch gives fewer, less overlapping patches) and keep their
    order. Each loader's dataset is a WoodPatchDataset, so
    loaders["test"].dataset.locations maps predictions back to images.
    """
    files = list_images(data_dir)
    class_to_idx = {name: i for i, name in enumerate(sorted({p.parent.name for p in files}))}
    splits = split_files(files, val_fraction, test_fraction, assignments, seed, group_pattern)
    loaders = {}
    for split, paths in splits.items():
        train = split == "train"
        stride = 1 if train else eval_stride
        dataset = WoodPatchDataset(paths, class_to_idx, x_patch, y_patch, stride, stride,
                                   transform=train_transform if train else None)
        loaders[split] = DataLoader(dataset, batch_size=batch_size, shuffle=train,
                                    num_workers=num_workers)
    return loaders
