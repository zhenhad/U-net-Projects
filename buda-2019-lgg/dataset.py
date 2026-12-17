import os
import random
import json
from pathlib import Path
import numpy as np
import torch
from skimage.io import imread
from torch.utils.data import Dataset

from utils import crop_sample, pad_sample, resize_sample, normalize_volume


class BrainSegmentationDataset(Dataset):
    """Brain MRI dataset for FLAIR abnormality segmentation"""

    in_channels = 3
    out_channels = 1

    def __init__(
        self,
        images_dir,
        transform=None,
        image_size=256,
        subset="train",
        random_sampling=True,
        validation_cases=10,
        seed=42,
    ):
        assert subset in ["all", "train", "validation", "test"]

        split_path = Path(__file__).resolve().parent / "splits.json"
        with split_path.open(encoding="utf-8") as file:
            splits = json.load(file)

        groups = [
            set(splits[name])
            for name in ("train", "validation", "test")
        ]
        assert groups[0].isdisjoint(groups[1])
        assert groups[0].isdisjoint(groups[2])
        assert groups[1].isdisjoint(groups[2])

        selected_patients = (
            set.union(*groups) if subset == "all" else set(splits[subset])
            )


        # read images
        volumes = {}
        masks = {}
        print("reading {} images...".format(subset))
        for (dirpath, dirnames, filenames) in os.walk(images_dir):
            folder_name = os.path.basename(os.path.normpath(dirpath))
            if folder_name not in selected_patients:
                continue
            image_slices = []
            mask_slices = []
            for filename in sorted(
                filter(lambda f: ".tif" in f, filenames),
                key=lambda x: int(x.split(".")[-2].split("_")[4]),
            ):
                filepath = os.path.join(dirpath, filename)
                if "mask" in filename:
                    mask_slices.append(imread(filepath, as_gray=True))
                else:
                    image_slices.append(imread(filepath))
            if len(image_slices) > 0:
                patient_id = os.path.basename(os.path.normpath(dirpath))
                volumes[patient_id] = np.array(image_slices)
                masks[patient_id] = np.array(mask_slices)

        self.patients = sorted(volumes)

        missing = selected_patients - set(self.patients)
        assert not missing, f"Patients missing from dataset: {sorted(missing)}"

        print(f"{subset}: {len(self.patients)} patients")

        print("preprocessing {} volumes...".format(subset))
        # create list of tuples (volume, mask)
        self.volumes = [
            (
                volumes[k],
                (masks[k] > 0).astype(np.float32),
            )
            for k in self.patients
        ]

        print("cropping {} volumes...".format(subset))
        # crop to smallest enclosing volume
        cropped_volumes = []

        for patient_id, sample in zip(self.patients, self.volumes):
            before = np.count_nonzero(sample[1])
            cropped = crop_sample(sample)
            after = np.count_nonzero(cropped[1])

            assert before == after, (
                f"{patient_id}: cropping removed "
                f"{before - after} labeled pixels"
            )
            cropped_volumes.append(cropped)

        self.volumes = cropped_volumes
        print("Cropping check passed: all labeled pixels preserved.")

        print("padding {} volumes...".format(subset))
        # pad to square
        self.volumes = [pad_sample(v) for v in self.volumes]

        print("resizing {} volumes...".format(subset))
        # resize
        self.volumes = [resize_sample(v, size=image_size) for v in self.volumes]

        print("normalizing {} volumes...".format(subset))
        # normalize channel-wise
        self.volumes = [(normalize_volume(v), m) for v, m in self.volumes]

        # probabilities for sampling slices based on masks
        self.slice_weights = [m.sum(axis=-1).sum(axis=-1) for v, m in self.volumes]
        self.slice_weights = [
            ((s + (s.sum() * 0.1 / len(s))) / (s.sum() * 1.1)
             if s.sum() > 0 else np.full(len(s), 1.0 / len(s)))
            for s in self.slice_weights
        ]

        # add channel dimension to masks
        self.volumes = [(v, m[..., np.newaxis]) for (v, m) in self.volumes]

        print("done creating {} dataset".format(subset))

        # create global index for patient and slice (idx -> (p_idx, s_idx))
        num_slices = [v.shape[0] for v, m in self.volumes]
        self.patient_slice_index = list(
            zip(
                sum([[i] * num_slices[i] for i in range(len(num_slices))], []),
                sum([list(range(x)) for x in num_slices], []),
            )
        )

        self.random_sampling = random_sampling

        self.transform = transform

    def __len__(self):
        return len(self.patient_slice_index)

    def __getitem__(self, idx):
        patient = self.patient_slice_index[idx][0]
        slice_n = self.patient_slice_index[idx][1]

        if self.random_sampling:
            patient = np.random.randint(len(self.volumes))
            slice_n = np.random.choice(
                range(self.volumes[patient][0].shape[0]), p=self.slice_weights[patient]
            )

        v, m = self.volumes[patient]
        image = v[slice_n]
        mask = m[slice_n]

        if self.transform is not None:
            image, mask = self.transform((image, mask))

        # fix dimensions (C, H, W)
        image = image.transpose(2, 0, 1)
        mask = mask.transpose(2, 0, 1)

        image_tensor = torch.from_numpy(image.astype(np.float32))
        mask_tensor = torch.from_numpy(mask.astype(np.float32))

        # return tensors
        return image_tensor, mask_tensor
