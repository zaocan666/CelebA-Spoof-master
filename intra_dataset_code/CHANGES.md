# Intra-dataset local test changes

Date: 2026-04-14

## Background

Running `python main.py` previously failed with:

- `ValueError: setting an array element with a sequence ... inhomogeneous shape`

Root cause: `client.get_image()` attempted to convert a batch of **variable-sized** cropped face images into a single NumPy array via `np.array(final_image)`. Because each cropped image can have different `H×W`, NumPy cannot form a dense tensor.

## What changed

### 1) `client.get_image()` now yields Python lists (no NumPy stacking)

File: `intra_dataset_code/client.py`

- Removed batch conversion:
  - `np_final_image = np.array(final_image)` (and the surrounding try/except + `pdb`)
  - `np_final_image_id = np.array(final_image_id)`
- New behavior:
  - Yields `batch_image_id: list[str]`
  - Yields `batch_image: list[np.ndarray]` where each image is `H×W×3`, RGB, `uint8`

This avoids the inhomogeneous-shape failure and delegates resizing to model-side preprocessing.

### 2) `TSNPredictor` owns the single preprocessing pipeline

File: `intra_dataset_code/tsn_predict.py`

Updated `self.transform` to be the only place that performs preprocessing:

- `Resize((224, 224))`
- `ToTensor()` (for `uint8` inputs: converts to `float32`, scales to `[0, 1]`, and changes layout `HWC → CHW`)
- `Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5))`

This guarantees each image becomes a fixed-shape tensor before batching (`torch.stack`).

## Compatibility notes

- `main.run_test()` iterates `for image_id, image in image_iter:` and then calls `detector.predict(image)`.
  - `image_id` is now a `list[str]` (instead of a NumPy array), but it is still iterable and works with the existing loop.
  - `image` is now a `list[np.ndarray]` (instead of a NumPy array batch). `TSNPredictor.predict()` already iterates over `images`, so this remains compatible.

## Verification

Smoke test (first batch + predict on a small subset) succeeded:

- Batch produced: `list` of 1024 image ids and `list` of 1024 images (variable shapes)
- `TSNPredictor.predict(images[:8])` produced probabilities of shape `(8, 2)`

