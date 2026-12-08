# Faster R-CNN from Scratch (PyTorch)

A from-scratch PyTorch implementation of **Faster R-CNN (Ren et al., 2015)**, aiming to closely — but not exactly — reproduce paper-level results on Pascal VOC under real compute constraints.

<p align="center">
  <a href="https://huggingface.co/spaces/BorderlineW/faster-rcnn-resnet50"><strong>🚀 Try the Live Demo on Hugging Face Spaces</strong></a>
</p>

**Implementation:** PyTorch · **Backbone:** ResNet-50 · **Dataset:** Pascal VOC 2007+2012

## Table of Contents

- [Overview](#overview)
- [Dataset](#dataset)
- [Backbone](#backbone)
- [Image Preprocessing](#image-preprocessing)
- [Region Proposal Network (RPN)](#region-proposal-network-rpn)
  - [Anchors](#anchors)
  - [Boundary Handling](#boundary-handling-train-vs-test)
  - [Anchor Labeling](#anchor-labeling-iou-based)
  - [RPN Loss](#rpn-loss)
  - [Proposal Generation](#proposal-generation)
- [RoI Pooling](#roi-pooling)
- [Detection Head (Fast R-CNN)](#detection-head-fast-r-cnn)
- [Detection Loss](#detection-loss)
- [Inference and Detection Decoding](#detection-net-inference-decode)
  - [Why Argmax Was Replaced](#why-argmax-was-replaced)
- [Training Protocol](#training-protocol-4-step-alternating-training)
- [Results](#results-voc2007-test)
- [Known Deviations From the Paper](#known-deviations-from-the-paper)

## Overview

This implementation covers the major components of the Faster R-CNN architecture:

- ResNet-50 feature extraction.
- Region Proposal Network (RPN).
- IoU-based anchor assignment and sampling.
- Bounding-box regression and proposal generation.
- RoI Pooling.
- Fast R-CNN classification and class-specific bounding-box regression.
- Four-step alternating training.
- Per-class inference, bounding-box decoding, and NMS.

The implementation follows the original Faster R-CNN training approach while making a few deliberate changes to accommodate available compute.

## Dataset

- **Training:** Pascal VOC 2007 trainval + VOC 2012 trainval (the "07+12" protocol).
  - VOC2007: 5,011 images.
  - VOC2012: 11,540 images.
  - Total: **16,551 training images**.
- Dataset splits are read from each dataset's `ImageSets/Main/trainval.txt`.
- **Evaluation:** VOC2007 test.

VOC2012 test is not used because its ground truth requires submission to the official evaluation server.

**Dataset loading note:** An early implementation mistakenly referenced the `Segmentation`/`Layout` subfolders instead of `ImageSets/Main`, silently reducing the training set to approximately 1,446 images. This was corrected.

## Backbone

- **ResNet-50**, initialized with ImageNet-pretrained weights.
- This differs from the paper's ResNet-101 backbone due to compute constraints.
- The smaller backbone is an intentional trade-off and is expected to contribute to a performance gap relative to the original paper.

## Image Preprocessing

- Resize images so the shorter side is 600 pixels.
- Cap the longer side at 1,000 pixels.
- Preserve the original aspect ratio.
- Images within a batch are padded to the batch's maximum dimensions to create a common image tensor.

The resizing protocol follows the paper. An earlier fixed 224×224 resize was replaced after checking the original paper's preprocessing description.

## Region Proposal Network (RPN)

### Anchors

Nine anchors are generated at each feature-map location:

- **Scales:** 128², 256², 512².
- **Aspect ratios:** 1:1, 1:2, 2:1.

The RPN predicts objectness scores and class-agnostic bounding-box regression deltas for these anchors.

### Boundary Handling (Train vs. Test)

Cross-boundary anchors are handled differently during training and inference.

- **Training:** Anchors extending beyond the image boundary are excluded from the loss. They are ignored rather than labeled positive or negative.
- **Testing:** Anchors are not excluded at this stage. Decoded proposals are clipped to the image boundary.

### Anchor Labeling (IoU-based)

Anchor labels use the following convention:

| Label | Meaning |
|---|---|
| `1` | Positive |
| `-1` | Negative |
| `0` | Ignore |

Assignment rules:

- **Positive:** An anchor with the highest IoU for a ground-truth box, or any anchor with IoU greater than 0.7 with a ground-truth box.
- **Negative:** An anchor with IoU below 0.3 with every ground-truth box.
- **Ignore:** Anchors that satisfy neither positive nor negative conditions.

The highest-IoU assignment is applied last, so it can override a negative or ignore label.

### RPN Loss

- Sample **256 anchors per image**.
- Aim for an approximately 1:1 positive-to-negative ratio.
- If fewer than 128 positive anchors are available, fill the remaining sample with negatives.

Loss components:

1. **Classification:** Cross-entropy over sampled anchors (background vs. foreground).
2. **Regression:** Smooth L1 loss on `(t_x, t_y, t_w, t_h)` deltas, computed only for positive anchors and normalized by the positive-anchor count.

Combined loss:

\[
L = L_{\mathrm{cls}} + \lambda L_{\mathrm{reg}}
\]

where \(\lambda = 10\).

### Proposal Generation

The RPN proposal pipeline follows these steps:

1. Decode anchors using predicted bounding-box deltas.
2. Clip decoded boxes to the image boundary at test time.
3. Remove boxes smaller than 16 pixels.
4. Select the highest-scoring Pre-NMS Top-N proposals.
5. Apply NMS with an IoU threshold of 0.7.
6. Retain the highest-scoring Post-NMS Top-N proposals.

## RoI Pooling

`RoIPool` maps each proposal from absolute image coordinates onto the shared feature map using:

\[
\text{stride} = \frac{\text{image dimension}}{\text{feature map dimension}}
\]

Each projected proposal is divided into bins and max-pooled to produce a fixed **7×7 feature map**.

This implements the original Fast R-CNN RoI Pooling operation, using quantized bin boundaries with `floor`/`ceil` operations. It is not RoIAlign, which uses bilinear interpolation.

Two implementations are available:

- **`loop` (default):** Manually calculates each bin's boundaries and performs max pooling. Each bin covers at least one pixel, even when the projected proposal is smaller than the output size.
- **`adaptive`:** Uses `nn.AdaptiveMaxPool2d` to produce the fixed-size output.

## Detection Head (Fast R-CNN)

The detection head reuses the `conv5_x` stage of an ImageNet-pretrained ResNet-50.

The backbone is split into two parts:

- `conv4_x`: Shared feature extractor used by the RPN.
- `conv5_x`: Per-RoI feature extractor used by the detection head.

BatchNorm affine parameters are frozen, and `.train()` is overridden to keep those BatchNorm layers in evaluation mode. Freezing `requires_grad` alone does not prevent `.train()` from updating BatchNorm running statistics.

After `conv5_x`:

1. Global average pooling is applied.
2. Two sibling linear layers predict classification scores and bounding-box deltas.

**Classification head**
- Outputs `num_classes + 1` logits.
- For Pascal VOC: 20 object classes + 1 background class.

**Bounding-box regression head**
- Outputs `num_classes × 4` deltas.
- Regression is class-specific, unlike the class-agnostic RPN regression head.

## Detection Loss

The Fast R-CNN detection loss consists of:

1. **Classification:** Cross-entropy over sampled proposals (21 classes for VOC, including background).
2. **Regression:** Smooth L1 loss on the predicted deltas for positive proposals, using the deltas corresponding to each proposal's ground-truth class.

Regression details:

- Predicted deltas are gathered from the class-specific `[N, num_classes, 4]` tensor.
- The regression loss is summed and divided by the number of sampled proposals for that image, not just the number of positive proposals.
- Regression targets use `(t_x, t_y, t_w, t_h)` and are normalized by:

\[
\text{delta\_std} = (0.1, 0.1, 0.2, 0.2)
\]

This follows the Fast R-CNN convention for zero-mean, unit-variance targets.

**Important:** Unlike the RPN's unnormalized deltas, detection-head deltas must be multiplied by `delta_std` before decoding them back into boxes. Omitting this step can silently produce incorrect, near-zero-offset predictions.

Combined loss:

\[
L = L_{\mathrm{cls}} + \lambda L_{\mathrm{reg}}
\]

where \(\lambda = 1\), following the Fast R-CNN balancing weight.

## Detection Net (Inference Decode)

The inference wrapper combines the trained detection head with RPN-generated proposals and their RoI-pooled features.

For each image:

1. The detection head processes the proposals in a batch.
2. Every `(proposal, foreground class)` pair whose softmax probability exceeds `score_thresh` is emitted as a candidate.
   - Default `score_thresh`: 0.3.
   - A proposal can produce multiple class-specific detections.
   - A proposal whose highest-scoring class is background can still contribute foreground-class detections.
3. The bounding-box deltas corresponding to each candidate's predicted class are gathered from the class-specific regression tensor.
4. Deltas are unnormalized using `delta_std` and decoded using the inverse center-format bounding-box transform.
5. Boxes are clipped to the image's pre-padding dimensions.
6. Boxes that become smaller than `min_box_size` in either dimension after clipping are discarded.
7. Per-class NMS is applied using `torchvision.ops.batched_nms`.
   - Default NMS IoU threshold: 0.3.
8. The highest-scoring detections are retained, up to `max_detections_per_image`.
   - Default maximum: 100.

### Why Argmax Was Replaced

The initial inference implementation retained only the argmax class for each proposal and discarded proposals when the predicted class was background.

Evaluation showed that this significantly restricted detection recall:

- Detections emitted: 16,819.
- Ground-truth boxes: 14,976.
- Mean detections per ground-truth object: approximately 1.12.
- Mean recall: 0.613.
- RPN proposal recall was approximately 80%.

The limited number of emitted detections capped recall and consequently limited achievable AP. Under the 11-point AP calculation, interpolated precision is zero for recall thresholds above the maximum achieved recall.

The measured mAP was 0.5389, against a recall-imposed ceiling of 0.6046. Precision was already approximately 89% of that ceiling.

The issue was therefore not primarily poor ranking of detections, but objects that never became detections.

The inference implementation was changed to emit every foreground class whose score exceeds the threshold, rather than relying exclusively on the argmax class.

**Per-class NMS is also important:** overlapping detections from different classes should not suppress each other. For example, a `person` detection should not suppress an overlapping `horse` detection.

## Training Protocol (4-Step Alternating Training)

The implementation follows the four-step alternating training approach described in the Faster R-CNN paper.

| Step | What's trained | Backbone |
|---|---|---|
| 1 | RPN (backbone + RPN head, end-to-end) | ImageNet-pretrained, fine-tuned |
| 2 | Fast R-CNN detector, using frozen Step-1 RPN proposals | Fresh ImageNet-pretrained backbone, fine-tuned |
| 3 | RPN again, with the shared backbone frozen | Frozen |
| 4 | Fast R-CNN unique layers only | Frozen |

### Step 1 Hyperparameters

The paper's reported optimization settings include:

- Optimizer: SGD.
- Momentum: 0.9.
- Weight decay: 0.0005.
- Initial learning rate: 0.001.
- Learning rate reduced to 0.0001 after approximately 60k mini-batches, followed by approximately 20k more.

**This project's realized schedule:**

- Batch size: 2, a deliberate deviation for GPU throughput.
- Total training: 10 epochs over VOC 2007+2012.
- Total iterations: approximately 82,760.
- Learning rate: 0.001 for 8 epochs, then 0.0001 for 2 epochs.

The paper's learning-rate schedule was reused with a batch size of 2 rather than 1.

## Results (VOC2007 Test)

### RPN Proposal Recall

| IoU threshold | Recall | GT boxes recalled |
|---|---:|---:|
| ≥ 0.5 | **83.91%** | 219 / 261 |
| 0.3–0.5 | 9.20% | 24 / 261 |
| < 0.3 | 6.90% | 18 / 261 |

### Detection Net (Fast R-CNN Head)

| Score threshold | NMS IoU threshold | mAP @ IoU 0.5 |
|---:|---:|---:|
| 0.1 | 0.3 | **~63%** |
| 0.3 | 0.3 | **62.52%** |

The 0.1 score-threshold configuration produced the best recorded result, approximately 63%. A separate per-class AP breakdown was not recorded for that configuration.

### Per-Class AP Breakdown

Configuration: `score_thresh=0.3`, `nms_iou_thresh=0.3`.

| Class | AP | Final Recall | AP Ceiling | Detections | GT | Difference |
|---|---:|---:|---:|---:|---:|---:|
| aeroplane | 0.6838 | 0.7333 | 0.7273 | 897 | 285 | 26 |
| bicycle | 0.6937 | 0.7953 | 0.7273 | 852 | 337 | 52 |
| bird | 0.6364 | 0.7211 | 0.7273 | 1,359 | 459 | 117 |
| boat | 0.5217 | 0.6540 | 0.6364 | 1,951 | 263 | 130 |
| bottle | 0.2293 | 0.3838 | 0.3636 | 1,934 | 469 | 188 |
| bus | 0.7971 | 0.9014 | 0.9091 | 869 | 213 | 41 |
| car | 0.6796 | 0.7502 | 0.7273 | 4,172 | 1,201 | 340 |
| cat | 0.8025 | 0.8966 | 0.8182 | 764 | 358 | 12 |
| chair | 0.3560 | 0.6389 | 0.6364 | 7,047 | 756 | 618 |
| cow | 0.6692 | 0.7623 | 0.7273 | 805 | 244 | 85 |
| diningtable | 0.6474 | 0.8447 | 0.8182 | 941 | 206 | 93 |
| dog | 0.7892 | 0.8875 | 0.8182 | 1,171 | 489 | 41 |
| horse | 0.7778 | 0.8391 | 0.8182 | 1,022 | 348 | 47 |
| motorbike | 0.6966 | 0.7877 | 0.7273 | 890 | 325 | 44 |
| person | 0.5916 | 0.6879 | 0.6364 | 10,485 | 4,528 | 699 |
| pottedplant | 0.2850 | 0.4729 | 0.4545 | 3,228 | 480 | 112 |
| sheep | 0.5681 | 0.6736 | 0.6364 | 880 | 242 | 69 |
| sofa | 0.6941 | 0.8912 | 0.8182 | 2,019 | 239 | 157 |
| train | 0.7728 | 0.8688 | 0.8182 | 1,163 | 282 | 20 |
| tvmonitor | 0.6119 | 0.7792 | 0.7273 | 2,071 | 308 | 53 |

**Overall results:**

- **mAP @ IoU 0.5:** 0.6252
- Mean final recall: 0.7485
- Total detections: 44,520
- Total non-difficult ground-truth boxes: 12,032
- Difficult ground-truth boxes excluded: 2,944

## Known Deviations From the Paper

| Deviation | Reason | Expected effect |
|---|---|---|
| ResNet-50 instead of ResNet-101 | Compute constraints | Potentially weaker features and lower mAP |
| Batch size 2 instead of 1 | GPU throughput | Changes gradient noise under the reused learning-rate schedule |
| No horizontal-flip augmentation | Not implemented | Omits the paper's 2× augmentation of training data |
| BatchNorm frozen from Step 2 onward | Small batch size makes running-statistic estimates unstable | Intended to maintain stable BatchNorm statistics |

The ResNet-50 backbone may particularly affect challenging classes such as `bottle` and `pottedplant`, which are among the weaker-performing classes in this evaluation.

These deviations were not evaluated through controlled ablation experiments. Therefore, the measured approximately 63% mAP reflects their combined effect, and the contribution of each individual deviation has not been isolated.

---

## Notes

This implementation is intended as an educational and engineering-focused reproduction of Faster R-CNN, with particular attention to the architecture, training procedure, proposal generation, inference decoding, and evaluation behaviour.

For an interactive demonstration, visit the **[Hugging Face Space](https://huggingface.co/spaces/BorderlineW/faster-rcnn-resnet50)**.
