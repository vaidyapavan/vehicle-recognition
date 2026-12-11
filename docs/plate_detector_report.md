# Number-plate detector report

Phase 2, 2026-12-11. Scores are on the held-out test split: 320 photos, 340 plates. The model and its confidence threshold
were chosen on validation, and the test split was scored once.

## Result

**YOLO11s** is the chosen detector. At a confidence of 0.53 on the test split:

| Measure | Score | 95% interval |
|---|---|---|
| Plates found (recall) | 98.5% (335 of 340) | 96.8% to 99.7% |
| Detections that are correct (precision) | 98.0% (335 of 342) | 96.4% to 99.4% |
| Photos whose largest plate was found | 99.7% | 99.0% to 100% |
| mAP50 | 0.987 | |
| mAP50-95 | 0.771 | |

The five missed plates are all small and far away. At least six of the seven wrong detections look like real plates that
the dataset did not label, so real precision is probably higher.

| Plate width in a 640-pixel image | Plates | Found |
|---|---|---|
| Under 64 px | 47 | 89.4% |
| 64 to 127 px | 129 | 100% |
| 128 px and over | 164 | 100% |

For the site this means: place the camera so the plate is at least a tenth of the picture's width.

## YOLO11s or YOLO11m

| | YOLO11s | YOLO11m |
|---|---|---|
| Validation mAP50 / mAP50-95 | 0.985 / 0.770 | 0.985 / 0.761 |
| Validation plates found with at most 10 wrong detections | 339 of 348 | 338 of 348 |
| Test mAP50 / mAP50-95 | 0.987 / 0.771 | 0.983 / 0.757 |
| Test plates found / wrong detections | 335 / 7 | 333 / 14 |
| Weights file | 18 MB | 39 MB |

YOLO11s was chosen on the validation rows: equal detection, tighter boxes and half the size. The test rows agree.

## Difficult conditions

Simulated on the same test photos. Real site photos may behave differently.

| Condition | Plates found | Correct detections |
|---|---|---|
| As is | 98.5% | 98.0% |
| Night | 96.8% | 97.9% |
| Glare | 96.2% | 97.9% |
| Rain | 97.4% | 98.2% |
| Fog | 96.5% | 99.1% |
| Out of focus | 95.0% | 98.8% |
| Low resolution | 95.0% | 98.8% |
| Strong motion blur | 87.6% | 99.7% |
| Colour | 97.9% | 96.8% |

Motion blur is the weak point. Weigh vehicles stationary, or use a fast shutter.

## Speed on the L40S

One 1920x1080 frame, from camera image to plate boxes. Other users' jobs were using 40 to 65% of the GPU at the time.

| Format | YOLO11s typical | YOLO11s slowest 5% | YOLO11m typical | YOLO11m slowest 5% |
|---|---|---|---|---|
| PyTorch FP32 | 10.8 ms | 14.6 ms | 11.7 ms | 16.5 ms |
| PyTorch FP16 | 10.8 ms | 14.4 ms | 11.7 ms | 15.7 ms |
| **TensorRT FP16** | **8.3 ms** | **11.0 ms** | 8.8 ms | 11.6 ms |

The network itself takes 0.8 ms in TensorRT, against 3.4 ms in PyTorch FP16. The rest is image preparation. Accuracy is the
same in all formats, within 0.001 mAP. The target is one second per transaction.

## Training

8,195 NPDS images at 640 pixels, AdamW at 0.0005, no flips, small turns, and added night, blur, noise, rain, fog and colour
tint. YOLO11s stopped at epoch 123 (best 103) and YOLO11m at 104 (best 84). Settings are in `configs/plate_detector.yaml`.

The detector adds a 16-pixel grey margin to every image. Without it, boxes came out 1 to 2 pixels too large on each side.

## Limits

- **No goods trucks** were seen in the samples of the dataset we looked at. Accuracy on weighbridge trucks is unknown until site photos
  arrive.
- **All training photos are grayscale.** The colour row above is simulated.
- **104 of the 320 test photos may be mirrored.** On those, 96.6% of plates were found, against 99.5% on the confirmed upright ones.
- **89 of the test photos** have no plate readable in any copy, so a repeat of the same vehicle in training cannot be ruled out.

## Credits

Indian Number Plate Dataset (NPDS), Mendeley Data, DOI 10.17632/sxrnr7hwtk.1, CC BY 4.0. Ultralytics YOLO11, AGPL-3.0.
