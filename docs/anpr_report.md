# Number-plate reading (ANPR) report

Phase 3, 2026-12-11.

**These scores are provisional.** The true numbers were read by Claude from the pictures, without seeing the OCR output. They
become final when a person has checked them with the labelling page.

## Result

245 test plates whose number can be read by eye with confidence, from detection on the whole photo to the final text:

| Measure | Score |
|---|---|
| Plates read without a single mistake | 91.8% (225 of 245), 95% interval 88.2% to 94.9% |
| Characters read correctly | 96.7% |
| Readings in a valid Indian format | 96.7% |
| Readings the system marks as trusted | 212 of 245 (87%) |
| Trusted readings that are wrong | 4 of 212 (1.9%) |
| Time per photo, detection and reading | 70 ms, 95% under 121 ms |

Every plate in this set was found by the detector, so all the mistakes are reading mistakes.

The other 95 test plates are not scored: 40 cannot be read, 24 are mirrored or sideways because of how the dataset was
augmented, 1 is cut off, and for 30 Claude could only guess. Counting those 30 guesses as true, 84.7% of 275 are exact.

Validation scored 98.4%. The reading rules were tuned there, so the test figure is the one to believe.

## By condition

| Condition | Plates | Exact |
|---|---|---|
| One line | 167 | 94.0% |
| Two lines | 78 | 87.2% |
| Blurred | 82 | 93.9% |
| Tilted more than 10 degrees | 72 | 95.8% |
| Plate under 64 px wide | 22 | 86.4% |
| Dark | 7 | 6 of 7, too few to judge |

Plates can be in several rows. The tags were set automatically and can be corrected while labelling. The dataset has almost
no night photos, so night was simulated on the 251 readable validation plates, given the true box:

| Simulated condition | Exact |
|---|---|
| As is | 98% |
| Fog | 98% |
| Glare | 82% |
| Rain | 79% |
| Night, a quarter of the light plus noise | 73% |
| Low resolution, a third of the detail | 56% |
| Out of focus | 43% |
| Strong motion blur | 16% |

For the site: photograph the vehicle standing still, in focus and with light on the plate.

## OCR engines compared

Same test plates, true box given, and the same format correction for all:

| Engine | Exact | Characters |
|---|---|---|
| PaddleOCR PP-OCRv6, four readings (in use) | 91.8% | 96.9% |
| PaddleOCR PP-OCRv6, one reading | 91.0% | 95.4% |
| fast-plate-ocr `cct-xs-v2-global`, best of its models | 63.7% | 89.3% |
| EasyOCR, best of four settings | 39.6% | 73.8% |

PaddleOCR was chosen on validation, where the order was the same. fast-plate-ocr is trained on plates of other countries.
One of its models has nine character places, so it cannot read most Indian plates at all.

## How it works

1. **Find.** The Phase 2 detector finds plates. Up to four are read per photo.
2. **Cut.** Each is cut out with a 12% margin.
3. **Read four times.** Three sizes, and one with the contrast raised (CLAHE). Different sizes make different mistakes.
4. **Put lines in order.** Two-line plates are joined top to bottom. Lines that do not belong, such as `IND` or `HONDA`, are
   left out when the rest makes a valid number.
5. **Correct.** Look-alike characters are fixed by position, such as `O` for `0` in the number. Text is only changed when that
   gives a valid number with a real state code.
6. **Vote.** The four readings vote. The confidence is the share of the vote, so it drops when readings disagree.

A reading is **trusted** when it is valid and its confidence is at least 0.5. Anything else should go to a person.

On the validation plates, CLAHE helped at night (70% to 73%) and made no difference in good light. Straightening the crop made
no difference, because PaddleOCR already levels each line, so it is not used.

PaddleOCR and the detector need conflicting packages. OCR therefore runs as a helper process that the pipeline starts and, if it
dies, restarts. Both together use 2.1 GB of GPU memory.

## Known limits

- **Plates this dataset does not have.** There are no goods trucks, hardly any plates from outside Gujarat, no colour and no
  photos from this site. Expect a different score at the weighbridge until it is measured there.
- **A Q can be taken for a zero.** PaddleOCR misses the tail of a Q. In the series letters a zero is read as Q, which was right
  in all nine validation cases, but wrong in one test case where the letter was really a D.
- **A plausible but wrong number is possible.** Four trusted test readings were wrong: D read as Q, M as N, 8 as B, and two
  worn letters left out. The same-vehicle check in Phase 4 is a second line of defence.
- **A few vehicles are in two splits.** Seven test vehicles also appear in training (5) or validation (2) photos. The Phase 1
  grouping missed them because the plate could not be read then. The OCR was not trained on this data, so it does not matter
  here, and in Phase 2 it concerns under 3% of the test plates.
