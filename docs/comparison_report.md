# Vehicle image comparison report

Phase 4, 2026-12-11. This covers how the system decides whether the vehicle in the Second Weight photo is the one in the
First Weight photo.

## Result

Tested on 519 vehicles (851 photos) kept out of all tuning: 322 pairs of the same vehicle and 20,000 pairs of different ones.

| | Numbers used | Numbers hidden, looks only |
|---|---|---|
| Same vehicle, system says SAME | 99.1% | 72.4% (95% interval 65% to 79%) |
| Same vehicle, left to the operator | 0.9% | 25.2% |
| Same vehicle, wrongly called DIFFERENT | 0% | 2.5% |
| Different vehicles, wrongly called SAME | 0% | 0.8% |

Looks alone: AUC 0.989, equal error rate 4.4%.

**What this means at the weighbridge.** When both numbers can be read, the decision is dependable. When one cannot, looks alone
cannot tell two vehicles of the same model and colour apart, so the operator must confirm. The application enforces this.

## Read these limits first

1. **No goods trucks.** The photos are cars (282 pairs) and buses (40 pairs), all grayscale. Truck accuracy is unknown until site
   photos arrive.
2. **The "numbers used" results are flattering.** Pairs of the same vehicle could only be found in photos whose number was read
   with confidence, so those photos have easy plates. The "looks only" results do not depend on this.
3. **Most same-vehicle photos were taken in one session**, in the same place and minutes apart. At a weighbridge the two photos
   can be hours apart.
4. **Light and weather below are simulated** on daylight photos. The same simulations were used, on other vehicles, to set the
   system up, so real conditions may score lower.
5. **The test set was used twice.** The first version, DINOv2 alone, scored 64.3% where this one scores 72.4%. The change to the
   second version was decided on development vehicles, not on that result.

## How it decides

1. Find the vehicle and cut it out of each photo.
2. Read both numbers.
3. Describe how each vehicle looks, whole and front, as a list of numbers, and compare the two lists.
4. Combine both:

| Numbers | Looks | Decision |
|---|---|---|
| Both trusted and equal | Alike or unclear | SAME |
| Both trusted and equal | Clearly unlike | SAME, with a warning that the plate may have been swapped. Operator must confirm |
| Both trusted, one character apart | Any | REVIEW, may be a misreading |
| Both trusted and different | Any | DIFFERENT, with a fraud alert |
| Not both trusted, but readings equal | Alike or unclear | SAME |
| Not both trusted, and readings clearly differ | Alike | REVIEW |
| Not both trusted | Alike | SAME, but the operator must confirm |
| Not both trusted | Unlike | DIFFERENT, no fraud alert. Operator must confirm |
| Not both trusted | Unclear | REVIEW |

The two limits, 0.9338 for SAME and 0.3775 for DIFFERENT, were chosen on 531 development vehicles so that looks alone are wrong
at most 1% of the time when saying SAME and 2% when saying DIFFERENT.

## By condition

The second photo is changed, the first is not.

| Condition | Number used: SAME | Number used: wrongly SAME | Looks only: SAME | Looks only: wrongly DIFFERENT | Looks only: wrongly SAME |
|---|---|---|---|---|---|
| Same light | 99.1% | 0.00% | 72.4% | 2.5% | 0.81% |
| Dusk | 98.5% | 0.00% | 72.4% | 2.8% | 0.84% |
| Night | 91.0% | 0.08% | 57.8% | 3.1% | 0.73% |
| Harsh sun | 95.3% | 0.03% | 65.5% | 2.8% | 0.76% |
| Glare | 99.1% | 0.01% | 67.1% | 2.5% | 0.78% |
| Rain | 91.0% | 0.03% | 53.1% | 3.7% | 0.63% |
| Fog | 99.1% | 0.01% | 73.3% | 2.8% | 0.86% |
| Motion blur | 60.6% | 0.66% | 64.6% | 3.1% | 0.75% |
| Out of focus | 61.8% | 0.34% | 56.8% | 2.2% | 0.69% |
| Camera moved | 98.8% | 0.00% | 72.1% | 2.5% | 0.83% |
| Load changed | 98.5% | 0.00% | 46.6% | 5.6% | 0.50% |
| Partly blocked | 51.2% | 0.09% | 21.7% | 38.8% | 0.32% |

- **Blur hurts most**, because the number can no longer be read. A short shutter time on the camera prevents it.
- **A blocked view is the worst case.** The application never rejects a vehicle on looks alone; it asks the operator.

## By vehicle type, looks only

| Type | Same pairs | AUC | Says SAME | Wrongly SAME |
|---|---|---|---|---|
| Cars | 282 | 0.993 | 75.2% | 0.45% |
| Buses | 40 | 0.921 | 52.5% | 4.9% |

The buses are one depot's near-identical fleet, which is closest to a transporter with many identical trucks. **4.9% is above the
1% aim.** Forty pairs is few, but expect this with identical trucks, and rely on the number.

## Look-alikes

The hardest cases: 851 pairs, each a vehicle with the different vehicle that looks most like it.

| | Number readable | Number hidden |
|---|---|---|
| DIFFERENT (right) | 97.1% | 10.9% |
| Left to the operator | 2.9% | 42.0% |
| SAME (wrong) | 0% | 47.1% |

The wrong ones are the same model and colour. The same vehicle is most often missed when a boot or bonnet is open in one photo.
Example pictures are in `data/processed/vehicles/examples_*.jpg`, which is not in git.

## Models compared

All three are pretrained and not trained on vehicles here. Chosen on development vehicles, averaged over the 12 conditions:

| Model | Same pairs accepted at 1% wrongly accepted |
|---|---|
| DINOv2 and CLIP together (chosen) | 67% |
| DINOv2 | 59% |
| CLIP | 53% |

Straight out of the box on the test vehicles, before any calibration:

| Model | AUC | Accepted at 1% |
|---|---|---|
| DINOv2 | 0.866 | 23% |
| CLIP | 0.922 | 40% |
| VeRi re-ID model | 0.934 | 30% |

The VeRi model is made for this task, but its training data needs an access request, so it was only measured, not used.

## Next: site photos

The biggest gain will come from the client's own trucks.

1. Every weighing in the application already saves two linked photos and the operator's answer.
2. After about 200 checked pairs, choose the two limits again from them. This is part of Phase 8.
3. After about 1,000 vehicles, fine-tune the model on them.
4. Never change the model during the 7-day test.

To repeat this test, in the `vrs` environment: `python -I scripts/eval_matcher.py`
