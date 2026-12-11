# Vehicle Recognition System

AI-based vehicle recognition for a weighbridge: number-plate reading (ANPR), same-vehicle verification
between the first and second weighing, vehicle and transaction records, and automatic test reports.

Everything runs on your own machine. No photo or record is sent anywhere.

## What you need

| | |
|---|---|
| Graphics card | NVIDIA with 6 GB or more, 4 GB of it free. The app uses about 3 GB |
| System | Linux, or Windows 11 with [WSL2 and Ubuntu](https://learn.microsoft.com/windows/wsl/install) |
| Driver | A recent NVIDIA driver. On Windows, install it in Windows, not inside WSL |
| Docker | [Docker Engine](https://docs.docker.com/engine/install/) on Linux, or [Docker Desktop](https://docs.docker.com/desktop/features/wsl/) with WSL integration switched on |
| Space | 16 GB of memory, 30 GB of disk |
| Google Chrome | Only for making PDF reports. Word reports work without it |

## Install and run

On Windows, do this in the Ubuntu window, and keep the project in your Ubuntu home folder.

```bash
git clone https://github.com/vaidyapavan/vehicle-recognition.git vehicle-recognition
cd vehicle-recognition
scripts/install.sh      # once. Downloads about 6 GB. If it stops, run it again
scripts/start.sh        # then open http://localhost:8770
```

Choose **Sign up** on the first page to make an account, and then **Choose a photo** on the Weighing screen.

```bash
scripts/stop.sh         # stop it
git pull && scripts/install.sh && scripts/stop.sh && scripts/start.sh      # update it
```

Daily use, backups and errors are in [docs/RUNBOOK.md](docs/RUNBOOK.md).

| What it does | Screen |
|---|---|
| Image recognition and comparison | Weighing, Image comparison |
| Records: create, read, update, delete | Vehicle master, Transactions, Photos, and the CRUD test on the 7-day test screen |
| Vehicle number recognition | Weighing, Number recognition |
| 7-day test and reports | 7-day test |

`scripts/start.sh --demo` starts a second copy with its own database, at http://localhost:8771, for trying things out. Do not run both on a
6 GB card.

**Training and scoring** need photos that are not in this repository, so most of the rest of this page is for developing the system further.

## Developing: environments

There are separate Python 3.11 environments, so that PyTorch and PaddlePaddle do not fight over CUDA libraries.
`scripts/install.sh` makes the first two.

| Environment | Purpose | Requirements |
|---|---|---|
| `vrs` | Detection, matching, API, reports | [requirements/run.txt](requirements/run.txt). For training too: [vrs.txt](requirements/vrs.txt), then [vrs-nodeps.txt](requirements/vrs-nodeps.txt) with `--no-deps` |
| `vrs-ocr` | PaddleOCR | [requirements/vrs-ocr.txt](requirements/vrs-ocr.txt) |
| `vrs-alt` | Load tests only | [requirements/vrs-alt.txt](requirements/vrs-alt.txt) |
| `vrs-export` | TensorRT export only | [requirements/vrs-export.txt](requirements/vrs-export.txt) |

They live in a user-level Miniforge at `~/miniforge3`. The system's Python is left alone. `export PYTHONNOUSERSITE=1` before calling
one directly, or packages in `~/.local` may override the ones in the environment.

## Check the environments

```bash
export PYTHONNOUSERSITE=1
scripts/check_gpu_free.sh                                        # free VRAM, fails under 12 GB
~/miniforge3/envs/vrs/bin/python     scripts/check_env_vrs.py    # PyTorch + YOLO on the GPU
~/miniforge3/envs/vrs-ocr/bin/python scripts/check_env_ocr.py    # PaddleOCR on the GPU
```

## Prepare the plate dataset (Phase 1)

Download NPDS in a browser from https://data.mendeley.com/datasets/sxrnr7hwtk/1 (the site blocks shell
downloads) and put the zip in `data/raw/npds/`. Then:

```bash
V=~/miniforge3/envs/vrs/bin/python; O=~/miniforge3/envs/vrs-ocr/bin/python
$V -I scripts/prepare_npds.py extract          # unzip
$V -I scripts/prepare_npds.py inspect          # structure, classes, counts
$O -I scripts/read_plates.py                   # GPU, about 30 minutes. Can be stopped and run again
$V -I scripts/find_turned.py                   # GPU, about 3 minutes. Finds sideways and upside-down images
$V -I scripts/prepare_npds.py build            # YOLO dataset + data/processed/dataset_report/
```

`-I` stops Python from importing anything that may sit beside the downloaded files.

The split keeps all copies of one photo together, and all photos of one vehicle, matched by plate number. Sideways and
upside-down images are removed. `build` re-checks the result on disk and fails if anything crosses splits.

## Train the plate detector (Phase 2)

Results: [docs/plate_detector_report.md](docs/plate_detector_report.md). Settings: [configs/plate_detector.yaml](configs/plate_detector.yaml).

```bash
# Training takes about 3 hours for both. Survives a disconnect, and resumes if run again
setsid nohup $V -I scripts/train_plate.py yolo11s yolo11m > logs/phase2_train.log 2>&1 < /dev/null &
$V -I scripts/eval_plate.py yolo11s yolo11m            # validation: choose a model and threshold
$V -I scripts/eval_plate.py yolo11s --test             # test: final score only
~/miniforge3/envs/vrs-export/bin/python -I scripts/export_plate.py yolo11s    # TensorRT, several minutes
$V -I scripts/bench_plate.py yolo11s                   # speed
```

To stop training: `pkill -u $USER -f scripts/train_plate.py`. Killing only the main process leaves workers holding GPU memory.

## Read number plates (Phase 3)

Results: [docs/anpr_report.md](docs/anpr_report.md). Settings: [configs/anpr.yaml](configs/anpr.yaml).

```bash
$V -I scripts/read_photo.py photo.jpg          # plates in a photo, as JSON
```

```python
from src.anpr.pipeline import Anpr

with Anpr.from_config() as anpr:               # loads the models: keep it and reuse it
    result = anpr(image)                       # BGR, as cv2.imread gives it
    print(result.text, result.confidence, result.best.trusted)
```

To check plate numbers by hand and score the system:

```bash
$V -I scripts/cut_plates.py                    # once: cut the plates out of the dataset
$V -I scripts/prefill_labels.py test           # or: prefill_labels.py site1 --images folder/
$V -I scripts/label_plates.py test             # open the link it prints. Ctrl+C to stop
$V -I scripts/eval_anpr.py test                # score
```

Answers are in `data/processed/labelling/<name>/labels.csv`. This is not in git, so keep a copy.

## Compare vehicles (Phase 4)

Results: [docs/comparison_report.md](docs/comparison_report.md). Settings: [configs/matching.yaml](configs/matching.yaml).

```python
from src.matching.compare import VehicleMatcher

with VehicleMatcher.from_config() as matcher:
    result = matcher.compare(first_photo, second_photo).decision
    print(result.decision, result.confidence, result.reason)
```

```bash
$V -I scripts/train_matcher.py     # calibrate on the development vehicles, choose the thresholds
$V -I scripts/eval_matcher.py      # score on the test vehicles, about 15 minutes
```

## The application (Phases 5 to 7)

| Part | Where |
|---|---|
| API, sign-in, cameras, errors | [src/api/](src/api/) |
| Screens: plain HTML, CSS and JavaScript, nothing to build | [src/ui/static/](src/ui/static/) |
| Tables and migrations | [src/db/](src/db/) |
| Test results and reports | [src/reports/](src/reports/) |

The database runs in Docker. The application does not, because a container with CUDA and both model environments would take about
20 GB of the nearly full system disk.

```bash
VRS_DB_NAME=vrs_demo $V -I scripts/dry_run.py     # rehearse seven days. Empties the demonstration database first
~/miniforge3/envs/vrs-alt/bin/locust -f scripts/load_test.py --headless -u 10 -r 2 -t 60s --host http://localhost:8771
```

After changing the tables: `$V -m alembic revision --autogenerate -m "what changed"`, then `scripts/setup.sh`.

## Tests

```bash
PYTHONNOUSERSITE=1 ~/miniforge3/envs/vrs/bin/python -m pytest
```

They need the database to be running, and use a separate one called `vrs_test`.

## Architecture

```
Camera (RTSP / USB / upload)
        |
        v
FastAPI backend ------------> PostgreSQL
        |
        +-> Vehicle detector (YOLO11)   -> vehicle crop
        +-> Plate detector (YOLO11)     -> plate crop
        +-> OCR (PaddleOCR)             -> validated plate number
        +-> Matcher (plate + embedding) -> SAME / DIFFERENT / REVIEW
        |
        v
Operator web UI -> evaluation log -> daily and final reports
```

## Layout

| Path | Contents |
|---|---|
| `configs/` | YAML configuration |
| `src/` | `dataprep`, `detection`, `anpr`, `matching`, `api`, `db`, `reports`, `ui` packages |
| `scripts/` | Data preparation, training, evaluation and check scripts |
| `tests/` | pytest tests |
| `data/` | `raw`, `processed`, `site` for the weighbridge's photos, `site_demo` (not in git) |
| `models/` | Trained weights (not in git) |
| `reports/` | Reports for the client (not in git) |
| `logs/` | Long-running job logs (not in git) |

## Credits

Plate detection data: Indian Number Plate Dataset (NPDS), Mendeley Data,
[10.17632/sxrnr7hwtk.1](https://data.mendeley.com/datasets/sxrnr7hwtk/1), CC BY 4.0.

Models: Ultralytics YOLO11 (AGPL-3.0), PaddleOCR (Apache 2.0), DINOv2 (Apache 2.0), CLIP (MIT). Font: Barlow (SIL Open Font License).
YOLO11's licence asks anyone who offers the system to others to publish its source code, or to buy a licence from Ultralytics.
