# Running the system

For whoever looks after the system during the 7-day test. Run every command from the project folder.

## Start and stop

```bash
scripts/start.sh            # the real system:      http://localhost:8770
scripts/start.sh --demo     # demonstration data:   http://localhost:8771
scripts/stop.sh             # or: scripts/stop.sh --demo
curl localhost:8770/health  # is it well?
```

The first start also makes the database. Each operator chooses **Sign up** on the first page once, then signs in with their username and
password. Their name is shown on the records they change. The real and demonstration copies have separate accounts.

- **Forgotten password:** `~/miniforge3/envs/vrs/bin/python -I scripts/reset_password.py <username>`
- **Stop new sign-ups**, once everyone has an account: set `allow_sign_up: false` in [configs/app.yaml](../configs/app.yaml) and restart.

The application runs in the background and survives closing the terminal. It does not start by itself when the server restarts. To
make it do so, run `crontab -e` and add this line, with the real path:

```
@reboot sleep 60 && /path/to/this/project/scripts/start.sh
```

## Before the test starts

1. **Photos are chosen as files for now**, and weights are typed. To use cameras later, put a camera's address in
   [configs/app.yaml](../configs/app.yaml), or set `computer_camera: true` there for the computer's or phone's own camera, and restart.
2. **Open it to the weighbridge computer**, if that is a different machine. Set `VRS_HOST=0.0.0.0` in `.env` and restart, then open
   `http://<server address>:8770`. Anyone who can open it can then sign up, so stop new sign-ups first. A browser only lets a page use the computer's own camera on `localhost` or over HTTPS, so on another
   machine use a network camera or choose photo files.
3. **Set the first day** on the 7-day test screen.

## Every day of the test

1. Weigh vehicles on the **Weighing** screen.
2. Check the day's photos: **Photos**, then **Not checked yet**. Type the number that is really on the vehicle. Accuracy counts only what
   has been checked, so check all of them, not just the mistakes.
3. Check the day's comparisons: **Image comparison**, then **Not checked yet**.
4. On **7-day test**, run the CRUD test and make the daily report.
5. Run `scripts/backup.sh`.

After day 7, make the five reports on the **7-day test** screen. They can also be made from the command line:

```bash
export PYTHONNOUSERSITE=1; V=~/miniforge3/envs/vrs/bin/python
$V -m src.reports.daily --date 2026-12-18
$V -m src.reports.final
```

## Backup and restore

`scripts/backup.sh` saves the records, photos and reports to `backups/`, and keeps the last 14. That is the same disk, so copy them to
another machine too. To restore, stop the application first. This replaces everything recorded since the backup:

```bash
scripts/stop.sh
docker exec -i vrs-db pg_restore -U vrs -d vrs --clean --if-exists --no-owner < backups/<date>/records.dump
tar -xzf backups/<date>/photos.tar.gz
scripts/start.sh
```

## When something is wrong

Each error shows a sentence on screen. Its code is in the report under "Speed and reliability". The log is `logs/vrs.log`.

| Code | What it means | What to do |
|---|---|---|
| `CAMERA_OFFLINE` | The camera is not answering | Check its power and cable. Upload photos meanwhile |
| `MODELS_LOADING` | The system has just started | Wait a minute |
| `MODELS_FAILED` | The models did not load, usually for lack of graphics memory | `nvidia-smi`, then restart the application |
| `GPU_FULL` | Another program took the graphics memory | Wait. If it repeats, ask that program's owner. Do not stop it yourself |
| `READER_FAILED` | The number reader stopped. It restarts by itself | Try again. See `logs/ocr_worker.log` |
| `BUSY`, `TOO_SLOW` | Too many photos at once | Wait a few seconds |
| `DATABASE_DOWN` | The database is not answering | `docker compose up -d db` |
| `FILE_MISSING` | A photo was removed from the disk | Restore it from a backup |
| `CONFLICT` | Two people edited one record | Reload and edit again |

If other programs share the graphics card, never stop one that is not yours. This system uses about 3 GB, and will not start with less
than 4 GB free.

## Where things are

| What | Where |
|---|---|
| Photos | `data/site/<date>/` |
| Reports | `reports/` |
| Records | Docker volume `vrs_vrs-db`, container `vrs-db`, port 5470 on this machine only |
| Passwords | `.env`, never in git |
| Logs | `logs/` |

## Do not change during the test

Models and thresholds stay as they are for all seven days, so that the days can be compared. They are in
[configs/anpr.yaml](../configs/anpr.yaml), [configs/matching.yaml](../configs/matching.yaml) and `models/`.
