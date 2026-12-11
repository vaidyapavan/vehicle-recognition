#!/usr/bin/env bash
# Save the records, photos and reports to backups/. Keeps the last 14.   scripts/backup.sh
set -euo pipefail
cd "$(dirname "$0")/.."
umask 077
dir="backups/$(date +%Y-%m-%d_%H-%M-%S)"
mkdir -p "$dir" data/site reports
docker exec vrs-db pg_dump -U vrs -Fc vrs > "$dir/records.dump"
tar -czf "$dir/photos.tar.gz" data/site reports
docker exec -i vrs-db pg_restore --list < "$dir/records.dump" > /dev/null     # fails if the copy cannot be read
tar -tzf "$dir/photos.tar.gz" > /dev/null
(cd backups && ls -1d 20*/ 2>/dev/null | head -n -14 | xargs -r rm -r --)
echo "Saved to $dir ($(du -sh "$dir" | cut -f1))"
