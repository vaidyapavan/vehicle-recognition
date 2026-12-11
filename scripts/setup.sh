#!/usr/bin/env bash
# Prepare the application: make passwords, start the database, create its tables. Safe to run again.
set -euo pipefail
cd "$(dirname "$0")/.."
PY="$HOME/miniforge3/envs/vrs/bin/python"
if [[ ! -f .env ]]; then
  umask 077
  sed -e "s|^VRS_DB_PASSWORD=.*|VRS_DB_PASSWORD=$(openssl rand -hex 16)|" \
      -e 's|[[:space:]]*#.*$||' .env.example > .env
  echo "Database password written to .env"
fi
docker compose up -d --wait db
for db in vrs_demo vrs_test; do
  docker exec vrs-db psql -U vrs -d vrs -tAc "SELECT 1 FROM pg_database WHERE datname='$db'" | grep -q 1 ||
    docker exec vrs-db createdb -U vrs "$db"
done
export PYTHONNOUSERSITE=1
for db in vrs vrs_demo; do VRS_DB_NAME=$db "$PY" -m alembic upgrade head; done
echo "Ready. Start the application with scripts/start.sh"
