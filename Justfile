set shell := ["bash", "-euo", "pipefail", "-c"]

default: setup

# Fetch the pinned Python and uv image used by the assessment.
setup:
    docker compose pull app

# Generate missing summaries and evaluate both saved versions in Docker.
pipeline:
    docker compose run --rm -T app uv run --locked --no-dev --env-file .env python evaluate_summaries.py --generate

# Start the viewer at http://localhost:${APP_PORT:-8000}, and wait until it's up.
up:
    docker compose up -d --wait
    @echo "Viewer: http://localhost:${APP_PORT:-8000}"

# Stop the viewer and keep the dependency volume.
down:
    docker compose down

# Check the viewer and pipeline with Ruff and Pyrefly.
lint:
    docker compose run --rm -T app sh -ec 'uv run --locked ruff check && uv run --locked ruff format --check && uv run --locked pyrefly check'
