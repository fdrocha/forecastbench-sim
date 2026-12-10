# fbs-micropolis: the fbs CLI plus the Micropolis world and its engine (Node, pnpm, prebuilt WASM).
# Built by `fbs --env <env> deploy` with Cloud Build, from `git archive` of the commit (repo root as context).
FROM node:22-bookworm-slim AS node

FROM python:3.13-slim

COPY --from=node /usr/local/bin/node /usr/local/bin/node
COPY --from=node /usr/local/lib/node_modules /usr/local/lib/node_modules
RUN ln -s ../lib/node_modules/corepack/dist/corepack.js /usr/local/bin/corepack \
    && ln -s ../lib/node_modules/npm/bin/npm-cli.js /usr/local/bin/npm \
    && corepack enable pnpm
COPY --from=ghcr.io/astral-sh/uv:0.13.0 /uv /usr/local/bin/uv
ENV UV_PYTHON_DOWNLOADS=never UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy COREPACK_ENABLE_DOWNLOAD_PROMPT=0

WORKDIR /app
COPY worlds/micropolis/MicropolisCore worlds/micropolis/MicropolisCore
RUN cd worlds/micropolis/MicropolisCore && pnpm install --frozen-lockfile

COPY pyproject.toml uv.lock ./
COPY packages/fbsim-core packages/fbsim-core
COPY packages/fbsim-benchmark packages/fbsim-benchmark
COPY packages/fbsim-live packages/fbsim-live
COPY worlds/micropolis worlds/micropolis
RUN uv sync --frozen --no-dev --package fbsim-live --extra micropolis

ARG FBS_COMMIT
ARG FBS_IMAGE
ENV FBS_COMMIT=${FBS_COMMIT} FBS_DIRTY=false FBS_IMAGE=${FBS_IMAGE}

ENTRYPOINT ["/app/.venv/bin/fbs"]
