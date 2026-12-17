# syntax=docker/dockerfile:1
# Build this from the root of the repository, or use docker_build.sh
FROM ghcr.io/astral-sh/uv:0.13.15@sha256:9e1afff0fa28872489c48436636abdb8b81f1a7cb4ad2052e73cb28b834f0027 AS uv

FROM python:3.12

LABEL maintainer="Paul Hancock <paul.hancock@curtin.edu.au>"

COPY --from=uv /uv /uvx /bin/

# Use the python of this image, and install into a place that all users can read
ENV UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/opt/aegean \
    UV_LINK_MODE=copy

# Dependencies before the code, so a code change doesn't reinstall them
WORKDIR /treasure-island
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    uv sync --frozen --no-dev --compile-bytecode --no-install-project

# The whole repository is needed, as the version comes from the git tags. It is
# only mounted, so it isn't part of the image
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,target=/treasure-island,rw \
    uv sync --frozen --no-dev --compile-bytecode --no-editable

ENV PATH="/opt/aegean/bin:${PATH}"
WORKDIR /root
