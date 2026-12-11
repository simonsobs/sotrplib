FROM python:3.13-slim AS build

# Pixell builds from source on platforms without a wheel.
RUN apt-get update \
    && apt-get install -y --no-install-recommends gcc gfortran libc6-dev make \
    && rm -rf /var/lib/apt/lists/*
RUN python -m venv /opt/worker
ENV PATH="/opt/worker/bin:$PATH"

WORKDIR /build/lightcurvedb
ADD https://github.com/simonsobs/soauth.git /build/soauth
COPY --from=workspace-lightcurvedb /pyproject.toml .
COPY --from=workspace-lightcurvedb /lightcurvedb ./lightcurvedb
COPY --from=workspace-lightcurvedb /socat ./socat
COPY --from=workspace-lightcurvedb /mapcat ./mapcat
RUN python -m pip install --no-cache-dir /build/soauth ".[map-tools,source-tools]"

WORKDIR /build/sotrplib
COPY pyproject.toml .
COPY sotrplib ./sotrplib
RUN python -m pip install --no-cache-dir .

FROM python:3.13-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgfortran5 libgomp1 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=build /opt/worker /opt/worker
ENV PATH="/opt/worker/bin:$PATH" PYTHONUNBUFFERED=1

ENTRYPOINT ["sotrp-historical-extract"]
CMD ["--run-root", "/data/extraction-runs", "--poll-seconds", "30"]
