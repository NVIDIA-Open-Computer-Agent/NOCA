# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

FROM nvcr.io/nvidia/base/ubuntu:24.04@sha256:d9461f428eea54e553add3a5158a0f245c6e1ea73efc59fff8e98e3d4a38e378 AS base
COPY scripts/apt-update.sh /usr/local/bin/noca-apt-update
RUN sh /usr/local/bin/noca-apt-update -y --no-install-recommends --only-upgrade \
        apt=2.8.4ubuntu0.1 libapt-pkg6.0t64=2.8.4ubuntu0.1 \
    && rm -rf /var/lib/apt/lists/*
RUN mkdir -p /opt/noca \
    && dpkg-query -W -f='${binary:Package}\t${Version}\t${source:Package}\t${source:Version}\n' \
        > /opt/noca/base-packages.tsv

FROM base AS build
RUN sh /usr/local/bin/noca-apt-update -y --no-install-recommends \
        python3.12=3.12.3-1ubuntu0.19 \
        python3.12-minimal=3.12.3-1ubuntu0.19 \
        python3.12-venv=3.12.3-1ubuntu0.19 \
        libpython3.12-minimal=3.12.3-1ubuntu0.19 \
        libpython3.12-stdlib=3.12.3-1ubuntu0.19 \
        ca-certificates libexpat1=2.6.1-2ubuntu0.9 python3 python3-venv \
    && rm -rf /var/lib/apt/lists/* \
    && python3 -m venv /opt/build-venv
ENV PATH="/opt/build-venv/bin:${PATH}"
WORKDIR /build
COPY pyproject.toml uv.lock README.md LICENSE NOTICE THIRD_PARTY_NOTICES.md ./
COPY third_party/ ./third_party/
COPY src/ ./src/
RUN python -m pip install --no-cache-dir uv==0.12.7 \
    && uv export --frozen --no-dev --no-emit-project --output-file /tmp/requirements.txt > /dev/null \
    && python -m pip wheel --no-cache-dir --require-hashes --wheel-dir /wheels -r /tmp/requirements.txt \
    && python -m pip wheel --no-cache-dir --no-deps --wheel-dir /wheels .

# Export the exact application wheel installed below for local qualification.
FROM scratch AS wheel
COPY --from=build /wheels/noca_agent-*.whl /

FROM base AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    LANG=C.UTF-8 \
    NOCA_AGENT_STATE_DIR=/var/lib/noca \
    SHELL=/bin/bash
RUN sh /usr/local/bin/noca-apt-update -y --no-install-recommends \
        python3.12=3.12.3-1ubuntu0.19 \
        python3.12-minimal=3.12.3-1ubuntu0.19 \
        python3.12-venv=3.12.3-1ubuntu0.19 \
        libpython3.12-minimal=3.12.3-1ubuntu0.19 \
        libpython3.12-stdlib=3.12.3-1ubuntu0.19 \
        bash ca-certificates libexpat1=2.6.1-2ubuntu0.9 libseccomp2 openssh-client procps python3 python3-pip python3-venv sshpass \
    && rm -rf /var/lib/apt/lists/* \
    # Sandbox/SSH terminals may omit /usr/local/bin from PATH. Keep both names
    # on the system PATH using the same interpreter as the installed agent.
    && ln -s /usr/bin/python3 /usr/bin/python \
    # Existing relay launchers also use the previous image's absolute path.
    && ln -s /usr/bin/python3.12 /usr/local/bin/python \
    && ln -s /usr/bin/python3.12 /usr/local/bin/python3 \
    && ln -s /usr/bin/python3.12 /usr/local/bin/python3.12 \
    && groupadd --gid 10001 agent \
    && useradd --uid 10001 --gid agent --create-home --shell /bin/bash agent \
    && install -d -o agent -g agent -m 700 /var/lib/noca
COPY --from=build /wheels /wheels
# Ubuntu marks its Python environment as externally managed. Install the locked
# application wheels into /usr/local; leave APT-managed files under /usr intact.
RUN python3 -m pip install --break-system-packages --no-cache-dir --no-index \
        --find-links=/wheels /wheels/noca_agent-*.whl \
    && rm -rf /wheels
COPY compliance/ /opt/noca/build-inputs/compliance/
COPY third_party/ /opt/noca/build-inputs/third_party/
COPY scripts/prepare-publishing.py /opt/noca/build-inputs/scripts/prepare-publishing.py
COPY scripts/check-publishing.py /opt/noca/build-inputs/scripts/check-publishing.py
COPY LICENSE NOTICE README.md /opt/noca/
RUN python3 /opt/noca/build-inputs/scripts/prepare-publishing.py capture
USER agent
WORKDIR /home/agent
ENTRYPOINT ["noca-agent"]
CMD ["--help"]

# Build tools and source downloads stay out of the runnable software layer.
# Recipients receive all collected archives in the final image below.
FROM runtime AS source-bundle
USER root
RUN python3 -c 'from pathlib import Path; p=Path("/etc/apt/sources.list.d/ubuntu.sources"); p.write_text(p.read_text().replace("Types: deb\n", "Types: deb deb-src\n"))' \
    && sh /usr/local/bin/noca-apt-update -y --no-install-recommends dpkg-dev
RUN --mount=type=cache,target=/var/cache/noca-sources,sharing=locked \
    python3 /opt/noca/build-inputs/scripts/prepare-publishing.py collect

FROM scratch AS publishing-artifacts
COPY --from=source-bundle /opt/noca/open-source/ /

FROM runtime AS final
COPY --from=source-bundle /opt/noca/open-source/ /opt/noca/open-source/
USER root
RUN ln -s /opt/noca/open-source/THIRD-PARTY.txt /THIRD-PARTY.txt
USER agent
RUN python3 /opt/noca/build-inputs/scripts/check-publishing.py --bundle-dir /opt/noca/open-source
