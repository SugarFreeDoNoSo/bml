# syntax=docker/dockerfile:1@sha256:4edf897a3ffa55b89f906fc8cc78afdb3f1834cc9c7083565e611a8a7d5fe99e
# Source-only runtime, --platform=linux/amd64. No compiler/model/keys in any layer.
FROM python:3.12.12-slim-bookworm@sha256:593bd06efe90efa80dc4eee3948be7c0fde4134606dd40d8dd8dbcade98e669c AS pilot
ARG SOURCE_COMMIT=unknown
LABEL org.opencontainers.image.title="BML native FFN fragment pilot roles" \
      org.opencontainers.image.revision=$SOURCE_COMMIT
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /opt/bml
COPY --chmod=0444 tools/validate_fragment_elf.py ./validate_fragment_elf.py
COPY --chmod=0444 tools/validate_fragment_tcp.py ./validate_fragment_tcp.py
COPY --chmod=0444 tools/fragment_private_transport.py ./fragment_private_transport.py
COPY --chmod=0444 tools/validate_fragment_private.py ./validate_fragment_private.py
COPY --chmod=0444 tools/validate_ffn_fragment_private.py ./validate_ffn_fragment_private.py
USER 1000:1000
ENTRYPOINT ["python", "/opt/bml/fragment_private_transport.py"]
