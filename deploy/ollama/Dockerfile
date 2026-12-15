# Ollama for TAE's mission-intent parser, as a private Railway service.
# Railway: new service from this repo, Root Directory = deploy/ollama, no public domain.
# TAE reaches it at http://ollama.railway.internal:11434 (service name "ollama").
#
# The model is pulled at build time, so the service needs no volume: redeploys have no
# downtime and no manual pull.  Bump OLLAMA_VERSION deliberately (qwen3.5 needs a recent one).
ARG OLLAMA_VERSION=latest
FROM ollama/ollama:${OLLAMA_VERSION}

ARG INTENT_MODEL=qwen3.5:2b

# [::] — Railway's private network resolves service names over IPv6 (IPv4 too in new projects)
ENV OLLAMA_HOST=[::]:11434 \
    OLLAMA_KEEP_ALIVE=10m

RUN (ollama serve > /tmp/ollama-build.log 2>&1 &) \
    && for i in $(seq 1 30); do ollama list > /dev/null 2>&1 && break; sleep 1; done \
    && ollama pull ${INTENT_MODEL} \
    && ollama list
