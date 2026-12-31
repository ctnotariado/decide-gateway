ARG VLLM_VERSION=v0.36.0
FROM vllm/vllm-openai:${VLLM_VERSION}

COPY pyproject.toml README.md /opt/decide-gateway/
COPY decide /opt/decide-gateway/decide

# Install decide-gateway into vLLM's Python environment without modifying any
# pre-installed vLLM/CUDA/PyTorch dependencies and without network access.
RUN uv pip install --system --no-deps --no-build-isolation --compile-bytecode /opt/decide-gateway \
    && rm -rf /opt/decide-gateway

# Enable the endpoint plugin while preserving vLLM's default LoRA resolvers,
# and keep the Python FastAPI frontend active so endpoint plugins are loaded.
ENV VLLM_PLUGINS="decide_gateway,lora_filesystem_resolver,lora_hf_hub_resolver" \
    VLLM_USE_RUST_FRONTEND="0"
