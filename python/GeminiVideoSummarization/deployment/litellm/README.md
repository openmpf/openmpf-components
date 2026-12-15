# LiteLLM round-robin deployment

This runs two independent, single-GPU vLLM replicas behind a small HTTP gateway
using **LiteLLM Router 1.106.0**. The component submits independent 30-second chunks
with `OPENAI_MAX_CONCURRENT_REQUESTS=3`, then one text-only synthesis request. All
requests use the same model alias and cycle through replicas 1, 2, 1, 2.
Requests carry their own prompt and media; the gateway stores no conversation.

LiteLLM's default `simple-shuffle` strategy is random or weighted. Exact round robin
uses its documented `Router.set_custom_routing_strategy` hook in
[gateway.py](gateway.py). This is a thin application around the LiteLLM SDK, rather
than the full LiteLLM proxy product and its database/dashboard features.

## Configure and launch

Run these commands from the GeminiVideoSummarization component directory. Check
which GPUs are available, then edit the copied environment file to select two
distinct free GPU IDs and an existing, tested vLLM image tag or digest. No default
GPU assignment is made by Compose.

```bash
nvidia-smi
cp deployment/litellm/.env.example deployment/litellm/.env
${EDITOR:-vi} deployment/litellm/.env
docker compose --env-file deployment/litellm/.env -f deployment/litellm/compose.yaml config --quiet
docker compose --env-file deployment/litellm/.env -f deployment/litellm/compose.yaml up -d --build
```

`VLLM_IMAGE` should reuse the Gemma 4 image built with the component's existing
`Dockerfile.vllm`, which installs its audio dependencies. If that image does not
already exist, build it explicitly:

```bash
docker build -f Dockerfile.vllm -t openmpf_gemini_video_summarization_server:latest .
```

The gateway pins its LiteLLM, FastAPI and Uvicorn versions in `requirements.txt`.
The inference image is selected explicitly because the workspace's vLLM image
includes model and audio fixes. Record a tested image digest for reproducible runs.
Each selected GPU must fit a complete model replica and its KV cache. The example
defaults to `VLLM_MAX_MODEL_LEN=32768` and one active sequence per replica. This
context limit was tested with one Gemma 4 12B replica per 40 GB GPU. On that setup,
vLLM reported 11.57 GiB of KV-cache memory and capacity for 65,178 tokens, below
the previous 131072-token default. Override `VLLM_MAX_MODEL_LEN` in `.env` for
larger GPUs or longer final-synthesis contexts, after verifying sufficient memory
for the chosen limit.

The model cache defaults to `~/.cache/huggingface`, and `HF_HUB_OFFLINE=1` requires
the model to be cached already. Set `GEMINI_HF_CACHE` for another cache location.
The gateway listens on `127.0.0.1:4000` on the host. Configure the component with:

| Property | Value |
| --- | --- |
| `API` | `OpenAI` |
| `OPENAI_BASE_URL` | `http://127.0.0.1:4000/v1` for a host-side component |
| `MODEL_NAME` | Served model ID (`GEMINI_SERVED_MODEL_NAME`, or `GEMINI_MODEL_NAME` when no alias is set) |
| `OPENAI_SUPPORTS_AUDIO` | `true` for an audio-capable model exposed through an unfamiliar alias; `false` for video-only models; otherwise `auto` |
| `OPENAI_MAX_CONCURRENT_REQUESTS` | `3` |
| `APPLICATION_CREDENTIALS` | Empty for this example; otherwise an environment variable name or file path containing the gateway key |

The local example key is `Empty`, matching the component's default. If changing
`LITELLM_MASTER_KEY`, expose the same value as, for example, `GEMINI_LITELLM_KEY`
in the component's environment and set `APPLICATION_CREDENTIALS=GEMINI_LITELLM_KEY`.
The property accepts an environment variable name or file path, not a literal key.

## Start with the OpenMPF Workflow Manager

The `openmpf-docker/docker-compose.gemini-litellm.yml` overlay starts the gateway
and replicas as part of the normal OpenMPF project. It requires Docker Compose
2.24.4 or later. From this component directory, after building the component and
selecting a tested vLLM image and two free GPUs, run:

```bash
export VLLM_IMAGE=openmpf_gemini_video_summarization_server:latest
export VLLM_GPU_1=1 VLLM_GPU_2=3  # Replace with two currently free GPU IDs.
export GEMINI_MODEL_NAME=google/gemma-4-12B-it
mpf_docker=../../../openmpf-docker
docker compose --project-directory "$mpf_docker" \
  -f "$mpf_docker/docker-compose.core.yml" \
  -f "$mpf_docker/docker-compose.components.yml" \
  -f "$mpf_docker/docker-compose.gemini-litellm.yml" \
  up -d --build gemini-video-summarization markup
```

LiteLLM runs in its **own CPU container**, service `litellm`. With the default
OpenMPF project name its container is `openmpf-litellm-1`; the standalone example
uses `openmpf-summary-round-robin-litellm-1`. It is not embedded in the component
or a vLLM container. Startup dependencies are:

1. Start `vllm-1` and `vllm-2` on the selected GPUs and wait for health checks.
2. Start `litellm`; its readiness check verifies both replicas serve the configured model.
3. Start `gemini-video-summarization`, which also depends on Workflow Manager.

The component calls `http://litellm:4000/v1` on the shared Compose network. The
overlay removes its dependency on the old single inference server and places
that direct server behind the `gemini-direct` profile. A direct server already
running from an earlier deployment must be stopped separately to release its GPU.

Submit the `GEMMA VIDEO SUMMARIZATION PIPELINE OPENAI` pipeline through Workflow
Manager. Leave `TARGET_SEGMENT_LENGTH` and `VFR_TARGET_SEGMENT_LENGTH` at `-1` so
the component receives the whole video and performs splitting and synthesis.
The request limit is the job property `OPENAI_MAX_CONCURRENT_REQUESTS`, default 3.
Do not force it through `MPF_PROP_OPENAI_MAX_CONCURRENT_REQUESTS`, which would
override job values. Multiple simultaneous Workflow Manager jobs require multiple
component replicas (for example, append `--scale gemini-video-summarization=3`
to the `up` options). This is separate from each video's request limit.

## Switch models or use a stable alias

`GEMINI_MODEL_NAME` selects the weights loaded by **both** vLLM replicas. Set
`GEMINI_SERVED_MODEL_NAME` optionally to give those weights a different API name,
such as `video-summarizer`. The gateway and component default use that same ID.
The backend image must support the selected model, each GPU must fit a replica,
and its modality/context limits must match the launch configuration.

For example, to serve E4B under a stable alias:

```bash
export GEMINI_MODEL_NAME=google/gemma-4-E4B-it
export GEMINI_SERVED_MODEL_NAME=video-summarizer
export GEMINI_OPENAI_SUPPORTS_AUDIO=true
```

Finish active jobs before switching models. Re-run the same Compose `up` command after changing deployment variables so both
replicas, the gateway, and the component are recreated with matching settings.
For video-only models, set `GEMINI_OPENAI_SUPPORTS_AUDIO=false` and
`VLLM_LIMIT_MM_PER_PROMPT='{"video":1}'`. For the standalone deployment, edit the
same values in `deployment/litellm/.env`; configure the component separately.

The OpenMPF overlay supplies `OPENAI_DEFAULT_MODEL_NAME` and
`OPENAI_DEFAULT_SUPPORTS_AUDIO` as fallback environment variables. Explicit job
properties `MODEL_NAME` and `OPENAI_SUPPORTS_AUDIO` take precedence. The gateway
serves one model ID at a time: changing only the job property does **not** load
other weights. An unconfigured model ID returns an error, and readiness fails
if a replica advertises a different ID. A stable alias must be switched on both
replicas together; matching aliases alone cannot prove identical weights.

For standalone deployment health and shutdown:

```bash
curl --fail http://127.0.0.1:4000/health
docker compose --env-file deployment/litellm/.env -f deployment/litellm/compose.yaml logs --tail 50 litellm
docker compose --env-file deployment/litellm/.env -f deployment/litellm/compose.yaml down
```

## Routing and media behavior

- Run **exactly one gateway worker/container**. The lock-protected counter is
  process-local and resets on restart. Multiple gateway workers would need a
  shared atomic counter to retain one global round-robin sequence.
- The sequence applies to dispatch attempts, including final synthesis. Completion
  order can differ. Simultaneous videos share the same cycle; the concurrency job
  property is a limit per component job, not a cluster-wide admission limit.
- Gateway and backend-client retries, fallbacks, affinity, response caching and
  cooldown filtering are disabled. A failed request returns an error. A component
  retry is a new request and advances the cycle once. This keeps selection exact;
  it does not automatically skip unhealthy replicas or optimize for their load.
- `/health` checks each replica and its authenticated `/v1/models` response,
  returning 503 if any is unavailable or lacks the configured model ID. Compose
  waits for both replicas at startup. These probes run for readiness checks, not before
  each inference request. Health checks do not consume round-robin slots.
- LiteLLM's `hosted_vllm` adapter retains user `video_url` and `audio_url` blocks.
  The existing `data:video/jpeg` frame-sequence envelope still contains the
  original WebP frames. The gateway forwards `media_io_kwargs`, including original
  frame indices/FPS/duration, through `extra_body` so the OpenAI client serializes
  them as top-level vLLM request fields. Other backend-specific fields use the
  same path. It neither resamples frames nor changes audio timestamps.
- This gateway exposes non-streaming Chat Completions, model discovery and health
  endpoints. It does not implement Responses or Conversations APIs.

## CPU-only verification

The tests use three local HTTP mock backends and the actual pinned LiteLLM Router
and provider adapter. They require no GPU, model files or inference. The first
four helper checks can run in the component environment without extra packages;
the HTTP checks are skipped unless the gateway dependencies are available.
They cover media forwarding, concurrent round robin, model changes and aliases,
unknown model rejection, and readiness when a replica serves the wrong model.

```bash
.venv/bin/python -m unittest discover -s deployment/litellm -p test_gateway.py -v
```

To run the full HTTP contract check without modifying the component environment:

```bash
.venv/bin/python -m pip install --target /tmp/openmpf-litellm-verification-deps -r deployment/litellm/requirements.txt
PYTHONPATH=/tmp/openmpf-litellm-verification-deps LITELLM_LOCAL_MODEL_COST_MAP=True DO_NOT_TRACK=True .venv/bin/python -m unittest discover -s deployment/litellm -p test_gateway.py -v
```

## Official references

- [LiteLLM routing and custom strategy documentation](https://docs.litellm.ai/docs/routing)
- [LiteLLM vLLM provider configuration](https://docs.litellm.ai/docs/providers/vllm)
- [Pinned Router implementation and custom strategy setter](https://github.com/BerriAI/litellm/blob/v1.106.0/litellm/router.py)
- [Pinned hosted-vLLM message transformation](https://github.com/BerriAI/litellm/blob/v1.106.0/litellm/llms/hosted_vllm/chat/transformation.py)
- [Pinned shared message transformation](https://github.com/BerriAI/litellm/blob/v1.106.0/litellm/llms/openai/chat/gpt_transformation.py)
- [vLLM multimodal inputs](https://docs.vllm.ai/en/latest/features/multimodal_inputs/)

The existing vLLM 0.28 image accepts request `media_io_kwargs` without the newer
`--trust-request-mm-kwargs` option. That flag does not exist in 0.28; if upgrading
vLLM, check the selected release's request-override policy and launch options.
