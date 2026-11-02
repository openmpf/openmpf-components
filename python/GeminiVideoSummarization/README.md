# Gemini Video Summarization Component

This component creates text summaries, and optionally event timelines, for OpenMPF video jobs. For OpenAI-compatible backends, the component splits the supplied video job into independent segments of at most 30 seconds, processes them concurrently, and makes one final text request to summarize their observations in chronological order. It validates model responses and emits OpenMPF `TEXT` tracks.

## Job Properties Used By The Component

These are the properties read directly by the current component code.

| Property | Default | Description |
| :--- | :--- | :--- |
| `API` | `OpenAI` | Backend API to use for model inference. Supported values are `OpenAI` and `Google`. |
| `OPENAI_BASE_URL` | empty | Optional base URL for an OpenAI-compatible API service such as the LiteLLM gateway or vLLM. Leave empty to use the OpenAI client default. |
| `OPENAI_MAX_CONCURRENT_REQUESTS` | `3` | Maximum simultaneous OpenAI requests per video job, including retries. Final synthesis starts after all segment requests finish. Must be a positive integer. |
| `MODEL_NAME` | empty | Model name sent to the backend. For OpenAI, an empty value uses `OPENAI_DEFAULT_MODEL_NAME` from the component environment. An explicit job value takes precedence. |
| `OPENAI_SUPPORTS_AUDIO` | `auto` | Audio capability: `true`, `false`, or `auto`. Auto uses `OPENAI_DEFAULT_SUPPORTS_AUDIO` from the environment if set; otherwise it recognizes known audio-capable Gemma names. `ENABLE_AUDIO` must also be enabled. |
| `APPLICATION_CREDENTIALS` | empty | Path to a credential file or the name of an environment variable containing credentials. |
| `GENERATION_PROMPT_PATH` | `data/default_prompt.txt` or `data/default_prompt_no_tl.txt` | Optional path to a prompt file. If unset, the component selects the timeline or no-timeline default based on `ENABLE_TIMELINE`. |
| `ENABLE_TIMELINE` | `1` | `1` asks the model for a summary and event timeline. `0` asks only for a summary. |
| `GENERATION_MAX_ATTEMPTS` | `5` | Validation attempts for each independent segment and final synthesis. Successful segments are not regenerated when another response is invalid. |
| `TIMELINE_CHECK_TARGET_THRESHOLD` | `10` | Number of seconds timeline events may fall outside segment bounds before retrying. Set to `-1` to disable this check. |
| `PROCESS_FPS` | `1.0` | Target FPS for the video supplied to the model. The component never exceeds the source FPS. MP4-based backends can pass the source MP4 directly or remux without reencoding when this matches the source FPS. |
| `PROJECT_ID` | empty | Google Cloud project id. Used by the Google/Vertex path. |
| `BUCKET_NAME` | empty | GCS bucket used by the Google/Vertex path for temporary model input video upload. |
| `LABEL_PREFIX` | empty | Optional prefix for Vertex AI request labels. |
| `LABEL_USER` | empty | Optional user label value. |
| `LABEL_PURPOSE` | empty | Optional purpose label value. |
| `ENABLE_AUDIO` | `1` | For OpenAI-compatible requests, extract the original segment audio and append it as an `audio_url` when the model name is recognized as audio-capable. Currently recognized audio-capable names include `gemma-4-e2b`, `gemma-4-e4b`, and `gemma-4-12b`. |
| `OPENAI_REQUEST_TIMEOUT_SECONDS` | `600` | Timeout for OpenAI-compatible chat completion requests. |
| `OPENAI_MAX_RETRIES` | `0` with `base_url`, otherwise `2` | Retry count for the OpenAI client. vLLM runs normally use `0` because the tester/component controls retry behavior separately. |
| `OPENAI_MAX_TOKENS` | empty | Optional `max_tokens` value for OpenAI-compatible chat completions. Empty means server default. |
| `OPENAI_TEMPERATURE` | `0.1` | Temperature for OpenAI-compatible chat completions. Use an empty value to select the server default. |
| `OPENAI_RESPONSE_FORMAT_JSON_OBJECT` | `false` with `base_url`, otherwise `true` | Sends `response_format={"type":"json_object"}` when true. This is disabled by default for vLLM because guided JSON can fail with some vLLM/model combinations. |
| `KEEP_TEMP_MEDIA` | `0` | When true, keeps temporary preprocessed MP4 and extracted WAV files for debugging. WebP frame sequences are held in memory and do not create a temporary video file. |

## Optional Embedding Profiler

Uniform sampling is the default. Motion profiling has been retired. Set `ENABLE_EMBEDDING_PROFILER=1` to use EmbeddingGemma 2 to select original frames from short audiovisual windows. Fixed generic action queries and semantic novelty prioritize candidate windows; half the frame budget is reserved for temporal coverage. These signals guide sampling and do not establish that an event occurred.

The profiler inspects up to 12 FPS, capped at source FPS, in overlapping four-second windows of up to 48 frames. `PROCESS_FPS` still determines the number of frames supplied to the summarizer. Selected frames are unique and chronological, with their original segment-relative timestamps; the original segment audio is unchanged. Profiling does not enlarge the summarizer context window or perform internal job segmentation.

| Property | Default | Description |
| :--- | :--- | :--- |
| `ENABLE_EMBEDDING_PROFILER` | `0` | Enable embedding-based sampling. Disabled performs uniform sampling without loading or contacting an embedding model. |
| `EMBEDDING_MODEL` | `google/embeddinggemma-2` | Embedding model name. |
| `EMBEDDING_SERVER_URL` | empty | Optional embedding service endpoint ending in `/embed`; empty uses the local backend. |
| `EMBEDDING_DEVICE` | `cpu` | Device for the local backend, such as `cuda:0`. |
| `EMBEDDING_PROFILE_FPS` | `12.0` | Candidate sampling FPS, capped at source FPS. |
| `EMBEDDING_WINDOW_SECONDS` | `4.0` | Embedding window duration. FPS × window duration must be at most 48 frames. |
| `EMBEDDING_WINDOW_OVERLAP_SECONDS` | `2.0` | Overlap between windows, strictly less than window duration. |
| `EMBEDDING_COVERAGE_FRACTION` | `0.5` | Fraction of the output frame budget reserved for temporal coverage. |

Install the optional local backend with `.venv/bin/python -m pip install -e '.[embedding]'`. The normal installation and disabled toggle do not require these model dependencies. The HTTP backend avoids loading an embedding model in the component process; it expects the profiler's `/embed` schema, not the OpenAI embeddings API.

Adaptive selection currently requires the OpenAI-compatible WebP path (`OPENAI_BASE_URL` configured), which can carry nonuniform source frame timestamps. Enabling it for an MP4 backend raises a configuration error. This prevents constant-rate MP4 encoding from changing the selected frames' timing. Audio profiling follows `ENABLE_AUDIO`; when enabled, absent audio is allowed but extraction errors fail the request.

These are OpenMPF pipeline/segmenter properties rather than properties consumed directly by this Python component:

- `TARGET_SEGMENT_LENGTH`
- `VFR_TARGET_SEGMENT_LENGTH`
- `SEGMENT_LENGTH_SPECIFICATION`
- `MERGE_TRACKS`
- `QUALITY_SELECTION_PROPERTY`

They may still be useful in the OpenMPF pipeline, but they are not read from `job.job_properties` by the component implementation.

## Custom Prompts

The default timeline prompt is:

- `gemini_video_summarization_component/data/default_prompt.txt`

The default no-timeline prompt is:

- `gemini_video_summarization_component/data/default_prompt_no_tl.txt`

Set `GENERATION_PROMPT_PATH` to use a mounted custom prompt file. If timelines are enabled, keep the JSON output instructions and timestamp-format instructions in the prompt. The component expects MM:SS timestamps and remaps timestamps when it sends a sampled/preprocessed video to the model.

## WebP Video Behavior

When `OPENAI_BASE_URL` is configured, the component automatically encodes its sampled video frames as individual WebP images and sends them through vLLM's built-in comma-separated frame-sequence interface. The outer data URL uses vLLM's supported `video/jpeg` sequence media type, while each decoded frame remains WebP-compressed and is detected from its bytes by vLLM's image loader. It also supplies the original FPS, segment duration, and segment-relative source frame indexes to vLLM, preserving the timing of nonuniform selections. There is no media-format job property or descriptor setting.

This works with an unmodified vLLM installation and does not require a WebP patch in `Dockerfile.vllm`. Hosted OpenAI requests without `OPENAI_BASE_URL`, Google requests, and the in-process local-model path continue to use MP4.

## Concurrent Segments and LiteLLM Routing

The OpenAI path divides the supplied job into consecutive, non-overlapping source frame ranges. Each range contains `floor(30 * source_fps)` frames or fewer, including the final remainder. Fractional source FPS can make a full segment slightly shorter than 30 seconds. Sampling FPS does not change these audio boundaries. Every segment request contains the static prompt and that segment's media, without earlier media or summaries.

`OPENAI_MAX_CONCURRENT_REQUESTS=3` permits up to three segment requests at once. A value of `1` processes segments sequentially. Each worker owns its preprocessing state and temporary files. Segment response validation and retries are independent; a terminal failure fails the job with the affected frame range. The limit applies to one job: multiple simultaneous component jobs can produce more requests in total.

After every segment succeeds, the component sends one additional **text-only** request to the same endpoint and model. Its input is the segment summaries in chronological order, with segment start/end times relative to the supplied job, so the model can describe progression across the video. A malformed synthesis response retries only synthesis. Jobs that fit in one segment return that segment's summary directly. When timelines are enabled, the component retains validated segment events, offsets them into the parent job, and creates tracks with the source job offset applied once. Timeline strings retain the existing whole-second precision.

Set `OPENAI_BASE_URL` to the LiteLLM gateway and `MODEL_NAME` to its shared model alias. LiteLLM distributes requests across separate vLLM instances; the component manages its own request concurrency. A two-replica deployment and instructions for the OpenMPF Compose overlay are provided in [`deployment/litellm`](deployment/litellm/README.md). Each replica hosts the same model on its configured GPU. The final synthesis request uses that same pool.

Workflow Manager segmentation defaults to disabled (`TARGET_SEGMENT_LENGTH=-1` and `VFR_TARGET_SEGMENT_LENGTH=-1`) so the component can produce one summary for the whole video. Existing pipelines can still supply a restricted frame range; splitting and final synthesis then apply only to that range. Explicit pipeline properties override descriptor defaults. Google and in-process model paths continue to process the supplied job without this OpenAI scheduler.

## Audio Behavior

When `ENABLE_AUDIO=1`, the OpenAI-compatible path extracts the original audio for the same video segment with ffmpeg/imageio-ffmpeg. The extracted audio is sent as a separate WAV data URL after the text prompt. The generated audio is mono, 16 kHz, float32 PCM WAV.

With `OPENAI_SUPPORTS_AUDIO=auto`, the component recognizes `gemma-4-e2b`, `gemma-4-e4b`, and `gemma-4-12b`. For an alias or another audio-capable model, set `OPENAI_SUPPORTS_AUDIO=true`, or set the deployment fallback `OPENAI_DEFAULT_SUPPORTS_AUDIO=true`. Set the property to `false` for a video-only model. Explicit job values override the fallback; `ENABLE_AUDIO=0` always disables audio. This setting describes the backend's capability; it does not add audio support to a model.

## Docker Container

Example OpenMPF Compose service for the OpenAI-compatible API path:

```yaml
gemini-video-summarization:
  <<: *detection-component-base
  image: <IMAGE>
  volumes:
    - host_directory/openai_api_key.txt:/run/secrets/openai_api_key.txt:ro
    - host_directory/prompt_file.txt:/opt/mpf/share/prompt_file.txt:ro # optional
    - shared_data:/opt/mpf/share
  environment:
    - MPF_PROP_API=OpenAI
    - MPF_PROP_OPENAI_BASE_URL=http://litellm:4000/v1
    - OPENAI_DEFAULT_MODEL_NAME=<MODEL NAME OR ALIAS>
    - OPENAI_DEFAULT_SUPPORTS_AUDIO=auto
    - MPF_PROP_APPLICATION_CREDENTIALS=/run/secrets/openai_api_key.txt
    - MPF_PROP_GENERATION_PROMPT_PATH=/opt/mpf/share/prompt_file.txt # optional
    - MPF_PROP_ENABLE_TIMELINE=0
    - MPF_PROP_ENABLE_AUDIO=1
    - MPF_PROP_PROCESS_FPS=1.0
    - MPF_PROP_OPENAI_REQUEST_TIMEOUT_SECONDS=600
```

`MODEL_NAME` must match the model exposed by the OpenAI-compatible service. The LiteLLM deployment accepts an optional served alias independent of the weights' repository name. See the audio override above when using an alias. Keep `MODEL_NAME`, `OPENAI_SUPPORTS_AUDIO`, and `OPENAI_MAX_CONCURRENT_REQUESTS` out of `MPF_PROP_*` environment variables when jobs should control them: OpenMPF environment overrides take precedence over job properties. The request limit defaults to 3 without an environment override.

## Tests

`RUN_TESTS=true` runs the OpenAI-compatible unit suite during the component image build. These tests use a mocked response client, following the `LlmSpeechSummarization` build-time test pattern, so normal CI builds do not require a GPU.

The `vllm-tests` Docker target runs only the live integration test with `RUN_VLLM_TESTS=true`, which sends one real video request to an OpenAI-compatible endpoint. In `openmpf-docker`, `docker-compose.components.test.yml` provides a separate `gemini-video-summarization-vllm-tests` service that waits for `gemini-video-summarization-server` to become healthy before running this target.
