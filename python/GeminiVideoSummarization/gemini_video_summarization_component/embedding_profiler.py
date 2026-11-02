#############################################################################
# NOTICE                                                                    #
#                                                                           #
# This software (or technical data) was produced for the U.S. Government    #
# under contract, and is subject to the Rights in Data-General Clause       #
# 52.227-14, Alt. IV (DEC 2007).                                            #
#                                                                           #
# Copyright 2024 The MITRE Corporation. All Rights Reserved.                #
#############################################################################

#############################################################################
# Copyright 2024 The MITRE Corporation                                      #
#                                                                           #
# Licensed under the Apache License, Version 2.0 (the "License");           #
# you may not use this file except in compliance with the License.          #
# You may obtain a copy of the License at                                   #
#                                                                           #
#    http://www.apache.org/licenses/LICENSE-2.0                             #
#                                                                           #
# Unless required by applicable law or agreed to in writing, software       #
# distributed under the License is distributed on an "AS IS" BASIS,         #
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.  #
# See the License for the specific language governing permissions and       #
# limitations under the License.                                            #
#############################################################################

"""Optional, reference-independent audiovisual sampling with EmbeddingGemma 2.

The planner only consumes vectors. Model imports and network requests happen in
the optional backends, after profiling has explicitly been enabled by the caller.
"""

from __future__ import annotations

import base64
from bisect import bisect_left
from collections import OrderedDict, deque
from dataclasses import dataclass, field
import heapq
import io
import json
import math
from pathlib import Path
import subprocess
import tempfile
import time
from typing import Protocol, Sequence
import urllib.request
import wave

import numpy as np


# These generic anchors are intentionally fixed. No captions, human summaries,
# evaluation references, or previous model answers are accepted by this module.
GENERIC_QUERIES = (
    'A person starts or completes an action or interacts with another person.',
    'An object is picked up, put down, opened, closed, or changes state.',
    'A person, animal, or vehicle enters, leaves, or moves through the scene.',
    'The setting changes or a new subject or activity becomes visible.',
    'Speech, music, or a distinct environmental sound begins or changes.',
)


@dataclass(frozen=True)
class EmbeddingProfilerConfig:
    model: str = 'google/embeddinggemma-2'
    server_url: str = ''
    device: str = 'cpu'
    profile_fps: float = 12.0
    window_seconds: float = 4.0
    window_overlap_seconds: float = 2.0
    coverage_fraction: float = 0.5
    thumbnail_width: int = 384
    request_timeout_seconds: float = 120.0

    def __post_init__(self):
        for name in ('profile_fps', 'window_seconds', 'request_timeout_seconds'):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f'{name} must be finite and positive.')
        if self.window_seconds > 30:
            raise ValueError('Embedding windows must not exceed 30 seconds.')
        if self.profile_fps * self.window_seconds > 48:
            raise ValueError('EMBEDDING_PROFILE_FPS * EMBEDDING_WINDOW_SECONDS must not '
                             'exceed 48 frames, the audiovisual embedding context budget.')
        if not 0 <= self.window_overlap_seconds < self.window_seconds:
            raise ValueError('Embedding window overlap must be nonnegative and shorter than the window.')
        if not 0 < self.coverage_fraction <= 1:
            raise ValueError('Embedding coverage fraction must be in (0, 1].')
        if self.thumbnail_width < 32:
            raise ValueError('Embedding thumbnail width must be at least 32 pixels.')
        if not self.model.strip():
            raise ValueError('EMBEDDING_MODEL must not be empty.')

    @classmethod
    def from_properties(cls, properties: dict) -> 'EmbeddingProfilerConfig':
        names = {
            'model': ('EMBEDDING_MODEL', str),
            'server_url': ('EMBEDDING_SERVER_URL', str),
            'device': ('EMBEDDING_DEVICE', str),
            'profile_fps': ('EMBEDDING_PROFILE_FPS', float),
            'window_seconds': ('EMBEDDING_WINDOW_SECONDS', float),
            'window_overlap_seconds': ('EMBEDDING_WINDOW_OVERLAP_SECONDS', float),
            'coverage_fraction': ('EMBEDDING_COVERAGE_FRACTION', float),
        }
        return cls(**{name: convert(properties[key]) for name, (key, convert) in names.items()
                      if key in properties})


@dataclass(frozen=True)
class WindowSpan:
    start_seconds: float
    end_seconds: float


@dataclass(frozen=True)
class EmbeddingWindow:
    start_seconds: float
    end_seconds: float
    source_timestamps_seconds: tuple[float, ...]
    frames: tuple[np.ndarray, ...]  # RGB thumbnails, chronological.
    audio_samples: np.ndarray | None
    sample_fps: float


@dataclass(frozen=True)
class EmbeddingProfile:
    selected_source_indices: tuple[int, ...]
    focus_ranges: tuple[dict, ...]
    chunk_boundaries_seconds: tuple[float, ...]
    metadata: dict = field(default_factory=dict)


class EmbeddingBackend(Protocol):
    def encode_windows(self, windows: Sequence[EmbeddingWindow]) -> np.ndarray: ...

    def encode_queries(self, queries: Sequence[str]) -> np.ndarray: ...


def timestamp_text(timestamps: Sequence[float]) -> str:
    return ('Video frames in chronological order at source timestamps (seconds): '
            + ', '.join(f'{timestamp:.6f}' for timestamp in timestamps) + '.')


class SentenceTransformerBackend:
    """Lazy native video + audio encoder; heavyweight imports stay inside _load."""

    def __init__(self, config: EmbeddingProfilerConfig):
        self.config = config
        self._model = None
        self.last_window_audits = []

    def _load(self):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as error:
                raise RuntimeError(
                    'Embedding profiling requires the embedding optional dependencies '
                    'or EMBEDDING_SERVER_URL. Install GeminiVideoSummarization[embedding].'
                ) from error
            self._model = SentenceTransformer(self.config.model, device=self.config.device)
        return self._model

    def encode_queries(self, queries: Sequence[str]) -> np.ndarray:
        return self._load().encode(list(queries), normalize_embeddings=True,
                                   convert_to_numpy=True, show_progress_bar=False)

    def encode_windows(self, windows: Sequence[EmbeddingWindow]) -> np.ndarray:
        model = self._load()
        from PIL import Image

        results = []
        self.last_window_audits = []
        for window in windows:
            content = {
                'video': [Image.fromarray(frame) for frame in window.frames],
                'text': timestamp_text(window.source_timestamps_seconds),
            }
            if window.audio_samples is not None:
                content['audio'] = window.audio_samples
            module = model[0]
            original_preprocess = module.preprocess
            audits = []

            def checked_preprocess(*args, **kwargs):
                features = original_preprocess(*args, **kwargs)
                tokens = features['input_ids']
                pixels = features.get('pixel_values_videos')
                frame_count = int(pixels.shape[0]) if pixels is not None else 0
                token_count = int(tokens.shape[-1])
                audio_tokens = int((tokens == module.config.audio_token_id).sum())
                if frame_count != len(window.frames):
                    raise ValueError('Embedding processor dropped video frames: '
                                     f'expected {len(window.frames)}, received {frame_count}.')
                if token_count > 8192:
                    raise ValueError(f'Embedding input has {token_count} tokens; the maximum is 8192.')
                if (audio_tokens > 0) != (window.audio_samples is not None):
                    raise ValueError('Embedding processor did not preserve the source audio modality.')
                audits.append({'processed_frames': frame_count, 'total_tokens': token_count,
                               'audio_tokens': audio_tokens})
                return features

            module.preprocess = checked_preprocess
            try:
                result = model.encode(
                    content, normalize_embeddings=True, convert_to_numpy=True,
                    show_progress_bar=False,
                    processing_kwargs={'text': {'truncation': False}, 'video': {
                        'max_frames': len(window.frames), 'fps': None,
                        'overflow_strategy': 'uniform', 'add_timestamps': False,
                        'do_sample_frames': False, 'max_soft_tokens': 140,
                    }})
            finally:
                module.preprocess = original_preprocess
            if not audits:
                raise RuntimeError('Embedding processor did not expose input validation; '
                                   'use the supported sentence-transformers version.')
            self.last_window_audits.extend(audits)
            results.append(result)
        return np.asarray(results)


class HttpEmbeddingBackend:
    """Small explicit JSON protocol shared with the optional local test service."""

    def __init__(self, config: EmbeddingProfilerConfig):
        self.config = config
        self.last_window_audits = []

    def _request(self, input_type: str, inputs: list) -> np.ndarray:
        payload = json.dumps({'model': self.config.model, 'input_type': input_type,
                              'inputs': inputs}).encode('utf-8')
        request = urllib.request.Request(self.config.server_url, data=payload,
                                         headers={'Content-Type': 'application/json'})
        with urllib.request.urlopen(request, timeout=self.config.request_timeout_seconds) as response:
            result = json.load(response)
        if input_type == 'windows':
            self.last_window_audits = result.get('media_audits', [])
        return _normalized_vectors(result['embeddings'], len(inputs), 'HTTP embeddings')

    def encode_queries(self, queries: Sequence[str]) -> np.ndarray:
        return self._request('queries', list(queries))

    def encode_windows(self, windows: Sequence[EmbeddingWindow]) -> np.ndarray:
        import cv2

        inputs = []
        for window in windows:
            frames = []
            for frame in window.frames:
                success, jpeg = cv2.imencode('.jpg', cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
                if not success:
                    raise RuntimeError('Could not encode an embedding thumbnail.')
                frames.append(base64.b64encode(jpeg).decode('ascii'))
            audio = None
            if window.audio_samples is not None:
                output = io.BytesIO()
                with wave.open(output, 'wb') as wav:
                    wav.setnchannels(1)
                    wav.setsampwidth(2)
                    wav.setframerate(16000)
                    samples = np.clip(window.audio_samples, -1, 1)
                    wav.writeframes((samples * 32767).astype('<i2').tobytes())
                audio = base64.b64encode(output.getvalue()).decode('ascii')
            inputs.append({
                'start_seconds': window.start_seconds,
                'end_seconds': window.end_seconds,
                'source_timestamps_seconds': window.source_timestamps_seconds,
                'frames': frames, 'audio_wav_base64': audio,
                'audio_status': 'present' if audio is not None else 'absent',
                'sample_fps': window.sample_fps,
            })
        return self._request('windows', inputs)


def uniform_source_indices(frame_count: int, source_fps: float, target_fps: float) -> tuple[int, ...]:
    """Match the component's first-frame-anchored uniform sampler, including tails."""
    if frame_count < 0 or int(frame_count) != frame_count:
        raise ValueError('Source frame count must be a nonnegative integer.')
    if any(not math.isfinite(value) or value <= 0 for value in (source_fps, target_fps)):
        raise ValueError('Source and target FPS must be finite and positive.')
    if not frame_count:
        return ()
    target_fps = min(source_fps, target_fps)
    sample_count = math.floor((frame_count - 1) * target_fps / source_fps + 1e-6 * target_fps) + 1
    return tuple(min(frame_count - 1, max(0, math.ceil(i * source_fps / target_fps - 1e-6 * source_fps)))
                 for i in range(sample_count))


def _normalized_vectors(vectors, expected_count: int, name: str) -> np.ndarray:
    array = np.asarray(vectors, dtype=np.float64)
    if array.ndim != 2 or array.shape[0] != expected_count or array.shape[1] == 0:
        raise ValueError(f'{name} must contain {expected_count} nonempty vectors.')
    norms = np.linalg.norm(array, axis=1)
    if not np.isfinite(array).all() or not np.isfinite(norms).all() or np.any(norms <= 0):
        raise ValueError(f'{name} must contain finite, nonzero vectors.')
    return array / norms[:, None]


def _scale_scores(values: np.ndarray) -> np.ndarray:
    spread = float(np.ptp(values))
    return np.zeros_like(values) if spread <= 1e-8 else (values - values.min()) / spread


def _fill_coverage(selected: set[int], budget: int, frame_count: int):
    """Fill remaining slots by repeatedly bisecting the largest uncovered gap."""
    if len(selected) >= budget:
        return
    for endpoint in (0, frame_count - 1):
        if len(selected) < budget:
            selected.add(endpoint)
    ordered = sorted(selected)
    gaps = [(-(right - left), left, right) for left, right in zip(ordered, ordered[1:]) if right - left > 1]
    heapq.heapify(gaps)
    while len(selected) < budget and gaps:
        _, left, right = heapq.heappop(gaps)
        midpoint = (left + right) // 2
        selected.add(midpoint)
        for a, b in ((left, midpoint), (midpoint, right)):
            if b - a > 1:
                heapq.heappush(gaps, (-(b - a), a, b))


def _window_candidates(window: WindowSpan, frame_count: int, source_fps: float,
                       target_fps: float, profile_fps: float):
    first = max(0, math.ceil(window.start_seconds * source_fps - 1e-8))
    last = min(frame_count - 1, math.ceil(window.end_seconds * source_fps - 1e-8) - 1)
    center = (first + last) // 2
    burst_fps = min(source_fps, profile_fps, target_fps * 3)
    stride = max(1, round(source_fps / burst_fps))
    yield center
    for distance in range(stride, last - first + 1, stride):
        if center - distance >= first:
            yield center - distance
        if center + distance <= last:
            yield center + distance


def plan_selection(windows: Sequence[WindowSpan], window_embeddings, query_embeddings,
                   source_frame_count: int, source_fps: float, target_fps: float,
                   config: EmbeddingProfilerConfig | None = None) -> EmbeddingProfile:
    """Select coverage + semantic neighborhoods with exactly the uniform budget."""
    config = config or EmbeddingProfilerConfig()
    uniform = uniform_source_indices(source_frame_count, source_fps, target_fps)
    duration = source_frame_count / source_fps
    boundaries = tuple([float(i * 30) for i in range(math.ceil(duration / 30))] + [duration])
    budget = len(uniform)
    base_metadata = {
        'model': config.model, 'frame_budget': budget, 'selected_frame_count': budget,
        'source_frame_count': source_frame_count, 'source_fps': source_fps,
        'target_fps': min(source_fps, target_fps), 'query_count': len(GENERIC_QUERIES),
        'coverage_fraction': config.coverage_fraction,
        'window_count': len(windows), 'windows': [],
    }
    if not windows or budget <= 2 or budget == source_frame_count:
        return EmbeddingProfile(uniform, (), boundaries,
                                {**base_metadata, 'selection_reason': 'uniform_budget_or_no_windows'})
    embeddings = _normalized_vectors(window_embeddings, len(windows), 'Window embeddings')
    queries = _normalized_vectors(query_embeddings, len(GENERIC_QUERIES), 'Query embeddings')
    if embeddings.shape[1] != queries.shape[1]:
        raise ValueError('Window and query embedding dimensions do not match.')
    for window in windows:
        if not 0 <= window.start_seconds < window.end_seconds <= duration + 1e-6:
            raise ValueError('Embedding window falls outside the source clip.')
        if window.end_seconds - window.start_seconds > 30 + 1e-6:
            raise ValueError('Embedding window exceeds 30 seconds.')
    novelty = np.zeros(len(windows))
    if len(windows) > 1:
        novelty[1:] = np.clip(1 - np.sum(embeddings[1:] * embeddings[:-1], axis=1), 0, 2)
    relevance = np.max(embeddings @ queries.T, axis=1)
    scores = 0.55 * _scale_scores(novelty) + 0.45 * _scale_scores(relevance)
    records = [
        {'start_seconds': window.start_seconds, 'end_seconds': window.end_seconds,
         'novelty': float(novelty[i]), 'relevance': float(relevance[i]), 'score': float(scores[i])}
        for i, window in enumerate(windows)
    ]
    if not np.any(scores > 1e-8):
        return EmbeddingProfile(uniform, (), boundaries,
                                {**base_metadata, 'windows': records,
                                 'selection_reason': 'uniform_constant_embeddings'})

    coverage_count = min(budget, max(2, math.ceil(budget * config.coverage_fraction)))
    selected = {round(i * (source_frame_count - 1) / (coverage_count - 1)) for i in range(coverage_count)}
    candidates = [_window_candidates(window, source_frame_count, source_fps,
                                     target_fps, config.profile_fps) for window in windows]
    # Each turn spends up to three slots in the same short window. Diminishing
    # priority spreads subsequent bursts across other informative windows.
    queue = [(-float(score), i, 0) for i, score in enumerate(scores) if score > 1e-8]
    heapq.heapify(queue)
    contributions = [0] * len(windows)
    while len(selected) < budget and queue:
        _, index, turns = heapq.heappop(queue)
        added = 0
        exhausted = False
        while added < 3 and len(selected) < budget:
            candidate = next(candidates[index], None)
            if candidate is None:
                exhausted = True
                break
            if candidate not in selected:
                selected.add(candidate)
                added += 1
        contributions[index] += added
        if not exhausted:
            heapq.heappush(queue, (-float(scores[index]) / (turns + 2), index, turns + 1))
    _fill_coverage(selected, budget, source_frame_count)
    indices = tuple(sorted(selected))
    if len(indices) != budget:
        raise RuntimeError('Embedding planner could not meet the uniform frame budget.')
    ranges = tuple({**record, 'selected_frame_count': contributions[i]}
                   for i, record in enumerate(records) if contributions[i])
    max_gap = max((b - a for a, b in zip(indices, indices[1:])), default=0) / source_fps
    return EmbeddingProfile(indices, ranges, boundaries, {
        **base_metadata, 'windows': records, 'coverage_frame_count': coverage_count,
        'semantic_frame_count': sum(contributions), 'maximum_gap_seconds': max_gap,
        'selection_reason': 'semantic_novelty_relevance_and_coverage',
    })


class EmbeddingProfiler:
    def __init__(self, config: EmbeddingProfilerConfig | None = None,
                 backend: EmbeddingBackend | None = None):
        self.config = config or EmbeddingProfilerConfig()
        self._backend = backend
        self._query_embeddings = None
        self._plans: OrderedDict[tuple, EmbeddingProfile] = OrderedDict()

    @property
    def backend(self) -> EmbeddingBackend:
        if self._backend is None:
            backend_type = HttpEmbeddingBackend if self.config.server_url else SentenceTransformerBackend
            self._backend = backend_type(self.config)
        return self._backend

    def profile(self, path: str, start_frame: int, stop_frame: int, source_fps: float,
                target_fps: float, ffmpeg_path: str | None = None,
                has_audio: bool | None = None) -> EmbeddingProfile:
        started = time.perf_counter()
        frame_count = max(0, stop_frame - start_frame + 1)
        if start_frame < 0:
            raise ValueError('Embedding profiling requires a nonnegative start frame.')
        uniform = uniform_source_indices(frame_count, source_fps, target_fps)
        if not uniform:
            raise ValueError('No frames are available for embedding profiling.')
        source = Path(path)
        stat = source.stat()
        key = (str(source.resolve()), stat.st_size, stat.st_mtime_ns, start_frame, stop_frame,
               source_fps, target_fps, has_audio)
        if key in self._plans:
            self._plans.move_to_end(key)
            cached = self._plans[key]
            return EmbeddingProfile(cached.selected_source_indices, cached.focus_ranges,
                                    cached.chunk_boundaries_seconds,
                                    {**cached.metadata, 'cache_hit': True,
                                     'profile_seconds': time.perf_counter() - started})
        if len(uniform) <= 2 or len(uniform) == frame_count:
            plan = plan_selection([], [], [], frame_count, source_fps, target_fps, self.config)
            metadata = {**plan.metadata, 'audio_status': 'not_profiled', 'profiled_frame_count': 0}
        else:
            with tempfile.TemporaryDirectory(prefix='embedding-profiler-') as directory:
                audio_path = self._extract_audio(path, start_frame / source_fps,
                                                 frame_count / source_fps, ffmpeg_path,
                                                 Path(directory) / 'audio.wav', has_audio)
                windows, vectors, decoded_count, profiled_count, processor_audits = self._embed_video(
                    path, start_frame, frame_count, source_fps, audio_path)
            if decoded_count != frame_count:
                raise ValueError(f'Embedding profiler decoded {decoded_count} frames; '
                                 f'the requested clip contains {frame_count}.')
            if self._query_embeddings is None:
                self._query_embeddings = _normalized_vectors(
                    self.backend.encode_queries(GENERIC_QUERIES), len(GENERIC_QUERIES), 'Query embeddings')
            plan = plan_selection(windows, vectors, self._query_embeddings, frame_count,
                                  source_fps, target_fps, self.config)
            metadata = {**plan.metadata, 'audio_status': 'present' if audio_path else 'absent',
                        'profiled_frame_count': profiled_count,
                        'processor_audits': processor_audits,
                        'audio_padding': 'silence_to_clip_duration' if audio_path else 'none'}
        plan = EmbeddingProfile(plan.selected_source_indices, plan.focus_ranges,
                                plan.chunk_boundaries_seconds, {
                                    **metadata, 'profile_seconds': time.perf_counter() - started,
                                    'cache_hit': False,
                                    'source_start_seconds': start_frame / source_fps,
                                    'profile_fps': min(source_fps, self.config.profile_fps),
                                })
        self._plans[key] = plan
        if len(self._plans) > 32:
            self._plans.popitem(last=False)
        return plan

    @staticmethod
    def _extract_audio(path: str, start_seconds: float, duration: float,
                       ffmpeg_path: str | None, output: Path,
                       has_audio: bool | None) -> Path | None:
        if has_audio is False:
            return None
        if not ffmpeg_path:
            raise RuntimeError('Embedding profiling requires ffmpeg to inspect and preserve source audio.')
        result = subprocess.run([
            ffmpeg_path, '-hide_banner', '-loglevel', 'error', '-nostdin', '-y',
            '-ss', str(start_seconds), '-i', path, '-t', str(duration),
            '-map', '0:a:0', '-vn', '-ac', '1', '-ar', '16000',
            '-af', 'aresample=async=1:first_pts=0,apad', '-c:a', 'pcm_s16le', str(output),
        ], capture_output=True, text=True, check=False)
        if result.returncode:
            if has_audio is None and 'matches no streams' in result.stderr:
                return None
            raise RuntimeError(f'Could not extract source audio for embedding profiling: {result.stderr.strip()}')
        with wave.open(str(output), 'rb') as audio:
            if audio.getnframes() == 0:
                raise RuntimeError('Source audio exists but embedding audio extraction returned no samples.')
        return output

    def _embed_video(self, path: str, start_frame: int, frame_count: int,
                     source_fps: float, audio_path: Path | None):
        import cv2

        duration = frame_count / source_fps
        step = self.config.window_seconds - self.config.window_overlap_seconds
        spans = [WindowSpan(i * step, min(duration, i * step + self.config.window_seconds))
                 for i in range(max(1, math.ceil(max(0, duration - self.config.window_seconds) / step) + 1))]
        sample_indices = uniform_source_indices(frame_count, source_fps, self.config.profile_fps)
        sample_times = [index / source_fps for index in sample_indices]
        spans = [span for span in spans if
                 (position := bisect_left(sample_times, span.start_seconds - 1e-8)) < len(sample_times)
                 and sample_times[position] < span.end_seconds]
        sampled = set(sample_indices)
        capture = cv2.VideoCapture(path)
        if not capture.isOpened():
            raise ValueError(f'Could not open video for embedding profiling: {path}')
        audio = wave.open(str(audio_path), 'rb') if audio_path else None
        buffer = deque()
        vectors = []
        completed = []
        window_index = 0
        frames_read = 0
        profiled_count = 0
        processor_audits = []
        try:
            if start_frame and not capture.set(cv2.CAP_PROP_POS_FRAMES, start_frame):
                raise ValueError('Could not seek to the embedding clip start frame.')
            for index in range(frame_count):
                success, frame = capture.read()
                if not success:
                    break
                frames_read += 1
                if index in sampled:
                    height, width = frame.shape[:2]
                    scale = min(1.0, self.config.thumbnail_width / width)
                    if scale < 1:
                        frame = cv2.resize(frame, (max(1, round(width * scale)), max(1, round(height * scale))),
                                           interpolation=cv2.INTER_AREA)
                    buffer.append((index, cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
                    profiled_count += 1
                while window_index < len(spans) and index >= min(
                        frame_count - 1, math.ceil(spans[window_index].end_seconds * source_fps - 1e-8) - 1):
                    span = spans[window_index]
                    window_frames = [(i, image) for i, image in buffer
                                     if span.start_seconds - 1e-8 <= i / source_fps < span.end_seconds]
                    if not window_frames:
                        raise ValueError('An embedding window has no decoded source frames.')
                    if len(window_frames) > 48:
                        raise ValueError('Embedding window exceeds the 48-frame audiovisual context budget; '
                                         'reduce EMBEDDING_PROFILE_FPS or EMBEDDING_WINDOW_SECONDS.')
                    audio_samples = None
                    if audio is not None:
                        begin = min(audio.getnframes(), round(span.start_seconds * 16000))
                        end = min(audio.getnframes(), round(span.end_seconds * 16000))
                        audio.setpos(begin)
                        audio_samples = np.frombuffer(audio.readframes(end - begin), dtype='<i2').astype(np.float32) / 32768
                        if not len(audio_samples):
                            # An audio stream may legitimately end before the video;
                            # represent the remaining interval explicitly as silence.
                            audio_samples = np.zeros(max(1, round((span.end_seconds - span.start_seconds) * 16000)), dtype=np.float32)
                    window = EmbeddingWindow(
                        span.start_seconds, span.end_seconds,
                        tuple((start_frame + i) / source_fps for i, _ in window_frames),
                        tuple(image for _, image in window_frames), audio_samples,
                        min(source_fps, self.config.profile_fps))
                    vector = _normalized_vectors(self.backend.encode_windows([window]), 1, 'Window embeddings')[0]
                    audits = getattr(self.backend, 'last_window_audits', None)
                    if isinstance(audits, list):
                        processor_audits.extend({**audit, 'start_seconds': span.start_seconds,
                                                 'end_seconds': span.end_seconds} for audit in audits)
                    vectors.append(vector)
                    completed.append(span)
                    window_index += 1
                    if window_index < len(spans):
                        while buffer and buffer[0][0] / source_fps < spans[window_index].start_seconds - 1e-8:
                            buffer.popleft()
        finally:
            capture.release()
            if audio is not None:
                audio.close()
        return completed, np.asarray(vectors), frames_read, profiled_count, processor_audits
