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

"""Offline checks of semantic sampling, bounded decoding, and backend contracts."""

import base64
import io
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
import wave

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gemini_video_summarization_component.embedding_profiler import (
    EmbeddingProfiler, EmbeddingProfilerConfig, EmbeddingWindow, GENERIC_QUERIES,
    HttpEmbeddingBackend, SentenceTransformerBackend, WindowSpan, plan_selection,
    timestamp_text, uniform_source_indices,
)


class SamplingPlannerTests(unittest.TestCase):
    def setUp(self):
        self.windows = [WindowSpan(float(i), float(i + 4)) for i in range(0, 28, 2)]
        self.embeddings = np.tile([1.0, 0.0], (len(self.windows), 1))
        self.queries = np.tile([0.0, 1.0], (len(GENERIC_QUERIES), 1))

    def test_uniform_budget_matches_existing_timestamp_sampler(self):
        for source_fps in (0.5, 1.0, 12.0, 23.976, 29.97, 30.0):
            for target_fps in (0.1, 0.5, 1.0, 2.5, 12.0, 60.0):
                for count in (0, 1, 2, 29, 30, 31, 171, 1001):
                    expected = []
                    next_time = 0.0
                    interval = 1 / min(source_fps, target_fps)
                    for index in range(count):
                        timestamp = index / source_fps
                        if timestamp + 1e-6 >= next_time:
                            expected.append(index)
                            while next_time <= timestamp + 1e-6:
                                next_time += interval
                    with self.subTest(source_fps=source_fps, target_fps=target_fps, count=count):
                        self.assertEqual(tuple(expected), uniform_source_indices(count, source_fps, target_fps))

    def test_semantic_selection_preserves_budget_coverage_and_neighbor_bursts(self):
        self.embeddings[6:8] = [0.0, 1.0]
        plan = plan_selection(self.windows, self.embeddings, self.queries, 900, 30, 1)
        indices = plan.selected_source_indices
        self.assertEqual(30, len(indices))
        self.assertEqual(tuple(sorted(set(indices))), indices)
        self.assertEqual(0, indices[0])
        self.assertEqual(899, indices[-1])
        self.assertLessEqual(max(b - a for a, b in zip(indices, indices[1:])), math.ceil(899 / 14))
        event_frames = [i for i in indices if 12 <= i / 30 < 18]
        self.assertGreater(len(event_frames), 6)  # Uniform sampling allocates six.
        self.assertTrue(any(b - a <= 10 for a, b in zip(event_frames, event_frames[1:])))
        self.assertTrue(plan.focus_ranges)
        self.assertEqual((0.0, 30.0), plan.chunk_boundaries_seconds)
        self.assertEqual(plan, plan_selection(self.windows, self.embeddings, self.queries, 900, 30, 1))

    def test_constant_embeddings_retain_uniform_sampling(self):
        plan = plan_selection(self.windows, self.embeddings, self.queries, 900, 30, 1)
        self.assertEqual(uniform_source_indices(900, 30, 1), plan.selected_source_indices)
        self.assertEqual('uniform_constant_embeddings', plan.metadata['selection_reason'])

    def test_query_relevance_changes_selection_independently_of_novelty(self):
        embeddings = np.asarray([[math.cos(i / 5), math.sin(i / 5)] for i in range(len(self.windows))])
        queries_early = np.tile([1.0, 0.0], (len(GENERIC_QUERIES), 1))
        queries_late = np.tile([-1.0, 0.0], (len(GENERIC_QUERIES), 1))
        early = plan_selection(self.windows, embeddings, queries_early, 900, 30, 1)
        late = plan_selection(self.windows, embeddings, queries_late, 900, 30, 1)
        self.assertNotEqual(early.selected_source_indices, late.selected_source_indices)

    def test_short_low_fps_and_tail_budgets(self):
        for count, source_fps, target_fps in ((1, 30, 1), (31, 30, 1), (7, 0.5, 1), (1811, 30, 1)):
            plan = plan_selection([], [], [], count, source_fps, target_fps)
            self.assertEqual(uniform_source_indices(count, source_fps, target_fps), plan.selected_source_indices)
            self.assertTrue(all(0 <= i < count for i in plan.selected_source_indices))
            self.assertTrue(all(b - a <= 30 for a, b in zip(plan.chunk_boundaries_seconds, plan.chunk_boundaries_seconds[1:])))
            self.assertEqual(count / source_fps, plan.chunk_boundaries_seconds[-1])

    def test_invalid_vectors_fail_without_silent_uniform_fallback(self):
        for bad in (np.zeros_like(self.embeddings), self.embeddings * np.nan,
                    self.embeddings[:-1], np.ones((len(self.windows), 3))):
            with self.subTest(shape=bad.shape):
                with self.assertRaises(ValueError):
                    plan_selection(self.windows, bad, self.queries, 900, 30, 1)

    def test_invalid_configuration_rejected_before_loading_model(self):
        for kwargs in ({'profile_fps': float('nan')}, {'profile_fps': 0},
                       {'profile_fps': 13}, {'window_seconds': 31},
                       {'window_overlap_seconds': 4}, {'coverage_fraction': 0}):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    EmbeddingProfilerConfig(**kwargs)


class BackendContractTests(unittest.TestCase):
    def setUp(self):
        self.window = EmbeddingWindow(
            0, 1, (10.0, 10.5),
            (np.zeros((16, 24, 3), dtype=np.uint8), np.full((16, 24, 3), 255, dtype=np.uint8)),
            np.zeros(16000, dtype=np.float32), 2.0)

    def test_http_preserves_timestamps_frames_and_silent_audio(self):
        backend = HttpEmbeddingBackend(EmbeddingProfilerConfig(server_url='http://localhost/embed'))
        response = mock.MagicMock()
        response.__enter__.return_value = io.BytesIO(b'{"embeddings": [[3, 4]]}')
        with mock.patch('urllib.request.urlopen', return_value=response) as request:
            vectors = backend.encode_windows([self.window])
        payload = json.loads(request.call_args.args[0].data)
        self.assertEqual('windows', payload['input_type'])
        value = payload['inputs'][0]
        self.assertEqual([10.0, 10.5], value['source_timestamps_seconds'])
        self.assertEqual(2, len(value['frames']))
        self.assertEqual('present', value['audio_status'])
        with wave.open(io.BytesIO(base64.b64decode(value['audio_wav_base64'])), 'rb') as audio:
            self.assertEqual(16000, audio.getframerate())
            self.assertEqual(16000, audio.getnframes())
        np.testing.assert_allclose(vectors, [[0.6, 0.8]])

    def test_native_backend_supplies_video_and_audio_with_exact_timing(self):
        backend = SentenceTransformerBackend(EmbeddingProfilerConfig())
        model = mock.MagicMock()
        module = model[0]
        module.config.audio_token_id = 9
        module.preprocess.return_value = {'input_ids': np.asarray([[1, 9, 2]]),
                                          'pixel_values_videos': np.zeros((2, 1, 3))}

        def encode(content, **kwargs):
            module.preprocess(content)
            return np.asarray([1.0, 0.0])

        model.encode.side_effect = encode
        backend._model = model
        fake_pil = mock.Mock()
        fake_pil.Image.fromarray.side_effect = lambda frame: frame
        with mock.patch.dict(sys.modules, {'PIL': fake_pil}):
            backend.encode_windows([self.window])
        content = model.encode.call_args.args[0]
        self.assertEqual(2, len(content['video']))
        self.assertEqual(timestamp_text((10.0, 10.5)), content['text'])
        self.assertIs(self.window.audio_samples, content['audio'])
        settings = model.encode.call_args.kwargs['processing_kwargs']['video']
        self.assertEqual(2, settings['max_frames'])
        self.assertFalse(settings['do_sample_frames'])
        self.assertFalse(settings['add_timestamps'])
        self.assertEqual(140, settings['max_soft_tokens'])
        self.assertEqual([{'processed_frames': 2, 'total_tokens': 3, 'audio_tokens': 1}], backend.last_window_audits)

    def test_native_guard_rejects_dropped_modalities_or_excessive_context(self):
        for frames, tokens in ((1, [1, 9, 2]), (2, [1, 2]), (2, [9] * 8193)):
            with self.subTest(frames=frames, token_count=len(tokens)):
                backend = SentenceTransformerBackend(EmbeddingProfilerConfig())
                model = mock.MagicMock()
                module = model[0]
                module.config.audio_token_id = 9
                original_preprocess = mock.Mock(return_value={
                    'input_ids': np.asarray([tokens]), 'pixel_values_videos': np.zeros((frames, 1, 3))})
                module.preprocess = original_preprocess
                model.encode.side_effect = lambda content, **kwargs: module.preprocess(content)
                backend._model = model
                with mock.patch.dict(sys.modules, {'PIL': mock.Mock()}):
                    with self.assertRaises(ValueError):
                        backend.encode_windows([self.window])
                self.assertIs(original_preprocess, module.preprocess)

    def test_backend_construction_does_not_import_or_load_model(self):
        with mock.patch.dict(sys.modules, {'sentence_transformers': None, 'torch': None}):
            profiler = EmbeddingProfiler()
            self.assertIsNone(profiler._backend)
            backend = profiler.backend
            self.assertIsNone(backend._model)
            with self.assertRaisesRegex(RuntimeError, 'optional dependencies'):
                backend.encode_queries(GENERIC_QUERIES)

    def test_audio_absence_is_distinguished_from_extraction_failure(self):
        absent = mock.Mock(returncode=1, stderr="Stream map '0:a:0' matches no streams.")
        with mock.patch('subprocess.run', return_value=absent):
            self.assertIsNone(EmbeddingProfiler._extract_audio('video', 0, 4, 'ffmpeg', Path('/unused'), None))
            with self.assertRaisesRegex(RuntimeError, 'Could not extract'):
                EmbeddingProfiler._extract_audio('video', 0, 4, 'ffmpeg', Path('/unused'), True)
        damaged = mock.Mock(returncode=1, stderr='Invalid data found when processing input')
        with mock.patch('subprocess.run', return_value=damaged):
            with self.assertRaisesRegex(RuntimeError, 'Invalid data'):
                EmbeddingProfiler._extract_audio('video', 0, 4, 'ffmpeg', Path('/unused'), None)


class VideoProfileTests(unittest.TestCase):
    def test_real_audio_extraction_and_dense_native_video_windows(self):
        import imageio_ffmpeg

        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        backend = mock.Mock()
        backend.encode_queries.return_value = np.tile([0.0, 1.0], (len(GENERIC_QUERIES), 1))
        backend.encode_windows.side_effect = [np.asarray([[1.0, 0.0]]), np.asarray([[0.0, 1.0]])]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'audiovisual.mp4'
            result = subprocess.run([
                ffmpeg, '-hide_banner', '-loglevel', 'error', '-nostdin',
                '-f', 'lavfi', '-i', 'color=c=blue:s=80x48:r=30:d=6',
                '-f', 'lavfi', '-i', 'sine=frequency=440:sample_rate=16000:duration=6',
                '-c:v', 'mpeg4', '-c:a', 'aac', '-shortest', str(path),
            ], capture_output=True, text=True, check=False)
            self.assertEqual(0, result.returncode, result.stderr)
            profiler = EmbeddingProfiler(backend=backend)
            plan = profiler.profile(str(path), 0, 179, 30, 1, ffmpeg)
            self.assertEqual('present', plan.metadata['audio_status'])
            self.assertEqual(6, plan.metadata['frame_budget'])
            self.assertEqual(72, plan.metadata['profiled_frame_count'])
            windows = [call.args[0][0] for call in backend.encode_windows.call_args_list]
            self.assertEqual(2, len(windows))
            for window in windows:
                self.assertEqual(48, len(window.frames))
                self.assertEqual(64000, len(window.audio_samples))
                self.assertGreater(float(np.abs(window.audio_samples).max()), 0.01)
                self.assertEqual(sorted(window.source_timestamps_seconds), list(window.source_timestamps_seconds))

    def test_overlapping_windows_bounded_thumbnails_timestamp_offset_and_cache(self):
        class RecordingBackend:
            def __init__(self):
                self.windows = []
                self.query_calls = 0

            def encode_windows(self, windows):
                self.windows.extend(windows)
                return np.asarray([[1.0, len(self.windows)]])

            def encode_queries(self, queries):
                self.query_calls += 1
                self.queries = queries
                return np.tile([0.0, 1.0], (len(queries), 1))

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'test.avi'
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'MJPG'), 10, (80, 48))
            if not writer.isOpened():
                self.skipTest('OpenCV MJPG encoder unavailable')
            try:
                for index in range(90):
                    writer.write(np.full((48, 80, 3), index * 2, dtype=np.uint8))
            finally:
                writer.release()
            backend = RecordingBackend()
            profiler = EmbeddingProfiler(EmbeddingProfilerConfig(thumbnail_width=32), backend)
            plan = profiler.profile(str(path), 10, 79, 10, 1, has_audio=False)
            self.assertEqual(7, len(plan.selected_source_indices))
            self.assertEqual(3, len(backend.windows))
            self.assertEqual([(0.0, 4.0), (2.0, 6.0), (4.0, 7.0)],
                             [(window.start_seconds, window.end_seconds) for window in backend.windows])
            self.assertEqual(1.0, backend.windows[0].source_timestamps_seconds[0])
            self.assertEqual(7.9, backend.windows[-1].source_timestamps_seconds[-1])
            self.assertTrue(set(backend.windows[0].source_timestamps_seconds) &
                            set(backend.windows[1].source_timestamps_seconds))
            self.assertTrue(all(frame.shape[1] <= 32 for window in backend.windows for frame in window.frames))
            self.assertTrue(all(len(window.frames) <= 48 for window in backend.windows))
            self.assertTrue(all(window.audio_samples is None for window in backend.windows))
            self.assertEqual(GENERIC_QUERIES, backend.queries)
            cached = profiler.profile(str(path), 10, 79, 10, 1, has_audio=False)
            self.assertEqual(plan.selected_source_indices, cached.selected_source_indices)
            self.assertTrue(cached.metadata['cache_hit'])
            self.assertFalse(plan.metadata['cache_hit'])
            self.assertEqual(1, backend.query_calls)
            self.assertEqual(3, len(backend.windows))

    def test_two_frame_budget_never_calls_embedding_provider(self):
        with tempfile.NamedTemporaryFile() as source:
            backend = mock.Mock()
            profiler = EmbeddingProfiler(backend=backend)
            plan = profiler.profile(source.name, 0, 30, 30, 1)
            self.assertEqual((0, 30), plan.selected_source_indices)
            self.assertEqual('not_profiled', plan.metadata['audio_status'])
            backend.encode_windows.assert_not_called()
            backend.encode_queries.assert_not_called()


if __name__ == '__main__':
    unittest.main()
