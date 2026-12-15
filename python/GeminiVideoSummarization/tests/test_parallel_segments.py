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
"""Offline coverage for independent, concurrent OpenAI video segments."""

import collections
import json
import threading
import unittest
from types import SimpleNamespace
from unittest import mock

import mpf_component_api as mpf

from gemini_video_summarization_component.gemini_video_summarization_component import (
    GeminiVideoSummarizationComponent,
    JobConfig,
)


MODULE = GeminiVideoSummarizationComponent.__module__


class TestParallelSegments(unittest.TestCase):
    @staticmethod
    def make_job(*, start=250, count=2250, fps=25.0, **properties):
        return mpf.VideoJob(
            'parallel video', 'unused-video.mp4', start, start + count - 1,
            {
                'API': 'OpenAI',
                'OPENAI_BASE_URL': 'http://litellm:4000/v1',
                'MODEL_NAME': 'google/gemma-4-12B-it',
                'ENABLE_TIMELINE': '0',
                'ENABLE_AUDIO': '1',
                'GENERATION_MAX_ATTEMPTS': '2',
                **properties,
            },
            {'FPS': str(fps), 'FRAME_WIDTH': '640', 'FRAME_HEIGHT': '480'})

    @staticmethod
    def response(summary, *, timeline=False, end='0:30'):
        result = {'video_summary': summary}
        if timeline:
            result['video_event_timeline'] = [{
                'timestamp_start': '0:00',
                'timestamp_end': end,
                'description': summary,
            }]
        return json.dumps(result)

    def run_response(self, component, job):
        config = JobConfig(job.job_properties, job.media_properties)
        return json.loads(component._openai_response(
            job, 'Static instructions.', config.model_name, config.process_fps, config))

    def test_concurrency_property_defaults_to_three_and_requires_positive_integer(self):
        job = self.make_job()
        self.assertEqual(3, JobConfig(job.job_properties).openai_max_concurrent_requests)
        for value in ('1', '5'):
            with self.subTest(value=value):
                props = {**job.job_properties, 'OPENAI_MAX_CONCURRENT_REQUESTS': value}
                self.assertEqual(int(value), JobConfig(props).openai_max_concurrent_requests)
        for value in ('0', '-1', '1.5', 'abc', ''):
            with self.subTest(value=value):
                props = {**job.job_properties, 'OPENAI_MAX_CONCURRENT_REQUESTS': value}
                with self.assertRaises(mpf.DetectionException):
                    JobConfig(props)

    def test_fractional_fps_nonzero_offset_and_tail_cover_source_once(self):
        component = GeminiVideoSummarizationComponent()
        job = self.make_job(start=299, count=1807, fps=29.97)
        chunks = component._split_openai_video_job(job)
        self.assertEqual([(299, 1197), (1198, 2096), (2097, 2105)], [
            (chunk.start_frame, chunk.stop_frame) for chunk in chunks])
        frames = []
        for chunk in chunks:
            self.assertEqual(job.data_uri, chunk.data_uri)
            self.assertEqual(job.job_properties, chunk.job_properties)
            self.assertEqual(job.media_properties, chunk.media_properties)
            self.assertLessEqual((chunk.stop_frame - chunk.start_frame + 1) / 29.97, 30)
            frames.extend(range(chunk.start_frame, chunk.stop_frame + 1))
        self.assertEqual(list(range(job.start_frame, job.stop_frame + 1)), frames)

    def test_single_segment_skips_final_synthesis(self):
        component = GeminiVideoSummarizationComponent()
        job = self.make_job(count=750)
        with mock.patch.object(
                GeminiVideoSummarizationComponent, '_openai_single_response',
                autospec=True, return_value=self.response('One segment.')) as request, \
                mock.patch.object(component, '_synthesize_segment_summaries') as synthesis:
            result = self.run_response(component, job)
        self.assertEqual('One segment.', result['video_summary'])
        request.assert_called_once()
        self.assertEqual((250, 999), (
            request.call_args.args[1].start_frame, request.call_args.args[1].stop_frame))
        synthesis.assert_not_called()

    def test_media_and_client_cleanup_on_success_and_request_failure(self):
        for fail in (False, True):
            with self.subTest(fail=fail):
                component = GeminiVideoSummarizationComponent()
                job = self.make_job(count=750, ENABLE_AUDIO='0')
                config = JobConfig(job.job_properties, job.media_properties)
                preprocessed = {
                    'path': None,
                    'video_data_url': 'data:video/jpeg;base64,test-frame',
                    'frame_timestamps': [0.0],
                    'fps': 1.0,
                    'duration_seconds': 30.0,
                    'original_duration_seconds': 30.0,
                    'original_fps': 25.0,
                    'source_frame_count': 750,
                    'source_frame_indices': [0],
                    'preprocess_mode': 'webp_frame_sequence',
                    'uses_source_clock': True,
                }
                client = mock.MagicMock()
                if fail:
                    client.chat.completions.create.side_effect = RuntimeError('Request failed.')
                else:
                    client.chat.completions.create.return_value = SimpleNamespace(
                        choices=[SimpleNamespace(message=SimpleNamespace(content=self.response('Done.')))])
                with mock.patch.object(
                        component, '_preprocess_video_for_model', return_value=preprocessed), \
                        mock.patch.object(component, '_create_openai_client', return_value=client), \
                        mock.patch.object(component, '_cleanup_preprocessed_video') as cleanup:
                    if fail:
                        with self.assertRaisesRegex(RuntimeError, 'Request failed'):
                            component._openai_single_response(
                                job, 'Instructions.', config.model_name, config.process_fps, config)
                    else:
                        response = component._openai_single_response(
                            job, 'Instructions.', config.model_name, config.process_fps, config)
                        self.assertEqual('Done.', json.loads(response)['video_summary'])
                cleanup.assert_called_once_with(preprocessed)
                client.close.assert_called_once()

    def test_media_requests_reach_but_do_not_exceed_configured_concurrency(self):
        # Each group must rendezvous: serial execution with a limit of three
        # fails the barrier rather than merely taking longer to complete.
        for limit in (3, 1):
            with self.subTest(limit=limit):
                component = GeminiVideoSummarizationComponent()
                properties = {} if limit == 3 else {'OPENAI_MAX_CONCURRENT_REQUESTS': '1'}
                job = self.make_job(count=4500, **properties)
                barrier = threading.Barrier(limit, timeout=5)
                lock = threading.Lock()
                active = 0
                peak = 0
                workers = set()

                def request(worker, chunk, prompt, model_name, fps, config=None):
                    nonlocal active, peak
                    with lock:
                        active += 1
                        peak = max(peak, active)
                        workers.add(worker)
                        self.assertLessEqual(active, limit)
                    try:
                        barrier.wait()
                        return self.response(f'Segment at frame {chunk.start_frame}.')
                    finally:
                        with lock:
                            active -= 1

                with mock.patch.object(
                        GeminiVideoSummarizationComponent, '_openai_single_response',
                        autospec=True, side_effect=request) as calls, mock.patch.object(
                            component, '_synthesize_segment_summaries', return_value='Final.'):
                    result = self.run_response(component, job)
                self.assertEqual('Final.', result['video_summary'])
                self.assertEqual(6, calls.call_count)
                self.assertEqual(limit, peak)
                self.assertNotIn(component, workers)

    def test_out_of_order_media_completions_reach_synthesis_in_source_order(self):
        component = GeminiVideoSummarizationComponent()
        job = self.make_job()
        barrier = threading.Barrier(3, timeout=5)
        release_first = threading.Event()
        release_second = threading.Event()
        completed = []
        lock = threading.Lock()

        def request(worker, chunk, prompt, model_name, fps, config=None):
            index = (chunk.start_frame - job.start_frame) // 750
            self.assertEqual('Static instructions.', prompt)
            barrier.wait()
            if index == 0:
                self.assertTrue(release_first.wait(5))
            elif index == 1:
                self.assertTrue(release_second.wait(5))
            with lock:
                completed.append(index)
            if index == 2:
                release_second.set()
            elif index == 1:
                release_first.set()
            return self.response(f'Observation {index}.')

        with mock.patch.object(
                GeminiVideoSummarizationComponent, '_openai_single_response',
                autospec=True, side_effect=request), mock.patch.object(
                    component, '_synthesize_segment_summaries', return_value='Final.') as synthesis:
            self.run_response(component, job)
        self.assertEqual([2, 1, 0], completed)
        synthesis.assert_called_once()
        segments = synthesis.call_args.args[-1]
        self.assertEqual([1, 2, 3], [segment['index'] for segment in segments])
        self.assertEqual([0, 30, 60], [segment['start_seconds'] for segment in segments])
        self.assertEqual([30, 60, 90], [segment['end_seconds'] for segment in segments])
        self.assertEqual(['Observation 0.', 'Observation 1.', 'Observation 2.'], [
            segment['video_summary'] for segment in segments])

    def test_invalid_chunk_retries_without_repeating_successful_chunks(self):
        component = GeminiVideoSummarizationComponent()
        job = self.make_job()
        attempts = collections.Counter()
        lock = threading.Lock()

        def request(worker, chunk, prompt, model_name, fps, config=None):
            with lock:
                attempts[chunk.start_frame] += 1
                attempt = attempts[chunk.start_frame]
            if chunk.start_frame == 1000 and attempt == 1:
                return 'This is not JSON.'
            return self.response(f'Segment at {chunk.start_frame}.')

        with mock.patch.object(
                GeminiVideoSummarizationComponent, '_openai_single_response',
                autospec=True, side_effect=request), mock.patch.object(
                    component, '_synthesize_segment_summaries', return_value='Final.') as synthesis:
            self.run_response(component, job)
        self.assertEqual({250: 1, 1000: 2, 1750: 1}, dict(attempts))
        synthesis.assert_called_once()

    def test_failed_chunk_prevents_synthesis(self):
        component = GeminiVideoSummarizationComponent()
        job = self.make_job()

        def request(worker, chunk, prompt, model_name, fps, config=None):
            return 'not JSON' if chunk.start_frame == 1000 else self.response('Valid segment.')

        with mock.patch.object(
                GeminiVideoSummarizationComponent, '_openai_single_response',
                autospec=True, side_effect=request), mock.patch.object(
                    component, '_synthesize_segment_summaries') as synthesis:
            with self.assertRaises(mpf.DetectionException):
                self.run_response(component, job)
        synthesis.assert_not_called()

    def test_chunk_timeline_and_parent_source_offsets_are_applied_once(self):
        component = GeminiVideoSummarizationComponent()
        job = self.make_job(ENABLE_TIMELINE='1')

        def request(worker, chunk, prompt, model_name, fps, config=None):
            return self.response(f'Event at {chunk.start_frame}.', timeline=True)

        with mock.patch.object(
                GeminiVideoSummarizationComponent, '_openai_single_response',
                autospec=True, side_effect=request), mock.patch.object(
                    component, '_synthesize_segment_summaries', return_value='Whole video.'):
            tracks = list(component.get_detections_from_video(job))
        summary_tracks = [track for track in tracks
                          if track.detection_properties.get('SEGMENT SUMMARY') == 'TRUE']
        events = [track for track in tracks
                  if track.detection_properties.get('SEGMENT SUMMARY') != 'TRUE']
        self.assertEqual(1, len(summary_tracks))
        self.assertEqual('Whole video.', summary_tracks[0].detection_properties['TEXT'])
        self.assertEqual((250, 2499), (summary_tracks[0].start_frame, summary_tracks[0].stop_frame))
        self.assertEqual([(250, 999), (1000, 1749), (1750, 2499)], [
            (track.start_frame, track.stop_frame) for track in events])
        self.assertTrue(all(track.detection_properties['SEGMENT ID'] == '250-2499'
                            for track in tracks))

    def test_tolerated_child_overrun_is_not_shifted_into_next_segment(self):
        component = GeminiVideoSummarizationComponent()
        job = self.make_job(count=1500, ENABLE_TIMELINE='1')
        response = json.loads(self.response('A full segment.', timeline=True))
        response['video_event_timeline'].extend([
            {'timestamp_start': '0:31', 'timestamp_end': '0:32', 'description': 'Outside child.'},
            {'timestamp_start': '0:10', 'timestamp_end': '0:10', 'description': 'Point event.'},
        ])
        with mock.patch.object(
                GeminiVideoSummarizationComponent, '_openai_single_response',
                autospec=True, return_value=json.dumps(response)), mock.patch.object(
                    component, '_synthesize_segment_summaries', return_value='Final.'):
            tracks = list(component.get_detections_from_video(job))
        self.assertFalse(any(t.detection_properties['TEXT'] == 'Outside child.' for t in tracks))
        points = [t for t in tracks if t.detection_properties['TEXT'] == 'Point event.']
        self.assertEqual(2, len(points))
        self.assertTrue(all(t.start_frame == t.stop_frame for t in points))
        self.assertTrue(all(t.start_frame <= t.stop_frame for t in tracks))

    def test_discarded_overrun_retries_only_affected_child(self):
        component = GeminiVideoSummarizationComponent()
        job = self.make_job(count=1500, ENABLE_TIMELINE='1')
        attempts = collections.Counter()
        lock = threading.Lock()

        def request(worker, chunk, prompt, model_name, fps, config=None):
            with lock:
                attempts[chunk.start_frame] += 1
                attempt = attempts[chunk.start_frame]
            if chunk.start_frame == 1000 and attempt == 1:
                return json.dumps({'video_summary': 'Incomplete.', 'video_event_timeline': [
                    {'timestamp_start': '0:00', 'timestamp_end': '0:00', 'description': 'Start.'},
                    {'timestamp_start': '0:31', 'timestamp_end': '0:32', 'description': 'Outside.'},
                ]})
            return self.response('Complete segment.', timeline=True)

        with mock.patch.object(
                GeminiVideoSummarizationComponent, '_openai_single_response',
                autospec=True, side_effect=request), mock.patch.object(
                    component, '_synthesize_segment_summaries', return_value='Final.') as synthesis:
            tracks = list(component.get_detections_from_video(job))
        self.assertEqual({250: 1, 1000: 2}, dict(attempts))
        synthesis.assert_called_once()
        self.assertTrue(all(t.start_frame <= t.stop_frame for t in tracks))

    def test_invalid_final_response_retries_only_text_synthesis(self):
        component = GeminiVideoSummarizationComponent()
        job = self.make_job()
        client = mock.MagicMock()
        client.chat.completions.create.side_effect = [
            SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])
            for content in ('not JSON', self.response('Final combined summary.'))
        ]

        def request(worker, chunk, prompt, model_name, fps, config=None):
            return self.response(f'Unique observation at frame {chunk.start_frame}.')

        with mock.patch.object(
                GeminiVideoSummarizationComponent, '_openai_single_response',
                autospec=True, side_effect=request) as media, mock.patch(
                    f'{MODULE}.OpenAI', return_value=client):
            result = self.run_response(component, job)
        self.assertEqual('Final combined summary.', result['video_summary'])
        self.assertEqual(3, media.call_count)
        self.assertEqual(2, client.chat.completions.create.call_count)
        client.close.assert_called_once()
        for call in client.chat.completions.create.call_args_list:
            messages = call.kwargs['messages']
            serialized = json.dumps(messages)
            self.assertLess(serialized.index('frame 250'), serialized.index('frame 1000'))
            self.assertLess(serialized.index('frame 1000'), serialized.index('frame 1750'))
            for message in messages:
                content = message['content']
                if isinstance(content, list):
                    self.assertTrue(all(part['type'] == 'text' for part in content))
                else:
                    self.assertIsInstance(content, str)
            self.assertNotIn('media_io_kwargs', call.kwargs.get('extra_body', {}))


if __name__ == '__main__':
    unittest.main()
