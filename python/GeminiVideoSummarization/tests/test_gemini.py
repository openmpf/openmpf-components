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
import base64
import json
import logging
import os
import sys
import unittest
import unittest.mock
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

# Add gemini_video_summarization_component to path.
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from gemini_video_summarization_component.gemini_video_summarization_component import GeminiVideoSummarizationComponent

import mpf_component_api as mpf

logging.basicConfig(level=logging.ERROR)
TEST_DATA = Path(__file__).resolve().parent / "data"
RUN_VLLM_TESTS = os.environ.get("RUN_VLLM_TESTS", "false").lower() == "true"
OPENAI_BASE_URL = os.environ.get(
    "GEMINI_TEST_OPENAI_BASE_URL",
    "http://gemini-video-summarization-server:8000/v1")
OPENAI_MODEL_NAME = os.environ.get(
    "GEMINI_TEST_MODEL_NAME",
    "google/gemma-4-12B-it")

job_properties = {
    "API": "OpenAI",
    "OPENAI_BASE_URL": OPENAI_BASE_URL,
    "MODEL_NAME": OPENAI_MODEL_NAME,
    "GENERATION_MAX_ATTEMPTS": "1",
}

CAT_TIMELINE = {
    "video_summary": "A cat is sitting on a cobblestone street, looking around as people walk by.",
    "video_event_timeline": [
        {
            "timestamp_start": "0:00",
            "timestamp_end": "0:04",
            "description": "The cat is sitting on the cobblestone street, looking around."
        },
        {
            "timestamp_start": "0:04",
            "timestamp_end": "0:06",
            "description": "The cat looks back at the camera and then walks away."
        }
    ]
}

INVALID_CAT_TIMELINE = {
    "video_summary": "A cat is sitting on a cobblestone street, looking around as people walk by.",
    "video_event_timeline": [
        {
            "timestamp_start": "0:00",
            "timestamp_end": "0:04",
            "description": "The cat is sitting on the cobblestone street, looking around."
        },
        {
            "timestamp_start": "0:04",
            "timestamp_end": "0:17",
            "description": "The cat looks back at the camera and then walks away."
        }
    ]
}

CAT_VIDEO_PROPERTIES = {
    'DURATION': '6840',
    'FPS': '25',
    'FRAME_COUNT': '171',
    'FRAME_HEIGHT': '640',
    'FRAME_WIDTH': '360',
    'HAS_CONSTANT_FRAME_RATE': 'true',
    'MIME_TYPE': 'video/mp4',
    'ROTATION': '0.0'
}

DOG_TIMELINE = {
    "video_summary": "A dog sitting by a window and looking around.",
    "video_event_timeline": [
        {
            "timestamp_start": "0:00",
            "timestamp_end": "0:06",
            "description": "Dog sitting by the window."
        }
    ]
}

DOG_VIDEO_PROPERTIES = {
    'DURATION': '6170',
    'FPS': '25',
    'FRAME_COUNT': '154',
    'FRAME_HEIGHT': '240',
    'FRAME_WIDTH': '426',
    'HAS_CONSTANT_FRAME_RATE': 'true',
    'MIME_TYPE': 'video/mp4',
    'ROTATION': '0.0'
}

SHORT_TIMELINE = {
    "video_summary": "A person is running around.",
    "video_event_timeline": [
        {
            "timestamp_start": "0:00",
            "timestamp_end": "0:01",
            "description": "A person running."
        }
    ]
}

SHORT_VIDEO_PROPERTIES = {
    'DURATION': '1000',
    'FPS': '30.0',
    'FRAME_COUNT': '31',
    'FRAME_HEIGHT': '1920',
    'FRAME_WIDTH': '1080',
    'HAS_CONSTANT_FRAME_RATE': 'true',
    'MIME_TYPE': 'video/mp4',
    'ROTATION': '0.0'
}

MISSILE_TIMELINE = {
    "video_summary": "A missile streaks downward across the frame and strikes the ground, producing a large fireball.",
    "video_event_timeline": [
        {
            "timestamp_start": "0:00",
            "timestamp_end": "0:01",
            "description": "A fast-moving projectile descends and impacts, creating an explosion."
        }
    ]
}

MISSILE_VIDEO_PROPERTIES = {
    'DURATION': '1000',
    'FPS': '30.0',
    'FRAME_COUNT': '30',
    'FRAME_HEIGHT': '852',
    'FRAME_WIDTH': '720',
    'HAS_CONSTANT_FRAME_RATE': 'true',
    'MIME_TYPE': 'video/mp4',
    'ROTATION': '0.0'
}

DRONE_TIMELINE_SEGMENT_1 = {
    "video_summary": "The video shows a street in Turkey with traffic and pedestrians.",
    "video_event_timeline": [
        {
            "timestamp_start": "0:00",
            "timestamp_end": "1:01",
            "description": "An aerial view of a city with traffic and pedestrians."
        },
        {
            "timestamp_start": "1:02",
            "timestamp_end": "1:29",
            "description": "Traffic continues to pass through with little change to the scenery."
        },
        {
            "timestamp_start": "1:30",
            "timestamp_end": "2:00",
            "description": "The video continues as pedestrains and street traffic pass through the city center."
        }
    ]
}

# Valid timeline for timeline integrity test (ends at 3:36 to fit 5393 frames at 25fps = 215.72s)
DRONE_TIMELINE_SEGMENT_1_VALID = {
    "video_summary": "The video shows a street in Turkey with traffic and pedestrians.",
    "video_event_timeline": [
        {
            "timestamp_start": "0:00",
            "timestamp_end": "1:01",
            "description": "An aerial view of a city with traffic and pedestrians."
        },
        {
            "timestamp_start": "1:02",
            "timestamp_end": "1:29",
            "description": "Traffic continues to pass through with little change to the scenery."
        },
        {
            "timestamp_start": "1:30",
            "timestamp_end": "3:36",
            "description": "The video continues as pedestrains and street traffic pass through the city center."
        }
    ]
}

# events beyond video length
DRONE_TIMELINE_SEGMENT_2 = {
    "video_event_timeline": [
        {
            "timestamp_start": "0:00",
            "timestamp_end": "1:58",
            "description": "An aerial view of a city with traffic and pedestrians."
        },
        {
            "timestamp_start": "1:58",
            "timestamp_end": "2:10",
            "description": "Traffic continues to pass through with little change to the scenery."
        },
        {
            "timestamp_start": "2:11",
            "timestamp_end": "2:40",
            "description": "The video continues as pedestrains and street traffic pass through the city center."
        }
    ]
}

# Short timeline for segment length validation test
DRONE_TIMELINE_SEGMENT_2_SHORT = {
    "video_summary": "An aerial view of a city with traffic and pedestrians.",
    "video_event_timeline": [
        {
            "timestamp_start": "0:00",
            "timestamp_end": "0:35",
            "description": "An aerial view of a city with traffic and pedestrians."
        }
    ]
}

DRONE_VIDEO_PROPERTIES = {
    'DURATION': '120000',
    'FPS': '25.0',
    'FRAME_COUNT': '3001',
    'FRAME_HEIGHT': '1080',
    'FRAME_WIDTH': '1920',
    'HAS_CONSTANT_FRAME_RATE': 'true',
    'MIME_TYPE': 'video/mp4',
    'ROTATION': '0.0'
}

class TestGemini(unittest.TestCase):

    @unittest.mock.patch.dict(os.environ, {'OPENAI_DEFAULT_SUPPORTS_AUDIO': 'auto'})
    def test_audio_capability_is_configurable_for_model_names_and_aliases(self):
        supports = GeminiVideoSummarizationComponent._model_supports_audio_input
        for name in ('google/gemma-4-12B-it', 'google/gemma-4-E4B-it', 'google/gemma-4-E2B-it'):
            with self.subTest(model=name):
                self.assertTrue(supports(name))
                self.assertFalse(supports(name, 'false'))
        for name in ('video-summarizer', 'another-org/another-model', 'google/gemma-4-31B-it'):
            with self.subTest(model=name):
                self.assertFalse(supports(name))
                self.assertTrue(supports(name, 'true'))
        with self.assertRaisesRegex(mpf.DetectionException, 'OPENAI_SUPPORTS_AUDIO'):
            supports('video-summarizer', 'sometimes')
        with unittest.mock.patch.dict(os.environ, {'OPENAI_DEFAULT_SUPPORTS_AUDIO': 'true'}):
            self.assertTrue(supports('video-summarizer'))
            self.assertFalse(supports('video-summarizer', 'false'))

    def test_job_model_overrides_deployment_default(self):
        from gemini_video_summarization_component.gemini_video_summarization_component import JobConfig
        with unittest.mock.patch.dict(os.environ, {'OPENAI_DEFAULT_MODEL_NAME': 'video-summarizer'}):
            self.assertEqual(JobConfig({}).model_name, 'video-summarizer')
            self.assertEqual(JobConfig({'MODEL_NAME': ''}).model_name, 'video-summarizer')
            self.assertEqual(JobConfig({'MODEL_NAME': 'another-org/model'}).model_name, 'another-org/model')

    def test_encodes_sampled_video_frames_as_webp(self):
        frame_one = np.zeros((4, 4, 3), dtype=np.uint8)
        frame_two = np.full((4, 4, 3), 255, dtype=np.uint8)

        data_url = GeminiVideoSummarizationComponent._encode_webp_frame_sequence_as_data_url([
            (0.0, frame_one),
            (0.5, frame_two),
        ])

        prefix = 'data:video/jpeg;base64,'
        self.assertTrue(data_url.startswith(prefix))
        encoded_frames = data_url[len(prefix):].split(',')
        self.assertEqual(2, len(encoded_frames))
        for encoded_frame in encoded_frames:
            frame_bytes = base64.b64decode(encoded_frame)
            self.assertEqual(b'RIFF', frame_bytes[:4])
            self.assertEqual(b'WEBP', frame_bytes[8:12])

    def test_openai_compatible_api_uses_webp_video_automatically(self):
        component = GeminiVideoSummarizationComponent()
        job = mpf.VideoJob(
            'webp video job',
            str(TEST_DATA / 'short.mp4'),
            0,
            30,
            {
                **job_properties,
                'ENABLE_AUDIO': '0',
                'ENABLE_TIMELINE': '0',
            },
            SHORT_VIDEO_PROPERTIES)
        preprocessed_video = {
            'path': None,
            'video_data_url': 'data:video/jpeg;base64,frame-one,frame-two',
            'frame_timestamps': [0.0, 0.5],
            'fps': 2.0,
            'duration_seconds': 1.0,
            'original_duration_seconds': 1.0,
            'original_fps': 30.0,
            'source_frame_count': 31,
            'preprocess_mode': 'webp_frame_sequence',
            'delete_video': False,
            'keep_temp_media': False,
        }
        response = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content='response text'))])
        openai_client = unittest.mock.MagicMock()
        openai_client.chat.completions.create.return_value = response
        config = SimpleNamespace(
            application_credentials='',
            base_url='http://vllm:8000/v1')

        with unittest.mock.patch(
                'gemini_video_summarization_component.gemini_video_summarization_component.OpenAI',
                return_value=openai_client), unittest.mock.patch.object(
                    component,
                    '_preprocess_video_for_model',
                    return_value=preprocessed_video) as preprocess, unittest.mock.patch.object(
                        component,
                        '_build_preprocessed_timing_prompt',
                        return_value='timing'), unittest.mock.patch.object(
                            component,
                            '_get_feed_forward_speech_summary_tracks',
                            return_value=[]):
            result = component._openai_response(
                job, 'prompt', OPENAI_MODEL_NAME, 2.0, config=config)

        self.assertEqual('response text', result)
        preprocess.assert_called_once_with(job, use_webp_frame_sequence=True)
        request = openai_client.chat.completions.create.call_args.kwargs
        video_url = request['messages'][0]['content'][0]['video_url']['url']
        self.assertTrue(video_url.startswith('data:video/jpeg;base64,'))
        self.assertEqual(-1, request['extra_body']['media_io_kwargs']['video']['num_frames'])
        self.assertEqual([0, 15], request['extra_body']['media_io_kwargs']['video']['frames_indices'])
        self.assertEqual(30.0, request['extra_body']['media_io_kwargs']['video']['fps'])
        self.assertEqual(0.1, request['temperature'])

    def test_preprocessing_prompt_preserves_source_clock(self):
        build = GeminiVideoSummarizationComponent._build_preprocessed_timing_prompt
        self.assertEqual('', build({'preprocess_mode': 'source_mp4_direct'}))
        self.assertIn('sampled at 1.000 FPS', build({'fps': 1.0}))
        adaptive = {'fps': 1.0, 'uses_source_clock': True,
                    'embedding_profile': {'selected_frame_count': 30}}
        prompt = build(adaptive)
        self.assertIn('nonuniform times', prompt)
        self.assertIn('original segment clock', prompt)
        self.assertNotIn('map them back', prompt)
        self.assertNotIn('timeline', build(adaptive, include_timestamp_instructions=False))

    def test_uniform_default_does_not_initialize_embedding_backend(self):
        component = GeminiVideoSummarizationComponent()
        job = mpf.VideoJob('uniform', 'video.mp4', 750, 1499, {}, {'FPS': '25'})
        with unittest.mock.patch.object(component, '_read_selected_source_frames',
                                       return_value=[(0.0, np.zeros((2, 2, 3)))]) as read, \
                unittest.mock.patch('gemini_video_summarization_component.'
                                    'gemini_video_summarization_component.EmbeddingProfiler') as profiler:
            result = component._collect_preprocessed_frames(job)
        profiler.assert_not_called()
        self.assertEqual(list(range(0, 750, 25)), result['source_frame_indices'])
        self.assertEqual({}, result['embedding_profile'])
        self.assertEqual(0.0, result['embedding_profile_seconds'])
        self.assertEqual(tuple(range(0, 750, 25)), read.call_args.args[1])

    def test_selected_frames_retain_clip_local_original_timestamps(self):
        component = GeminiVideoSummarizationComponent()
        job = mpf.VideoJob('second segment', 'video.mp4', 300, 329, {}, {'FPS': '30'})
        frames = [np.full((2, 2, 3), i, dtype=np.uint8) for i in range(30)]
        reader = unittest.mock.MagicMock()
        reader.read.side_effect = [(True, frame) for frame in frames]
        with unittest.mock.patch('gemini_video_summarization_component.'
                                'gemini_video_summarization_component.mpf_util.VideoCapture',
                                return_value=reader):
            selected = component._read_selected_source_frames(job, (0, 4, 29), 30.0)
        self.assertEqual([0, 4 / 30, 29 / 30], [t for t, _ in selected])
        self.assertEqual([0, 4, 29], [int(frame[0, 0, 0]) for _, frame in selected])
        reader.release.assert_called_once()

    def test_enabled_profiler_preserves_selected_metadata_and_audio_setting(self):
        from gemini_video_summarization_component.embedding_profiler import EmbeddingProfilerConfig
        component = GeminiVideoSummarizationComponent()
        job = mpf.VideoJob('adaptive', 'video.mp4', 300, 389,
                           {'ENABLE_EMBEDDING_PROFILER': '1', 'ENABLE_AUDIO': '0'}, {'FPS': '30'})
        profiler = unittest.mock.MagicMock()
        profiler.config = EmbeddingProfilerConfig()
        profiler.profile.return_value = SimpleNamespace(
            selected_source_indices=(0, 14, 89),
            metadata={'frame_budget': 3, 'profile_seconds': 2.5})
        component._embedding_profiler = profiler
        frames = [(i / 30, np.zeros((2, 2, 3), dtype=np.uint8)) for i in (0, 14, 89)]
        with unittest.mock.patch.object(component, '_read_selected_source_frames', return_value=frames), \
                unittest.mock.patch.object(component, '_get_ffmpeg_path', return_value='/ffmpeg'):
            result = component._preprocess_video_for_model(job, use_webp_frame_sequence=True)
        profiler.profile.assert_called_once_with(
            'video.mp4', 300, 389, 30.0, 1.0, ffmpeg_path='/ffmpeg', has_audio=False)
        self.assertEqual([0, 14, 89], result['source_frame_indices'])
        self.assertEqual([0, 14 / 30, 89 / 30], result['frame_timestamps'])
        self.assertEqual(3.0, result['duration_seconds'])
        self.assertEqual(2.5, result['embedding_profile_seconds'])
        self.assertTrue(result['uses_source_clock'])

    def test_embedding_requires_timestamped_frame_backend(self):
        component = GeminiVideoSummarizationComponent()
        job = SimpleNamespace(job_properties={'ENABLE_EMBEDDING_PROFILER': '1'})
        with unittest.mock.patch.object(component, '_collect_preprocessed_frames') as collect:
            with self.assertRaisesRegex(ValueError, 'timestamped WebP'):
                component._preprocess_video_for_model(job)
        collect.assert_not_called()

    def test_original_clock_response_is_not_remapped(self):
        component = GeminiVideoSummarizationComponent()
        component._last_preprocessed_uses_source_clock = True
        component._last_preprocessed_frame_timestamps = [0, 0.1, 9.9]
        component._last_preprocessed_fps = 1
        response = {'video_event_timeline': [
            {'timestamp_start': '0:09', 'timestamp_end': '0:11', 'description': 'End'}]}
        component._remap_response_timestamps_from_preprocessed_video(response, 10)
        # Bounds checking handles an invalid end; source-clock values must never be warped.
        self.assertEqual('0:11', response['video_event_timeline'][0]['timestamp_end'])

    def test_openai_splits_long_jobs_independently_and_synthesizes_once(self):
        from gemini_video_summarization_component.gemini_video_summarization_component import JobConfig

        # Both video-only and audio-enabled requests use the same 30-second cap.
        for enable_audio in ('0', '1'):
            with self.subTest(enable_audio=enable_audio):
                component = GeminiVideoSummarizationComponent()
                job = mpf.VideoJob(
                    'supplied workflow segment', 'video.mp4', 250, 2499,
                    {**job_properties, 'ENABLE_AUDIO': enable_audio, 'ENABLE_TIMELINE': '0'},
                    {**DRONE_VIDEO_PROPERTIES, 'FPS': '25.0'})
                response_text = json.dumps({'video_summary': 'An independent segment.'})
                config = JobConfig(job.job_properties, job.media_properties)
                with unittest.mock.patch.object(
                        GeminiVideoSummarizationComponent, '_openai_single_response',
                        autospec=True, return_value=response_text) as requests, \
                        unittest.mock.patch.object(
                            component, '_synthesize_segment_summaries',
                            return_value='The entire supplied video.') as synthesis:
                    result = component._openai_response(job, 'prompt', OPENAI_MODEL_NAME, 1.0, config)
                self.assertEqual('The entire supplied video.', json.loads(result)['video_summary'])
                self.assertEqual(3, requests.call_count)
                ranges = sorted((call.args[1].start_frame, call.args[1].stop_frame)
                                for call in requests.call_args_list)
                self.assertEqual([(250, 999), (1000, 1749), (1750, 2499)], ranges)
                for call in requests.call_args_list:
                    self.assertEqual('prompt', call.args[2])
                    self.assertEqual(enable_audio, call.args[1].job_properties['ENABLE_AUDIO'])
                synthesis.assert_called_once()

    def test_workflow_segment_audio_uses_source_offset_and_inclusive_frame_count(self):
        component = GeminiVideoSummarizationComponent()
        for start, stop, fps, expected_start, expected_duration in (
                (750, 1499, 25.0, '30.000000', '30.000000'),
                (899, 1797, 29.97, '29.996663', '29.996663'),
                (1500, 1581, 25.0, '60.000000', '3.280000')):
            with self.subTest(start=start, stop=stop, fps=fps):
                job = mpf.VideoJob('workflow segment', 'video.mp4', start, stop,
                                   job_properties, {**DRONE_VIDEO_PROPERTIES, 'FPS': str(fps)})
                self.assertEqual(
                    ['-ss', expected_start, '-t', expected_duration, '-i', 'video.mp4'],
                    component._build_ffmpeg_audio_input_args(job, fps, stop - start + 1))

    def test_workflow_segment_timeline_gets_source_offset_once(self):
        component = GeminiVideoSummarizationComponent()
        job = mpf.VideoJob(
            'second workflow segment', 'video.mp4', 750, 1499,
            {**job_properties, 'ENABLE_TIMELINE': '1'},
            {**DRONE_VIDEO_PROPERTIES, 'FPS': '25.0'})
        response = json.dumps({
            'video_summary': 'The second segment.',
            'video_event_timeline': [
                {'timestamp_start': '0:00', 'timestamp_end': '0:30', 'description': 'An event.'}]})
        tracks = list(self.run_patched_job(component, job, response))
        self.assertEqual(2, len(tracks))
        for track in tracks:
            self.assertEqual((750, 1499), (track.start_frame, track.stop_frame))
            self.assertEqual('750-1499', track.detection_properties['SEGMENT ID'])
            self.assertIn(750, track.frame_locations)
            self.assertIn(1499, track.frame_locations)

    def test_response_schema_validation_survives_chunking_removal(self):
        component = GeminiVideoSummarizationComponent()
        for payload in ([], {}, {'video_summary': ''}, {'video_summary': '   '}, {'video_summary': 7}):
            with self.subTest(payload=payload):
                attempts = {'base': 0, 'timeline': 0}
                _, error = component._check_response(attempts, 1, json.dumps(payload))
                self.assertIsNotNone(error)
                self.assertEqual(1, attempts['base'])

    def test_workflow_timeline_rejects_missing_text_and_negative_local_time(self):
        component = GeminiVideoSummarizationComponent()
        for event in (
                {'timestamp_start': '0:00', 'timestamp_end': '0:30'},
                {'timestamp_start': '0:00', 'timestamp_end': '0:30', 'description': 7},
                {'timestamp_start': '-1:59', 'timestamp_end': '0:30', 'description': 'An event.'}):
            with self.subTest(event=event):
                attempts = {'base': 0, 'timeline': 0}
                error = component._check_timeline(-1, attempts, 1, 30.0, 60.0, [event])
                self.assertIsNotNone(error)
                self.assertEqual(1, attempts['timeline'])

    def run_patched_job(self, component, job, response):
        patch_path = (
            "gemini_video_summarization_component.gemini_video_summarization_component."
            "GeminiVideoSummarizationComponent._openai_response"
        )
        with unittest.mock.patch(patch_path, return_value=response):
            return component.get_detections_from_video(job)
    
    def assert_detection_region(self, detection, frame_width, frame_height):    
        self.assertEqual(0, detection.x_left_upper)
        self.assertEqual(0, detection.y_left_upper)
        self.assertEqual(frame_width, detection.width)
        self.assertEqual(frame_height, detection.height)


    def assert_first_middle_last_detections(self, track, frame_width, frame_height):    
        self.assertIn(track.start_frame, track.frame_locations)
        self.assert_detection_region(track.frame_locations[track.start_frame], frame_width, frame_height)

        self.assertIn(track.stop_frame, track.frame_locations)
        self.assert_detection_region(track.frame_locations[track.stop_frame], frame_width, frame_height)

        middle_frame = int((track.stop_frame - track.start_frame) / 2) + track.start_frame
        self.assertIn(middle_frame, track.frame_locations)
        self.assert_detection_region(track.frame_locations[middle_frame], frame_width, frame_height)

    def test_openai_api_routes_to_openai_response(self):
        component = GeminiVideoSummarizationComponent()

        job = mpf.VideoJob('openai cat job', str(TEST_DATA / 'cat.mp4'), 0, 170,
            {
                **job_properties,
                "MODEL_NAME": OPENAI_MODEL_NAME,
                "GENERATION_MAX_ATTEMPTS" : "1",
            },
            CAT_VIDEO_PROPERTIES)
        frame_width = int(job.media_properties['FRAME_WIDTH'])
        frame_height = int(job.media_properties['FRAME_HEIGHT'])

        with unittest.mock.patch(
            "gemini_video_summarization_component.gemini_video_summarization_component."
            "GeminiVideoSummarizationComponent._openai_response",
            return_value=json.dumps(CAT_TIMELINE)
        ) as openai_response, unittest.mock.patch(
            "gemini_video_summarization_component.gemini_video_summarization_component."
            "GeminiVideoSummarizationComponent._google_response"
        ) as google_response:
            results = component.get_detections_from_video(job)

        openai_response.assert_called_once()
        google_response.assert_not_called()
        self.assertEqual(3, len(results))
        self.assertEqual('TRUE', results[0].detection_properties['SEGMENT SUMMARY'])
        self.assertIn("looking around as people walk by.", results[0].detection_properties["TEXT"])
        self.assert_first_middle_last_detections(results[0], frame_width, frame_height)

    def test_openai_api_invalid_json_response(self):
        component = GeminiVideoSummarizationComponent()

        job = mpf.VideoJob('openai invalid cat job JSON', str(TEST_DATA / 'cat.mp4'), 0, 100,
            {
                **job_properties,
                "MODEL_NAME": OPENAI_MODEL_NAME,
                "GENERATION_MAX_ATTEMPTS" : "1",
            },
            CAT_VIDEO_PROPERTIES)

        with self.assertRaises(mpf.DetectionException) as cm:
            self.run_patched_job(component, job, "garbage xyz")

        self.assertEqual(mpf.DetectionError.DETECTION_FAILED, cm.exception.error_code)
        self.assertIn("not valid JSON", str(cm.exception))

    def test_multiple_videos(self):
        component = GeminiVideoSummarizationComponent()
        job_props = job_properties.copy()
        
        job = mpf.VideoJob('valid cat job', str(TEST_DATA / 'cat.mp4'), 0, 170, job_props, CAT_VIDEO_PROPERTIES)
        frame_width = int(job.media_properties['FRAME_WIDTH'])
        frame_height = int(job.media_properties['FRAME_HEIGHT'])


        results = self.run_patched_job(component, job, json.dumps(CAT_TIMELINE))
        self.assertEqual(3, len(results))
        self.assertEqual('TRUE', results[0].detection_properties['SEGMENT SUMMARY'])
        self.assertIn("looking around as people walk by.", results[0].detection_properties["TEXT"])
        self.assertEqual(0, results[0].start_frame)
        self.assertEqual(170, results[0].stop_frame)
        self.assert_first_middle_last_detections(results[0], frame_width, frame_height)

        self.assertIn("looking around.", results[1].detection_properties["TEXT"])
        self.assertEqual(0, results[1].start_frame) # 0 * 25
        self.assertEqual(99, results[1].stop_frame) # (4 * 25) - 1
        self.assert_first_middle_last_detections(results[1], frame_width, frame_height)

        self.assertIn("looks back at the camera", results[2].detection_properties["TEXT"])
        self.assertEqual(100, results[2].start_frame) # 4 * 25
        self.assertEqual(149, results[2].stop_frame) # (6 * 25) - 1 
        self.assert_first_middle_last_detections(results[2], frame_width, frame_height)


        job = mpf.VideoJob('valid dog job', str(TEST_DATA / 'dog.mp4'), 0, 153, job_props, DOG_VIDEO_PROPERTIES)
        frame_width = int(job.media_properties['FRAME_WIDTH'])
        frame_height = int(job.media_properties['FRAME_HEIGHT'])

        results = self.run_patched_job(component, job, json.dumps(DOG_TIMELINE))
        self.assertEqual(2, len(results))

        self.assertEqual('TRUE', results[0].detection_properties['SEGMENT SUMMARY'])
        self.assertIn("sitting by a window and looking around", results[0].detection_properties["TEXT"])
        self.assertEqual(0, results[0].start_frame)
        self.assertEqual(153, results[0].stop_frame)
        self.assert_first_middle_last_detections(results[0], frame_width, frame_height)

        self.assertIn("sitting by the window.", results[1].detection_properties["TEXT"])
        self.assertEqual(0, results[1].start_frame) # 0 * 25
        self.assertEqual(149, results[1].stop_frame) # (6 * 25) - 1
        self.assert_first_middle_last_detections(results[1], frame_width, frame_height)

        job = mpf.VideoJob('short job', str(TEST_DATA / 'short.mp4'), 0, 0, job_props, SHORT_VIDEO_PROPERTIES)
        frame_width = int(job.media_properties['FRAME_WIDTH'])
        frame_height = int(job.media_properties['FRAME_HEIGHT'])

        results = self.run_patched_job(component, job, json.dumps(SHORT_TIMELINE))
        self.assertEqual(2, len(results))

        self.assertEqual('TRUE', results[0].detection_properties['SEGMENT SUMMARY'])
        self.assertIn("A person is running around.", results[0].detection_properties["TEXT"])
        self.assertEqual(0, results[0].start_frame)
        self.assertEqual(0, results[0].stop_frame)
        self.assert_first_middle_last_detections(results[0], frame_width, frame_height)

        self.assertIn("A person running.", results[1].detection_properties["TEXT"])
        self.assertEqual(0, results[1].start_frame)
        self.assertEqual(0, results[1].stop_frame) 
        self.assert_first_middle_last_detections(results[1], frame_width, frame_height)

        job = mpf.VideoJob(
            'missile job',
            str(TEST_DATA / 'falling-missile-cropped-speedup-trimmed 2.mp4'),
            0,
            29,
            job_properties,
            MISSILE_VIDEO_PROPERTIES
        )
        frame_width = int(job.media_properties['FRAME_WIDTH'])
        frame_height = int(job.media_properties['FRAME_HEIGHT'])

        results = self.run_patched_job(component, job, json.dumps(MISSILE_TIMELINE))
        self.assertEqual(2, len(results))

        self.assertEqual('TRUE', results[0].detection_properties['SEGMENT SUMMARY'])
        self.assertIn("missile", results[0].detection_properties["TEXT"].lower())
        self.assertEqual(0, results[0].start_frame)
        self.assertEqual(29, results[0].stop_frame)
        self.assert_first_middle_last_detections(results[0], frame_width, frame_height)

        self.assertIn("explosion", results[1].detection_properties["TEXT"].lower())
        self.assertEqual(0, results[1].start_frame)
        self.assertEqual(29, results[1].stop_frame)
        self.assert_first_middle_last_detections(results[1], frame_width, frame_height)

    def test_invalid_timeline(self):
        component = GeminiVideoSummarizationComponent()

        job = mpf.VideoJob('invalid cat job', str(TEST_DATA / 'cat.mp4'), 0, 15000,
            { 
                **job_properties,
                "GENERATION_MAX_ATTEMPTS" : "1",
            }, 
            CAT_VIDEO_PROPERTIES)
        
        with self.assertRaises(mpf.DetectionException) as cm:
             self.run_patched_job(component, job, json.dumps(INVALID_CAT_TIMELINE)) # don't care about results

        self.assertEqual(mpf.DetectionError.DETECTION_FAILED, cm.exception.error_code)
        self.assertIn("Max timeline event end time not close enough to segment stop time.", str(cm.exception))

        # test disabling time check
        job = mpf.VideoJob('invalid cat job', str(TEST_DATA / 'cat.mp4'), 0, 15000, 
            {
                **job_properties,
                "GENERATION_MAX_ATTEMPTS" : "1",
                "TIMELINE_CHECK_TARGET_THRESHOLD" : "-1"
            },
            CAT_VIDEO_PROPERTIES)
            
        results = self.run_patched_job(component, job, json.dumps(INVALID_CAT_TIMELINE))

        self.assertIn("cat", results[0].detection_properties["TEXT"])

    def test_invalid_json_response(self):
        component = GeminiVideoSummarizationComponent()

        job = mpf.VideoJob('invalid cat job JSON', str(TEST_DATA / 'cat.mp4'), 0, 100,
            {
                **job_properties,
                "GENERATION_MAX_ATTEMPTS" : "1",
            },
            CAT_VIDEO_PROPERTIES)

        with self.assertRaises(mpf.DetectionException) as cm:
            self.run_patched_job(component, job, "garbage xyz") # don't care about results
        
        self.assertEqual(mpf.DetectionError.DETECTION_FAILED, cm.exception.error_code)
        self.assertIn("not valid JSON", str(cm.exception))

    def test_empty_response(self):
        component = GeminiVideoSummarizationComponent()

        job = mpf.VideoJob('empty cat job', str(TEST_DATA / 'cat.mp4'), 0,  170,
            {
                **job_properties,
            },
            CAT_VIDEO_PROPERTIES)

        with self.assertRaises(mpf.DetectionException) as cm:
            self.run_patched_job(component, job, "") # don't care about results

        self.assertEqual(mpf.DetectionError.DETECTION_FAILED, cm.exception.error_code)
        self.assertIn("Empty response", str(cm.exception))


    @unittest.skipUnless(RUN_VLLM_TESTS, "RUN_VLLM_TESTS is disabled")
    def test_vllm_openai_compatible_api(self):
        component = GeminiVideoSummarizationComponent()
        integration_properties = {
            **job_properties,
            "ENABLE_AUDIO": "0",
            "ENABLE_TIMELINE": "0",
            "GENERATION_MAX_ATTEMPTS": "2",
            "OPENAI_REQUEST_TIMEOUT_SECONDS": "600",
            "OPENAI_RESPONSE_FORMAT_JSON_OBJECT": "false",
        }
        job = mpf.VideoJob(
            "vllm cat job",
            str(TEST_DATA / "cat.mp4"),
            0,
            170,
            integration_properties,
            CAT_VIDEO_PROPERTIES)

        results = component.get_detections_from_video(job)

        self.assertEqual(1, len(results))
        self.assertEqual(
            "TRUE",
            results[0].detection_properties["SEGMENT SUMMARY"])
        self.assertTrue(results[0].detection_properties["TEXT"].strip())

if __name__ == "__main__":
    unittest.main(verbosity=2)
