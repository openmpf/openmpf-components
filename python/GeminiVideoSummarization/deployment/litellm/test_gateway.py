#############################################################################
# NOTICE                                                                    #
#                                                                           #
# This software (or technical data) was produced for the U.S. Government    #
# under contract, and is subject to the Rights in Data-General Clause       #
# 52.227-14, Alt. IV (DEC 2007).                                            #
#                                                                           #
# Copyright 2026 The MITRE Corporation. All Rights Reserved.                #
#############################################################################

#############################################################################
# Copyright 2026 The MITRE Corporation                                      #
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

"""CPU-only routing contracts and optional real-LiteLLM mock-upstream checks."""

import asyncio
import base64
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import copy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
import io
import json
import os
from threading import Lock, Thread
import time
import unittest
from unittest.mock import patch
import wave

from gateway import RoundRobinSelector, create_app, prepare_completion


MODEL = 'google/gemma-4-12B-it'


def media_request(model=MODEL):
    # Real small WebP and WAV payloads; the backend checks transport, not inference.
    webp = 'UklGRiIAAABXRUJQVlA4IBYAAAAwAQCdASoBAAEADsD+JaQAA3AAAAAA'
    wav_bytes = io.BytesIO()
    with wave.open(wav_bytes, 'wb') as audio:
        audio.setparams((1, 2, 16000, 0, 'NONE', 'not compressed'))
        audio.writeframes(b'\x00\x00' * 160)
    audio_url = 'data:audio/wav;base64,' + base64.b64encode(wav_bytes.getvalue()).decode()
    return {
        'model': model,
        'messages': [{'role': 'user', 'content': [
            {'type': 'video_url', 'video_url': {'url': f'data:video/jpeg;base64,{webp},{webp},{webp}'}},
            {'type': 'text', 'text': 'Summarize this independent segment.'},
            {'type': 'audio_url', 'audio_url': {'url': audio_url}},
        ]}],
        'max_tokens': 16,
        'temperature': 0.1,
        'media_io_kwargs': {'video': {
            'num_frames': -1, 'fps': 30, 'frames_indices': [0, 45, 90],
            'total_num_frames': 120, 'duration': 4, 'do_sample_frames': False,
        }},
        'chat_template_kwargs': {'enable_thinking': False},
    }


class RoutingContracts(unittest.TestCase):
    def test_round_robin_and_independent_model_groups(self):
        deployments = [{'model_name': group, 'id': index}
                       for group in ('one', 'two') for index in range(3)]
        selector = RoundRobinSelector(deployments)
        self.assertEqual([selector.select('one')['id'] for _ in range(7)],
                         [0, 1, 2, 0, 1, 2, 0])
        self.assertEqual(selector.select('two')['id'], 0)
        with self.assertRaises(ValueError):
            selector.select('missing')
        self.assertEqual(selector.select('one')['id'], 1)

    def test_concurrent_selection_has_no_lost_slots(self):
        selector = RoundRobinSelector([{'model_name': MODEL, 'id': i} for i in range(3)])
        with ThreadPoolExecutor(max_workers=12) as workers:
            choices = list(workers.map(lambda _: selector.select(MODEL)['id'], range(300)))
        self.assertEqual(Counter(choices), {0: 100, 1: 100, 2: 100})

    def test_media_and_extensions_remain_exact(self):
        body = media_request()
        original = copy.deepcopy(body)
        result = prepare_completion(body, MODEL)
        self.assertEqual(result['messages'], original['messages'])
        self.assertEqual(result['extra_body']['media_io_kwargs'], original['media_io_kwargs'])
        self.assertEqual(result['extra_body']['chat_template_kwargs'], original['chat_template_kwargs'])
        self.assertEqual(body, original)

    def test_clients_cannot_override_routing_or_request_streaming(self):
        for override in ({'api_base': 'http://other/v1'}, {'stream': True},
                         {'extra_body': {'model': 'other'}}, {'model': 'other'}):
            with self.subTest(override=override), self.assertRaises(ValueError):
                prepare_completion({**media_request(), **override}, MODEL)


HAS_GATEWAY_DEPENDENCIES = all(importlib.util.find_spec(name) is not None
                               for name in ('litellm', 'fastapi', 'httpx'))


@unittest.skipUnless(HAS_GATEWAY_DEPENDENCIES, 'Install deployment/litellm/requirements.txt for the HTTP contract check.')
class LiteLLMWireContracts(unittest.IsolatedAsyncioTestCase):
    """Actual Router + hosted_vllm adapter + OpenAI HTTP serialization, no GPUs."""

    async def asyncSetUp(self):
        import httpx
        self.records = []
        self.record_lock = Lock()
        self.active = 0
        self.maximum_active = 0
        self.fail_next = False
        self.servers = []
        self.threads = []
        owner = self

        class Backend(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                if self.path == '/v1/models':
                    if self.headers.get('authorization') != 'Bearer EMPTY':
                        self.send_response(401)
                        self.end_headers()
                        return
                    payload = json.dumps({'data': [{'id': model} for model in self.server.models]}).encode()
                    self.send_response(200)
                    self.send_header('content-type', 'application/json')
                    self.send_header('content-length', str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                    return
                self.send_response(200 if self.path == '/health' else 404)
                self.end_headers()

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers['content-length'])))
                with owner.record_lock:
                    owner.records.append((self.server.replica_id, self.path, body))
                    owner.active += 1
                    owner.maximum_active = max(owner.maximum_active, owner.active)
                    fail = owner.fail_next
                    owner.fail_next = False
                time.sleep(0.03)
                status = 503 if fail else 200
                response = ({'error': {'message': 'Planned mock failure', 'type': 'server_error'}}
                            if fail else {
                                'id': 'chatcmpl-mock', 'object': 'chat.completion',
                                'created': 0, 'model': body['model'],
                                'choices': [{'index': 0, 'message': {
                                    'role': 'assistant', 'content': 'Mock summary'},
                                    'finish_reason': 'stop'}],
                                'usage': {'prompt_tokens': 10, 'completion_tokens': 2,
                                          'total_tokens': 12},
                            })
                payload = json.dumps(response).encode()
                self.send_response(status)
                self.send_header('content-type', 'application/json')
                self.send_header('content-length', str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                with owner.record_lock:
                    owner.active -= 1

        for replica_id in range(1, 4):
            server = ThreadingHTTPServer(('127.0.0.1', 0), Backend)
            server.replica_id = replica_id
            server.models = [MODEL]
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            self.servers.append(server)
            self.threads.append(thread)
        bases = ','.join(f'http://127.0.0.1:{server.server_port}/v1' for server in self.servers)
        self.environment = patch.dict(os.environ, {
            'VLLM_API_BASES': bases, 'GEMINI_MODEL_NAME': MODEL,
            'LITELLM_MASTER_KEY': 'test-key', 'VLLM_API_KEY': 'EMPTY',
            'LITELLM_LOCAL_MODEL_COST_MAP': 'True', 'DO_NOT_TRACK': 'True',
        })
        self.environment.start()
        self.app = create_app()
        self.lifespan = self.app.router.lifespan_context(self.app)
        await self.lifespan.__aenter__()
        self.client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=self.app), base_url='http://gateway',
            headers={'authorization': 'Bearer test-key'},
        )

    async def asyncTearDown(self):
        await self.client.aclose()
        await self.lifespan.__aexit__(None, None, None)
        self.environment.stop()
        for server in self.servers:
            await asyncio.to_thread(server.shutdown)
            server.server_close()
        for thread in self.threads:
            thread.join()

    async def test_real_litellm_cycles_and_preserves_media(self):
        body = media_request()
        self.assertEqual((await self.client.get('/health')).status_code, 200)
        for expected_replica in (1, 2, 3, 1, 2, 3):
            response = await self.client.post('/v1/chat/completions', json=body)
            self.assertEqual(response.status_code, 200, response.text)
            self.assertEqual(response.headers['x-litellm-model-id'], f'vllm-{expected_replica}')
        self.assertEqual([replica for replica, _, _ in self.records], [1, 2, 3, 1, 2, 3])
        for _, path, received in self.records:
            self.assertEqual(path, '/v1/chat/completions')
            self.assertEqual(received['model'], MODEL)
            self.assertEqual(received['messages'], body['messages'])
            self.assertEqual(received['media_io_kwargs'], body['media_io_kwargs'])
            self.assertEqual(received['chat_template_kwargs'], body['chat_template_kwargs'])
            self.assertNotIn('extra_body', received)
        responses = await asyncio.gather(*(
            self.client.post('/v1/chat/completions', json=body) for _ in range(3)))
        self.assertEqual([response.status_code for response in responses], [200] * 3)
        self.assertEqual(Counter(replica for replica, _, _ in self.records), {1: 3, 2: 3, 3: 3})
        self.assertGreater(self.maximum_active, 1)
        # The final synthesis is a fresh text-only request, using the same cycle.
        synthesis = {'model': MODEL, 'messages': [
            {'role': 'user', 'content': 'Combine the ordered chunk observations.'}]}
        response = await self.client.post('/v1/chat/completions', json=synthesis)
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(self.records[-1][0], 1)
        self.assertEqual(self.records[-1][2]['messages'], synthesis['messages'])

    async def test_failure_is_not_retried_and_next_request_advances(self):
        self.fail_next = True
        response = await self.client.post('/v1/chat/completions', json=media_request())
        self.assertEqual(response.status_code, 503, response.text)
        self.assertEqual(len(self.records), 1)
        response = await self.client.post('/v1/chat/completions', json=media_request())
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual([replica for replica, _, _ in self.records], [1, 2])

    async def test_health_rejects_a_replica_serving_the_wrong_model_without_advancing(self):
        self.servers[1].models = ['another-model']
        response = await self.client.get('/health')
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json()['backends'], {'vllm-1': True, 'vllm-2': False, 'vllm-3': True})
        self.servers[1].models = [MODEL]
        self.assertEqual((await self.client.get('/health')).status_code, 200)
        response = await self.client.post('/v1/chat/completions', json=media_request())
        self.assertEqual(response.headers['x-litellm-model-id'], 'vllm-1')

    async def test_switching_model_ids_and_custom_aliases_preserves_routing_and_payloads(self):
        import httpx
        for model in ('google/gemma-4-E4B-it', 'another-org/video-model', 'video-summarizer'):
            with self.subTest(model=model):
                await self.client.aclose()
                await self.lifespan.__aexit__(None, None, None)
                for server in self.servers:
                    server.models = [model]
                os.environ['GEMINI_MODEL_NAME'] = model
                self.app = create_app()
                self.lifespan = self.app.router.lifespan_context(self.app)
                await self.lifespan.__aenter__()
                self.client = httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=self.app), base_url='http://gateway',
                    headers={'authorization': 'Bearer test-key'})
                self.assertEqual((await self.client.get('/health')).status_code, 200)
                models = (await self.client.get('/v1/models')).json()
                self.assertEqual([item['id'] for item in models['data']], [model])
                before = len(self.records)
                rejected = await self.client.post('/v1/chat/completions', json=media_request())
                self.assertEqual(rejected.status_code, 400)
                self.assertEqual(len(self.records), before)
                body = media_request(model)
                for route in (1, 2, 3, 1):
                    response = await self.client.post('/v1/chat/completions', json=body)
                    self.assertEqual(response.status_code, 200, response.text)
                    self.assertEqual(response.headers['x-litellm-model-id'], f'vllm-{route}')
                    self.assertEqual(self.records[-1][2]['model'], model)
                    self.assertEqual(self.records[-1][2]['messages'], body['messages'])
                    self.assertEqual(self.records[-1][2]['media_io_kwargs'], body['media_io_kwargs'])
                synthesis = {'model': model, 'messages': [{'role': 'user', 'content': 'Ordered observations'}]}
                response = await self.client.post('/v1/chat/completions', json=synthesis)
                self.assertEqual(response.status_code, 200, response.text)
                self.assertEqual(response.headers['x-litellm-model-id'], 'vllm-2')
                self.assertEqual(self.records[-1][2]['model'], model)

    async def test_empty_or_padded_model_configuration_fails_early(self):
        for model in ('', ' ', ' model', 'model '):
            with self.subTest(model=model), patch.dict(os.environ, {'GEMINI_MODEL_NAME': model}):
                with self.assertRaisesRegex(ValueError, 'GEMINI_MODEL_NAME'):
                    create_app()


if __name__ == '__main__':
    unittest.main()
