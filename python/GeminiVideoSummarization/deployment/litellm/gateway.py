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

"""A single-worker, stateless Chat Completions gateway using LiteLLM Router.

Run with ``uvicorn gateway:create_app --factory --host 0.0.0.0 --port 4000
--workers 1``. Heavy imports are kept in create_app so routing and payload
contracts can be checked using the component's existing Python environment.
"""

import asyncio
from collections import defaultdict
from contextlib import asynccontextmanager
import logging
import math
import os
import secrets
from threading import Lock
from urllib.parse import urlsplit


LOGGER = logging.getLogger(__name__)

# Everything else is a vLLM request-body extension, never a LiteLLM routing option.
CHAT_PARAMETERS = frozenset({
    'temperature', 'top_p', 'max_tokens', 'max_completion_tokens', 'seed', 'stop',
    'n', 'response_format', 'frequency_penalty', 'presence_penalty', 'logit_bias',
    'logprobs', 'top_logprobs', 'user', 'tools', 'tool_choice',
    'parallel_tool_calls', 'modalities', 'audio',
})
ROUTING_PARAMETERS = frozenset({
    'api_base', 'base_url', 'api_key', 'custom_llm_provider', 'specific_deployment',
    'fallbacks', 'num_retries', 'max_retries', 'mock_response', 'timeout',
    'extra_headers', 'extra_query', 'litellm_params', 'metadata', 'litellm_metadata',
})


class RoundRobinSelector:
    """One atomic counter per alias, shared by all requests in this process."""

    def __init__(self, deployments):
        self._groups = defaultdict(list)
        for deployment in deployments:
            self._groups[deployment['model_name']].append(deployment)
        if not self._groups:
            raise ValueError('At least one vLLM deployment is required.')
        self._next = defaultdict(int)
        self._lock = Lock()

    def select(self, model):
        with self._lock:
            group = self._groups.get(model)
            if not group:
                raise ValueError(f'Unknown model alias: {model}')
            position = self._next[model]
            self._next[model] = (position + 1) % len(group)
            return group[position]


def prepare_completion(body, model_alias):
    """Preserve media blocks and vLLM extensions without exposing router knobs."""
    if not isinstance(body, dict):
        raise ValueError('The request body must be a JSON object.')
    if body.get('model') != model_alias:
        raise ValueError(f'Use the configured model alias: {model_alias}')
    if not isinstance(body.get('messages'), list) or not body['messages']:
        raise ValueError('messages must be a nonempty list.')
    if body.get('stream', False) is not False:
        raise ValueError('This component gateway supports non-streaming requests only.')
    forbidden = ROUTING_PARAMETERS.intersection(body)
    if forbidden:
        raise ValueError(f'Gateway routing options cannot be supplied by clients: {sorted(forbidden)}')

    extra_body = body.get('extra_body', {})
    if not isinstance(extra_body, dict):
        raise ValueError('extra_body must be a JSON object.')
    extra_body = extra_body.copy()
    if {'model', 'messages', 'stream'}.intersection(extra_body):
        raise ValueError('extra_body cannot override model, messages, or stream.')
    result = {'model': model_alias, 'messages': body['messages'], 'stream': False}
    for name, value in body.items():
        if name in {'model', 'messages', 'stream', 'extra_body'}:
            continue
        if name in CHAT_PARAMETERS:
            result[name] = value
        else:
            if name in extra_body:
                raise ValueError(f'Duplicate request field in extra_body: {name}')
            extra_body[name] = value
    if extra_body:
        result['extra_body'] = extra_body
    return result


def create_app():
    import httpx
    import litellm
    from fastapi import FastAPI, HTTPException, Request
    from fastapi.responses import JSONResponse
    from litellm.router import CustomRoutingStrategyBase

    model = os.environ.get('GEMINI_MODEL_NAME', 'google/gemma-4-12B-it')
    if not model or model != model.strip():
        raise ValueError('GEMINI_MODEL_NAME must be a nonempty model ID without surrounding whitespace.')
    bases = [base.strip().rstrip('/') for base in
             os.environ.get('VLLM_API_BASES', '').split(',') if base.strip()]
    if not bases or len(set(bases)) != len(bases):
        raise ValueError('VLLM_API_BASES must contain distinct comma-separated backend /v1 URLs.')
    for base in bases:
        url = urlsplit(base)
        if (url.scheme not in {'http', 'https'} or not url.netloc or
                url.username or url.password or url.query or url.fragment or
                not url.path.endswith('/v1')):
            raise ValueError('Each VLLM_API_BASES entry must be an HTTP(S) /v1 URL without credentials.')
    timeout = float(os.environ.get('GATEWAY_REQUEST_TIMEOUT_SECONDS', '600'))
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError('GATEWAY_REQUEST_TIMEOUT_SECONDS must be finite and positive.')
    master_key = os.environ.get('LITELLM_MASTER_KEY', 'Empty')
    if not master_key:
        raise ValueError('LITELLM_MASTER_KEY must be nonempty.')
    backend_key = os.environ.get('VLLM_API_KEY', 'EMPTY')

    deployments = [{
        'model_name': model,
        'litellm_params': {
            'model': f'hosted_vllm/{model}',
            'api_base': base,
            'api_key': backend_key,
            'max_retries': 0,
        },
        'model_info': {'id': f'vllm-{index}'},
    } for index, base in enumerate(bases, 1)]
    # No retry/fallback/health-filter can silently turn strict cyclic selection
    # into another policy. A client retry is a new request and gets the next slot.
    router = litellm.Router(
        model_list=deployments, num_retries=0, max_fallbacks=0, fallbacks=[],
        timeout=timeout, cache_responses=False, disable_cooldowns=True,
        enable_pre_call_checks=False,
        default_litellm_params={'max_retries': 0},
    )
    selector = RoundRobinSelector(router.model_list)

    class RoundRobinStrategy(CustomRoutingStrategyBase):
        def get_available_deployment(self, model, messages=None, input=None,
                                     specific_deployment=False, request_kwargs=None):
            if specific_deployment:
                raise ValueError('Specific-deployment routing is disabled.')
            return selector.select(model)

        async def async_get_available_deployment(self, model, messages=None, input=None,
                                                 specific_deployment=False, request_kwargs=None):
            return self.get_available_deployment(model, messages, input,
                                                 specific_deployment, request_kwargs)

    router.set_custom_routing_strategy(RoundRobinStrategy())

    @asynccontextmanager
    async def lifespan(app):
        async with httpx.AsyncClient(timeout=3, trust_env=False) as health_client:
            app.state.health_client = health_client
            yield

    app = FastAPI(title='OpenMPF LiteLLM round-robin gateway', lifespan=lifespan)

    def authorize(request):
        expected = f'Bearer {master_key}'.encode()
        supplied = request.headers.get('authorization', '').encode()
        if not secrets.compare_digest(supplied, expected):
            raise HTTPException(status_code=401, detail='Invalid API key.')

    @app.get('/health')
    async def health():
        """Every replica must be healthy and advertise the configured model ID."""
        async def check(base):
            try:
                response = await app.state.health_client.get(base[:-3] + '/health')
                if response.status_code != 200:
                    return False
                response = await app.state.health_client.get(
                    base + '/models', headers={'Authorization': f'Bearer {backend_key}'})
                if response.status_code != 200:
                    return False
                data = response.json()
                return isinstance(data, dict) and isinstance(data.get('data'), list) and any(
                    isinstance(item, dict) and item.get('id') == model for item in data['data'])
            except (httpx.HTTPError, ValueError):
                return False
        healthy = await asyncio.gather(*(check(base) for base in bases))
        return JSONResponse(
            {'ready': all(healthy), 'model': model, 'backends': dict(zip(
                (f'vllm-{i}' for i in range(1, len(bases) + 1)), healthy))},
            status_code=200 if all(healthy) else 503,
        )

    @app.get('/v1/models')
    async def models(request: Request):
        authorize(request)
        return {'object': 'list', 'data': [{
            'id': model, 'object': 'model', 'created': 0, 'owned_by': 'local-vllm',
        }]}

    @app.post('/v1/chat/completions')
    async def completions(request: Request):
        authorize(request)
        try:
            arguments = prepare_completion(await request.json(), model)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        try:
            response = await router.acompletion(**arguments)
        except Exception as exc:
            status = getattr(exc, 'status_code', 502)
            if not isinstance(status, int) or not 400 <= status <= 599:
                status = 502
            # Do not log prompts or inline base64 video/audio on failure.
            LOGGER.error('vLLM request failed: %s (HTTP %s)', type(exc).__name__, status)
            return JSONResponse({'error': {
                'message': f'vLLM request failed ({type(exc).__name__}); inspect backend logs.',
                'type': 'upstream_error', 'code': status,
            }}, status_code=status)
        deployment_id = getattr(response, '_hidden_params', {}).get('model_id')
        headers = {'x-litellm-model-id': str(deployment_id)} if deployment_id else {}
        return JSONResponse(response.model_dump(exclude_none=True), headers=headers)

    return app
