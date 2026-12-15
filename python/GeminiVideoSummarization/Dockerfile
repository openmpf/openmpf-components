# syntax=docker/dockerfile:experimental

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

ARG BUILD_REGISTRY
ARG BUILD_TAG=latest
FROM ${BUILD_REGISTRY}openmpf_python_executor_ssb:${BUILD_TAG} AS component

RUN pip3 install --no-cache-dir \
    tenacity \
    numpy \
    imageio-ffmpeg \
    openai \
    google-genai \
    google-cloud-storage \
    opencv-python-headless
        
ARG RUN_TESTS=false

RUN --mount=target=.,readwrite \
    install-component.sh && \
    if [ "${RUN_TESTS,,}" == true ]; then python -m unittest discover -s tests -p 'test_*.py' -v; fi

LABEL org.label-schema.license="Apache 2.0" \
      org.label-schema.name="OpenMPF Gemini Video Summarization" \
      org.label-schema.schema-version="1.1" \
      org.label-schema.url="https://openmpf.github.io" \
      org.label-schema.vcs-url="https://github.com/openmpf/openmpf-components" \
      org.label-schema.vendor="MITRE"


FROM component AS vllm-tests
ARG RUN_TESTS=false
ENV RUN_TESTS=${RUN_TESTS}

WORKDIR /opt/gemini-tests
COPY tests/test_gemini.py ./
COPY tests/data/cat.mp4 data/cat.mp4

ENTRYPOINT ["/bin/bash", "-lc", "if [ \"${RUN_TESTS,,}\" == \"true\" ]; then exec /opt/mpf/plugin-venv/bin/python3 -m unittest -v test_gemini.TestGemini.test_vllm_openai_compatible_api; fi"]


FROM component AS final
