# Copyright (c) 2024 Alibaba Inc (authors: Xiang Lyu)
#               2025 Alibaba Inc (authors: Xiang Lyu, Bofan Zhou)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import os
from typing import Generator
import torch
import numpy as np
import threading
import time
import inspect
from torch.nn import functional as F
from contextlib import nullcontext
import uuid
from cosyvoice.utils.common import fade_in_out
from cosyvoice.utils.file_utils import convert_onnx_to_trt, export_cosyvoice2_vllm, export_cosyvoice2_sglang
from cosyvoice.utils.common import TrtContextWrapper


class CosyVoiceModel:

    def __init__(self,
                 llm: torch.nn.Module,
                 flow: torch.nn.Module,
                 hift: torch.nn.Module,
                 fp16: bool = False):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.llm = llm
        self.flow = flow
        self.hift = hift
        self.fp16 = fp16
        self.token_min_hop_len = 2 * self.flow.input_frame_rate
        self.token_max_hop_len = 4 * self.flow.input_frame_rate
        self.token_overlap_len = 20
        # mel fade in out
        self.mel_overlap_len = int(self.token_overlap_len / self.flow.input_frame_rate * 22050 / 256)
        self.mel_window = np.hamming(2 * self.mel_overlap_len)
        # hift cache
        self.mel_cache_len = 20
        self.source_cache_len = int(self.mel_cache_len * 256)
        # speech fade in out
        self.speech_window = np.hamming(2 * self.source_cache_len)
        # rtf and decoding related
        self.stream_scale_factor = 1
        assert self.stream_scale_factor >= 1, 'stream_scale_factor should be greater than 1, change it according to your actual rtf'
        self.llm_context = torch.cuda.stream(torch.cuda.Stream(self.device)) if torch.cuda.is_available() else nullcontext()
        self.lock = threading.Lock()
        # dict used to store session related variable
        self.tts_speech_token_dict = {}
        self.llm_end_dict = {}
        self.mel_overlap_dict = {}
        self.flow_cache_dict = {}
        self.hift_cache_dict = {}
        self.silent_tokens = []
        self.request_profile_dict = {}

    def load(self, llm_model, flow_model, hift_model):
        self.llm.load_state_dict(torch.load(llm_model, map_location=self.device, weights_only=True), strict=True)
        self.llm.to(self.device).eval()
        self.flow.load_state_dict(torch.load(flow_model, map_location=self.device, weights_only=True), strict=True)
        self.flow.to(self.device).eval()
        # in case hift_model is a hifigan model
        hift_state_dict = {k.replace('generator.', ''): v for k, v in torch.load(hift_model, map_location=self.device, weights_only=True).items()}
        self.hift.load_state_dict(hift_state_dict, strict=True)
        self.hift.to(self.device).eval()

    def load_jit(self, llm_text_encoder_model, llm_llm_model, flow_encoder_model):
        llm_text_encoder = torch.jit.load(llm_text_encoder_model, map_location=self.device)
        self.llm.text_encoder = llm_text_encoder
        llm_llm = torch.jit.load(llm_llm_model, map_location=self.device)
        self.llm.llm = llm_llm
        flow_encoder = torch.jit.load(flow_encoder_model, map_location=self.device)
        self.flow.encoder = flow_encoder

    def load_trt(self, flow_decoder_estimator_model, flow_decoder_onnx_model, trt_concurrent, fp16):
        assert torch.cuda.is_available(), 'tensorrt only supports gpu!'
        if not os.path.exists(flow_decoder_estimator_model) or os.path.getsize(flow_decoder_estimator_model) == 0:
            convert_onnx_to_trt(flow_decoder_estimator_model, self.get_trt_kwargs(), flow_decoder_onnx_model, fp16)
        del self.flow.decoder.estimator
        import tensorrt as trt
        with open(flow_decoder_estimator_model, 'rb') as f:
            estimator_engine = trt.Runtime(trt.Logger(trt.Logger.INFO)).deserialize_cuda_engine(f.read())
        assert estimator_engine is not None, 'failed to load trt {}'.format(flow_decoder_estimator_model)
        self.flow.decoder.estimator = TrtContextWrapper(estimator_engine, trt_concurrent=trt_concurrent, device=self.device)

    def get_trt_kwargs(self):
        min_shape = [(2, 80, 4), (2, 1, 4), (2, 80, 4), (2, 80, 4)]
        opt_shape = [(2, 80, 500), (2, 1, 500), (2, 80, 500), (2, 80, 500)]
        max_shape = [(2, 80, 3000), (2, 1, 3000), (2, 80, 3000), (2, 80, 3000)]
        input_names = ["x", "mask", "mu", "cond"]
        return {'min_shape': min_shape, 'opt_shape': opt_shape, 'max_shape': max_shape, 'input_names': input_names}

    def _init_request_profile(self, request_id):
        with self.lock:
            self.request_profile_dict[request_id] = {
                'llm_time_s': 0.0,
                'token2wav_time_s': 0.0,
                'end_to_end_time_s': 0.0,
                'lock_wait_ms': 0.0,
                'next_chunk_ms': 0.0,
                'next_calls': 0,
                'stream_chunks': 0,
                'stream_tokens': 0,
            }

    def _update_request_profile(self, request_id, **kwargs):
        if len(kwargs) == 0:
            return
        incremental_keys = {
            'llm_time_s',
            'token2wav_time_s',
            'lock_wait_ms',
            'next_chunk_ms',
            'next_calls',
            'stream_chunks',
            'stream_tokens',
        }
        with self.lock:
            profile = self.request_profile_dict.get(request_id)
            if profile is None:
                return
            for key, value in kwargs.items():
                if value is None:
                    continue
                if isinstance(value, (int, float)) and key in incremental_keys and key in profile:
                    profile[key] += value
                else:
                    profile[key] = value

    def _snapshot_request_profile(self, request_id):
        with self.lock:
            profile = self.request_profile_dict.get(request_id)
            if profile is None:
                return {}
            return dict(profile)

    def llm_job(self, text, prompt_text, llm_prompt_speech_token, llm_embedding, uuid):
        '''text:目标文本（要合成的话）。
            prompt_text:提示文本（参考音频对应的文本）。
            llm_prompt_speech_token:提示语音 Token(参考音频的特征）。
            llm_embedding:说话人向量(Speaker Embedding)'''
        cur_silent_token_num, max_silent_token_num = 0, 5   # 静音token数和最大静音token数
        llm_start = time.perf_counter()
        try:
            with self.llm_context, torch.cuda.amp.autocast(self.fp16 is True and hasattr(self.llm, 'vllm') is False and hasattr(self.llm, 'sglang_generate') is False):
                if isinstance(text, Generator):
                    # 断言：仅 CosyVoice2/3 支持且不支持 vllm/sglang
                    assert (self.__class__.__name__ != 'CosyVoiceModel') and not hasattr(self.llm, 'vllm') and not hasattr(self.llm, 'sglang_generate'), 'streaming input text is only implemented for CosyVoice2/3 and do not support vllm/sglang!'
                    token_generator = self.llm.inference_bistream(text=text,
                                                                  prompt_text=prompt_text.to(self.device),
                                                                  prompt_text_len=torch.tensor([prompt_text.shape[1]], dtype=torch.int32).to(self.device),
                                                                  prompt_speech_token=llm_prompt_speech_token.to(self.device),
                                                                  prompt_speech_token_len=torch.tensor([llm_prompt_speech_token.shape[1]], dtype=torch.int32).to(self.device),
                                                                  embedding=llm_embedding.to(self.device))
                else:
                    token_generator = self.llm.inference(text=text.to(self.device),
                                                         text_len=torch.tensor([text.shape[1]], dtype=torch.int32).to(self.device),
                                                         prompt_text=prompt_text.to(self.device),
                                                         prompt_text_len=torch.tensor([prompt_text.shape[1]], dtype=torch.int32).to(self.device),
                                                         prompt_speech_token=llm_prompt_speech_token.to(self.device),
                                                         prompt_speech_token_len=torch.tensor([llm_prompt_speech_token.shape[1]], dtype=torch.int32).to(self.device),
                                                         embedding=llm_embedding.to(self.device),
                                                         uuid=uuid)
                for i in token_generator:
                    if i in self.silent_tokens:
                        cur_silent_token_num += 1
                        # 如果连续静音 Token 超过 5 个，则丢弃后续的静音 Token
                        if cur_silent_token_num > max_silent_token_num:
                            continue
                    else:
                        # 一旦出现非静音 Token，计数器清零
                        cur_silent_token_num = 0
                    self.tts_speech_token_dict[uuid].append(i)
        finally:
            self._update_request_profile(uuid, llm_time_s=time.perf_counter() - llm_start)
            if hasattr(self.llm, 'sglang_output_queue'):
                sglang_stats = self.llm.sglang_output_queue.pop(uuid, None)
                if isinstance(sglang_stats, dict):
                    self._update_request_profile(
                        uuid,
                        lock_wait_ms=float(sglang_stats.get('lock_wait_ms', 0.0)),
                        next_chunk_ms=float(sglang_stats.get('next_chunk_ms', 0.0)),
                        next_calls=int(sglang_stats.get('next_calls', 0)),
                        stream_chunks=int(sglang_stats.get('stream_chunks', 0)),
                        stream_tokens=int(sglang_stats.get('stream_tokens', 0)),
                    )
            self.llm_end_dict[uuid] = True

    def vc_job(self, source_speech_token, uuid):
        self.tts_speech_token_dict[uuid] = source_speech_token.flatten().tolist()
        self.llm_end_dict[uuid] = True

    def token2wav(self, token, prompt_token, prompt_feat, embedding, uuid, finalize=False, speed=1.0):
        token2wav_start = time.perf_counter()
        with torch.cuda.amp.autocast(self.fp16):
            tts_mel, self.flow_cache_dict[uuid] = self.flow.inference(token=token.to(self.device, dtype=torch.int32),
                                                                      token_len=torch.tensor([token.shape[1]], dtype=torch.int32).to(self.device),
                                                                      prompt_token=prompt_token.to(self.device),
                                                                      prompt_token_len=torch.tensor([prompt_token.shape[1]], dtype=torch.int32).to(self.device),
                                                                      prompt_feat=prompt_feat.to(self.device),
                                                                      prompt_feat_len=torch.tensor([prompt_feat.shape[1]], dtype=torch.int32).to(self.device),
                                                                      embedding=embedding.to(self.device),
                                                                      flow_cache=self.flow_cache_dict[uuid])

        # mel overlap fade in out
        if self.mel_overlap_dict[uuid].shape[2] != 0:
            tts_mel = fade_in_out(tts_mel, self.mel_overlap_dict[uuid], self.mel_window)
        # append hift cache
        if self.hift_cache_dict[uuid] is not None:
            hift_cache_mel, hift_cache_source = self.hift_cache_dict[uuid]['mel'], self.hift_cache_dict[uuid]['source']
            tts_mel = torch.concat([hift_cache_mel, tts_mel], dim=2)
        else:
            hift_cache_source = torch.zeros(1, 1, 0)
        # keep overlap mel and hift cache
        if finalize is False:
            self.mel_overlap_dict[uuid] = tts_mel[:, :, -self.mel_overlap_len:]
            tts_mel = tts_mel[:, :, :-self.mel_overlap_len]
            tts_speech, tts_source = self.hift.inference(speech_feat=tts_mel, cache_source=hift_cache_source)
            if self.hift_cache_dict[uuid] is not None:
                tts_speech = fade_in_out(tts_speech, self.hift_cache_dict[uuid]['speech'], self.speech_window)
            self.hift_cache_dict[uuid] = {'mel': tts_mel[:, :, -self.mel_cache_len:],
                                          'source': tts_source[:, :, -self.source_cache_len:],
                                          'speech': tts_speech[:, -self.source_cache_len:]}
            tts_speech = tts_speech[:, :-self.source_cache_len]
        else:
            if speed != 1.0:
                assert self.hift_cache_dict[uuid] is None, 'speed change only support non-stream inference mode'
                tts_mel = F.interpolate(tts_mel, size=int(tts_mel.shape[2] / speed), mode='linear')
            tts_speech, tts_source = self.hift.inference(speech_feat=tts_mel, cache_source=hift_cache_source)
            if self.hift_cache_dict[uuid] is not None:
                tts_speech = fade_in_out(tts_speech, self.hift_cache_dict[uuid]['speech'], self.speech_window)
        self._update_request_profile(uuid, token2wav_time_s=time.perf_counter() - token2wav_start)
        return tts_speech

    def tts(self, text=torch.zeros(1, 0, dtype=torch.int32), flow_embedding=torch.zeros(0, 192), llm_embedding=torch.zeros(0, 192),
            prompt_text=torch.zeros(1, 0, dtype=torch.int32),
            llm_prompt_speech_token=torch.zeros(1, 0, dtype=torch.int32),
            flow_prompt_speech_token=torch.zeros(1, 0, dtype=torch.int32),
            prompt_speech_feat=torch.zeros(1, 0, 80), source_speech_token=torch.zeros(1, 0, dtype=torch.int32), stream=False, speed=1.0, **kwargs):
        # this_uuid is used to track variables related to this inference thread
        this_uuid = str(uuid.uuid1())
        request_start = time.perf_counter()
        self._init_request_profile(this_uuid)
        with self.lock:
            # 初始化各种状态字典，使用 uuid 作为 key
            # tts_speech_token_dict: 存放 LLM 生成的语音 token
            self.tts_speech_token_dict[this_uuid], self.llm_end_dict[this_uuid] = [], False
            self.hift_cache_dict[this_uuid] = None
            self.mel_overlap_dict[this_uuid] = torch.zeros(1, 80, 0)
            self.flow_cache_dict[this_uuid] = torch.zeros(1, 80, 0, 2)
        if source_speech_token.shape[1] == 0:
            p = threading.Thread(target=self.llm_job, args=(text, prompt_text, llm_prompt_speech_token, llm_embedding, this_uuid))
        else:
            p = threading.Thread(target=self.vc_job, args=(source_speech_token, this_uuid))
        p.start()
        if stream is True:
            token_hop_len = self.token_min_hop_len
            while True:
                time.sleep(0.1)
                if len(self.tts_speech_token_dict[this_uuid]) >= token_hop_len + self.token_overlap_len:
                    this_tts_speech_token = torch.tensor(self.tts_speech_token_dict[this_uuid][:token_hop_len + self.token_overlap_len]) \
                        .unsqueeze(dim=0)
                        # finalize为False意味着需要保留一部分状态用于平滑拼接下一段音频
                    this_tts_speech = self.token2wav(token=this_tts_speech_token,
                                                     prompt_token=flow_prompt_speech_token,
                                                     prompt_feat=prompt_speech_feat,
                                                     embedding=flow_embedding,
                                                     uuid=this_uuid,
                                                     finalize=False)
                    self._update_request_profile(this_uuid, end_to_end_time_s=time.perf_counter() - request_start)
                    yield {'tts_speech': this_tts_speech.cpu(), 'profiling': self._snapshot_request_profile(this_uuid)}
                    with self.lock:
                        self.tts_speech_token_dict[this_uuid] = self.tts_speech_token_dict[this_uuid][token_hop_len:]
                    # increase token_hop_len for better speech quality
                    # 开始时步长小以降低首字延迟，后续步长变大以提高吞吐量和音质稳定性 
                    token_hop_len = min(self.token_max_hop_len, int(token_hop_len * self.stream_scale_factor))
                if self.llm_end_dict[this_uuid] is True and len(self.tts_speech_token_dict[this_uuid]) < token_hop_len + self.token_overlap_len:
                    break
            p.join()
            # deal with remain tokens, make sure inference remain token len equals token_hop_len when cache_speech is not None
            this_tts_speech_token = torch.tensor(self.tts_speech_token_dict[this_uuid]).unsqueeze(dim=0)
            this_tts_speech = self.token2wav(token=this_tts_speech_token,
                                             prompt_token=flow_prompt_speech_token,
                                             prompt_feat=prompt_speech_feat,
                                             embedding=flow_embedding,
                                             uuid=this_uuid,
                                             finalize=True)
            self._update_request_profile(this_uuid, end_to_end_time_s=time.perf_counter() - request_start)
            yield {'tts_speech': this_tts_speech.cpu(), 'profiling': self._snapshot_request_profile(this_uuid)}
        else:
            # deal with all tokens
            p.join()
            this_tts_speech_token = torch.tensor(self.tts_speech_token_dict[this_uuid]).unsqueeze(dim=0)
            this_tts_speech = self.token2wav(token=this_tts_speech_token,
                                             prompt_token=flow_prompt_speech_token,
                                             prompt_feat=prompt_speech_feat,
                                             embedding=flow_embedding,
                                             uuid=this_uuid,
                                             finalize=True,
                                             speed=speed)
            self._update_request_profile(this_uuid, end_to_end_time_s=time.perf_counter() - request_start)
            yield {'tts_speech': this_tts_speech.cpu(), 'profiling': self._snapshot_request_profile(this_uuid)}
            # print(f"wav的token长度为{self.this_tts_speech_token[this_uuid]}")
        with self.lock:
            self.tts_speech_token_dict.pop(this_uuid)
            self.llm_end_dict.pop(this_uuid)
            self.mel_overlap_dict.pop(this_uuid)
            self.hift_cache_dict.pop(this_uuid)
            self.flow_cache_dict.pop(this_uuid)
            self.request_profile_dict.pop(this_uuid, None)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.current_stream().synchronize()


class CosyVoice2Model(CosyVoiceModel):

    def __init__(self,
                 llm: torch.nn.Module,
                 flow: torch.nn.Module,
                 hift: torch.nn.Module,
                 fp16: bool = False):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.llm = llm
        self.flow = flow
        self.hift = hift
        self.fp16 = fp16
        # NOTE must matching training static_chunk_size
        self.token_hop_len = 25
        # hift cache
        self.mel_cache_len = 8
        self.source_cache_len = int(self.mel_cache_len * 480)
        # speech fade in out
        self.speech_window = np.hamming(2 * self.source_cache_len)
        # rtf and decoding related
        self.llm_context = torch.cuda.stream(torch.cuda.Stream(self.device)) if torch.cuda.is_available() else nullcontext()
        self.lock = threading.Lock()
        # dict used to store session related variable
        self.tts_speech_token_dict = {}
        self.llm_end_dict = {}
        self.hift_cache_dict = {}
        self.silent_tokens = []
        self.request_profile_dict = {}

    def load_jit(self, flow_encoder_model):
        flow_encoder = torch.jit.load(flow_encoder_model, map_location=self.device)
        self.flow.encoder = flow_encoder
    # 支持vllm
    def load_vllm(self, model_dir):
        # 这里只是传了llm，没有设计flow matching和HiFi阶段
        export_cosyvoice2_vllm(self.llm, model_dir, self.device)
        from vllm import EngineArgs, LLMEngine
        engine_args = EngineArgs(model=model_dir,
                                 skip_tokenizer_init=True,
                                 enable_prompt_embeds=True,
                                 gpu_memory_utilization=0.2)
        self.llm.vllm = LLMEngine.from_engine_args(engine_args)
        self.llm.lock = threading.Lock()
        del self.llm.llm.model.model.layers

    # 支持sglang
    def load_sglang(self, model_dir):
        export_cosyvoice2_sglang(self.llm, model_dir, self.device)
        try:
            import sglang as sgl
            from sglang.srt.models.registry import ModelRegistry
            from cosyvoice.sglang.cosyvoice2 import CosyVoice2ForCausalLM
        except ImportError as e:
            raise ImportError('load_sglang=True requires sglang package and cosyvoice.sglang wrapper') from e
        ModelRegistry.models['CosyVoice2ForCausalLM'] = CosyVoice2ForCausalLM

        engine_kwargs = {'model_path': model_dir}
        # SGLang versions differ in Engine args.
        engine_sig = inspect.signature(sgl.Engine.__init__)
        # Always try to pass mem_fraction_static first (same effect as Engine(..., mem_fraction_static=...)).
        # Fallback to retry without it when this SGLang version does not accept this arg.
        mem_fraction_static = float(os.environ.get('COSYVOICE_SGLANG_MEM_FRACTION', '0.4'))
        engine_kwargs['mem_fraction_static'] = mem_fraction_static
        # input_embeds requires disable_radix_cache in SGLang tokenizer manager.
        # if 'disable_radix_cache' in engine_sig.parameters:
        engine_kwargs['disable_radix_cache'] = True # 为了适配input_embeds
        engine_kwargs['speculative_algorithm'] = "NGRAM"

        if 'skip_tokenizer_init' in engine_sig.parameters:
            engine_kwargs['skip_tokenizer_init'] = True
        if 'tokenizer_path' in engine_sig.parameters:
            # Prefer tokenizer shipped with Qwen pretrain directory if present.
            qwen_tokenizer_dir = os.path.join(os.path.dirname(model_dir), 'CosyVoice-BlankEN')
            if os.path.isdir(qwen_tokenizer_dir):
                engine_kwargs['tokenizer_path'] = qwen_tokenizer_dir
            else:
                engine_kwargs['tokenizer_path'] = model_dir
        try:
            self.llm.sglang = sgl.Engine(**engine_kwargs)
        except TypeError as e:
            if 'mem_fraction_static' in str(e):
                engine_kwargs.pop('mem_fraction_static', None)
                self.llm.sglang = sgl.Engine(**engine_kwargs)
            else:
                raise
        self.llm.lock = threading.Lock()

        def _normalize_prompt_inputs(prompt_embeds, prompt_token_ids):
            # SGLang GenerateReqInput expects input_embeds as python list:
            # single request: [seq, hidden], batch request: [batch, seq, hidden].
            if isinstance(prompt_embeds, torch.Tensor):
                if prompt_embeds.dim() == 3 and prompt_embeds.size(0) == 1:
                    prompt_embeds = prompt_embeds.squeeze(0)
                if prompt_embeds.dim() not in (2, 3):
                    raise ValueError(
                        f'input_embeds tensor must be 2D or 3D, got shape={tuple(prompt_embeds.shape)}'
                    )
                prompt_embeds = prompt_embeds.detach().to(torch.float32).cpu().tolist()
            elif not isinstance(prompt_embeds, list):
                raise TypeError(
                    f'input_embeds must be torch.Tensor or list, got {type(prompt_embeds)}'
                )

            # token ids are optional and currently used as cache-compatible side inputs.
            # Keep shape aligned with input_embeds:
            # single request [seq], batch request [batch, seq].
            if prompt_token_ids is not None:
                if isinstance(prompt_token_ids, torch.Tensor):
                    if prompt_token_ids.dim() == 2 and prompt_token_ids.size(0) == 1:
                        prompt_token_ids = prompt_token_ids.squeeze(0)
                    if prompt_token_ids.dim() not in (1, 2):
                        raise ValueError(
                            f'input_ids tensor must be 1D or 2D, got shape={tuple(prompt_token_ids.shape)}'
                        )
                    prompt_token_ids = prompt_token_ids.detach().to(torch.int64).cpu().tolist()
                elif not isinstance(prompt_token_ids, list):
                    raise TypeError(
                        f'input_ids must be torch.Tensor or list, got {type(prompt_token_ids)}'
                    )
            return prompt_embeds, prompt_token_ids

        def _extract_token_ids(payload):
            if isinstance(payload, list):
                if len(payload) == 0:
                    return []
                payload = payload[0]
            if isinstance(payload, dict):
                for key in ['token_ids', 'output_ids', 'ids']:
                    if key in payload and payload[key] is not None:
                        return payload[key]
            for attr in ['token_ids', 'output_ids', 'ids']:
                if hasattr(payload, attr):
                    value = getattr(payload, attr)
                    if value is not None:
                        return value
            return None

        def _sglang_generate(prompt_embeds, prompt_token_ids=None, sampling=25, min_len=0, max_len=0, stop_token_ids=None):
            sampling_params = {
                'top_k': int(sampling),
                'min_new_tokens': int(0),
                'max_new_tokens': int(max_len),
                'stop_token_ids': list(stop_token_ids) if stop_token_ids is not None else [],
            }

            prompt_embeds, prompt_token_ids = _normalize_prompt_inputs(prompt_embeds, prompt_token_ids)

            call_candidates = [
                lambda: self.llm.sglang.generate(
                    input_embeds=prompt_embeds,
                    input_ids=prompt_token_ids,
                    sampling_params=sampling_params,
                ),
            ]
            last_exc = None
            outputs = None
            for call in call_candidates:
                try:
                    outputs = call()
                    break
                except Exception as e:  # pragma: no cover - fallback path
                    print(f"调用失败信息{e}")
                    last_exc = e
                    continue
            if outputs is None:
                raise RuntimeError('failed to call sglang Engine.generate with prompt embeds') from last_exc
            token_ids = _extract_token_ids(outputs)
            if token_ids is not None:
                return token_ids
            raise RuntimeError('unable to parse token ids from sglang output')

        def _sglang_generate_stream(prompt_embeds, prompt_token_ids=None, sampling=25, min_len=0, max_len=0, stop_token_ids=None, request_key=None):
            sampling_params = {
                'top_k': int(sampling),
                # Keep behavior aligned with existing sync path for minimum token handling.
                'min_new_tokens': int(0),
                'max_new_tokens': int(max_len),
                'stop_token_ids': list(stop_token_ids) if stop_token_ids is not None else [],
            }
            prompt_embeds, prompt_token_ids = _normalize_prompt_inputs(prompt_embeds, prompt_token_ids)
            profile_stats = None
            if request_key is not None and hasattr(self.llm, 'sglang_output_queue'):
                profile_stats = {
                    'lock_wait_ms': 0.0,
                    'next_chunk_ms': 0.0,
                    'next_calls': 0,
                    'stream_chunks': 0,
                    'stream_tokens': 0,
                }
                self.llm.sglang_output_queue[request_key] = profile_stats

            request_id = uuid.uuid4().hex
            stream_iter = self.llm.sglang.generate(
                input_embeds=prompt_embeds,
                input_ids=prompt_token_ids,
                sampling_params=sampling_params,
                stream=True,
                rid=request_id,
            )
            collected_ids = []
            while True:
                wait_start = time.perf_counter()
                try:
                    # SGLang Engine uses one event loop. Serialize one __anext__ call at a time.
                    with self.llm.lock:
                        lock_acquired = time.perf_counter()
                        if profile_stats is not None:
                            profile_stats['lock_wait_ms'] += (lock_acquired - wait_start) * 1000.0
                            profile_stats['next_calls'] += 1
                        next_start = time.perf_counter()
                        chunk = next(stream_iter)
                        if profile_stats is not None:
                            profile_stats['next_chunk_ms'] += (time.perf_counter() - next_start) * 1000.0
                except StopIteration:
                    break
                chunk_ids = _extract_token_ids(chunk)
                if chunk_ids is None:
                    continue
                if isinstance(chunk_ids, tuple):
                    chunk_ids = list(chunk_ids)
                elif not isinstance(chunk_ids, list):
                    chunk_ids = [chunk_ids]
                chunk_ids = [int(tid) for tid in chunk_ids]

                # Compatible with both cumulative and incremental stream outputs.
                if (
                    len(chunk_ids) >= len(collected_ids)
                    and chunk_ids[:len(collected_ids)] == collected_ids
                ):
                    new_ids = chunk_ids[len(collected_ids):]
                    collected_ids = chunk_ids
                else:
                    new_ids = chunk_ids
                    collected_ids.extend(chunk_ids)
                if profile_stats is not None:
                    profile_stats['stream_chunks'] += 1
                    profile_stats['stream_tokens'] += len(new_ids)

                for tid in new_ids:
                    yield tid

        self.llm.sglang_generate = _sglang_generate
        self.llm.sglang_generate_stream = _sglang_generate_stream

    def token2wav(self, token, prompt_token, prompt_feat, embedding, token_offset, uuid, stream=False, finalize=False, speed=1.0):
        token2wav_start = time.perf_counter()
        with torch.cuda.amp.autocast(self.fp16):
            tts_mel, _ = self.flow.inference(token=token.to(self.device, dtype=torch.int32),
                                             token_len=torch.tensor([token.shape[1]], dtype=torch.int32).to(self.device),
                                             prompt_token=prompt_token.to(self.device),
                                             prompt_token_len=torch.tensor([prompt_token.shape[1]], dtype=torch.int32).to(self.device),
                                             prompt_feat=prompt_feat.to(self.device),
                                             prompt_feat_len=torch.tensor([prompt_feat.shape[1]], dtype=torch.int32).to(self.device),
                                             embedding=embedding.to(self.device),
                                             streaming=stream,
                                             finalize=finalize)
        tts_mel = tts_mel[:, :, token_offset * self.flow.token_mel_ratio:]
        # append hift cache
        if self.hift_cache_dict[uuid] is not None:
            hift_cache_mel, hift_cache_source = self.hift_cache_dict[uuid]['mel'], self.hift_cache_dict[uuid]['source']
            tts_mel = torch.concat([hift_cache_mel, tts_mel], dim=2)
        else:
            hift_cache_source = torch.zeros(1, 1, 0)
        # keep overlap mel and hift cache
        if finalize is False:
            tts_speech, tts_source = self.hift.inference(speech_feat=tts_mel, cache_source=hift_cache_source)
            if self.hift_cache_dict[uuid] is not None:
                tts_speech = fade_in_out(tts_speech, self.hift_cache_dict[uuid]['speech'], self.speech_window)
            self.hift_cache_dict[uuid] = {'mel': tts_mel[:, :, -self.mel_cache_len:],
                                          'source': tts_source[:, :, -self.source_cache_len:],
                                          'speech': tts_speech[:, -self.source_cache_len:]}
            tts_speech = tts_speech[:, :-self.source_cache_len]
        else:
            if speed != 1.0:
                assert self.hift_cache_dict[uuid] is None, 'speed change only support non-stream inference mode'
                tts_mel = F.interpolate(tts_mel, size=int(tts_mel.shape[2] / speed), mode='linear')
            tts_speech, tts_source = self.hift.inference(speech_feat=tts_mel, cache_source=hift_cache_source)
            if self.hift_cache_dict[uuid] is not None:
                tts_speech = fade_in_out(tts_speech, self.hift_cache_dict[uuid]['speech'], self.speech_window)
        self._update_request_profile(uuid, token2wav_time_s=time.perf_counter() - token2wav_start)
        return tts_speech

    def tts(self, text=torch.zeros(1, 0, dtype=torch.int32), flow_embedding=torch.zeros(0, 192), llm_embedding=torch.zeros(0, 192),
            prompt_text=torch.zeros(1, 0, dtype=torch.int32),
            llm_prompt_speech_token=torch.zeros(1, 0, dtype=torch.int32),
            flow_prompt_speech_token=torch.zeros(1, 0, dtype=torch.int32),
            prompt_speech_feat=torch.zeros(1, 0, 80), source_speech_token=torch.zeros(1, 0, dtype=torch.int32), stream=False, speed=1.0, **kwargs):
        # this_uuid is used to track variables related to this inference thread
        this_uuid = str(uuid.uuid1())
        request_start = time.perf_counter()
        self._init_request_profile(this_uuid)
        with self.lock:
            self.tts_speech_token_dict[this_uuid], self.llm_end_dict[this_uuid] = [], False
            self.hift_cache_dict[this_uuid] = None
        if source_speech_token.shape[1] == 0:
            p = threading.Thread(target=self.llm_job, args=(text, prompt_text, llm_prompt_speech_token, llm_embedding, this_uuid))
            # self.llm_job(text, prompt_text, llm_prompt_speech_token, llm_embedding, this_uuid)
        else:
            p = threading.Thread(target=self.vc_job, args=(source_speech_token, this_uuid))
        # p = threading.Thread()
        p.start()
        if stream is True:
            token_offset = 0
            prompt_token_pad = int(np.ceil(flow_prompt_speech_token.shape[1] / self.token_hop_len) * self.token_hop_len - flow_prompt_speech_token.shape[1])
            while True:
                time.sleep(0.1)
                this_token_hop_len = self.token_hop_len + prompt_token_pad if token_offset == 0 else self.token_hop_len
                if len(self.tts_speech_token_dict[this_uuid]) - token_offset >= this_token_hop_len + self.flow.pre_lookahead_len:
                    this_tts_speech_token = torch.tensor(self.tts_speech_token_dict[this_uuid][:token_offset + this_token_hop_len + self.flow.pre_lookahead_len]).unsqueeze(dim=0)
                    this_tts_speech = self.token2wav(token=this_tts_speech_token,
                                                     prompt_token=flow_prompt_speech_token,
                                                     prompt_feat=prompt_speech_feat,
                                                     embedding=flow_embedding,
                                                     token_offset=token_offset,
                                                     uuid=this_uuid,
                                                     stream=stream,
                                                     finalize=False)
                    token_offset += this_token_hop_len
                    self._update_request_profile(this_uuid, end_to_end_time_s=time.perf_counter() - request_start)
                    yield {'tts_speech': this_tts_speech.cpu(), 'profiling': self._snapshot_request_profile(this_uuid)}
                if self.llm_end_dict[this_uuid] is True and len(self.tts_speech_token_dict[this_uuid]) - token_offset < this_token_hop_len + self.flow.pre_lookahead_len:
                    break
            p.join()
            # deal with remain tokens, make sure inference remain token len equals token_hop_len when cache_speech is not None
            this_tts_speech_token = torch.tensor(self.tts_speech_token_dict[this_uuid]).unsqueeze(dim=0)
            this_tts_speech = self.token2wav(token=this_tts_speech_token,
                                             prompt_token=flow_prompt_speech_token,
                                             prompt_feat=prompt_speech_feat,
                                             embedding=flow_embedding,
                                             token_offset=token_offset,
                                             uuid=this_uuid,
                                             finalize=True)
            self._update_request_profile(this_uuid, end_to_end_time_s=time.perf_counter() - request_start)
            yield {'tts_speech': this_tts_speech.cpu(), 'profiling': self._snapshot_request_profile(this_uuid)}
        else:
            # deal with all tokens
            p.join()
            this_tts_speech_token = torch.tensor(self.tts_speech_token_dict[this_uuid]).unsqueeze(dim=0)
            this_tts_speech = self.token2wav(token=this_tts_speech_token,
                                             prompt_token=flow_prompt_speech_token,
                                             prompt_feat=prompt_speech_feat,
                                             embedding=flow_embedding,
                                             token_offset=0,
                                             uuid=this_uuid,
                                             finalize=True,
                                             speed=speed)
            self._update_request_profile(this_uuid, end_to_end_time_s=time.perf_counter() - request_start)
            yield {'tts_speech': this_tts_speech.cpu(), 'profiling': self._snapshot_request_profile(this_uuid)}
        with self.lock:
            self.tts_speech_token_dict.pop(this_uuid)
            self.llm_end_dict.pop(this_uuid)
            self.hift_cache_dict.pop(this_uuid)
            self.request_profile_dict.pop(this_uuid, None)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.current_stream().synchronize()


class CosyVoice3Model(CosyVoice2Model):

    def __init__(self,
                 llm: torch.nn.Module,
                 flow: torch.nn.Module,
                 hift: torch.nn.Module,
                 fp16: bool = False):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.llm = llm
        self.flow = flow
        self.hift = hift
        self.fp16 = fp16
        # NOTE must matching training static_chunk_size
        self.token_hop_len = 25
        # rtf and decoding related
        self.llm_context = torch.cuda.stream(torch.cuda.Stream(self.device)) if torch.cuda.is_available() else nullcontext()
        self.lock = threading.Lock()
        # dict used to store session related variable
        self.tts_speech_token_dict = {}
        self.llm_end_dict = {}
        self.hift_cache_dict = {}
        # FSQ silent and breath token
        self.silent_tokens = [1, 2, 28, 29, 55, 248, 494, 2241, 2242, 2322, 2323]
        self.request_profile_dict = {}

    def token2wav(self, token, prompt_token, prompt_feat, embedding, token_offset, uuid, stream=False, finalize=False, speed=1.0):
        token2wav_start = time.perf_counter()
        with torch.cuda.amp.autocast(self.fp16):
            tts_mel, _ = self.flow.inference(token=token.to(self.device, dtype=torch.int32),
                                             token_len=torch.tensor([token.shape[1]], dtype=torch.int32).to(self.device),
                                             prompt_token=prompt_token.to(self.device),
                                             prompt_token_len=torch.tensor([prompt_token.shape[1]], dtype=torch.int32).to(self.device),
                                             prompt_feat=prompt_feat.to(self.device),
                                             prompt_feat_len=torch.tensor([prompt_feat.shape[1]], dtype=torch.int32).to(self.device),
                                             embedding=embedding.to(self.device),
                                             streaming=stream,
                                             finalize=finalize)
            tts_mel = tts_mel[:, :, token_offset * self.flow.token_mel_ratio:]
            # append mel cache
            if self.hift_cache_dict[uuid] is not None:
                hift_cache_mel = self.hift_cache_dict[uuid]['mel']
                tts_mel = torch.concat([hift_cache_mel, tts_mel], dim=2)
                self.hift_cache_dict[uuid]['mel'] = tts_mel
            else:
                self.hift_cache_dict[uuid] = {'mel': tts_mel, 'speech_offset': 0}
            if speed != 1.0:
                assert token_offset == 0 and finalize is True, 'speed change only support non-stream inference mode'
                tts_mel = F.interpolate(tts_mel, size=int(tts_mel.shape[2] / speed), mode='linear')
            tts_speech, _ = self.hift.inference(speech_feat=tts_mel, finalize=finalize)
            tts_speech = tts_speech[:, self.hift_cache_dict[uuid]['speech_offset']:]
            self.hift_cache_dict[uuid]['speech_offset'] += tts_speech.shape[1]
        self._update_request_profile(uuid, token2wav_time_s=time.perf_counter() - token2wav_start)
        return tts_speech
