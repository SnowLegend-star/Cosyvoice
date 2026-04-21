# Copyright (c) 2021 Mobvoi Inc. (authors: Binbin Zhang)
#               2024 Alibaba Inc (authors: Xiang Lyu, Zetao Hu)
#               2025 Alibaba Inc (authors: Xiang Lyu, Yabin Li)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os
import json
import torch
import torchaudio
import logging
logging.getLogger('matplotlib').setLevel(logging.WARNING)
logging.basicConfig(level=logging.DEBUG,
                    format='%(asctime)s %(levelname)s %(message)s')


def resolve_pretrained_path(path):
    """Resolve relocated pretrained assets via environment-configured model roots."""
    resolved_path = os.path.expandvars(os.path.expanduser(path))
    if os.path.exists(resolved_path):
        return os.path.abspath(resolved_path)

    model_root = os.environ.get('COSYVOICE_PRETRAINED_MODELS_DIR') or os.environ.get('COSYVOICE_MODEL_DIR')
    if not model_root:
        return resolved_path

    model_root = os.path.abspath(os.path.expandvars(os.path.expanduser(model_root)))
    normalized_path = os.path.normpath(resolved_path)
    candidates = []
    pretrained_prefix = 'pretrained_models'
    if normalized_path == pretrained_prefix:
        candidates.append(model_root)
    elif normalized_path.startswith(pretrained_prefix + os.sep):
        rel_path = os.path.relpath(normalized_path, pretrained_prefix)
        candidates.append(os.path.join(model_root, rel_path))
    candidates.append(os.path.join(model_root, os.path.basename(normalized_path)))

    for candidate in candidates:
        candidate = os.path.abspath(candidate)
        if os.path.exists(candidate):
            return candidate
    return resolved_path


def read_lists(list_file):
    lists = []
    with open(list_file, 'r', encoding='utf8') as fin:
        for line in fin:
            lists.append(line.strip())
    return lists


def read_json_lists(list_file):
    lists = read_lists(list_file)
    results = {}
    for fn in lists:
        with open(fn, 'r', encoding='utf8') as fin:
            results.update(json.load(fin))
    return results


def load_wav(wav, target_sr, min_sr=16000):
    speech, sample_rate = torchaudio.load(wav, backend='soundfile')
    speech = speech.mean(dim=0, keepdim=True)
    if sample_rate != target_sr:
        assert sample_rate >= min_sr, 'wav sample rate {} must be greater than {}'.format(sample_rate, target_sr)
        speech = torchaudio.transforms.Resample(orig_freq=sample_rate, new_freq=target_sr)(speech)
    return speech


def convert_onnx_to_trt(trt_model, trt_kwargs, onnx_model, fp16):
    import tensorrt as trt
    logging.info("Converting onnx to trt...")
    network_flags = 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    logger = trt.Logger(trt.Logger.INFO)
    builder = trt.Builder(logger)
    network = builder.create_network(network_flags)
    parser = trt.OnnxParser(network, logger)
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 32)  # 4GB
    if fp16:
        config.set_flag(trt.BuilderFlag.FP16)
    profile = builder.create_optimization_profile()
    # load onnx model
    with open(onnx_model, "rb") as f:
        if not parser.parse(f.read()):
            for error in range(parser.num_errors):
                print(parser.get_error(error))
            raise ValueError('failed to parse {}'.format(onnx_model))
    # set input shapes
    for i in range(len(trt_kwargs['input_names'])):
        profile.set_shape(trt_kwargs['input_names'][i], trt_kwargs['min_shape'][i], trt_kwargs['opt_shape'][i], trt_kwargs['max_shape'][i])
    tensor_dtype = trt.DataType.HALF if fp16 else trt.DataType.FLOAT
    # set input and output data type
    for i in range(network.num_inputs):
        input_tensor = network.get_input(i)
        input_tensor.dtype = tensor_dtype
    for i in range(network.num_outputs):
        output_tensor = network.get_output(i)
        output_tensor.dtype = tensor_dtype
    config.add_optimization_profile(profile)
    engine_bytes = builder.build_serialized_network(network, config)
    # save trt engine
    with open(trt_model, "wb") as f:
        f.write(engine_bytes)
    logging.info("Succesfully convert onnx to trt...")


# NOTE do not support bistream inference as only speech token embedding/head is kept
def export_cosyvoice2_vllm(model, model_path, device):
    """
    导出 CosyVoice2 模型以适配 vLLM 推理框架。
    由于 vLLM 主要针对标准的 CausalLM 结构，这里需要对 CosyVoice 的模型结构进行一些适配性修改，
    主要是将语音 token 的 embedding 和 decoder 映射到标准 LLM 的 input/output 层。
    注意:此导出不支持双流(bistream)推理，因为只保留了语音 token 的相关层。
    """
    if os.path.exists(model_path):
        return

    dtype = torch.bfloat16
    # lm_head
    # 检查 LLM Decoder 是否使用 bias
    use_bias = True if model.llm_decoder.bias is not None else False
    # 将 CosyVoice 自定义的 llm_decoder (输出层) 赋值给 Qwen2 模型的 lm_head
    # 这样 vLLM 就可以直接识别并使用这个输出层
    model.llm.model.lm_head = model.llm_decoder
    
    # embed_tokens
    # 保存原始的文本 embedding 层，以便最后恢复
    embed_tokens = model.llm.model.model.embed_tokens
    # 将 Qwen2 的输入 embedding 层替换为 CosyVoice 的 speech_embedding
    # 这样 vLLM 处理输入 token 时，使用的是语音 token 的向量表示
    model.llm.model.set_input_embeddings(model.speech_embedding)
    
    # 移动模型到指定设备并转换精度
    model.llm.model.to(device)
    model.llm.model.to(dtype)
    
    # 备份原始配置，因为下面要修改 config
    tmp_vocab_size = model.llm.model.config.vocab_size
    tmp_tie_embedding = model.llm.model.config.tie_word_embeddings
    
    # 删除生成配置中的特殊 token ID，避免 vLLM 自动处理这些逻辑
    del model.llm.model.generation_config.eos_token_id
    del model.llm.model.config.bos_token_id
    del model.llm.model.config.eos_token_id
    
    # 修改配置以匹配语音 token 的词表大小
    model.llm.model.config.vocab_size = model.speech_embedding.num_embeddings
    model.llm.model.config.tie_word_embeddings = False # 输入输出 embedding 不共享
    model.llm.model.config.use_bias = use_bias
    
    # 保存修改后的模型和配置到指定路径,放到磁盘上
    model.llm.model.save_pretrained(model_path)
    
    # 关键步骤:修改 config.json 中的架构名称
    # 将 Qwen2ForCausalLM 替换为 CosyVoice2ForCausalLM
    # 这样 vLLM 在加载时会寻找注册为 CosyVoice2ForCausalLM 的自定义模型类(在 vllm/cosyvoice2.py 中定义)
    if use_bias is True:
        os.system('sed -i s@Qwen2ForCausalLM@CosyVoice2ForCausalLM@g {}/config.json'.format(os.path.abspath(model_path)))
    
    # 恢复内存中模型的原始配置，避免副作用影响后续可能的非 vLLM 推理
    model.llm.model.config.vocab_size = tmp_vocab_size
    model.llm.model.config.tie_word_embeddings = tmp_tie_embedding
    model.llm.model.set_input_embeddings(embed_tokens)


# NOTE do not support bistream inference as only speech token embedding/head is kept
def export_cosyvoice2_sglang(model, model_path, device):
    """Export CosyVoice LLM checkpoint for SGLang runtime."""
    def _copy_tokenizer_artifacts(src_tokenizer_dir, dst_model_dir):
        if src_tokenizer_dir is None or (not os.path.isdir(src_tokenizer_dir)):
            return
        import shutil
        tokenizer_files = [
            'tokenizer.json',
            'tokenizer_config.json',
            'special_tokens_map.json',
            'tokenizer.model',
            'vocab.json',
            'merges.txt',
            'added_tokens.json',
            'vocab.txt',
        ]
        for filename in tokenizer_files:
            src = os.path.join(src_tokenizer_dir, filename)
            dst = os.path.join(dst_model_dir, filename)
            if os.path.exists(src) and (not os.path.exists(dst)):
                shutil.copy2(src, dst)

    src_tokenizer_dir = getattr(model.llm.model.config, '_name_or_path', None)
    if os.path.exists(model_path):
        _copy_tokenizer_artifacts(src_tokenizer_dir, model_path)
        return

    dtype = torch.bfloat16
    use_bias = model.llm_decoder.bias is not None
    model.llm.model.lm_head = model.llm_decoder

    embed_tokens = model.llm.model.model.embed_tokens
    model.llm.model.set_input_embeddings(model.speech_embedding)
    model.llm.model.to(device)
    model.llm.model.to(dtype)

    tmp_vocab_size = model.llm.model.config.vocab_size
    tmp_tie_embedding = model.llm.model.config.tie_word_embeddings
    tmp_use_bias = getattr(model.llm.model.config, 'use_bias', None)
    tmp_architectures = list(getattr(model.llm.model.config, 'architectures', ['Qwen2ForCausalLM']))

    # Keep config consistent with CosyVoice speech token space.
    if hasattr(model.llm.model.generation_config, 'eos_token_id'):
        del model.llm.model.generation_config.eos_token_id
    if hasattr(model.llm.model.config, 'bos_token_id'):
        del model.llm.model.config.bos_token_id
    if hasattr(model.llm.model.config, 'eos_token_id'):
        del model.llm.model.config.eos_token_id
    model.llm.model.config.vocab_size = model.speech_embedding.num_embeddings
    model.llm.model.config.tie_word_embeddings = False
    model.llm.model.config.use_bias = use_bias
    model.llm.model.config.architectures = ['CosyVoice2ForCausalLM']
    model.llm.model.save_pretrained(model_path)

    # Best-effort copy tokenizer artifacts for engines that require tokenizer init.
    _copy_tokenizer_artifacts(src_tokenizer_dir, model_path)

    # Use a custom architecture name so SGLang can map it via external ModelRegistry.
    os.system('sed -i s@Qwen2ForCausalLM@CosyVoice2ForCausalLM@g {}/config.json'.format(os.path.abspath(model_path)))

    model.llm.model.config.vocab_size = tmp_vocab_size
    model.llm.model.config.tie_word_embeddings = tmp_tie_embedding
    if tmp_use_bias is not None:
        model.llm.model.config.use_bias = tmp_use_bias
    model.llm.model.config.architectures = tmp_architectures
    model.llm.model.set_input_embeddings(embed_tokens)
