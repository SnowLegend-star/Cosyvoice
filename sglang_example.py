import sys
import os
import time
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed

import torchaudio
sys.path.append('third_party/Matcha-TTS')

from sglang.srt.models.registry import ModelRegistry
from cosyvoice.sglang.cosyvoice2 import CosyVoice2ForCausalLM
ModelRegistry.models['CosyVoice2ForCausalLM'] = CosyVoice2ForCausalLM

from cosyvoice.cli.cosyvoice import AutoModel
from cosyvoice.cli import cosyvoice as cosyvoice_cli_module
from cosyvoice.utils.common import set_all_random_seed
from tqdm import tqdm
import numpy as np


def cosyvoice3_example():
    """CosyVoice3 sglang usage"""
    cosyvoice = None
    try:
        cosyvoice = AutoModel(model_dir='/home/aitogether/xuyuxiang/WorkSpace/cosyvoice/pretrained_models/Fun-CosyVoice3-0.5B', load_trt=True, load_sglang=True, fp16=False)
        # --- 在这里插入诊断代码 ---
        import logging
        print("=== Logging Diagnosis Start ===")
        print(f"Root Logger Level: {logging.getLogger().getEffectiveLevel()} (EXPECTED: 20 for INFO)")
        print(f"Root Logger Handlers: {logging.getLogger().handlers}")
        # 同时检查一下 sglang 自己的 logger
        print(f"SGLang Logger Level: {logging.getLogger('sglang').getEffectiveLevel()}")
        print("=== Logging Diagnosis End ===")
        logging.getLogger().setLevel(logging.INFO)
        rtf_stats = []
        n_runs = 2
        for i in tqdm(range(n_runs)):
            set_all_random_seed(i)
            for _, j in enumerate(cosyvoice.inference_zero_shot('收到好友从远方寄来的生日礼物，那份意外的惊喜与深深的祝福让我心中充满了甜蜜的快乐，笑容如花儿般绽放。', 'You are a helpful assistant.<|endofprompt|>希望你以后能够做的比我还好呦。',
                                                                './asset/zero_shot_prompt.wav', stream=False, rtf_stats=rtf_stats)):
                torchaudio.save(f"./temp_test/test_sglang_{i}.wav", j['tts_speech'], cosyvoice.sample_rate)
                continue
        if len(rtf_stats) > 0:
            rtf_arr = np.array(rtf_stats, dtype=np.float64)
            print("\n=== RTF Stats ({} samples, {} runs) ===".format(len(rtf_arr), n_runs))
            print("p01 : {:.6f}".format(np.percentile(rtf_arr, 1)))
            print("p05 : {:.6f}".format(np.percentile(rtf_arr, 5)))
            print("mean: {:.6f}".format(np.mean(rtf_arr)))
            print("max : {:.6f}".format(np.max(rtf_arr)))
            print("min : {:.6f}".format(np.min(rtf_arr)))
        else:
            print("No RTF samples collected.")
    finally:
        if cosyvoice is not None:
            engine = getattr(getattr(cosyvoice.model, 'llm', None), 'sglang', None)
            if engine is not None:
                engine.shutdown()


def cosyvoice3_sglang_saturation_test(
    model_dir='pretrained_models/Fun-CosyVoice3-0.5B',
    concurrency_levels=(1, 2, 4, 8, 16),
    requests_per_level=100,
    warmup_requests=5,
    stream=False,
    save_wav=False,
):
    """并发打满 sglang 压测：逐级提高并发，观察吞吐/延迟/RTF 变化。"""
    cosyvoice = None
    original_tqdm = cosyvoice_cli_module.tqdm
    cosyvoice_cli_module.tqdm = lambda x, **kwargs: x

    def _print_latency_stats(latencies):
        if len(latencies) == 0:
            print("Latency stats: no successful requests.")
            return
        arr = np.array(latencies, dtype=np.float64)
        print(
            "Latency(s): p50={:.4f}, p90={:.4f}, p95={:.4f}, p99={:.4f}, mean={:.4f}, max={:.4f}, min={:.4f}".format(
                np.percentile(arr, 50),
                np.percentile(arr, 90),
                np.percentile(arr, 95),
                np.percentile(arr, 99),
                np.mean(arr),
                np.max(arr),
                np.min(arr),
            )
        )

    def _print_rtf_stats(rtf_values):
        if len(rtf_values) == 0:
            print("RTF stats: no samples.")
            return
        arr = np.array(rtf_values, dtype=np.float64)
        print(
            "RTF: p01={:.6f}, p05={:.6f}, p50={:.6f}, p95={:.6f}, mean={:.6f}, max={:.6f}, min={:.6f}".format(
                np.percentile(arr, 1),
                np.percentile(arr, 5),
                np.percentile(arr, 50),
                np.percentile(arr, 95),
                np.mean(arr),
                np.max(arr),
                np.min(arr),
            )
        )

    def _print_profile_metric(values, metric_name):
        if len(values) == 0:
            print(f"{metric_name}: no samples.")
            return
        arr = np.array(values, dtype=np.float64)
        print(
            "{}: p50={:.6f}, p95={:.6f}, mean={:.6f}, max={:.6f}, min={:.6f}".format(
                metric_name,
                np.percentile(arr, 50),
                np.percentile(arr, 95),
                np.mean(arr),
                np.max(arr),
                np.min(arr),
            )
        )

    def _run_one_request(req_id, concurrency):
        start = time.perf_counter()
        req_rtf = []
        audio_seconds = 0.0
        chunk_count = 0
        profiling = {}
        for chunk_idx, result in enumerate(
            cosyvoice.inference_zero_shot(
                '收到好友从远方寄来的生日礼物，那份意外的惊喜与深深的祝福让我心中充满了甜蜜的快乐，笑容如花儿般绽放。',
                'You are a helpful assistant.<|endofprompt|>希望你以后能够做的比我还好呦。',
                './asset/zero_shot_prompt.wav',
                stream=stream,
                rtf_stats=req_rtf,
            )
        ):
            chunk_count += 1
            audio_seconds += result['tts_speech'].shape[1] / cosyvoice.sample_rate
            if isinstance(result, dict) and isinstance(result.get('profiling'), dict):
                profiling = result['profiling']
            if save_wav:
                torchaudio.save(
                    f'./temp_test/stress_c{concurrency}_r{req_id}_k{chunk_idx}.wav',
                    result['tts_speech'],
                    cosyvoice.sample_rate,
                )
        return {
            'ok': True,
            'latency': time.perf_counter() - start,
            'rtf': req_rtf,
            'audio_seconds': audio_seconds,
            'chunk_count': chunk_count,
            'profiling': profiling,
            'error': '',
        }

    try:
        logging.getLogger().setLevel(logging.WARNING)
        cosyvoice = AutoModel(model_dir=model_dir, load_trt=True, load_sglang=True, fp16=False)
        if save_wav:
            os.makedirs('./temp_test', exist_ok=True)

        if warmup_requests > 0:
            print(f'Warmup {warmup_requests} requests...')
            for i in tqdm(range(warmup_requests), desc='warmup'):
                _run_one_request(i, concurrency=0)

        all_level_results = []
        for concurrency in concurrency_levels:
            print('\n' + '=' * 72)
            print(f'Start stress level: concurrency={concurrency}, requests={requests_per_level}')
            level_start = time.perf_counter()
            results = []

            with ThreadPoolExecutor(max_workers=int(concurrency)) as executor:
                futures = [executor.submit(_run_one_request, req_id, concurrency) for req_id in range(requests_per_level)]
                for future in tqdm(as_completed(futures), total=requests_per_level, desc=f'conc={concurrency}'):
                    try:
                        results.append(future.result())
                    except Exception as e:
                        results.append({
                            'ok': False,
                            'latency': 0.0,
                            'rtf': [],
                            'audio_seconds': 0.0,
                            'chunk_count': 0,
                            'error': str(e),
                        })

            wall_time = time.perf_counter() - level_start
            success = [x for x in results if x['ok']]
            failed = [x for x in results if not x['ok']]
            latencies = [x['latency'] for x in success]
            rtf_values = []
            total_audio_seconds = 0.0
            total_chunks = 0
            llm_time_s_values = []
            token2wav_time_s_values = []
            end_to_end_time_s_values = []
            lock_wait_ms_values = []
            next_chunk_ms_values = []
            for item in success:
                rtf_values.extend(item['rtf'])
                total_audio_seconds += item['audio_seconds']
                total_chunks += item['chunk_count']
                profile = item.get('profiling') or {}
                if 'llm_time_s' in profile:
                    llm_time_s_values.append(profile['llm_time_s'])
                if 'token2wav_time_s' in profile:
                    token2wav_time_s_values.append(profile['token2wav_time_s'])
                if 'end_to_end_time_s' in profile:
                    end_to_end_time_s_values.append(profile['end_to_end_time_s'])
                if 'lock_wait_ms' in profile:
                    lock_wait_ms_values.append(profile['lock_wait_ms'])
                if 'next_chunk_ms' in profile:
                    next_chunk_ms_values.append(profile['next_chunk_ms'])

            success_count = len(success)
            fail_count = len(failed)
            qps = success_count / wall_time if wall_time > 0 else 0.0
            audio_throughput = total_audio_seconds / wall_time if wall_time > 0 else 0.0

            print(f'Concurrency={concurrency} done.')
            print(
                'Requests: success={}/{}, failed={}, wall_time={:.4f}s, qps={:.4f}, audio_throughput={:.4f}x'.format(
                    success_count, requests_per_level, fail_count, wall_time, qps, audio_throughput
                )
            )
            print(f'Chunks generated: {total_chunks}')
            _print_latency_stats(latencies)
            _print_rtf_stats(rtf_values)
            _print_profile_metric(llm_time_s_values, 'llm_time_s')
            _print_profile_metric(token2wav_time_s_values, 'token2wav_time_s')
            _print_profile_metric(end_to_end_time_s_values, 'end_to_end_time_s')
            _print_profile_metric(lock_wait_ms_values, 'lock_wait_ms')
            _print_profile_metric(next_chunk_ms_values, 'next_chunk_ms')
            if fail_count > 0:
                print('Sample errors:')
                for err_item in failed[:5]:
                    print(f"  - {err_item['error']}")

            all_level_results.append({
                'concurrency': int(concurrency),
                'success': success_count,
                'failed': fail_count,
                'wall_time': wall_time,
                'qps': qps,
                'audio_throughput': audio_throughput,
                'latencies': latencies,
                'rtf': rtf_values,
            })

        print('\n' + '=' * 72)
        print('Saturation summary (higher qps is better):')
        for item in all_level_results:
            print(
                'concurrency={:<3d} success={:<4d} failed={:<4d} qps={:.4f} audio_x={:.4f}'.format(
                    item['concurrency'], item['success'], item['failed'], item['qps'], item['audio_throughput']
                )
            )
    finally:
        cosyvoice_cli_module.tqdm = original_tqdm
        if cosyvoice is not None:
            engine = getattr(getattr(cosyvoice.model, 'llm', None), 'sglang', None)
            if engine is not None:
                engine.shutdown()


def main():
    cosyvoice3_example()
    # cosyvoice3_sglang_saturation_test(save_wav=True)


if __name__ == '__main__':
    main()

