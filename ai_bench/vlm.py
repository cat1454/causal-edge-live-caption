"""Pinned local-only public VLM inference. No training/checkpoint discovery."""
import os
import hashlib
import re
import time
from collections import Counter
from dataclasses import dataclass

from .common import ROOT
from .gpu_probe import GPUProbe

os.environ['HF_HOME'] = str(ROOT / '.cache' / 'huggingface')
os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'
import cv2
import numpy as np
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig, TextStreamer

CANDIDATES = {
    'qwen3vl_2b_bf16': ('Qwen/Qwen3-VL-2B-Instruct', False),
    'qwen35_2b_bf16': ('Qwen/Qwen3.5-2B', False),
    'onestreamer_4b_nf4': ('MCG-NJU/OneStreamer-4B', True),
    'qwen35_08b_bf16': ('Qwen/Qwen3.5-0.8B', False),
}


def normalize_id_delimiters(text):
    text = re.sub(r'</(?:Response|Standby|Silence)>', '\n', text)
    return re.sub(r';[ \t]*(?=P\d+[ \t]*[|:])', '\n', text)


def parse_lines(text):
    text = normalize_id_delimiters(text)
    result = {}
    for match in re.finditer(r'(?:^|\n)[ \t]*(P\d+)[ \t]*[|:][ \t]*([^\n<>]+)', text):
        action = match.group(2).strip()
        if action:
            result[match.group(1)] = action
    return result


def prompt_for(ids, boxes):
    locations = '; '.join(f'{key}: {boxes[key]}' for key in ids if key in boxes)
    return ("Describe the current visible action of every requested tracked person in this CCTV video. "
            "Use motion across the observed frames. IDs are drawn on boxes; coordinates below are "
            "latest bounding boxes scaled to 0..1000 [left,top,right,bottom]. "
            "Do not infer intent, identity, occupation, unseen objects, or hidden actions. "
            "If action is not visually clear, say 'action unclear'. "
            "Output exactly one English line per requested ID, at most nine words per action. "
            "No introduction, reasoning, or additional IDs. For each line write the requested ID, "
            "then a vertical bar '|', then that person's observed action. "
            f"Requested IDs: {', '.join(ids)}. Locations: {locations}")


class TimedStreamer(TextStreamer):
    def __init__(self, tokenizer, origin):
        super().__init__(tokenizer, skip_prompt=True, skip_special_tokens=True)
        self.origin = origin
        self.text = ''
        self.first_text_sec = None
        self.line_seconds = {}

    def on_finalized_text(self, text, stream_end=False):
        now = time.perf_counter() - self.origin
        if text.strip() and self.first_text_sec is None:
            self.first_text_sec = now
        self.text += text
        normalized = normalize_id_delimiters(self.text)
        complete = normalized if stream_end else normalized.rsplit('\n', 1)[0] if '\n' in normalized else ''
        for key in parse_lines(complete):
            self.line_seconds.setdefault(key, now)


@dataclass
class Backend:
    name: str
    width: int = 448

    def load(self):
        repo, nf4 = CANDIDATES[self.name]
        self.repo = repo
        directory = ROOT / 'models' / repo.replace('/', '--')
        started = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        self.processor = AutoProcessor.from_pretrained(directory, local_files_only=True, trust_remote_code=False)
        kwargs = dict(local_files_only=True, trust_remote_code=False, device_map={'': 'cuda:0'},
                      dtype=torch.bfloat16, attn_implementation='sdpa')
        if nf4:
            kwargs['quantization_config'] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True, llm_int8_skip_modules=['visual', 'model.visual', 'lm_head'])
        self.model, loading = AutoModelForImageTextToText.from_pretrained(
            directory, output_loading_info=True, **kwargs)
        self.loading_info = {key: list(loading.get(key, [])) for key in
                             ['missing_keys', 'unexpected_keys', 'mismatched_keys', 'error_msgs']}
        if any(self.loading_info.values()):
            raise RuntimeError(f'Pretrained loading was not exact: {self.loading_info}')
        self.model.eval()
        self.quantization_audit = {'mode': 'bf16'}
        if nf4:
            import bitsandbytes as bnb
            layers = [(name, layer) for name, layer in self.model.named_modules() if isinstance(layer, bnb.nn.Linear4bit)]
            bad = [name for name, layer in layers if getattr(layer.weight, 'quant_state', None) is None]
            vision_quantized = [name for name, _ in layers if 'visual' in name]
            self.quantization_audit = dict(mode='nf4', linear4bit_count=len(layers),
                missing_quant_state=bad, vision_quantized=vision_quantized,
                output_head_class=type(self.model.get_output_embeddings()).__name__,
                output_head_dtype=str(self.model.get_output_embeddings().weight.dtype),
                input_output_embeddings_tied=self.model.get_input_embeddings().weight.data_ptr() ==
                                             self.model.get_output_embeddings().weight.data_ptr())
            if not layers or bad or vision_quantized or isinstance(self.model.get_output_embeddings(), bnb.nn.Linear4bit):
                raise RuntimeError(f'Invalid language-only NF4 setup: {self.quantization_audit}')
        torch.cuda.synchronize()
        self.load_memory_info = dict(cold_peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
            cold_peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
            post_load_allocated_mib=torch.cuda.memory_allocated() / 2**20,
            post_load_reserved_before_cleanup_mib=torch.cuda.memory_reserved() / 2**20)
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        self.load_memory_info['post_load_reserved_after_cleanup_mib'] = torch.cuda.memory_reserved() / 2**20
        self.load_seconds = time.perf_counter() - started
        self.gpu_probe = GPUProbe()
        return self

    def infer(self, frames, timestamps, ids, boxes):
        torch.cuda.synchronize()
        origin = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        h, w = frames.shape[1:3]
        height = round(h * self.width / w)
        sampled = np.stack([cv2.resize(f, (self.width, height)) for f in frames])
        prompt = prompt_for(ids, boxes)
        messages = [{'role': 'user', 'content': [
            {'type': 'video'}, {'type': 'text', 'text': prompt}]}]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                  enable_thinking=False)
        indices = [int(round(float(t) * 15)) for t in timestamps]
        metadata = [{'fps': 15.0, 'total_num_frames': indices[-1] + 1, 'frames_indices': indices,
                     'duration': (indices[-1] + 1) / 15, 'width': self.width, 'height': height}]
        inputs = self.processor(text=[text], videos=[sampled], video_metadata=metadata,
                                do_sample_frames=False, return_tensors='pt')
        inputs = inputs.to('cuda:0')
        for key in ['pixel_values', 'pixel_values_videos']:
            if key in inputs:
                inputs[key] = inputs[key].to(torch.bfloat16)
        torch.cuda.synchronize()
        preprocess_sec = time.perf_counter() - origin
        streamer = TimedStreamer(self.processor.tokenizer, origin)
        max_tokens = min(192, len(ids) * 18 + 24)
        with torch.inference_mode():
            output = self.model.generate(**inputs, max_new_tokens=max_tokens, do_sample=False,
                                         use_cache=True, streamer=streamer)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - origin
        input_tokens = inputs['input_ids'].shape[-1]
        output_tokens = output.shape[-1] - input_tokens
        eos_ids = self.model.generation_config.eos_token_id
        eos_ids = eos_ids if isinstance(eos_ids, list) else [eos_ids]
        finished_with_eos = int(output[0, -1]) in eos_ids
        raw = self.processor.batch_decode(output[:, input_tokens:], skip_special_tokens=True)[0]
        parsed = parse_lines(raw)
        missing = sorted(set(ids) - set(parsed))
        extras = sorted(set(parsed) - set(ids))
        normalized = normalize_id_delimiters(raw)
        counts = Counter(re.findall(r'(?:^|\n)[ \t]*(P\d+)[ \t]*[|:]', normalized))
        duplicate_ids = sorted(key for key, count in counts.items() if count > 1)
        return dict(**self.gpu_probe.since(origin), text=raw, captions=parsed, requested_ids=ids, missing_ids=missing, extra_ids=extras,
                    prompt_version='person-grounding-v2-no-action-example',
                    prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(), prompt=prompt,
                    duplicate_ids=duplicate_ids,
                    word_limit_violations=[key for key, action in parsed.items() if len(action.split()) > 9],
                    colon_separator_used=bool(re.search(r'(?:^|\n)[ \t]*P\d+[ \t]*:', normalized)),
                    abstaining_id_count=sum(action.lower().strip(' .') == 'action unclear' for action in parsed.values()),
                    complete_id_coverage=not missing and not extras and not duplicate_ids, input_tokens=input_tokens,
                    finished_with_eos=finished_with_eos,
                    complete_caption_response=not missing and not extras and not duplicate_ids and finished_with_eos,
                    output_tokens=output_tokens, token_limit=max_tokens,
                    reached_token_limit=output_tokens >= max_tokens, preprocess_sec=preprocess_sec,
                    full_response_sec=elapsed, first_text_sec=streamer.first_text_sec,
                    per_person_line_sec=streamer.line_seconds,
                    per_person_line_timestamps_missing=sorted(set(parsed) - set(streamer.line_seconds)),
                    peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
                    peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
                    width=self.width, frames=len(frames), timestamps_sec=list(map(float, timestamps)),
                    model_repo=self.repo, quantization='nf4' if CANDIDATES[self.name][1] else 'bf16',
                    protocol='stateless_person_caption_probe; not official OneStreamer PHCM SDK')
