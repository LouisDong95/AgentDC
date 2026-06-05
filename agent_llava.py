import os
import re
import gc
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor
from PIL import Image
import numpy as np
from tqdm import tqdm

from agent_qwen import load_images


class LLaVAAgent:
    """Drop-in replacement for QwenAgent using LLaVA-OneVision.

    LLaVA-OneVision differs from Qwen3-VL in how images are supplied:
      - message content uses {"type": "image"} placeholders (no "image" key)
      - actual PIL images are passed separately to processor(images=..., text=...)
    """

    def __init__(self, model_path="./models/llava-onevision-qwen2-7b-ov-chat-hf"):
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16,
            device_map="auto",
        )
        self.processor = AutoProcessor.from_pretrained(model_path)
        self.model.eval()

    def _infer(self, messages, images, max_new_tokens=64):
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.processor(
            images=images, text=text, return_tensors="pt"
        ).to(self.model.device, torch.bfloat16)

        with torch.no_grad():
            generated_ids = self.model.generate(**inputs, max_new_tokens=max_new_tokens)

        trimmed = [
            out[len(inp):]
            for inp, out in zip(inputs.input_ids, generated_ids)
        ]
        return self.processor.batch_decode(
            trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )

    @torch.no_grad()
    def caption_image(self, dataset, anchor_idx, save_dir):
        captions = []
        for i in range(len(anchor_idx)):
            images = load_images(dataset, anchor_idx[i])
            messages = [
                {
                    "role": "user",
                    "content": (
                        [{"type": "image"} for _ in images] +
                        [{
                            "type": "text",
                            "text": (
                                "These images all belong to the same visual category.\n"
                                "Ignore individual differences and focus only on what they have in common.\n"
                                "Describe the shared object or concept in one concise sentence."
                            )
                        }]
                    ),
                }
            ]
            output_text = self._infer(messages, images, max_new_tokens=64)
            captions += output_text

        if save_dir is not None:
            with open(os.path.join(save_dir, 'anchor_caption.txt'), 'w') as f:
                for cap in captions:
                    f.write(cap + "\n")
        print("Anchor_captions generated successfully！！！")
        return captions

    @torch.no_grad()
    def match_query_to_anchors(self, dataset, query_idx, anchor_captions: list,
                               max_new_tokens=2, allow_negative=True, desc=None):
        print('In the process of querying edge samples...')
        K = len(anchor_captions)
        options = "\n".join([f"{i}. {cap}" for i, cap in enumerate(anchor_captions)])

        if allow_negative:
            prompt = (
                "You are given an image and several candidate descriptions.\n"
                "Each description corresponds to a visual category.\n"
                "If none of the descriptions match the image, return -1.\n"
                "Otherwise, return the index of the best matching description.\n\n"
                f"{options}\n\n"
                "Which description best matches the image?\n"
                "Answer with a single integer only."
            )
        else:
            prompt = (
                "You are given an image and several candidate descriptions.\n"
                "Each description corresponds to a visual category.\n"
                "Return the index of the best matching description.\n\n"
                f"{options}\n\n"
                "Which description best matches the image?\n"
                f"Answer with a single integer from 0 to {K - 1} only."
            )

        pseudo_labels = []
        for i in tqdm(query_idx, desc=desc or 'querying', total=len(query_idx), unit='img'):
            images = load_images(dataset, i)
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": prompt},
                    ],
                }
            ]
            output_text = self._infer(messages, images, max_new_tokens=max_new_tokens)

            if allow_negative:
                try:
                    pseudo_labels.append(int(output_text[0].strip()))
                except ValueError:
                    pseudo_labels.append(-1)
            else:
                nums = re.findall(r'-?\d+', output_text[0])
                pred = int(nums[0]) if nums else 0
                pred = max(0, min(pred, K - 1))
                pseudo_labels.append(pred)

        print("query match successfully！！！")
        return torch.tensor(pseudo_labels)

    def release(self):
        del self.model
        del self.processor
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
