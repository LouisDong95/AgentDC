import os
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor
from PIL import Image
import numpy as np
from tqdm import tqdm
from qwen3_vl_embedding import Qwen3VLEmbedder

class QwenAgent():
    def __init__(
            self,
            model_path = "./models/Qwen3-VL-8B-Instruct",
    ):
        self.model = AutoModelForImageTextToText.from_pretrained(pretrained_model_name_or_path=model_path, dtype="auto",  device_map="auto")
        self.processor = AutoProcessor.from_pretrained(pretrained_model_name_or_path=model_path)
        self.model.eval()

    @torch.no_grad()
    def caption_image(self, dataset, anchor_idx, save_dir):
        captions = []
        for i in range(len(anchor_idx)):
            images = load_images(dataset, anchor_idx[i])
            messages = [
                {
                    "role": "user",
                    "content": (
                            [{"type": "image", "image": img} for img in images] + [
                        {
                            "type": "text",
                            "text": (
                                "These images all belong to the same visual category.\n"
                                "Ignore individual differences and focus only on what they have in common.\n"
                                "Describe the shared object or concept in one concise sentence."
                            )
                        }
                    ]
                    ),
                }
            ]

            inputs = self.processor.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt",
            ).to(self.model.device)

            # Inference: Generation of the output
            generated_ids = self.model.generate(**inputs, max_new_tokens=64)
            generated_ids_trimmed = [
                out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
            ]
            output_text = self.processor.batch_decode(
                generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )
            captions += output_text

        if save_dir is not None:
            with open(os.path.join(save_dir, 'anchor_caption.txt'), 'w') as f:
                for cap in captions:
                    f.write(cap + "\n")
        print("Anchor_captions generated successfully！！！")
        return captions


    @torch.no_grad()
    def match_query_to_anchors(self, dataset, query_idx, anchor_captions: list, max_new_tokens=2,):
        """
        Query image → choose best anchor caption
        Returns: selected index
        """
        print('In the process of querying edge samples...')
        options = "\n".join(
            [f"{i}. {cap}" for i, cap in enumerate(anchor_captions)]
        )

        prompt = (
            "You are given an image and several candidate descriptions.\n"
            "Each description corresponds to a visual category.\n"
            "If none of the descriptions match the image, return -1.\n"
            "Otherwise, return the index of the best matching description.\n\n"
            f"{options}\n\n"
            "Which description best matches the image?\n"
            "Answer with a single integer only."
        )

        pesudo_labels = []
        for i in tqdm(query_idx):
            img = load_images(dataset, i)
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": img[0]},
                        {"type": "text", "text": prompt},
                    ],
                }
            ]

            inputs = self.processor.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt",
            ).to(self.model.device)

            generated_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
            )

            generated_ids_trimmed = [
                out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
            ]
            output_text = self.processor.batch_decode(
                generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )

            pesudo_labels.append(int(output_text[0]))
        print("query match successfully！！！")
        return torch.tensor(pesudo_labels)

    def release(self):
        if hasattr(self, 'model'):
            self.model.cpu()
        del self.model
        del self.processor
        import gc
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


class QwenVLEmbedding():
    def __init__(
            self,
            model_path = './models/Qwen3-VL-Embedding-8B',
            device="cuda:1"
    ):
        self.device = torch.device(device)
        self.model = Qwen3VLEmbedder(model_name_or_path=model_path, torch_dtype=torch.float16)

    def embedding(self, data_loader, dataset):
        features = []
        targets = []
        for i, batch in enumerate(data_loader):
            idx = batch['meta']['index'].tolist()
            images = load_images(dataset, idx)

            queries = [{"image": img} for img in images]
            embeddings = self.model.process(queries)
            features.append(embeddings.cpu().numpy())
            targets.append(batch['target'].cpu().numpy())
        features = np.concatenate(features, axis=0)
        targets = np.concatenate(targets, axis=0)

        return features, targets

def load_images(dataset, indices):
    if isinstance(indices, list):
        images = [dataset.get_image(idx) for idx in indices]
    else:
        images = [dataset.get_image(indices)]

    if isinstance(images[0], Image.Image):
        images = [img.convert("RGB") for img in images]
    else:
        images = [Image.fromarray(img) if isinstance(img, np.ndarray) else img for img in images]
    return images