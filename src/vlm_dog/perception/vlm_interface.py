"""VLM 视觉语言模型接口（模块 3-4）。

加载 Qwen2.5-VL-7B 模型，接收相机图像 + 用户指令，输出场景理解结果。
"""

import json
import re
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import yaml
from PIL import Image
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor


class VLMInterface:
    """Qwen2.5-VL 封装。

    输入: RGB 图像 + 自然语言指令
    输出: 结构化 JSON (target_object, action, obstacles, ...)

    使用方式::

        vlm = VLMInterface("config/vlm.yaml")
        result = vlm.query(images=[rgb_array], instruction="去厨房")
        print(result["action"])  # -> "move_forward"
    """

    def __init__(self, config_path: str = "config/vlm.yaml"):
        with open(config_path, "r") as f:
            self.config = yaml.safe_load(f)["vlm"]

        self.model_name = self.config["model_name"]
        self.infer_cfg = self.config["inference"]
        self.mem_cfg = self.config["memory"]
        self.prompt_cfg = self.config["prompt"]

        self.model: Optional[Qwen2_5_VLForConditionalGeneration] = None
        self.processor: Optional[AutoProcessor] = None

    def load_model(self, device: str = "cuda:0"):
        """加载 VLM 模型到显存。

        Args:
            device: 推理设备，4090 使用 "cuda:0"
        """
        print(f"[VLM] 加载模型 {self.model_name} ...")
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            self.model_name,
            dtype=torch.float16,
            device_map=device,
            **({} if not self.mem_cfg.get("load_in_4bit") else {
                "load_in_4bit": True,
                "bnb_4bit_compute_dtype": getattr(torch, self.mem_cfg["bnb_4bit_compute_dtype"]),
                "bnb_4bit_use_double_quant": self.mem_cfg["bnb_4bit_use_double_quant"],
            }),
        )
        self.processor = AutoProcessor.from_pretrained(self.model_name)
        print("[VLM] 模型加载完成。")

    def query(
        self,
        images: List[np.ndarray],
        instruction: str,
    ) -> Dict:
        """执行一次 VLM 推理。

        Args:
            images: RGB 图像列表 (numpy uint8 H×W×3)
            instruction: 用户自然语言指令，如 "去厨房"

        Returns:
            dict: {"target_object": ..., "action": ..., "obstacles": [...], ...}
        """
        if self.model is None or self.processor is None:
            raise RuntimeError("模型未加载，请先调用 load_model()")

        # 构建 prompt
        user_prompt = self.prompt_cfg["user_template"].format(instruction=instruction)
        messages = [
            {"role": "system", "content": self.prompt_cfg["system"]},
            {"role": "user", "content": [
                {"type": "image", "image": self._to_pil(img)}
                for img in images[: self.config["input"]["max_images_per_query"]]
            ] + [
                {"type": "text", "text": user_prompt}
            ]},
        ]

        # 推理
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=text, images=[self._to_pil(img) for img in images], return_tensors="pt").to(self.model.device)

        with torch.no_grad():
            outputs = self.model.generate(**inputs, **self.infer_cfg)

        response = self.processor.decode(outputs[0], skip_special_tokens=True)

        # 解析 JSON
        return self._parse_response(response)

    def unload(self):
        """释放显存。"""
        del self.model, self.processor
        torch.cuda.empty_cache()

    # ---- 内部方法 ----

    @staticmethod
    def _to_pil(array: np.ndarray) -> Image.Image:
        """numpy (H,W,3) uint8 → PIL Image."""
        return Image.fromarray(array)

    def _parse_response(self, text: str) -> Dict:
        """从 VLM 回复中提取 JSON。

        回退: 返回空占位字典。
        """
        # 跳过可能的 system/user prompt 回声，找 assistant 的最后输出
        # 尝试找最后一个 JSON 块
        json_blocks = list(re.finditer(r"\{[\s\S]*?\}", text))
        for match in reversed(json_blocks):
            try:
                return json.loads(match.group())
            except json.JSONDecodeError:
                continue

        # 试图提取最后一段有意义文字
        lines = text.strip().split("\n")
        last_words = " ".join(lines[-3:]) if len(lines) > 3 else text
        return {
            "target_object": None,
            "target_direction": None,
            "target_distance": "unknown",
            "obstacles": [],
            "action": "stop",
            "reasoning": f"JSON 解析失败，模型输出: {last_words[:200]}",
        }
