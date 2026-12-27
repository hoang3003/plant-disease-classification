import unittest
from pathlib import Path

import torch
from PIL import Image

from predict import MODEL_PATHS, build_eval_transform, load_checkpoint


class CheckpointSmokeTests(unittest.TestCase):
    def test_all_tracked_models_can_predict_a_sample_image(self):
        root = Path(__file__).resolve().parents[1]
        with Image.open(root / "image test" / "tomato1.jpg") as sample:
            image = sample.convert("RGB")

        torch.set_num_threads(1)
        with torch.inference_mode():
            for model_name in MODEL_PATHS:
                with self.subTest(model=model_name):
                    model, checkpoint = load_checkpoint(model_name)
                    batch = build_eval_transform(checkpoint)(image).unsqueeze(0)
                    logits = model(batch)
                    self.assertEqual(len(checkpoint["class_names"]), 38)
                    self.assertEqual(tuple(logits.shape), (1, 38))
                    self.assertTrue(torch.isfinite(logits).all().item())
