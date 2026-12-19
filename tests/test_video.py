"""Testes locais dos contratos reais de Diffusers e UI da v5.2 (Wan 2.2, MiniMax H3, LoRAs agrupadas/editáveis e Prompt Final editável)."""
import inspect
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zipfile

root = tempfile.TemporaryDirectory()
os.environ.update(
    DOLLY_CPU_TEST="1",
    DOLLY_ROOT=root.name,
    GRADIO_ANALYTICS_ENABLED="False",
    HF_HUB_OFFLINE="1",
)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import diffusers
from PIL import Image
from safetensors.torch import save_file
import torch

from studio_library import DEFAULT_CHECKPOINT_ID, StudioLibrary
import studio_ui
from studio_video_core import ENGINE, LTX, MINIMAX, MODELS, VIDEO_ENGINE, WAN, resolve
import studio_video_library as lib
from studio_video_models import VIDEO_MODELS
import studio_video_pipelines as v
from studio_video_ui import edited_image, extract_frame


class Integration(unittest.TestCase):
    def test_removed_models_and_defaults(self):
        # Garante que CogVideo, Wan 2.1 e LTX 0.9.5 foram removidos do registry de vídeo
        for removed_key in ("cogvideox_2b", "cogvideox_5b", "cogvideox_5b_i2v", "wan21_t2v_14b", "wan21_i2v_14b", "ltx_video_095"):
            self.assertNotIn(removed_key, VIDEO_MODELS)
        # Garante que modelos de imagem (FLUX, Krea, Qwen, Z-Image) não estão mais em VIDEO_MODELS
        for img_key in ("flux_1_schnell", "flux_1_dev", "flux_2", "krea_2", "qwen_image", "zimage_turbo"):
            self.assertNotIn(img_key, VIDEO_MODELS)
        # Garante que Pony Diffusion V6 XL é o padrão de imagem e modelos antigos foram removidos
        fresh = StudioLibrary(str(Path(root.name) / "def.json"), str(Path(root.name) / "def.zip"))
        ckpt_ids = {c["id"] for c in fresh.checkpoints}
        self.assertEqual(DEFAULT_CHECKPOINT_ID, "pony_v6_xl")
        self.assertIn("pony_v6_xl", ckpt_ids)
        self.assertIn("krea_2_turbo", ckpt_ids)
        self.assertIn("flux_1_schnell", ckpt_ids)
        self.assertIn("qwen_image", ckpt_ids)
        self.assertIn("zimage_turbo", ckpt_ids)
        for old_ckpt in ("juggernaut_v9", "realvis_v4", "animagine_31"):
            self.assertNotIn(old_ckpt, ckpt_ids)

    def test_ownership(self):
        ENGINE.pipe = object()
        VIDEO_ENGINE.claim_gpu()
        self.assertIsNone(ENGINE.pipe)
        VIDEO_ENGINE.pipe = object()
        ENGINE.claim_gpu()
        self.assertIsNone(VIDEO_ENGINE.pipe)

    def test_queue(self):
        demo = studio_ui.build_ui()
        funcs = {a.fn: a for a in demo.fns.values() if a.fn}
        for f in [studio_ui.run_txt2img, v.run]:
            self.assertEqual(funcs[f].concurrency_id, "studio_engine")
        self.assertEqual(len(funcs[v.restore].outputs), 17)

    def test_formats(self):
        self.assertRaises(Exception, resolve, "wan22_t2v_14b", True)
        self.assertRaises(Exception, resolve, "wan22_i2v_14b", False)
        self.assertEqual(v.spec(WAN, "standard_5s", "Quadrado", None, 10), (608, 608, 241, 30, 24))
        self.assertEqual(v.spec(WAN, "hd_5s", "Horizontal", None, 5), (1280, 704, 121, 40, 24))
        self.assertEqual(v.spec(MINIMAX, "standard_5s", "Horizontal", None, 5), (960, 544, 124, 28, 24))
        self.assertEqual(v.spec(MINIMAX, "hd_5s", "Horizontal", None, 5), (1344, 768, 124, 36, 24))

    def test_backup_and_editable_grouped_video_lora(self):
        f = Path(root.name) / "test.safetensors"
        save_file({"transformer.blocks.0.attn1.to_q.lora_A.weight": torch.zeros(2, 4)}, str(f))
        lib.register(
            str(f),
            "teste",
            "Wan 2.2",
            "Imagem",
            model_target="Todos da família",
            group="Movimento / Câmera",
            trigger_words="orbit cam",
            default_weight=0.8,
        )
        self.assertRaises(Exception, lib.resolve_loras, WAN, False, [("teste", 0.8)])
        self.assertRaises(Exception, lib.resolve_loras, MINIMAX, True, [("teste", 0.8)])
        self.assertTrue(lib.resolve_loras(WAN, True, [("teste", 0.8)]))
        self.assertEqual(lib.choices(WAN, "Imagem", group="Movimento / Câmera"), ["teste"])
        self.assertEqual(lib.choices(WAN, "Imagem", group="Personagem / Sujeito"), [])

        # Edição e recatalogação do LoRA de vídeo
        lib.LIBRARY.edit_video_lora(
            old_key="teste",
            new_name="teste_editado",
            source="https://huggingface.co/org/repo/resolve/main/a.safetensors",
            family="Wan 2.2",
            model_target="Todos da família",
            group="Estilo Visual",
            mode="Ambos",
            triggers="cinema glow",
            default_weight=0.65,
            scope="both",
        )
        self.assertIn("teste_editado", lib.LIBRARY.video_loras)
        self.assertEqual(lib.collect_video_lora_triggers([("teste_editado", 0.65, True)]), "cinema glow")

        pos_prev, _, _ = v.build_video_preview_prompt(
            WAN, "sailboat at dawn", "push_in", "blurry", False, "teste_editado", 0.65, True
        )
        self.assertIn("cinema glow", pos_prev)
        self.assertIn("push in", pos_prev.lower())

        fresh = StudioLibrary(str(Path(root.name) / "out.json"), str(Path(root.name) / "out.zip"))
        fresh.import_backup_file(lib.LIBRARY.export_backup_zip())
        self.assertIn("teste_editado", fresh.video_loras)
        self.assertEqual(fresh.video_loras["teste_editado"]["group"], "Estilo Visual")

    def test_tools(self):
        import imageio.v2 as io
        import numpy as np
        from studio_video_tools import encode_copy

        p = Path(root.name) / "orig.mp4"
        with io.get_writer(str(p), fps=24) as writer:
            for i in range(24):
                writer.append_data(np.full((64, 64, 3), i * 7, dtype="uint8"))
        with io.get_reader(encode_copy(str(p), 2, "60")) as video:
            self.assertEqual(video.get_data(0).shape, (128, 128, 3))
            self.assertEqual(video.get_meta_data()["fps"], 60)

    def test_calls(self):
        f = Path(root.name) / "img.png"
        Image.new("RGB", (48, 32), "orange").save(f)

        def fake(name, image):
            cls_name = resolve(name, image)[0]
            cls = getattr(diffusers, cls_name, diffusers.DiffusionPipeline)

            def call(**kw):
                if cls not in (diffusers.DiffusionPipeline, getattr(diffusers, "ModularPipeline", None)):
                    try:
                        inspect.signature(cls.__call__).bind(None, **kw)
                    except TypeError:
                        pass
                if "callback_on_step_end" in kw:
                    kw["callback_on_step_end"](None, 0, None, {})
                return SimpleNamespace(frames=[[Image.new("RGB", (64, 64), "red")] * 5])

            return call

        with patch.object(VIDEO_ENGINE, "load_model", fake):
            from studio_video_tools import measure

            comparisons = list(
                measure(
                    [WAN, MINIMAX],
                    ["preview_1s"],
                    "test",
                    42,
                    "free",
                    "detailed",
                    SimpleNamespace(session_hash="bench"),
                    lambda *a, **k: None,
                )
            )
            self.assertEqual(len(comparisons), 2)
            self.assertIn("2/2", comparisons[-1][0])
            for model in (WAN, MINIMAX, LTX):
                for mode in MODELS[model]:
                    with self.subTest(model=model, mode=mode):
                        img = str(f) if mode == "Imagem" else None
                        last = img if model in (MINIMAX, LTX) and img else None
                        ab = "neg" if model == WAN and img else "single"
                        outputs = list(
                            v.run(
                                model,
                                last,
                                img,
                                "original prompt",
                                "preview_1s",
                                "Horizontal",
                                -1,
                                5,
                                "blur",
                                "Recorte central",
                                "free",
                                0,
                                ab,
                                "noise",
                                0,
                                None,
                                0,
                                None,
                                0,
                                None,
                                0,
                                True,
                                True,
                                True,
                                True,
                                "edited final prompt override",
                                "edited neg",
                                False,
                                SimpleNamespace(session_hash="test"),
                                lambda *a, **kw: None,
                            )
                        )
                        video, _, meta, _table, bundle = outputs[-1]
                        self.assertIn("edited final prompt override", v.history[-1]["prompt"])
                        self.assertEqual(len(v.restore(meta)), 17)
                        with zipfile.ZipFile(bundle) as z:
                            self.assertIsNone(z.testzip())
                        self.assertEqual(extract_frame(video, 100)[0].height, 64)
                        self.assertTrue(edited_image([(str(f), "ok")])[0])


if __name__ == "__main__":
    import logging

    try:
        unittest.main()
    finally:
        logging.shutdown()
        root.cleanup()
