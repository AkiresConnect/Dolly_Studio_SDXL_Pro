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


def tearDownModule():
    import logging
    logging.shutdown()
    root.cleanup()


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

    def test_migrate_image_adapter(self):
        fresh = StudioLibrary(str(Path(root.name) / "migration.json"), str(Path(root.name) / "migration.zip"))
        data = fresh.payload()
        data["video_loras"] = {"portrait": dict(model="Krea", sha="f" * 64, mode="Imagem", type="video")}
        fresh._apply_loaded_data(data)
        self.assertNotIn("portrait", fresh.video_loras)
        self.assertEqual(fresh.loras[-1]["family"], "Krea 2")

    def test_catalog_filters(self):
        from studio_video_ui import filters
        name = VIDEO_MODELS[WAN].display_name
        row = dict(model="Wan 2.2", model_target=name, group="Zoom", mode="Ambos",
                   source="https://huggingface.co/test/test/resolve/main/test.safetensors", type="both")
        with patch.dict(lib.LIBRARY.video_loras, {"zoom": row}, clear=True):
            self.assertEqual(studio_ui.library_video_fields("zoom")[3]["value"], name)
            self.assertEqual(filters(WAN, None, "standard_5s", "Geral", "zoom", None, None)[3]["value"], "zoom")
            self.assertEqual(filters(MINIMAX, None, "standard_5s", "Todos", "zoom", None, None)[3]["value"], "none")
            self.assertEqual(studio_ui._collect_transfer_catalog("both")[0]["name"], "zoom")
            self.assertFalse(lib.choices("wan22_i2v_14b"))

    def test_recovery(self):
        calls = []
        def render(*args, **kw):
            calls.append((args[4], args[6], kw["reduced"]))
            if len(calls) == 1:
                raise torch.cuda.OutOfMemoryError("test")
            yield "video", "ok", None, None, None
        with patch.object(v, "render", render), patch.object(v, "choose_plan", return_value=(False, "test")):
            out = list(v.run(WAN, None, None, "pose", "hd_5s", "Horizontal", 42, 5, "", "", "free",
                             0, "single", "", 5, progress=lambda *a, **k: None))
        self.assertEqual(calls, [("hd_5s", 42, False), ("preview_1s", 42, True)])
        self.assertEqual(out[0][1], "ok")
        VIDEO_ENGINE.economical = False

    def test_wan_variant(self):
        f = Path(root.name) / "wan5.safetensors"
        save_file({"diffusion_model.blocks.0.self_attn.q.lora_down.weight": torch.zeros(4, 3072)}, str(f))
        lib.validate_wan_width(f, WAN)
        with self.assertRaisesRegex(Exception, "5B"):
            lib.validate_wan_width(f, "wan22_t2v_14b")

    def test_memory_and_cancel_hooks(self):
        import threading
        from studio_guard import choose_plan, watch_forward
        self.assertTrue(choose_plan(VIDEO_MODELS[MINIMAX], 1344, 768, 243, stats=(8, 80, 18))[0])
        event = threading.Event()
        mod = torch.nn.Linear(2, 2)
        with watch_forward(SimpleNamespace(transformer=mod), event):
            event.set()
            with self.assertRaises(InterruptedError):
                mod(torch.zeros(2))
        self.assertEqual(mod(torch.zeros(2)).shape[0], 2)

    def test_hf_auth(self):
        from studio_download import check_hub_access
        with patch.dict(os.environ, {"HF_TOKEN":"local_dummy"}), patch("studio_download.requests.get") as get:
            response = get.return_value.__enter__.return_value
            response.status_code = 401
            with self.assertRaisesRegex(ValueError, "401") as exc:
                check_hub_access("krea/Krea-2-Turbo")
            self.assertNotIn("local_dummy", str(exc.exception))
            self.assertEqual(get.call_args.kwargs["headers"]["Authorization"], "Bearer local_dummy")
            response.status_code = 200
            self.assertIn("confirmado", check_hub_access("krea/Krea-2-Turbo"))

    def test_preload_stop(self):
        from studio_video_ui import preload
        from studio_download import report
        request = SimpleNamespace(session_hash="preload")
        def cancel(*args):
            self.assertTrue(v.stop_job("preload"))
            report()
        with patch.object(VIDEO_ENGINE, "load_model", cancel):
            result = preload(WAN, None, request=request, progress=lambda *a, **kw: None)
        self.assertIn("interrompida", result[0])
        self.assertFalse(v.stop_job("preload"))

    def test_minimax_lora_offload(self):
        from diffusers import MiniMaxH3Transformer3DModel, MiniMaxH3ModularPipeline
        from accelerate import cpu_offload
        tr = MiniMaxH3Transformer3DModel(num_attention_heads=2, attention_head_dim=16, hidden_size=32,
              num_layers=1, num_refiner_layers=1, ffn_dim=64, text_dim=32, freq_dim=16,
              time_embed_hidden_dim=32, time_embed_dim=16)
        pipe = MiniMaxH3ModularPipeline()
        encoder = torch.nn.Linear(4, 4)
        cpu_offload(encoder, execution_device=torch.device("cpu"))
        pipe.update_components(transformer=tr, text_encoder=encoder)
        hook = encoder._hf_hook
        path = Path(root.name) / "tiny_h3.safetensors"
        save_file({"transformer.audio_proj_in.lora_A.weight": torch.ones(2, 32),
                   "transformer.audio_proj_in.lora_B.weight": torch.ones(32, 2)}, str(path))
        with patch.object(VIDEO_ENGINE, "model_key", MINIMAX), patch.object(VIDEO_ENGINE, "pipe", pipe):
            x = torch.ones(1, 32)
            baseline = tr.audio_proj_in(x)
            VIDEO_ENGINE.apply_multiple_loras([(str(path), .5, "tiny")])
            self.assertIs(encoder._hf_hook, hook)
            self.assertFalse(torch.allclose(tr.audio_proj_in(x), baseline))
            VIDEO_ENGINE.apply_multiple_loras([])
            self.assertTrue(torch.allclose(tr.audio_proj_in(x), baseline))

    def test_krea_conversion(self):
        from studio_civitai import krea_adapter, direct_url
        self.assertEqual(direct_url("https://civitai.com/models/5/test?modelVersionId=234&fileId=42"),
                         "https://civitai.com/api/download/models/234?fileId=42")
        path = Path(root.name) / "kohya.safetensors"
        prefix = "lora_unet_blocks_0_attn_wq"
        save_file({prefix+".lora_down.weight": torch.ones(2, 4),
                   prefix+".lora_up.weight": torch.ones(4, 2), prefix+".alpha": torch.tensor(1.)}, str(path))
        weights = diffusers.Krea2Pipeline.lora_state_dict(krea_adapter(path))
        self.assertEqual(float(weights["transformer.transformer_blocks.0.attn.to_q.lora_B.weight"][0, 0]), .5)

    def test_civitai_checkpoint_and_lora(self):
        from studio_civitai import validate_transformer, version_words
        from studio_core import inspect_safetensors_file
        from diffusers import Krea2Transformer2DModel
        with patch("requests.get") as get:
            get.return_value.json.return_value = {"baseModel":"Krea 2","trainedWords":["test", "test", "style"]}
            self.assertEqual(version_words("https://civitai.com/api/download/models/100?fileId=12"), ("test, style", "Krea 2"))
        folder = Path(root.name) / "krea"
        model = Krea2Transformer2DModel(num_layers=1, attention_head_dim=16, num_attention_heads=2,
            num_key_value_heads=1, intermediate_size=64, text_hidden_dim=32, text_num_attention_heads=2,
            text_num_key_value_heads=1, text_intermediate_size=64, axes_dims_rope=(4,6,6))
        model.save_pretrained(folder / "transformer")
        weights = next((folder / "transformer").glob("*.safetensors"))
        validate_transformer(weights, "Krea 2")
        other = Krea2Transformer2DModel.from_single_file(str(weights), config=str(folder),
                                                         subfolder="transformer", local_files_only=True)
        self.assertTrue(torch.equal(next(model.parameters()), next(other.parameters())))
        f = folder / "test.safetensors"
        save_file({"unet.down_blocks.1.attentions.0.transformer_blocks.0.attn2.to_k.lora_A.weight":torch.zeros(2,2048)},str(f))
        self.assertEqual(inspect_safetensors_file(str(f))["kind"], "lora_sdxl")
        with self.assertRaises(ValueError):
            validate_transformer(f, "Krea 2")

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
        self.assertEqual(len(funcs[v.restore].outputs), 20)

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

    def test_minimax_stereo(self):
        import av
        info = {"fps": 24}
        path, _, _ = v.record([Image.new("RGB", (64, 64))] * 12, info, torch.zeros(1, 2, 24000), 48000)
        with av.open(path) as container:
            self.assertEqual(container.streams.audio[0].codec_context.channels, 2)
            self.assertEqual(len(container.streams.video), 1)
        self.assertTrue(info["audio_sincronizado"])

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
            self.assertEqual(len(comparisons), 3)
            self.assertIn("2/2", comparisons[1][0])
            self.assertIn("concluído", comparisons[2][0])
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
                        self.assertEqual(v.restore(meta)[-3:], ["none", True, v.history[-1]["prompt"]])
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
