"""Teste local com Gradio real e execução SDXL simulada, sem downloads ou GPU."""
import asyncio
import inspect
import logging
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch
import zipfile

os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import gradio as gr
from PIL import Image

sandbox = tempfile.TemporaryDirectory()
os.environ["DOLLY_ROOT"] = sandbox.name
torch = MagicMock()
torch.cuda.mem_get_info.return_value = (14 * 1024**3, 15 * 1024**3)
torch.cuda.get_device_name.return_value = "Teste"
torch.cuda.get_device_capability.return_value = (7, 5)
torch.cuda.get_device_properties.return_value.total_memory = 15 * 1024**3
torch.cuda.memory_reserved.return_value = torch.cuda.memory_allocated.return_value = 0
torch.cuda.OutOfMemoryError = MemoryError
with patch.dict(sys.modules, {"torch": torch, "cv2": MagicMock(), "safetensors": MagicMock(),
                              "diffusers": MagicMock(), "diffusers.utils": MagicMock(), "transformers": MagicMock()}):
    import studio_core as core
    import studio_ui as ui
    import studio_pipelines as flows
    from studio_storage import RECIPE_FIELDS, read_backup
    import studio_library as library
    from studio_library import StudioLibrary

def tearDownModule():
    logging.shutdown()
    sandbox.cleanup()


class Tokenizer:
    bos_token_id = eos_token_id = pad_token_id = 0
    def __call__(self, text, **kwargs):
        return SimpleNamespace(input_ids=list(range(len(text.split()))))


class TestStudio(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.lib = StudioLibrary(str(self.root / "lib.json"), str(self.root / "lib.zip"))
        for mod in (ui, flows):
            p = patch.object(mod, "LIBRARY", self.lib)
            p.start()
            self.addCleanup(p.stop)
        self.values = ["pony_v6_xl", "none", .85, "balanced", "sq_1024", 2, "gato", "", "", "",
                       "off", True, "Livre (sem estilo extra)", False, "", "", "none", "euler_a", 28,
                       5.5, 42, "", False, False, 1024, 1024, False, .38, "PNG", 95]

    def test_ui(self):
        async def exercise():
            demo = ui.build_ui()
            actions = list(demo.fns.values())
            create = next(a for a in actions if a.fn is flows.run_txt2img)
            args = [c.value for c in create.inputs[:30] + create.inputs[33:]]
            save = next(a for a in actions if a.fn is ui.store_creation)
            restore = next(a for a in actions if a.fn is ui.restore_creation)
            preview = next(a for a in actions if a.fn is flows.build_preview_prompt)
            from gradio.state_holder import SessionState
            state = SessionState(demo)
            output = await demo.process_api(save, ["Via Gradio", *args], state=state)
            self.assertIn("Salvo em", output["data"][1])
            loaded = await demo.process_api(restore, ["Via Gradio"], state=state)
            self.assertEqual(loaded["data"][0], "pony_v6_xl")
            previewed = await demo.process_api(preview, [c.value for c in preview.inputs])
            self.assertIn("Estimativa", previewed["data"][2])
            return demo
        demo = asyncio.run(exercise())
        actions = list(demo.fns.values())
        create = next(a for a in actions if a.fn is flows.run_txt2img)
        self.assertEqual(len(create.inputs), 42)
        self.assertEqual(len(create.outputs), 7)
        self.assertEqual(create.concurrency_id, "studio_engine")
        self.assertEqual(list(inspect.signature(create.fn).parameters)[:30], RECIPE_FIELDS)
        self.assertEqual(len(next(a for a in actions if a.fn is ui.restore_creation).outputs), 44)
        values = [c.value for c in create.inputs[:30]]
        self.assertIn("Salvo em", ui.store_creation("Padrão", *values)[1])
        for action in actions:
            if action.fn and getattr(action.fn, "__name__", "") in ("store_creation", "restore_creation"):
                out = action.fn("Padrão", *values) if action.fn is ui.store_creation else action.fn("Padrão")
                self.assertEqual(len(out), len(action.outputs))

    def test_backup(self):
        lid, _ = self.lib.add_lora("Teste", "link", validate_now=False)
        self.values[1:3] = [lid, .45]
        ui.store_creation("Estúdio", *self.values)
        self.assertEqual(list(ui.restore_creation("Estúdio")[:30]), self.values)
        original = Path(self.lib.export_backup_zip())
        backup = self.root / "copy.zip"
        backup.write_bytes(original.read_bytes())
        self.lib.add_lora("Outro", "outro", validate_now=False)
        self.lib.import_backup_file(str(backup))
        self.assertEqual(len(self.lib.loras), 2)
        self.assertEqual(read_backup(self.lib.storage_path)["recipes"]["Estúdio"]["lora_weight"], .45)
        self.assertTrue(list(self.root.glob("antes_importacao*.zip")))

    def test_bad_backup(self):
        self.lib.add_lora("Teste", "link", validate_now=False)
        before = Path(self.lib.storage_path).read_bytes()
        for filename in ("img.json", "studio_library.json"):
            with zipfile.ZipFile(self.root / "wrong.zip", "w") as z:
                z.writestr(filename, '{"mode":"txt2img","seed":42}')
            with self.assertRaises(ValueError):
                self.lib.import_backup_file(str(self.root / "wrong.zip"))
            self.assertEqual(len(self.lib.loras), 1)
            self.assertEqual(before, Path(self.lib.storage_path).read_bytes())

    def test_legacy(self):
        old = dict(version=3.1, checkpoints=[], loras=[dict(id="1", source="foo")], positive_presets={"Teste": "azul"})
        path = self.root / "legacy.json"
        path.write_text(json.dumps(old))
        self.lib.import_backup_file(str(path))
        self.assertEqual(self.lib.positive_presets["Teste"], "azul")
        self.assertEqual(self.lib.get_lora("1")["source"], "foo")

    def test_cache(self):
        f = core._build_safe_cache_filename
        self.assertNotEqual(f("https://example.org/a/model"), f("https://example.org/b/model"))
        self.assertEqual(f("https://example.org/a?token=x"), f("https://example.org/a?token=y"))
        self.assertEqual(core._extract_top_tags_from_metadata(dict(trigger_words="test", ss_tag_frequency='{"a":{"sky":42}}')), ["test"])

    def test_profile_and_stop(self):
        self.assertEqual(flows._resolve_profile_params("manual", "lightning_4", "euler_a", 28, 5, True),
                         ("lightning_4", "euler_trailing", 4, 0, False))
        cancel = core.start_job("a")
        ui.stop_batch(SimpleNamespace(session_hash="b"))
        self.assertFalse(cancel.is_set())
        ui.stop_batch(SimpleNamespace(session_hash="a"))
        self.assertTrue(cancel.is_set())
        core.finish_job("a", cancel)
        pipe = SimpleNamespace(_interrupt=False)
        flows._make_step_callback(None, 0, 1, 5, 0)(pipe, 0, 0, {})
        self.assertFalse(pipe._interrupt)
        with self.assertRaises(InterruptedError):
            flows._make_step_callback(None, 0, 1, 5, 0, cancel_event=cancel)(pipe, 0, 0, {})
        self.assertTrue(pipe._interrupt)

    def test_drive(self):
        drive = self.root / "Drive"
        drive.mkdir()
        with patch.object(library, "DRIVE_OUTPUT_DIR", str(drive / "Outputs")), \
             patch.object(library, "DRIVE_LIBRARY_FILE", str(drive / "Outputs/lib.json")), \
             patch.object(library, "LOCAL_LIBRARY_FILE", self.lib.storage_path):
            lib = StudioLibrary(self.lib.storage_path, self.lib.backup_zip_path)
            lib.save_recipe("Primeiro", self.values)
            lib.save_recipe("Segundo", self.values)
            self.assertEqual(len(read_backup(lib.drive_path)["recipes"]), 2)
            self.assertEqual(len(read_backup(drive / "Outputs/lib.previous.json")["recipes"]), 1)
            self.assertFalse(list(drive.rglob("*.png")))
            self.assertFalse(list(drive.rglob("anterior*")))

    def test_invalid_startup(self):
        path = self.root / "broken.json"
        path.write_text("incompleto")
        lib = StudioLibrary(str(path), self.lib.backup_zip_path)
        lib.save_recipe("Teste", self.values)
        self.assertEqual(path.read_text(), "incompleto")
        self.assertIn("Teste", read_backup(lib.export_backup_zip())["recipes"])

    def test_lora(self):
        lid, _ = self.lib.add_lora("Teste", "demo", validate_now=False)
        ui.update_lora(lid, "Teste editado", "demo", "meu modelo", "Pony", "trigger", .4, "pony_v6_xl", lid, group="Personagem", scope="both")
        self.lib.reclassify_saved_loras()
        self.assertEqual(ui.edit_fields(lid), ("Teste editado", "demo", "meu modelo", "Pony", "trigger", .4))
        self.assertEqual(self.lib.get_lora(lid)["group"], "Personagem")
        self.assertEqual(self.lib.get_lora(lid)["scope"], "both")
        self.assertIn("meu modelo", self.lib.summary_html())
        self.assertEqual(self.lib.get_lora(lid)["trigger_words"], "trigger")
        engine = core.StudioEngine()
        engine.pipe = MagicMock()
        engine.pipe.get_active_adapters.return_value = ["custom"]
        engine.active_lora_signature = ((("custom", "demo"),), (.8,))
        engine.ensure_lora("none", "demo", .4, "Teste")
        engine.pipe.set_adapters.assert_called_once_with(["custom"], adapter_weights=[.4])
        engine.pipe.load_lora_weights.assert_not_called()
        engine.pipe.get_active_adapters.return_value = []
        with self.assertRaisesRegex(ValueError, "inativos"):
            engine.ensure_lora("none", "demo", .6, "Teste")

    def test_mix(self):
        a, _ = self.lib.add_lora("A", "a", trigger_words="alpha", validate_now=False)
        b, _ = self.lib.add_lora("B", "b", trigger_words="beta", validate_now=False)
        self.values[1] = a
        mix = [b, .55, True, "none", .85, True, "none", .85, True]
        self.assertIn("Salvo em", ui.store_creation("Mix", *self.values, *mix)[1])
        self.assertEqual(list(ui.restore_creation("Mix")[30:39]), mix)
        self.assertEqual(read_backup(self.lib.export_backup_zip())["recipes"]["Mix"]["lora_2"], b)
        pos, *_ = flows.build_preview_prompt("pony_v6_xl", a, "cat", "", "", "", "off", False,
                                             "Livre (sem estilo extra)", "", False, False, *mix)
        self.assertIn("beta", pos)
        self.assertNotIn("alpha", pos)
        self.values[1] = "none"
        ui.store_creation("B solo", *self.values, *mix)
        self.assertEqual(list(ui.restore_creation("B solo")[30:39]), mix)
        pos, *_ = flows.build_preview_prompt("pony_v6_xl", "none", "cat", "", "", "", "off", False,
                                             "Livre (sem estilo extra)", "", False, False, *mix)
        self.assertIn("beta", pos)
        with self.assertRaisesRegex(ValueError, "repetido"):
            flows.resolve_mix(a, [a,.4,True])

    def test_translate(self):
        with patch.object(flows, "translate_batch_pt_en", return_value=["sleeping cat", "", ""]) as tr:
            result = flows.translate_creation(["gato dormindo", "", "", "35mm"], "pt")
            self.assertEqual(result, ["sleeping cat", "", "", "35mm"])
            tr.assert_called_once_with(["gato dormindo", "", ""], force=True)
        pos, neg, *_ = flows.build_preview_prompt("pony_v6_xl", "none", "cat", "", "", "",
                                                  "off", False, "Anime / Ilustração 2D", "", False, False)
        self.assertIn("anime illustration", pos)
        self.assertIn("photorealistic", neg)

    @patch.dict(os.environ, {"DOLLY_CPU_TEST": "1"})
    def test_creation(self):
        pipe = MagicMock()
        pipe.tokenizer = pipe.tokenizer_2 = Tokenizer()
        pipe.encode_prompt.return_value = (1, 2, 3, 4)
        pipe.return_value.images = [Image.new("RGB", (8, 8))]
        ckpt = self.lib.get_checkpoint("pony_v6_xl")
        with patch.object(flows, "_prepare_model_and_lora", return_value=(pipe, ckpt, None, "teste")), \
             patch.object(flows.ENGINE, "output_dir", str(self.root)):
            results = list(flows.run_txt2img(*self.values, False, False, progress=MagicMock()))
            self.assertEqual([row["seed"] for row in results[-1][2]], [42, 43], results[-1][1])
            self.assertEqual(pipe.encode_prompt.call_count, 1)
            self.assertEqual(pipe.call_count, 2)
            self.values[6] = "gato " * 601
            result = list(flows.run_txt2img(*self.values, False, False, progress=MagicMock()))[-1]
            self.assertIn("Excesso", result[1])
            self.assertEqual(pipe.call_count, 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
