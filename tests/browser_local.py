"""Verifica o caminho do clique à galeria em um servidor de teste local e temporário."""
from inference_cpu import flows, root, sys, Path
import studio_ui as ui
from playwright.sync_api import sync_playwright
import logging
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from inference_cpu import torch, save_file
from safetensors.torch import save
from studio_download import DOWNLOADS

payload = save({"model.diffusion_model.input_blocks.0.0.weight": torch.ones(1024,1024),
                "model.diffusion_model.label_emb.0.0.weight": torch.ones(8)})
release = threading.Event()
started = threading.Event()


class Server(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload[:1024**2])
        started.set()
        release.wait(24)
        self.wfile.write(payload[1024**2:])


server = ThreadingHTTPServer(("127.0.0.1", 0), Server)
threading.Thread(target=server.serve_forever, daemon=True).start()
source = f"http://127.0.0.1:{server.server_port}/test.safetensors"


flows.LIBRARY.get_checkpoint("pony_v6_xl")["source"] = sys.argv[1]
flows.RESOLUTIONS["sq_1024"] = (64, 64)
lib = flows.LIBRARY
lib.add_checkpoint("Ilustração XL", source, family="Illustrious")
lib.add_checkpoint("Pony Diffusion V6 XL", "teste-p", family="Pony")
examples = [
    ("Editorial · luz natural e textura de pele", "SDXL 1.0", "RealVisXL_V4.0.safetensors", "editorial, soft light"),
    ("Ilustração em aquarela e nanquim", "Illustrious", "OnomaAIResearch/Illustrious-XL-v1.0", "watercolor, ink"),
    ("Expressões e gestos de personagens", "Pony", "ponyDiffusionV6XL_v6StartWithThisOne", "expression"),
    ("Cenários urbanos à noite", "SDXL 1.0", "Juggernaut XL v9", ""),
    ("Iluminação de estúdio", "SDXL 1.0", "RealVisXL_V4.0", "studio light"),
    ("Paisagem panorâmica", "Illustrious", "Illustrious-XL-v1.0", "landscape"),
    ("Personagens em movimento", "Pony", "Pony V6", "action pose")]
for i, (name, fam, base, tags) in enumerate(examples * 3):
    lib.loras.append(dict(id=str(i), name=name if i<7 else f"{name} {i}", source="teste"+str(i),
                          family=fam, base_hint=base, default_weight=.7, trigger_words=tags))
demo = ui.build_ui()
try:
    _, url, _ = demo.queue().launch(share=False, prevent_thread_lock=True,
        allowed_paths=[root.name], css=ui.STUDIO_CSS,
        theme=ui.gr.themes.Soft(primary_hue="teal", neutral_hue="slate", font=["system-ui", "sans-serif"]))
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel="msedge", headless=True)
        page = browser.new_page(viewport={"width":1366,"height":800})
        page.on("pageerror", lambda e: print("JS", e))
        page.goto(url + "?__theme=dark")
        page.locator("#mainprompt textarea").wait_for(timeout=20000)
        page.wait_for_timeout(1600)
        page.screenshot(path="../Dolly_Studio_4.0.png")
        page.set_default_timeout(7000)
        page.get_by_role("tab", name="Biblioteca").click()
        page.wait_for_timeout(600)
        page.screenshot(path="../Dolly_Downloads_4.0.png")
        assert page.locator(".matrix-card").bounding_box()["width"] > 1150
        assert page.locator(".matrix-scroll td").first.bounding_box()["height"] < 115
        page.locator("#edit-lora input").first.click()
        page.locator("#edit-lora input").first.press("ArrowDown")
        page.locator("#edit-lora input").first.press("Enter")
        page.wait_for_function("document.querySelector('#edit-tags textarea').value.includes('editorial')")
        page.locator("#edit-tags textarea").fill("updated, trigger")
        page.get_by_text("Salvar alterações", exact=True).first.click()
        page.locator(".matrix-scroll").get_by_text("updated, trigger", exact=True).wait_for(timeout=6000)
        page.set_viewport_size({"width": 820,"height":760})
        assert page.locator(".matrix-scroll td").first.bounding_box()["width"] > 170
        assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth+2")
        page.set_viewport_size({"width":1366,"height":800})
        picker = page.locator("#library-pick input").first
        picker.click()
        picker.fill("Ilustração XL")
        page.wait_for_timeout(300)
        picker.press("Enter")
        picker.press("Escape")
        page.locator("#library-download").click()
        assert started.wait(5)
        page.locator("#library-status").get_by_text("Baixando", exact=True).wait_for()
        page.get_by_role("tab", name="Criar").click()
        page.locator("#preload").click()
        page.locator("#mainprompt textarea").fill("writing during load")
        page.wait_for_function("document.querySelector('#job-status textarea').value.includes('pronto ·')",timeout=18000)
        assert page.locator("#mainprompt textarea").input_value() == "writing during load"
        print("Matriz, editor e pré-carga OK")
        page.locator("#mainprompt textarea").fill("red bicycle by the river")
        page.get_by_text("Gerar imagem", exact=True).first.click()
        try:
            page.locator("#results img").first.wait_for(timeout=40000)
            page.wait_for_timeout(1000)
            assert "Gerada 1/1" in page.locator("#job-status textarea").first.input_value()
        finally:
            print("STATUS", page.locator("#job-status textarea").first.input_value())
            page.screenshot(path="../auditoria/teste_ui4.png")
        assert DOWNLOADS.busy(source)
        release.set()
        DOWNLOADS.pending.join()
        assert DOWNLOADS.snapshot()[source][0] == "Disponível", DOWNLOADS.snapshot()
        print("Geração com download concorrente OK")
        for i in range(2):
            tensors = {}
            for name, layer in flows.ENGINE.pipe.unet.named_modules():
                if name.endswith("attn2.to_q"):
                    tensors[f"unet.{name}.lora_A.weight"] = torch.randn(2, layer.in_features) * .1
                    tensors[f"unet.{name}.lora_B.weight"] = torch.randn(layer.out_features, 2) * .1
            dest = Path(root.name) / f"lora{i}.safetensors"
            save_file(tensors, str(dest), metadata={"ss_base_model_version":"sdxl"})
            lib.get_lora(str(i))["source"] = str(dest)
        del layer
        def choose(selector, name):
            input_box = page.locator(selector + " input").first
            input_box.click()
            input_box.fill(name)
            page.wait_for_timeout(300)
            input_box.press("Enter")
            page.wait_for_timeout(550)
            assert input_box.input_value() == name, input_box.input_value()
        page.get_by_text("LoRAs simultâneos · 0/4", exact=True).first.click()
        choose("#primary-lora", examples[0][0])
        choose("#extra-2", examples[1][0])
        page.wait_for_timeout(1200)
        page.evaluate("window.scrollTo(0,0)")
        page.screenshot(path="../Dolly_LoRAs_4.0.png")
        page.get_by_text("Prompt final e negativo",exact=True).first.click()
        page.get_by_text("Montar prévia",exact=True).first.click()
        page.wait_for_function("Array.from(document.querySelectorAll('textarea')).some(t=>t.value.includes('updated, trigger') && t.value.includes('watercolor, ink'))")
        print("Combinação na prévia OK")
        page.get_by_text("Gerar imagem", exact=True).first.click()
        page.wait_for_function("document.querySelector('#job-status textarea').value.includes('aquarela')",timeout=16000)
        assert len(flows.ENGINE.pipe.get_active_adapters()) == 2
        print("Dois LoRAs pelo navegador OK")
        import studio_video_pipelines as video
        from unittest.mock import patch
        from types import SimpleNamespace
        from PIL import Image
        def fake_engine(name,image):
            assert image
            video.VIDEO_ENGINE.claim_gpu()
            assert flows.ENGINE.pipe is None
            def call(**kwargs):
                assert kwargs["output_type"]=="pil"
                kwargs["callback_on_step_end"](None, 0, None, {})
                return SimpleNamespace(frames=[[kwargs["image"]]*8])
            return call
        page.get_by_role("button",name="Enviar para Vídeo",exact=True).click()
        page.get_by_placeholder("A small sailboat",exact=False).wait_for()
        page.wait_for_timeout(1200)
        page.screenshot(path="../Dolly_Video_4.0.png")
        page.get_by_placeholder("A small sailboat",exact=False).fill("Red bike")
        with patch.object(video.VIDEO_ENGINE,"load_model",fake_engine),patch.object(torch.cuda,"reset_peak_memory_stats"),patch.object(torch.cuda,"synchronize"):
            page.get_by_role("button",name="Gerar vídeo",exact=True).click()
            try:
                page.get_by_text("Picos de VRAM",exact=False).first.wait_for(timeout=18000)
            except Exception:
                print(page.locator("body").inner_text()[-1400:])
                raise
        page.get_by_text("Extrair quadro",exact=True).first.click()
        page.get_by_role("button",name="Enviar quadro para Editar",exact=True).first.click()
        page.get_by_role("button",name="Aplicar Edição",exact=True).wait_for()
        page.wait_for_timeout(1000)
        print("Galeria → vídeo → editor OK")
        browser.close()
finally:
    release.set()
    server.shutdown()
    server.server_close()
    demo.close()
    flows.ENGINE.unload_all()
    import time
    time.sleep(.6)
    for handler in list(logging.getLogger().handlers):
        logging.getLogger().removeHandler(handler)
        handler.close()
    logging.shutdown()
    root.cleanup()
