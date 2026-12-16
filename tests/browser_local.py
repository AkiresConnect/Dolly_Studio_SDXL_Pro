"""Verifica o caminho do clique à galeria em um servidor de teste local e temporário."""
from inference_cpu import flows, root, sys, Path
import studio_ui as ui
from playwright.sync_api import sync_playwright
import logging

flows.LIBRARY.get_checkpoint("juggernaut_v9")["source"] = sys.argv[1]
flows.RESOLUTIONS["sq_1024"] = (64, 64)
lib = flows.LIBRARY
lib.add_checkpoint("Ilustração XL", "teste-il", family="Illustrious")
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
        page.screenshot(path="../Dolly_Studio_3.5.png")
        page.set_default_timeout(7000)
        page.get_by_role("tab", name="Biblioteca").click()
        page.wait_for_timeout(600)
        page.screenshot(path="../Dolly_Matriz_3.5.png")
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
            page.screenshot(path="../auditoria/teste_ui.png")
        def choose(selector, name):
            input_box = page.locator(selector + " input").first
            input_box.click()
            input_box.fill(name)
            page.wait_for_timeout(300)
            input_box.press("Enter")
            page.wait_for_timeout(550)
            assert input_box.input_value() == name, input_box.input_value()
        choose("#primary-lora", examples[0][0])
        page.get_by_text("Combinar mais LoRAs", exact=True).first.click()
        choose("#extra-2", examples[1][0])
        page.wait_for_timeout(1200)
        page.evaluate("window.scrollTo(0,0)")
        page.screenshot(path="../Dolly_LoRAs_3.5.png")
        page.get_by_text("Prompt final e negativo",exact=True).first.click()
        page.get_by_text("Montar prévia",exact=True).first.click()
        page.wait_for_function("Array.from(document.querySelectorAll('textarea')).some(t=>t.value.includes('updated, trigger') && t.value.includes('watercolor, ink'))")
        print("Combinação na prévia OK")
        browser.close()
finally:
    demo.close()
    import time
    time.sleep(.6)
    for handler in list(logging.getLogger().handlers):
        logging.getLogger().removeHandler(handler)
        handler.close()
    logging.shutdown()
    root.cleanup()
