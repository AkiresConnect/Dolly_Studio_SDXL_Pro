"""Inferência real com SDXL reduzido local, salvo em Safetensors. Passe a pasta como argumento."""
import sys
import os
from pathlib import Path
import tempfile
import json

root = tempfile.TemporaryDirectory()
os.environ.update(DOLLY_CPU_TEST="1", DOLLY_ROOT=root.name, GRADIO_ANALYTICS_ENABLED="False",
                  HF_HUB_OFFLINE="1", DOLLY_PESOS_DRIVE="0")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from PIL import Image
from safetensors.torch import save_file
import studio_pipelines as flows
from studio_core import RESOLUTIONS

torch.set_num_threads(3)
torch.manual_seed(11)
RESOLUTIONS["tiny"] = (64, 64)
lib = flows.LIBRARY
ckpt, _ = lib.add_checkpoint("SDXL teste", str(Path(sys.argv[1]).resolve()))
values = [ckpt, "none", .85, "manual", "tiny", 2, "cat", "", "", "", "off", True,
          "Livre (sem estilo extra)", False, "", "", "none", "euler_a", 4, 4.5, 42, "blur",
          False, False, 1024, 1024, False, .38, "PNG", 95, False, False]


def run(compare=False, mix=None):
    for result in flows.run_txt2img(*values, compare_lora=compare, **(mix or {}), progress=lambda *a, **k: None):
        print(result[1], flush=True)
    assert len(result[2]) == (3 if compare else values[5]), result[1]
    pixels = []
    for row in result[2]:
        pic = Image.open(row["path"])
        assert pic.size == (64,64) and pic.getextrema()[0][0] != pic.getextrema()[0][1]
        pixels.append(pic.tobytes())
    assert len(set(pixels)) == len(pixels)
    return [json.loads(Path(row["path"]).with_suffix(".json").read_text(encoding="utf-8")) for row in result[2]]


if __name__ == "__main__":
    assert [m["seed"] for m in run()] == [42, 43]
    values[5] = 1
    values[6] = "cat " * 55
    assert run()[0]["tokens"]["pos"] > 75
    tensors = {}
    for name, layer in flows.ENGINE.pipe.unet.named_modules():
        if name.endswith("attn2.to_q"):
            tensors[f"unet.{name}.lora_A.weight"] = torch.randn(2, layer.in_features) * .12
            tensors[f"unet.{name}.lora_B.weight"] = torch.randn(layer.out_features, 2) * .12
    dest = Path(root.name) / "fixture.safetensors"
    save_file(tensors, str(dest), metadata={"ss_base_model_version":"sdxl"})
    values[1], _ = lib.add_lora("LoRA teste", str(dest), validate_now=True)
    values[6] = "blue flower"
    assert [(m["seed"], m["lora_weight"]) for m in run(True)] == [(42, .4), (42, .7), (42, 1.)]
    mix = {}
    for i in [2,3,4]:
        new_path = Path(root.name) / f"fixture{i}.safetensors"
        save_file({k: torch.randn_like(t)*.09 for k,t in tensors.items()}, str(new_path),
                  metadata={"ss_base_model_version":"sdxl"})
        mix[f"lora_{i}"], _ = lib.add_lora(f"Teste {i}", str(new_path), trigger_words=f"tag{i}", validate_now=True)
        mix[f"weight_{i}"] = .1 * i
    mix["triggers_3"] = False
    result = run(True, mix)
    for meta in result:
        assert len(meta["loras"]) == 4 and "tag2" in meta["final_prompt"] and "tag3" not in meta["final_prompt"]
        # Os quatro adaptadores atingem as mesmas 12 camadas da UNet.
        assert meta["peft_layers"] == 12
    for adapter in ("custom","custom_2","custom_3","custom_4"):
        assert flows.ENGINE._count_active_peft_layers(adapter)["total"] == 12
    assert len(flows.ENGINE.pipe.get_active_adapters()) == 4
    assert run()[0]["peft_layers"] == 12
    values[1] = "none"
    assert run()[0]["peft_layers"] == 0
    print("OK · 11 imagens em CPU, 4 LoRAs simultâneos, retorno para 1 e 0")
    import logging
    del layer
    flows.ENGINE.unload_all()
    logging.shutdown()
    root.cleanup()
