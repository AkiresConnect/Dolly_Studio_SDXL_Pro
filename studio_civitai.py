"""Pontes para checkpoints e adaptadores em arquivo único."""
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlparse, parse_qsl, urlencode
import re

from safetensors import safe_open

IMAGE_BASES = {
    "krea/Krea-2-Turbo": ("Krea 2", "Krea2Pipeline", "Krea2Transformer2DModel"),
    "krea/Krea-2": ("Krea 2", "Krea2Pipeline", "Krea2Transformer2DModel"),
    "black-forest-labs/FLUX.1-dev": ("FLUX", "FluxPipeline", "FluxTransformer2DModel"),
    "black-forest-labs/FLUX.1-schnell": ("FLUX", "FluxPipeline", "FluxTransformer2DModel"),
    "black-forest-labs/FLUX.2-klein-4B": ("FLUX", "Flux2KleinPipeline", "Flux2Transformer2DModel"),
    "Qwen/Qwen-Image": ("Qwen Image", "QwenImagePipeline", "QwenImageTransformer2DModel"),
    "Tongyi-MAI/Z-Image-Turbo": ("Z-Image", "ZImagePipeline", "ZImageTransformer2DModel"),
}


def base_for(family, repo=""):
    if repo and repo != "Automático":
        if repo not in IMAGE_BASES or IMAGE_BASES[repo][0] != family:
            raise ValueError("A base de componentes precisa ser da mesma família do checkpoint.")
        return repo
    return next((key for key, item in IMAGE_BASES.items() if item[0] == family), "")


def direct_url(url):
    parsed = urlparse(url)
    if parsed.hostname not in ("civitai.com", "www.civitai.com", "civitai.red", "www.civitai.red"):
        return url
    if parsed.scheme != "https":
        raise ValueError("Use o link HTTPS do Civitai.")
    query = dict(parse_qsl(parsed.query))
    if parsed.path.startswith("/models/"):
        version = query.get("modelVersionId", "")
        if not version.isdigit():
            raise ValueError("Escolha a versão no Civitai e cole o link com modelVersionId ou o link direto de download.")
        parsed = parsed._replace(path=f"/api/download/models/{version}")
        query = {k:v for k,v in query.items() if k in ("fileId", "token")}
    return parsed._replace(query=urlencode(query), fragment="").geturl()


def krea_adapter(path):
    """Traduz módulos Kohya sem alterar o arquivo. Incorpora alpha/rank uma vez."""
    with safe_open(str(path), framework="pt", device="cpu") as f:
        keys = set(f.keys())
        if not any(k.startswith("lora_unet_blocks_") for k in keys):
            return str(path)
        converted = {}
        consumed = set()
        for down in sorted(keys):
            if not down.endswith(".lora_down.weight"):
                continue
            stem = down.removesuffix(".lora_down.weight")
            up, alpha = stem + ".lora_up.weight", stem + ".alpha"
            if up not in keys:
                raise ValueError(f"LoRA Krea incompleta em {stem}.")
            a, b = f.get_tensor(down), f.get_tensor(up)
            rank = a.shape[0]
            if not rank or b.shape[1] != rank:
                raise ValueError(f"Dimensões incompatíveis em {stem}.")
            scale = float(f.get_tensor(alpha).item()) / rank if alpha in keys else 1.
            module = stem.removeprefix("lora_unet_").replace("_", ".")
            module = module.replace("layerwise.blocks", "layerwise_blocks").replace("refiner.blocks", "refiner_blocks")
            name = "diffusion_model." + module
            converted[name + ".lora_A.weight"] = a
            converted[name + ".lora_B.weight"] = b if scale == 1 else b * scale
            consumed.update((down, up, alpha))
        if not converted or keys - consumed:
            raise ValueError("Formato Krea não reconhecido. Confira a versão da LoRA.")
        return converted


def validate_transformer(path, family):
    with safe_open(str(path), framework="pt", device="cpu") as f:
        keys = f.keys()
        if any("lora_" in k.lower() or ".lokr_" in k for k in keys):
            raise ValueError("O arquivo é um adaptador. Cadastre-o em LoRAs.")
        if not any(re.search(r"(?:^|[.])(?:transformer_blocks|blocks|double_blocks|layers|joint_blocks)\.\d+\.", k) for k in keys):
            raise ValueError(f"Transformer {family} não encontrado. Um VAE ou codificador isolado não substitui o checkpoint.")
        for key in keys:
            if key.endswith(("blocks.0.self_attn.q.weight", "transformer_blocks.0.attn1.to_q.weight")):
                width = f.get_slice(key).get_shape()[-1]
                if family == "Wan 2.2" and width == 5120:
                    raise ValueError("Checkpoint Wan 14B detectado. O carregador avulso aceita Wan 2.2 TI2V 5B.")
                if family == "MiniMax H3" and width == 3072:
                    raise ValueError("Este checkpoint parece ser Wan 5B. Confira a arquitetura selecionada.")
                break
        if family == "Wan 2.2" and any("audio_proj_in" in k or "token_refiner." in k for k in keys):
            raise ValueError("O checkpoint contém módulos de outra arquitetura. Confira se é MiniMax H3.")
        if any(str(f.get_slice(k).get_dtype()).startswith("F8") or "quant_state" in k for k in keys):
            raise ValueError("Use um checkpoint FP16/BF16 ou FP32. Pesos FP8 e quantizados exigem outro carregador.")


def components(repo, subdir, exclude=()):
    from studio_core import weights_root
    from studio_download import generic_repo_folder, repo_ready, prepare_generic_repo
    root = weights_root()
    full = generic_repo_folder(repo, root, subdir=subdir)
    if repo_ready(full):
        return str(full)
    return prepare_generic_repo(repo, root, subdir=subdir + "_parts", exclude_prefixes=exclude)


def minimax_adapter(pipe, path, name):
    # Apenas o transformer recebe a LoRA. O encoder sob Accelerate mantém seus próprios hooks.
    weights, metadata = pipe.lora_state_dict(str(path), local_files_only=True, return_lora_metadata=True)
    if not weights or any(not k.startswith("transformer.") or "lora" not in k for k in weights):
        raise ValueError("Use uma LoRA MiniMax H3 para texto ou quadros, sem a partição de referências.")
    tr = pipe.transformer
    scope = SimpleNamespace(hf_device_map=None, components={"transformer": tr})
    pipe.load_lora_into_transformer(weights, transformer=tr, adapter_name=name,
                                    metadata=metadata, _pipeline=scope)
    if name not in getattr(tr, "peft_config", {}):
        raise ValueError("A LoRA não ativou camadas no transformer MiniMax H3.")


def store_upload(upload):
    import hashlib
    import shutil
    from studio_core import weights_root
    from studio_download import report
    path = Path(upload)
    if path.suffix.lower() != ".safetensors":
        raise ValueError("Escolha um checkpoint .safetensors.")
    with path.open("rb") as src:
        digest = hashlib.sha256()
        for chunk in iter(lambda: src.read(8 * 1024**2), b""):
            report()
            digest.update(chunk)
    dest = Path(weights_root()) / "checkpoints" / (digest.hexdigest() + ".safetensors")
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        part = dest.with_suffix(".part")
        shutil.copyfile(path, part)
        part.replace(dest)
    return str(dest)


def version_words(url, token="", red_token=""):
    """Consulta exclusivamente a versão informada. Não envia arquivos nem o prompt."""
    import requests
    parsed = urlparse(direct_url((url or "").strip()))
    host = (parsed.hostname or "").removeprefix("www.")
    match = re.fullmatch(r"/api/download/models/(\d+)/?", parsed.path)
    if host not in ("civitai.com", "civitai.red") or not match:
        raise ValueError("Informe o download do Civitai ou a página com modelVersionId.")
    key = red_token if host == "civitai.red" else token
    headers = {"Authorization": "Bearer " + key} if key else {}
    response = requests.get(f"https://{host}/api/v1/model-versions/{match.group(1)}",
                            headers=headers, timeout=(5, 12))
    response.raise_for_status()
    data = response.json()
    words = data.get("trainedWords") or []
    if not isinstance(words, list):
        words = [words]
    return ", ".join(dict.fromkeys(w.strip() for w in words if isinstance(w, str) and w.strip())), data.get("baseModel", "")
