"""Denoising e VAE reais com dimensões mínimas, pesos aleatórios e embeddings fixos."""
import tempfile, os, sys, logging
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace
root=tempfile.TemporaryDirectory()
os.environ.update(DOLLY_CPU_TEST="1",DOLLY_ROOT=root.name,GRADIO_ANALYTICS_ENABLED="False",HF_HUB_OFFLINE="1")
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from diffusers import WanPipeline,WanImageToVideoPipeline,WanTransformer3DModel,AutoencoderKLWan,FlowMatchEulerDiscreteScheduler
from PIL import Image
import studio_video_pipelines as v

torch.manual_seed(42)
torch.set_num_threads(2)
transformer=WanTransformer3DModel(num_attention_heads=2,attention_head_dim=16,text_dim=32,ffn_dim=64,num_layers=1)
vae=AutoencoderKLWan(base_dim=8,dim_mult=[1,2,4,4],num_res_blocks=1)
def small(name,image):
    cls=WanImageToVideoPipeline if image else WanPipeline
    obj=cls(tokenizer=None,text_encoder=None,transformer=transformer,vae=vae,
            scheduler=FlowMatchEulerDiscreteScheduler(),expand_timesteps=True)
    embeds=torch.zeros(1,8,32)
    obj.encode_prompt=lambda *a,**kw:(embeds,None)
    return obj

try:
    photo=Path(root.name)/"reference.png"
    Image.new("RGB",(64,64),"green").save(photo)
    with patch.object(v.VIDEO_ENGINE,"load_model",small),patch.object(torch.cuda,"reset_peak_memory_stats"),patch.object(torch.cuda,"synchronize"),patch.object(v,"spec",return_value=(64,64,5,2,24)):
        for path in (None,str(photo)):
            items=list(v.run(v.WAN,None,path,"test","Prévia · 1 s","Horizontal",42,1,"","Recorte central","Livre",2,"single","",0,None,0,None,0,SimpleNamespace(session_hash="local"),lambda *a,**kw:None))
            with v.io.get_reader(items[-1][0]) as reader:
                assert reader.count_frames()==5
            print("OK",v.history[-1]["modo"],v.history[-1]["quadros"])
finally:
    logging.shutdown()
    root.cleanup()
