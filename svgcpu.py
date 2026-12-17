import re, sys, time, torch
from pathlib import Path
from PIL import Image, ImageOps
from huggingface_hub import snapshot_download
from transformers import AutoModel, AutoTokenizer
torch.set_num_threads(4)
torch.Tensor.cuda = lambda self, *a, **k: self
torch.nn.Module.cuda = lambda self, *a, **k: self
_ac = torch.autocast
class _AC(_ac):
    def __init__(self, device_type='cuda', *a, **k): super().__init__('cpu', *a, **k)
torch.autocast = _AC
torch.cuda.is_available = lambda: False
mp = snapshot_download('baidu/Unlimited-SVG')
import transformers.modeling_utils as _mu
from safetensors.torch import load_file as _lf
_olsd = _mu.load_state_dict
def _lsd(cf, *a, **k):
    return _lf(str(cf)) if str(cf).endswith('.safetensors') else _olsd(cf, *a, **k)
_mu.load_state_dict = _lsd
tok = AutoTokenizer.from_pretrained(mp, trust_remote_code=True)
model = AutoModel.from_pretrained(mp, trust_remote_code=True, use_safetensors=True, torch_dtype=torch.bfloat16, attn_implementation='eager', low_cpu_mem_usage=True).eval()
og = model.generate; CFG = {}
def gen(*a, **k):
    k.pop('temperature', None); k.update(max_new_tokens=6000, no_repeat_ngram_size=0, repetition_penalty=1, **CFG); return og(*a, **k)
model.generate = gen
Path('out').mkdir(exist_ok=True)
for img, T in [(p.split('@')[0], float(p.split('@')[1])) for p in sys.argv[1:]]:
    ImageOps.pad(Image.open(img).convert('RGB'), (2048, 2048), method=Image.Resampling.BICUBIC, color=(127, 127, 127)).save('in.png')
    CFG.clear(); CFG.update(do_sample=T > 0, **({'temperature': T, 'top_p': 0.95} if T > 0 else {}))
    torch.manual_seed(7); t = time.time()
    with torch.inference_mode():
        raw = model.infer(tok, prompt='<image> SVG:', image_file='in.png', output_path='.', base_size=2048, image_size=2048, crop_mode=False, eval_mode=True)
    name = Path(img).stem + f'_t{T}'
    Path(f'out/{name}.txt').write_text(raw); m = re.search(r'<svg\b.*?</svg>', raw, re.DOTALL)
    print(name, 'sec', round(time.time() - t), 'len', len(raw), 'ok', bool(m), flush=True)
    if m: Path(f'out/{name}.svg').write_text(m.group())
