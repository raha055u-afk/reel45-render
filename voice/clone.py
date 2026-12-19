# IndicF5 (ungated MIT mirror Aditya02/IndicF5) voice clone: every line x every ref -> out/<line>_<ref>.wav
import json, os, numpy as np, soundfile as sf, torch
from transformers import AutoModel
torch.set_num_threads(os.cpu_count())
J = json.load(open('job.json')); os.makedirs('out', exist_ok=True)
m = AutoModel.from_pretrained('Aditya02/IndicF5', trust_remote_code=True)
m.config.speed = float(os.environ.get('SPEED', '1.0')); print('speed', m.config.speed)
K, N = int(os.environ.get('K', 0)), int(os.environ.get('N', 1))
for lid, txt in J['lines'][K::N]:
    for rid, (rp, rt) in J['refs'].items():
        if os.environ.get('REF') and rid != os.environ['REF']: continue
        a = m(txt, ref_audio_path=rp, ref_text=rt)
        if a.dtype == np.int16: a = a.astype(np.float32) / 32768.0
        sf.write(f'out/{lid}_{rid}.wav', np.asarray(a, np.float32), 24000); print('done', lid, rid, len(a) / 24000, flush=True)
