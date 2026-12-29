import io, os, struct, sys

proto_in = sys.stdin.buffer
proto_out = os.fdopen(os.dup(1), 'wb')
os.dup2(2, 1)
sys.stdout = sys.stderr

import numpy as np


def read_exact(n):
    buf = b''
    while len(buf) < n:
        chunk = proto_in.read(n - len(buf))
        if not chunk:
            return None
        buf += chunk
    return buf


def send(obj):
    bio = io.BytesIO()
    np.savez(bio, **obj)
    data = bio.getvalue()
    proto_out.write(struct.pack('>I', len(data)) + data)
    proto_out.flush()


def loop(handle):
    while True:
        h = read_exact(4)
        if h is None:
            break
        req = np.load(io.BytesIO(read_exact(struct.unpack('>I', h)[0])), allow_pickle=False)
        if 'quit' in req.files:
            break
        send(handle(req))


def xvla2(model_dir, frac):
    import torch
    from PIL import Image
    from transformers import AutoModel, AutoProcessor

    torch.cuda.set_per_process_memory_fraction(frac, 0)
    model = (
        AutoModel.from_pretrained(
            model_dir,
            trust_remote_code=True,
            local_files_only=True,
            torch_dtype=torch.float32,
            attn_implementation='eager',
        )
        .cuda()
        .eval()
    )
    processor = AutoProcessor.from_pretrained(model_dir, trust_remote_code=True, local_files_only=True)
    dev = next(model.parameters()).device
    send({'ready': np.array(1)})

    def handle(req):
        seed = int(req['seed'])
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        n = int(req['n_images'])
        inputs = processor([Image.fromarray(req[f'img{i}']) for i in range(n)], str(req['instruction']))
        inputs = {k: (v.to(dev, torch.float32) if v.is_floating_point() else v.to(dev)) for k, v in inputs.items()}
        inputs['proprio'] = torch.as_tensor(req['proprio'], dtype=torch.float32, device=dev)[None]
        inputs['domain_id'] = torch.tensor([int(req['domain_id'])], dtype=torch.long, device=dev)
        with torch.inference_mode():
            act = model.generate_actions(**inputs, steps=int(req['steps'])).squeeze(0).float().cpu().numpy()
        return {'action': act.astype(np.float32)}

    loop(handle)


def pointer(ckpt):
    import train_pointer as PD
    import torch
    from PIL import Image

    torch.set_num_threads(4)
    proc, model = PD.load(ckpt)
    model.eval()
    send({'ready': np.array(1)})

    def handle(req):
        im = Image.fromarray(req['image']).convert('RGB').resize((PD.RES, PD.RES), Image.BICUBIC)
        pts, raw = PD.infer(proc, model, [im], [str(req['text'])], [str(req['role'])])
        return {'xy256': np.array(pts[0], np.float64), 'raw': np.array(raw[0])}

    loop(handle)


def pi05(checkpoint, frac):
    import pi05_transforms as T
    import torch

    torch.cuda.set_per_process_memory_fraction(frac, 0)
    policy = T.load_policy(checkpoint)
    send({'ready': np.array(1)})

    def handle(req):
        obs = {
            'observation/image': req['image'],
            'observation/second_image': req['second_image'],
            'observation/wrist_image': req['wrist_image'],
            'observation/state': np.asarray(req['state'], np.float32),
            'prompt': str(req['prompt']),
        }
        with torch.no_grad():
            actions = policy.infer(obs, noise=T.flow_noise(int(req['seed'])))['actions']
        return {'action': np.asarray(actions, np.float32)}

    loop(handle)


if __name__ == '__main__':
    mode = sys.argv[1]
    if mode == 'xvla2':
        xvla2(sys.argv[2], float(sys.argv[3]))
    elif mode == 'pointer':
        pointer(sys.argv[2])
    elif mode == 'pi05':
        pi05(sys.argv[2], float(sys.argv[3]))
    else:
        raise SystemExit(mode)
