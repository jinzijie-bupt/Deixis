import argparse, hashlib, json, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import wording as RW

sys.path.insert(0, str(RW.SP / 'p2e' / 'code'))
import train_negation as E

PD, torch = E.PD, E.torch
AUG_P = 0.7


def augment(D, seed):

    text = np.array([str(t) for t in D['text']], dtype=object)
    idx = []
    alt = two_member_flags(len(text))
    for i in np.nonzero(np.isin(D['bucket'], RW.NEG_BUCKETS))[0]:
        R = RW.rng_for('negaug-train', seed, int(i))
        if R.random() >= AUG_P:
            continue
        text[i] = RW.rewrite(str(text[i]), alt[int(i)], 'train', R)[0]
        idx.append(int(i))
    return dict(D, text=text), idx


def two_member_flags(n):

    alts = []
    for f in E.TRAIN_SHARDS:
        alts += list(np.load(f, allow_pickle=True)['alt'])
    return [None] * (n - len(alts)) + alts


def make_loader(a):
    def load():
        D = E.load_train_e()
        n = two_member_flags(len(D['x']))
        z = np.load(E.TRAIN_SHARDS[0], allow_pickle=True)
        off = len(D['x']) - sum(x is not None for x in n)
        assert str(D['text'][off]) == str(z['text'][0]), 'shard alignment'
        N, idx = augment(D, a.seed)
        n_neg = int(np.isin(D['bucket'], RW.NEG_BUCKETS).sum())
        (Path(a.out) / 'negation_augmentation_TRAIN_DATA.json').write_text(
            json.dumps(
                dict(
                    time_utc=PD.now(),
                    aug_p=AUG_P,
                    seed=a.seed,
                    n_neg_rows=n_neg,
                    n_rewritten=len(idx),
                    wording_sha256=RW.sha(RW.WORDING),
                    rewrite_code_sha256=RW.sha(RW.__file__),
                    code_sha256=RW.sha(__file__),
                    text_sha256=hashlib.sha256('\n'.join(N['text']).encode()).hexdigest(),
                ),
                indent=1,
            )
        )
        return N

    return load


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('cmd', choices=['train'])
    p.add_argument('--model', default=PD.M4B)
    p.add_argument('--out', required=True)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--steps', type=int, default=3000)
    p.add_argument('--warmup', type=int, default=100)
    p.add_argument('--micro', type=int, default=16)
    p.add_argument('--accum', type=int, default=2)
    p.add_argument('--lr', type=float, default=1e-5)
    p.add_argument('--vis_lr_mult', type=float, default=0.2)
    p.add_argument('--bs', type=int, default=32)
    p.add_argument('--limit', type=int, default=0)
    p.add_argument('--opt_gpu', type=int, default=-1)
    p.add_argument('--reserve_gib', type=float, default=0)
    E.ARGS = a = p.parse_args()
    torch.set_num_threads(4)
    PD.load_train = make_loader(a)
    PD.MIX_D = E.MIX_E
    Path(a.out).mkdir(parents=True, exist_ok=True)
    PD.train(a)
