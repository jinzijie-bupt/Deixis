M32, M64, M128 = (1 << 32) - 1, (1 << 64) - 1, (1 << 128) - 1
PCG_MULT = 0x2360ED051FC65DA44385DF649FCCF645
INIT_A, MULT_A, INIT_B, MULT_B = 0x43B0D7E5, 0x931E8875, 0x8B51F9DD, 0x58F38DED
MIX_MULT_L, MIX_MULT_R, XSHIFT, POOL = 0xCA01F9DD, 0x4973F715, 16, 4


def _u32_words(n):
    out = []
    while True:
        out.append(n & M32)
        n >>= 32
        if not n:
            return out


def seed_sequence_state(seed, n_words64=4):
    """SeedSequence(seed).generate_state(n_words64, uint64)"""
    ent = _u32_words(seed)
    hc = [INIT_A]

    def hashmix(v):
        v = (v ^ hc[0]) & M32
        hc[0] = (hc[0] * MULT_A) & M32
        v = (v * hc[0]) & M32
        return (v ^ (v >> XSHIFT)) & M32

    def mix(x, y):
        r = (MIX_MULT_L * x - MIX_MULT_R * y) & M32
        return (r ^ (r >> XSHIFT)) & M32

    pool = [hashmix(ent[i] if i < len(ent) else 0) for i in range(POOL)]
    for s in range(POOL):
        for d in range(POOL):
            if s != d:
                pool[d] = mix(pool[d], hashmix(pool[s]))
    for s in range(POOL, len(ent)):
        for d in range(POOL):
            pool[d] = mix(pool[d], hashmix(ent[s]))
    h = INIT_B
    w32 = []
    for i in range(2 * n_words64):
        v = pool[i % POOL] ^ h
        h = (h * MULT_B) & M32
        v = (v * h) & M32
        w32.append((v ^ (v >> XSHIFT)) & M32)
    return [w32[2 * i] | (w32[2 * i + 1] << 32) for i in range(n_words64)]


class Generator:
    def __init__(self, seed):
        v = seed_sequence_state(seed, 4)
        initstate, initseq = (v[0] << 64) | v[1], (v[2] << 64) | v[3]
        self.inc = ((initseq << 1) | 1) & M128
        self.state = 0
        self._step()
        self.state = (self.state + initstate) & M128
        self._step()
        self._has32, self._buf32 = False, 0

    def _step(self):
        self.state = (self.state * PCG_MULT + self.inc) & M128

    def next64(self):
        self._step()
        s = self.state
        x = ((s >> 64) ^ s) & M64
        r = s >> 122
        return ((x >> r) | (x << ((-r) & 63))) & M64

    def next32(self):
        if self._has32:
            self._has32 = False
            return self._buf32
        n = self.next64()
        self._has32, self._buf32 = True, n >> 32
        return n & M32

    def _bounded(self, n):
        """uniform integer in [0, n), n < 2**32 (Lemire, as numpy's buffered_bounded_lemire_uint32)"""
        m = self.next32() * n
        left = m & M32
        if left < n:
            thr = ((1 << 32) - n) % n
            while left < thr:
                m = self.next32() * n
                left = m & M32
        return m >> 32

    def integers(self, n, size):
        assert 0 < n < (1 << 32)
        if n == 1:
            return [0] * size
        return [self._bounded(n) for _ in range(size)]

    def choice(self, a, size):
        return [a[i] for i in self.integers(len(a), size)]


def quantile(xs, q):
    s = sorted(xs)
    pos = (len(s) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def state_boot(units, n=10000, seed=0):

    st = sorted({s for s, _ in units})
    si = {s: i for i, s in enumerate(st)}
    ssum = [0.0] * len(st)
    scnt = [0] * len(st)
    for s, d in units:
        ssum[si[s]] += d
        scnt[si[s]] += 1
    g = Generator(seed)
    S = len(st)
    bs = []
    for _ in range(n):
        ix = g.integers(S, S)
        bs.append(sum(ssum[i] for i in ix) / sum(scnt[i] for i in ix))
    return sum(d for _, d in units) / len(units), quantile(bs, 0.025), quantile(bs, 0.975)


def selftest():
    """first draws of numpy.random.default_rng(0): integers(0, 10, 5), integers(0, 37, 3), integers(0, 360, 2)"""
    g = Generator(0)
    got = (g.integers(10, 5), g.integers(37, 3), g.integers(360, 2))
    return got


if __name__ == '__main__':
    print(selftest())
