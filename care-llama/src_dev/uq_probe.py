"""UQProbeGate: wraps any gate; per sequence it accumulates, over every injection point and every counted token,
  H  = normalised router entropy  -(1/log N) sum p log p            (Eq.6 H-bar)
  D  = admitted-expert disagreement (exact, Gram) over the set the inner gate actually admitted   (Eq.6 D-bar)
and returns the inner gate's output unchanged. `row_mask` [B,T] (bool) selects which tokens count (e.g. prompt tokens only);
if None, state.token_mask is used. exclude_pos0 drops the attention-sink token. D=0 when fewer than 2 experts are admitted."""
import math, torch
from gates import CAREGate

class UQProbeGate:
    def __init__(self, inner, exclude_pos0=False):
        self.inner, self.exclude_pos0, self.row_mask = inner, exclude_pos0, None
        self.name = "uq(" + getattr(inner, "name", "gate") + ")"; self._dis = CAREGate(0.9); self.clear()

    def clear(self): self.sH = self.sD = self.n = self.sH0 = self.sD0 = self.n0 = None

    @torch.no_grad()
    def __call__(self, probs, layer, z):
        w, k = self.inner(probs, layer, z)
        m = self.row_mask if self.row_mask is not None else layer.state.token_mask
        m = torch.ones(probs.shape[:-1], dtype=torch.bool, device=probs.device) if m is None else m.bool().to(probs.device)
        if self.exclude_pos0: m = m.clone(); m[:, 0] = False
        N = probs.shape[-1]; pf = probs.float()
        H = -(pf.clamp_min(1e-12).log() * pf).sum(-1) / math.log(N)
        D = self._dis.disagreement(layer, z, w.float())
        m0 = m.clone(); m0[:, 0] = False                            # same tokens minus the attention-sink position
        acc = []
        for mm in (m, m0):
            mf = mm.float(); acc.append(((H * mf).sum(1), (D * mf).sum(1), mf.sum(1)))
        if self.sH is None: (self.sH, self.sD, self.n), (self.sH0, self.sD0, self.n0) = acc
        else:
            self.sH, self.sD, self.n = self.sH + acc[0][0], self.sD + acc[0][1], self.n + acc[0][2]
            self.sH0, self.sD0, self.n0 = self.sH0 + acc[1][0], self.sD0 + acc[1][1], self.n0 + acc[1][2]
        return w, k

    @staticmethod
    def _rows(sH, sD, n):
        bad = n == 0; n = n.clamp_min(1); H, D = sH / n, sD / n; H[bad] = float("nan"); D[bad] = float("nan"); return H.cpu(), D.cpu()

    def rows(self):
        """Per-sequence (H-bar, D-bar), averaged over modules x counted tokens. NaN for rows with no counted token."""
        return self._rows(self.sH, self.sD, self.n)

    def rows_np0(self):
        """Same, with position 0 (attention sink) excluded from the average."""
        return self._rows(self.sH0, self.sD0, self.n0)
