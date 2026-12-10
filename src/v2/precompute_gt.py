"""Precompute and cache exact ground truth for every stream state. argv: --nq N (0 = all)."""
import sys, os, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import core
ap = argparse.ArgumentParser(); ap.add_argument("--nq", type=int, default=0)
ap.add_argument("--L", type=int, default=5000000); ap.add_argument("--step", type=int, default=250000)
a = ap.parse_args()
base = core.read_fbin("data/t3/msturing-10M-clustered.fbin"); q = core.read_fbin("data/t3/queries_10K.fbin")
if a.nq: q = q[:a.nq]
st = core.Stream(base, q, a.L, a.step, "msturing")
for i in range(st.n_states):
    st.gt(i); print("gt", i, flush=True)
print("DONE", flush=True)
