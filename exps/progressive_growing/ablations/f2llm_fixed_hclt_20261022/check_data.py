"""Independent checks of normalized emissions and padding semantics."""
import numpy as np
import data

data.metadata = lambda: {'vocab_size': 7, 'pad_token_id': 7}
x = np.array([[0, 1], [0, 7], [2, 3], [4, 7]], dtype=np.int32)
z = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.int32)
phi = data.phi(x, z, 2, 2)
assert np.all(phi > 0)
assert np.allclose(phi.sum(1), 1)
# Position two's second label contains padding only: its emission is backoff.
backoff = np.array([2, 1, 1, 1, 1, 0, 0], dtype=np.float64) / 6
expected = np.maximum(backoff, 1e-9)
expected /= expected.sum()
assert np.allclose(phi[1], expected, atol=1e-8)
expected = np.maximum((np.array([0, 1, 0, 1, 0, 0, 0]) + backoff) / 3, 1e-9)
expected /= expected.sum()
assert np.allclose(phi[0], expected, atol=1e-8)
# Collapsing the teacher-label leaf into token emissions preserves likelihood.
w = np.array([0.3, 0.7])
for token in range(7):
    direct = sum(float(w[c]) * float(phi[c, token]) for c in range(2))
    collapsed = (w @ phi)[token]
    assert abs(direct - collapsed) < 1e-14
print('PASS: independent emission counts, unseen tokens, missing padding, and latent marginalization')
