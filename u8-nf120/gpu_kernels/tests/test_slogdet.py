import numpy as np
import cupy as cp
import pytest
from hubkern import batched_slogdet


@pytest.mark.parametrize("n", [1, 2, 7, 16, 24, 32])
@pytest.mark.parametrize("dt", [np.float64, np.float32])
def test_batched_slogdet(n, dt):
    rng = np.random.default_rng(n)
    A = rng.standard_normal((3, 1000, n, n)).astype(dt)
    s_ref, l_ref = np.linalg.slogdet(A.astype(np.float64))
    s, l = batched_slogdet(cp.asarray(A))
    np.testing.assert_array_equal(cp.asnumpy(s), s_ref)
    np.testing.assert_allclose(cp.asnumpy(l), l_ref, rtol=1e-9, atol=1e-9)


def test_singular():
    A = np.ones((4, 5, 5))
    s, l = batched_slogdet(cp.asarray(A))
    assert (cp.asnumpy(s) == 0).all() and np.isneginf(cp.asnumpy(l)).all()


def test_jax_dlpack():
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    A = jax.random.normal(jax.random.PRNGKey(0), (512, 12, 12), dtype=jnp.float32)
    s, l = batched_slogdet(A)
    s_ref, l_ref = np.linalg.slogdet(np.asarray(A, dtype=np.float64))
    np.testing.assert_array_equal(cp.asnumpy(s), s_ref)
    np.testing.assert_allclose(cp.asnumpy(l), l_ref, rtol=1e-6, atol=1e-6)


def test_empty_matrices():
    s, l = batched_slogdet(cp.zeros((3, 0, 0)))
    np.testing.assert_array_equal(cp.asnumpy(s), np.ones(3))
    np.testing.assert_array_equal(cp.asnumpy(l), np.zeros(3))
