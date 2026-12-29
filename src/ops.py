import jax
import jax.numpy as jnp
import jax.random as jrd

def SiLU(x):
    return x / (1 + jnp.exp(-x))


def SwiGLU(x, Wup, Wdown, Wgate):
    return (SiLU(x @ Wgate) * (x @ Wup)) @ Wdown


def SwiGLUbackward(x, Wup, Wdown, Wgate):
    Xg, Xu = (x @ Wgate, x @ Wup)
    siluxg = SiLU(Xg)
    return ((siluxg * Xu) @ Wdown, Xg, Xu, siluxg)


def Sigmoid(x):
    return 1 / (1 + jnp.exp(-x))


def VJPSwiGLU(x, Wup, TWdown, Wgate, y):
    Xu = x @ Wup
    Xg = x @ Wgate
    Siluxg = SiLU(Xg)
    Silupxg = Siluxg + Sigmoid(Xg) * (1 - Siluxg)
    SilupxgXu = Xu * Silupxg
    TWdy = y @ TWdown

    hup = jnp.outer(x, Siluxg * TWdy)
    #htdown = jnp.outer(Siluxg * Xu, y)
    htdown = jnp.outer(y, Siluxg * Xu)
    hgate = jnp.outer(x, SilupxgXu * TWdy)
    hx = (Siluxg * TWdy) @ jnp.transpose(Wup) + (SilupxgXu * TWdy) @ jnp.transpose(Wgate)

    return (hx, hup, htdown, hgate)


def RMSNorm(x, g, e=1e-6):
    return g * x / jnp.sqrt(jnp.dot(x, x) / x.size + e)


def VJPRMSNorm(x, g, y, e=1e-6):

    L = jnp.sqrt(jnp.dot(x, x) / x.size + e)
    xbarre = x / L
    hg = y * xbarre
    hx = g * y / L - jnp.dot(g, hg) * xbarre / (x.size * L)
    return (hx, hg)


def Rotation(vec, cos, sin):
    return jnp.array([[cos, -sin], [sin, cos]]) @ vec


def RoPE(vec, L):
    vec1 = vec.reshape(-1, 2)
    funv = jax.vmap(Rotation, in_axes=(0, 0, 0))
    A = funv(vec1, L[::2], L[1::2])
    return A.reshape(-1)


def VJPRoPE(y, L):
    vec1 = y.reshape(-1, 2)
    funv = jax.vmap(Rotation, in_axes=(0, 0, 0))
    A = funv(vec1, L[::2], -L[1::2])
    return A.reshape(-1)


def Softmax(vec):
    L = jnp.exp(vec - jnp.max(vec))  # to avoid overflow
    return L / jnp.sum(L)


def VJPSoftmax(a, y):
    # a here is already the softmaxed version of the real original input vector
    # a=Softmax(vec)
    r = a * (y - jnp.dot(a, y))
    return r


def AttentionHead(X, Wq, Wk, Wv, Wo, Wrot, gq, gk, Mask, c=30):
    # X de taille (M,D) donc chaque ligne represente un token !!!
    # Wrot de taille (M,d) pour les sin et cos
    RMSnormFam = jax.vmap(RMSNorm, in_axes=(0, None))
    Softmaxline = jax.vmap(Softmax)
    RoPEfam = jax.vmap(RoPE)
    Qtild = RMSnormFam(X @ Wq, gq)
    Ktild = RMSnormFam(X @ Wk, gk)
    Q = RoPEfam(Qtild, Wrot)
    K = RoPEfam(Ktild, Wrot)
    V = X @ Wv
    S = Q @ jnp.transpose(K) / jnp.sqrt(Q.shape[1])
    L = c * jnp.tanh(S / c) + Mask
    Z = Softmaxline(L) @ V
    Y = Z @ Wo
    return Y


def AttentionHeadtraining(X, Wq, Wk, Wv, Wo, Wrot, gq, gk, Mask, c=30):
    # X de taille (M,D) donc chaque ligne represente un token !!!
    # Wrot de taille (M,d) pour les sin et cos
    RMSnormFam = jax.vmap(RMSNorm, in_axes=(0, None))
    Softmaxline = jax.vmap(Softmax)
    RoPEfam = jax.vmap(RoPE)
    Qtild0, Ktild0 = (X @ Wq, X @ Wk)
    Qtild = RMSnormFam(X @ Wq, gq)
    Ktild = RMSnormFam(X @ Wk, gk)
    Q = RoPEfam(Qtild, Wrot)
    K = RoPEfam(Ktild, Wrot)
    V = X @ Wv
    S = Q @ jnp.transpose(K) / jnp.sqrt(Q.shape[1])
    tanhSc = jnp.tanh(S / c)
    L = c * tanhSc + Mask
    A = Softmaxline(L)
    Z = A @ V
    Y = Z @ Wo
    return (Y, Qtild0, Ktild0, Q, K, V, tanhSc, A, Z)


def VJPAttentionHead(
    X, Wq, Wk, Wv, Wo, Wrot, gq, gk, Qtild0, Ktild0, Q, K, V, tanhSc, A, Z, Y):

    hWo = jnp.transpose(Z) @ Y
    hZ = Y @ jnp.transpose(Wo)
    hV = jnp.transpose(A) @ hZ
    hWv = jnp.transpose(X) @ hV
    hX1 = hV @ jnp.transpose(Wv)  # premier diff de X qui vient du X@Wv de la fin
    VJPSoftmaxline = jax.vmap(VJPSoftmax, in_axes=(0, 0))
    hL = VJPSoftmaxline(A, hZ @ jnp.transpose(V))
    hS = (hL * (1 - tanhSc**2))  # no need to reaply the mask since the vjpsoftmax already takes the softmaxed one making zeros all the -inf
    hQ = hS @ K / jnp.sqrt(Q.shape[1])
    hK = jnp.transpose(hS) @ Q / jnp.sqrt(Q.shape[1])
    VJPRoPEFam = jax.vmap(VJPRoPE, in_axes=(0, 0))
    hQtild = VJPRoPEFam(hQ, Wrot)
    hKtild = VJPRoPEFam(hK, Wrot)
    VJPRMSNormFam = jax.vmap(VJPRMSNorm, in_axes=(0, None, 0))
    hQ0, LhgQ = VJPRMSNormFam(Qtild0, gq, hQtild)
    hK0, LhgK = VJPRMSNormFam(Ktild0, gk, hKtild)
    hgQ = jnp.sum(LhgQ, axis=0)
    hgK = jnp.sum(LhgK, axis=0)
    hX2 = hQ0 @ jnp.transpose(Wq)
    hX3 = hK0 @ jnp.transpose(Wk)
    hWq = jnp.transpose(X) @ hQ0
    hWk = jnp.transpose(X) @ hK0
    hX = hX1 + hX2 + hX3
    return (hX, hWq, hWk, hWv, hWo, hgQ, hgK)

