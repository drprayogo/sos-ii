# Pin-jointed 2D or 3D truss, linear elastic, direct stiffness method, several load cases.
# Developed by Doddy Prayogo
import numpy as np

class Truss:
    def __init__(self, nodes, members, fixed, loads, E, rho):
        self.X = np.asarray(nodes, float); self.M = np.asarray(members, int)
        n, d = self.X.shape; self.d = d; self.ndof = n * d
        free = np.ones(self.ndof, bool)
        for nd in fixed: free[d * nd:d * nd + d] = False
        self.free = np.where(free)[0]
        v = self.X[self.M[:, 1]] - self.X[self.M[:, 0]]
        self.L = np.linalg.norm(v, axis=1); self.e = v / self.L[:, None]
        nn = np.einsum('mi,mj->mij', self.e, self.e)
        self.k0 = np.block([[nn, -nn], [-nn, nn]])                     # (member, 2d, 2d)
        self.dofs = np.concatenate([d * self.M[:, [0]] + np.arange(d), d * self.M[:, [1]] + np.arange(d)], 1)
        k = 2 * d
        self.rows = np.repeat(self.dofs, k, 1).ravel(); self.cols = np.tile(self.dofs, (1, k)).ravel()
        self.E, self.rho = E, rho
        self.P = np.zeros((len(loads), self.ndof))
        for c, lc in enumerate(loads):
            for nd, *f in lc: self.P[c, d * nd:d * nd + d] += f

    def analyze(self, A):
        ke = (self.E * A / self.L)[:, None, None] * self.k0
        K = np.zeros((self.ndof, self.ndof))
        np.add.at(K, (self.rows, self.cols), ke.ravel())
        U = np.zeros((len(self.P), self.ndof))
        U[:, self.free] = np.linalg.solve(K[np.ix_(self.free, self.free)], self.P[:, self.free].T).T
        u = U[:, self.dofs]                                              # (load case, member, 2d)
        elong = np.einsum('cmi,mi->cm', u[..., self.d:] - u[..., :self.d], self.e)
        return self.E * elong / self.L, U

    def weight(self, A):
        return self.rho * np.sum(A * self.L)
