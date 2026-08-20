/**
 * E[# mutations at a site on a branch of length `branchLength`, given the state
 * at both ends of the branch is `state`] — i.e. 2x the expected number of
 * round-trip (X->Y->X) pairs, since MutationBranchOperator/MutationClassOperator
 * only ever add/remove matched pairs.
 */
static double expectedMutationsGivenSameState(SubstitutionModel substModel, double branchLength, int state) {
    final int stateCount = 4;
    final double EPS = 1e-8;

    EigenDecomposition eigen = substModel.getEigenDecomposition(null);
    double[] E = eigen.getEigenValues();
    double[] V = eigen.getEigenVectors();
    double[] Vinv = eigen.getInverseEigenVectors();

    // Q[i][j] = sum_k V[i,k] * E[k] * Vinv[k,j]
    double[][] Q = new double[stateCount][stateCount];
    for (int i = 0; i < stateCount; i++) {
        for (int j = 0; j < stateCount; j++) {
            double sum = 0.0;
            for (int k = 0; k < stateCount; k++) {
                sum += V[i * stateCount + k] * E[k] * Vinv[k * stateCount + j];
            }
            Q[i][j] = sum;
        }
    }

    // Q0 = Q with diagonal zeroed -- only real jumps get counted
    double[][] Q0 = new double[stateCount][stateCount];
    for (int i = 0; i < stateCount; i++) {
        for (int j = 0; j < stateCount; j++) {
            Q0[i][j] = (i == j) ? 0.0 : Q[i][j];
        }
    }

    // B = Vinv * Q0 * V  (Q0 expressed in the eigenbasis)
    double[][] B = new double[stateCount][stateCount];
    for (int k = 0; k < stateCount; k++) {
        for (int l = 0
        }
    }

    // divided-difference matrix G(t)
    double[][] G = new double[stateCount][stateCount];
    double[] expEt = new double[stateCount];
    for (int k = 0; k < stateCount; k++) {
        expEt[k] = Math.exp(branchLength * E[k]);
    }
    for (int k = 0; k < stateCount; k++) {
        for (int l = 0; l < stateCount; l++) {
            if (Math.abs(E[k] - E[l]) < EPS) {
                G[k][l] = branchLength * expEt[k];
            } else {
                G[k][l] = (expEt[k] - expEt[l]) / (E[k] - E[l]);
            }
        }
    }

    // H = B (elementwise*) G,  M = V * H * Vinv,  P = V * diag(expEt) * Vinv
    double Mii = 0.0;
    double Pii = 0.0;
    for (int k = 0; k < stateCount; k++) {
        for (int l = 0; l < stateCount; l++) {
            double H_kl = B[k][l] * G[k][l];
            Mii += V[state * stateCount + k] * H_kl * Vinv[l * stateCount + state];
        }
        Pii += V[state * stateCount + k] * expEt[k] * Vinv[k * stateCount + state];
    }

    return Mii / Pii;
}