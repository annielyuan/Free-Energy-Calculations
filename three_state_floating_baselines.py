import numpy as np
from scipy.optimize import curve_fit

class model:
    def __init__(self, temperature=310.15):
        self.R = 0.001987 
        self.T = temperature
        self.RT = self.R * self.T
        self.m1_fixed = 2.03
        self.m2_fixed = 7.18

    def K1(self, denaturant, deltaG1, m1):
        x = -(deltaG1 - m1 * denaturant)/self.RT
        x = np.clip(x, -50, 50)
        return np.exp(x)

    def K2(self, denaturant, deltaG2, m2):
        x = -(deltaG2 - m2 * denaturant)/self.RT
        x = np.clip(x, -50, 50)
        return np.exp(x)

    def signal(self, denaturant, IF, SF, II, SI, IU, SU, deltaG1, deltaG2):
        YF = IF + SF * denaturant
        YI = II + SI * denaturant
        YU = IU + SU * denaturant
        K1val = self.K1(denaturant, deltaG1, self.m1_fixed)
        K2val = self.K2(denaturant, deltaG2, self.m2_fixed)
        K1K2 = K1val * K2val
        denom = 1 + K1val + K1K2
        return (YF + YI * K1val + YU * K1K2) / denom

    def thermodynamics(self, denaturant, signal):
        g = np.asarray(denaturant, float)
        y = np.asarray(signal, float)

        IF0 = y[0]  
        IU0 = y[-1] 
        II0 = np.mean(y) 
        SF0 = 0
        SI0 = 0
        SU0 = 0
        deltaG1_0 = 5
        deltaG2_0 = 30
        p0 = [IF0, SF0, II0, SI0, IU0, SU0, deltaG1_0, deltaG2_0]

        lower = [-np.inf, -np.inf, -np.inf, -np.inf, -np.inf, -10, 0, 0]
        upper = [np.inf, np.inf, np.inf, np.inf, np.inf, 10, 50, 50]

        popt, pcov = curve_fit(self.signal, g, y, p0=p0, bounds=(lower, upper), maxfev=50000)

        IF, SF, II, SI, IU, SU, deltaG1, deltaG2 = popt
        self.thermo_params = {'IF': IF, 'SF': SF, 'II': II, 'SI': SI, 'IU': IU, 'SU': SU,' deltaG1': deltaG1, 'deltaG2': deltaG2,'m1': self.m1_fixed, 'm2': self.m2_fixed}

        print("\nThermodynamic fit (floating baselines):")
        print("Folded baseline:   YF = %.3f + %.3f*[D]" % (IF, SF))
        print("Intermediate baseline: YI = %.3f + %.3f*[D]" % (II, SI))
        print("Unfolded baseline: YU = %.3f + %.3f*[D]" % (IU, SU))
        print("ΔG1 = %.3f kcal/mol" %deltaG1)
        print("ΔG2 = %.3f kcal/mol" %deltaG2)
        print("Total ΔG = %.3f kcal/mol" %(deltaG1 + deltaG2))

    def fit(self, denaturant, signal):
        self.thermodynamics(denaturant, signal)
