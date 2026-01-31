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

    def signal(self, denaturant, IF, SF, II, SI, IU, SU, deltaG1, m1, deltaG2, m2):
        YF = IF + SF * denaturant
        YI = II + SI * denaturant
        YU = IU + SU * denaturant
        K1val = self.K1(denaturant, deltaG1, m1)
        K2val = self.K2(denaturant, deltaG2, m2)
        K1K2 = K1val * K2val
        denom = 1 + K1val + K1K2
        return (YF + YI * K1val + YU * K1K2) / denom

    def baselines(self, denaturant, signal):
        g = np.asarray(denaturant, dtype=float)
        y = np.asarray(signal, dtype=float)
        
        boolF = (g >= 0.0) & (g <= 2.0)
        boolU = (g > 3.5) & (g <= 6.0)
        gfolded = g[boolF]
        yfolded = y[boolF]
        gunfolded = g[boolU]
        yunfolded = y[boolU]
        print("Folded count:", boolF.sum())
        print("Unfolded count:", boolU.sum())

        coeffF = np.polyfit(gfolded, yfolded, 1)
        SF, IF = coeffF[0], coeffF[1]

        coeffU = np.polyfit(gunfolded, yunfolded, 1)
        SU, IU = coeffU[0], coeffU[1]
        
        print('Folded baseline')
        print('YF = %.3f + %3.f*[D]' %(IF, SF))
        print('Unfolded baseline')
        print('YU = %.3f + %3.f*[D]' %(IU, SU))


        self.baseline_params = {'IF': IF, 'SF': SF,'IU': IU, 'SU': SU}

    
    def thermodynamics(self, denaturant, signal):
        g = np.asarray(denaturant, float)
        y = np.asarray(signal, float)

        II0 = np.mean(y)
        p0 = [5, 30, II0, 1]

        Ymin, Ymax = np.min(y), np.max(y)

        lower = [0, -0, Ymin - 50, -10]
        upper = [ 40,  40, Ymax + 50,  10]

        popt, pcov = curve_fit(self.signalfixedbaselines,g, y,p0=p0,bounds=(lower, upper),maxfev=20000)

        deltaG1, deltaG2, II, SI = popt

        self.thermo_params = {'deltaG1': deltaG1,'m1': self.m1_fixed,'deltaG2': deltaG2,'m2': self.m2_fixed,'II': II,'SI': SI}

        print("\nThermodynamic fit:")
        print("ΔG1 = %.3f kcal/mol" % deltaG1)
        print("ΔG2 = %.3f kcal/mol" % deltaG2)
        print("Intermediate baseline:  YI = %.3f + %.3f*[D]" % (II, SI))
        print("Total ΔG = %.3f kcal/mol" % (deltaG1 + deltaG2))
        

        print("\nThermodynamic fit:")
        print("ΔG1 = %.3f kcal/mol" % deltaG1)
        print("ΔG2 = %.3f kcal/mol" % deltaG2)
        print("Intermediate baseline:  YI = %.3f + %.3f*[D]" % (II, SI))
        print("Total ΔG = %.3f kcal/mol" % (deltaG1 + deltaG2))
        
    def signalfixedbaselines(self, denaturant, deltaG1, deltaG2, II, SI):
        m1 = self.m1_fixed
        m2 = self.m2_fixed
        IF = self.baseline_params['IF']
        SF = self.baseline_params['SF']
        IU = self.baseline_params['IU']
        SU = self.baseline_params['SU']
        return self.signal(denaturant, IF, SF, II, SI, IU, SU, deltaG1, m1, deltaG2, m2)


    def fit(self, denaturant, signal):
        self.baselines(denaturant, signal)
        self.thermodynamics(denaturant, signal)
