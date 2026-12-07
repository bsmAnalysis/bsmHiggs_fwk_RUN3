import uproot
import awkward as ak
import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# Input ROOT files
# ============================================================

files = {"M12": "ZH-ZToAll-HToAATo4B_Par-M-12_0.root", "M15": "ZH-ZToAll-HToAATo4B_Par-M-15_2.root", "M25": "ZH-ZToAll-HToAATo4B_Par-M-25_5.root", "M30": "ZH-ZToAll-HToAATo4B_Par-M-30_6.root", "M40": "ZH-ZToAll-HToAATo4B_Par-M-40_3.root", "M60": "ZH-ZToAll-HToAATo4B_Par-M-60_1.root", "TTbar": "TTto2L2Nu_2024_1.root"}
labels = {"M12": r"$m_A = 12$ GeV", "M15": r"$m_A = 15$ GeV", "M25": r"$m_A = 25$ GeV", "M30": r"$m_A = 30$ GeV", "M40": r"$m_A = 40$ GeV", "M60": r"$m_A = 60$ GeV", "TTbar": r"$t\bar{t}$ dilepton"}

# ============================================================
# Read FatJet branches
# ============================================================

samples = {}

for name, filename in files.items() :
    with uproot.open(filename) as f :
        tree = f["Events"]
        arrays = tree.arrays(["nFatJet", "FatJet_pt", "FatJet_eta", "FatJet_phi", "FatJet_mass"], library = "ak")

    # Event-level FatJet multiplicity
    FatJetsMultiplicity = ak.to_numpy(arrays["nFatJet"])

    # Convert jagged FatJet arrays into one-dimensional arrays
    FatJetsPt = ak.to_numpy(ak.flatten(arrays["FatJet_pt"]))
    FatJetsEta = ak.to_numpy(ak.flatten(arrays["FatJet_eta"]))
    FatJetsPhi = ak.to_numpy(ak.flatten(arrays["FatJet_phi"]))
    FatJetsMass = ak.to_numpy(ak.flatten(arrays["FatJet_mass"]))

    # ========================================================
    # Calculate FatJet energy
    # p = pT*cosh(eta)
    # E = sqrt(p^2 + m^2)
    # ========================================================

    FatJetsEnergy = np.sqrt((FatJetsPt * np.cosh(FatJetsEta))**2 + FatJetsMass**2)

    samples[name] = {"Multiplicity": FatJetsMultiplicity, "Pt": FatJetsPt, "Energy": FatJetsEnergy, "Mass": FatJetsMass, "Eta": FatJetsEta, "Phi": FatJetsPhi}

# ============================================================
# General plotting function
# ============================================================

def MakePlot(variable, bins, xlabel, output) :
    plt.figure(figsize=(7,5))
    for name in ["M12", "M15", "M25", "M30", "M40", "M60", "TTbar"] :
        values = samples[name][variable]
        plt.hist(values, bins=bins, histtype = "step", linewidth=2.0, label=labels[name])
    plt.xlabel(xlabel)
    plt.yscale("log")
    plt.ylabel("Events")
    plt.legend()
    plt.grid(alpha=0.2)
    plt.tight_layout()
    plt.savefig(output + ".pdf")
    plt.close()
    print(f"Saved {output}.pdf")


MaxMultiplicity = max(np.max(samples["M12"]["Multiplicity"]), np.max(samples["M15"]["Multiplicity"]), np.max(samples["M25"]["Multiplicity"]), np.max(samples["M30"]["Multiplicity"]), np.max(samples["M40"]["Multiplicity"]), np.max(samples["M60"]["Multiplicity"]), np.max(samples["TTbar"]["Multiplicity"]))
MultiplicityBins = np.arange(-0.5,MaxMultiplicity+1.5,1)

# ============================================================
# 1. FatJet multiplicity
# ============================================================
# ============================================================
# 2. FatJet pT
# ============================================================
# ============================================================
# 3. FatJet energy
# ============================================================
# ============================================================
# 4. FatJet mass
# ============================================================
# ============================================================
# 5. FatJet eta
# ============================================================
# ============================================================
# 6. FatJet phi
# ============================================================

MakePlot("Multiplicity", MultiplicityBins, "FatJets Multiplicity", "FatJetsMultiplicity")
MakePlot("Pt", np.linspace(0,1000,51), r"FatJet $p_T$ [GeV]", "FatJetsPt")
MakePlot("Energy", np.linspace(0,1500,61), r"FatJet energy [GeV]", "FatJetsEnergy")
MakePlot("Mass", np.linspace(0,300,61), r"FatJet mass [GeV]", "FatJetsMass")
MakePlot("Eta", np.linspace(-3,3,61), r"FatJet $\eta$", "FatJetsEta")
MakePlot("Phi", np.linspace(-np.pi,np.pi,65), r"FatJet $\phi$", "FatJetsPhi")

print("Plots for all the FatJets of the samples with Mass = 12, 15, 25, 30, 40, 60 GeV")
