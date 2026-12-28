# Test of the AdaptiveCG model (needs pyGrained >= 1.0.11): bonds and native contacts, for the two mappings (kmeans,
# neuralGas) and the two interaction models (distance, alphaCarbonProjection), against an independent calculation
# from the pdb file. System: two copies of GFP (1EMA) in contact, written by this script in a temporary folder.
#     python test_adaptiveCG.py          (exit code 0 = passed)
import os, sys, tempfile, warnings, logging
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
warnings.filterwarnings("ignore")
from VLMP.components.models.AdaptiveCG import AdaptiveCG
logging.disable(logging.CRITICAL)

RESOLUTION = 60   # atoms per bead
MASS = {"C":12.011,"N":14.007,"O":15.999,"S":32.06}

########################## 1. DIMER: 1EMA AND A COPY ROTATED BY 180 DEG AND MOVED UNTIL THE CLOSEST ATOMS ARE AT 3 A
here  = os.path.dirname(os.path.abspath(__file__))
lines = [l for l in open(os.path.join(here,"../../Examples/prot_idp/1ema.pdb")) if l.startswith("ATOM") and l[16] in " A"]
xA    = np.array([[float(l[30:38]),float(l[38:46]),float(l[46:54])] for l in lines])
xA   -= xA.mean(axis=0)
shift = 0.0
while cKDTree(xA).query(xA*[-1,-1,1]+[shift,0,0])[0].min() < 3.0: shift += 0.25
xB    = xA*[-1,-1,1]+[shift,0,0]

pdb = os.path.join(tempfile.mkdtemp(),"dimer.pdb")
with open(pdb,"w") as f:
    n = 0
    for chain,x in (("A",xA),("B",xB)):
        for l,p in zip(lines,x):
            n += 1
            f.write(f"ATOM  {n:5d}{l[11:21]}{chain}{l[22:30]}{p[0]:8.3f}{p[1]:8.3f}{p[2]:8.3f}{l[54:].rstrip()}\n")
        n += 1
        f.write(f"TER   {n:5d}\n")
    f.write("END\n")
xA,xB = np.round(xA,3),np.round(xB,3)
isCA  = np.array([l[12:16].strip()=="CA" for l in lines])
mass  = np.array([MASS[l[12:16].strip()[0]] for l in lines])

########################## 2. COMPARISON
class Types:                                  # the model only adds its types here
    def addType(self,**k): pass

nFail = 0
def check(ok,text):
    global nFail
    if not ok: nFail += 1
    print(("ok    " if ok else "FAIL  ")+text)

mappings  = {"kmeans":   {"name":"kmeans"},
             "neuralGas":{"name":"neuralGas","parameters":{"steps":5000}}}
distance  = ({"name":"distance","parameters":{"enmCut":15.0,"K":2.0}},
             {"name":"distance","parameters":{"ncCut":18.0,"epsilon":1.5,"D":1.2,"eps0":0.7}})
projected = ({"name":"alphaCarbonProjection","parameters":{"caCut":10.0,"K0":4.0,"n0":30,"alpha":1.5,"nMin":3}},
             {"name":"alphaCarbonProjection","parameters":{"caCut":12.0,"E0":3.0,"n0":10,"beta":0.5,"nMin":2,"D":1.2}})

for mapName,mapping in mappings.items():
    for interactions in (distance,projected):
        kind  = interactions[0]["name"]
        label = f"{mapName:9s} {kind:21s}"
        model = AdaptiveCG("test",units=None,types=Types(),ensemble=None,PDB=pdb,resolution=RESOLUTION,centerInput=False,
                           mapping=mapping,bondsModel=interactions[0],nativeContactsModel=interactions[1])
        ff    = model.getForceField()
        R     = np.array([d[1] for d in model.getState()["data"]],dtype=float)
        chain = np.array([d[3] for d in model.getStructure()["data"]])
        nBead = int(len(lines)/RESOLUTION)+1

        # Atoms -> beads. Voronoi cells of the beads (kmeans: a bead is the centre of mass of its own cell).
        # neuralGas: the cells are those of the positions before moving the beads to the centres of mass. They are not
        # in the output, so they are generated again with pyGrained's function (the only part not independent).
        check(len(R)==2*nBead and list(chain)==[0]*nBead+[1]*nBead, f"{label} {len(R)} beads, {nBead} per chain")
        if mapName=="kmeans":
            aA  = cdist(xA,R[:nBead]).argmin(axis=1)
            com = np.array([np.average(xA[aA==b],axis=0,weights=mass[aA==b]) for b in range(nBead)])
            check(np.abs(com-R[:nBead]).max()<2e-2, f"{label} beads = centres of mass of their cells")
        else:
            gen = AdaptiveCG.__init__.__globals__["proteinModel"].AdaptiveCG._mappingNeuralGas
            class Log:
                logger = logging.getLogger("x")
            c   = gen(Log(),xA,mass,RESOLUTION,1,0,5000,0.3,0.05,0.2,0.01)
            aA  = cdist(xA,c).argmin(axis=1)
            com = np.array([np.average(xA[aA==b],axis=0,weights=mass[aA==b]) for b in range(nBead)])
            check(np.abs(com-R[:nBead]).max()<2e-2, f"{label} beads = centres of mass of their cells")
        check(np.abs(R[:nBead]*[-1,-1,1]+[shift,0,0]-R[nBead:]).max()<2e-2, f"{label} chain B = chain A rotated and moved")

        # Expected interactions {(i,j):strength}
        bond,contact = {},{}
        if kind=="distance":
            for i in range(2*nBead):
                for j in range(i+1,2*nBead):
                    r = np.linalg.norm(R[i]-R[j])
                    if chain[i]==chain[j] and r<=15.0: bond[i,j]    = 2.0
                    if chain[i]!=chain[j] and r<=18.0: contact[i,j] = 1.5
        else:
            ca,bead,ch = np.vstack([xA[isCA],xB[isCA]]),np.concatenate([aA[isCA],aA[isCA]+nBead]),np.repeat([0,1],isCA.sum())
            d = cdist(ca,ca)
            nB,nC = {},{}
            for a in range(len(ca)):
                for b in range(a+1,len(ca)):
                    if bead[a]==bead[b]: continue
                    pair = (min(bead[a],bead[b]),max(bead[a],bead[b]))
                    if ch[a]==ch[b] and d[a,b]<=10.0: nB[pair] = nB.get(pair,0)+1
                    if ch[a]!=ch[b] and d[a,b]<=12.0: nC[pair] = nC.get(pair,0)+1
            bond    = {p:4.0*(n/30)**1.5 for p,n in nB.items() if n>=3}
            contact = {p:3.0*(n/10)**0.5 for p,n in nC.items() if n>=2}

        # Model
        for name,expected in (("bonds",bond),("nativeContacts",contact)):
            e   = ff[name]
            L   = e["labels"]
            got = {}
            for row in e["data"]:
                v = dict(zip(L,row)); v.update(e["parameters"])
                got[v["id_i"],v["id_j"]] = v
            same = set(got)==set(expected) and len(got)==len(e["data"]) and len(got)>0
            check(same, f"{label} {name}: {len(got)} pairs, expected {len(expected)}")
            if not same: continue
            k = "K" if name=="bonds" else "E"
            check(all(abs(got[p][k]-expected[p])<1e-9 for p in got) and
                  all(abs(got[p]["r0"]-np.linalg.norm(R[p[0]]-R[p[1]]))<1e-3 for p in got), f"{label} {name}: strength and r0")
        check(ff["bonds"]["type"]==["Bond2","HarmonicCommon_K" if kind=="distance" else "Harmonic"] and
              ff["nativeContacts"]["type"]==["Bond2","MorseWCACommon_eps0"] and
              ff["nativeContacts"]["parameters"]["eps0"]==(0.7 if kind=="distance" else 1.0) and
              all(row[4]==1.2 for row in ff["nativeContacts"]["data"]), f"{label} potentials, D and eps0")
        excl = {i:set() for i in range(2*nBead)}
        for i,j in list(bond)+list(contact): excl[i].add(j); excl[j].add(i)
        check({i:set(l) for i,l in ff["nl"]["data"]}==excl, f"{label} exclusions = bonds + native contacts")

print("ALL PASSED" if nFail==0 else f"{nFail} FAILED")
sys.exit(nFail>0)
