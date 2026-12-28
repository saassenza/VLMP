from VLMP.components.models import modelBase

import numpy as np
import icosphere

class ICOSPHERE(modelBase):
    """
    {"author": "Pablo Ibáñez-Freire",
     "description":
     "ICOSPHERE model for creating spherical structures based on icosahedron subdivision.
      This model generates a highly uniform spherical distribution of particles, which is
      particularly useful for simulating spherical objects or creating starting configurations
      for various spherical systems.
      <p>
      The model uses the icosphere algorithm, which starts with a regular icosahedron and
      repeatedly subdivides its faces to create a more refined spherical approximation.
      This approach ensures a nearly uniform distribution of vertices on the sphere's surface.
      <p>
      Key features of the model include:
      <p>
      - Adjustable resolution through subdivision levels
      <p>
      - Customizable particle properties (name, mass, radius, charge)
      <p>
      - Ability to add bonds between neighboring vertices
      <p>
      - Optional steric interactions between particles
      <p>",
     "parameters":{
        "particleName":{"description":"Name identifier for the particles.",
                        "type":"str",
                        "default":"A"},
        "particleMass":{"description":"Mass of each particle.",
                        "type":"float",
                        "default":1.0},
        "particleRadius":{"description":"Radius of each particle.",
                          "type":"float",
                          "default":1.0},
        "particleCharge":{"description":"Charge of each particle.",
                          "type":"float",
                          "default":0.0},
        "position":{"description":"Center position of the icosphere.",
                    "type":"list of float",
                    "default":[0.0, 0.0, 0.0]},
        "resolution":{"description":"Subdivision level for icosphere.",
                      "type":"int",
                      "default":1},
        "radius":{"description":"Radius of the icosphere.",
                  "type":"float",
                  "default":1.0},
        "Kb":{"description":"Spring constant for bonds between neighboring vertices.",
             "type":"float",
             "default":null},
        "Kd":{"description":"Spring constant for dihedral angles (if applicable).",
              "type":"float",
              "default":0.0},
        "steric":{"description":"Whether to include steric interactions between particles.",
                  "type":"bool",
                  "default":false}
     },
     "example":"
         {
            \"type\":\"ICOSPHERE\",
            \"parameters\":{
                \"resolution\":3,
                \"radius\":10.0,
                \"particleName\":\"S\",
                \"particleRadius\":0.5,
                \"K\":100.0,
                \"steric\":true
            }
         }
        "
    }
    """

    availableParameters = {"particleName",
                           "particleMass","particleRadius","particleCharge",
                           "position",
                           "resolution",
                           "radius",
                           "Kb",
                           "Kd",
                           "steric"}
    requiredParameters  = {"particleName"}
    definedSelections   = set()

    def __generateBonds(self,faces):

        bonds = set()
        for face in faces:
            bonds.add(tuple(sorted([int(face[0]),int(face[1])])))
            bonds.add(tuple(sorted([int(face[1]),int(face[2])])))
            bonds.add(tuple(sorted([int(face[2]),int(face[0])])))
        bonds = list(bonds)

        return bonds

    def __generateDihedrals(self,faces):

        dihedrals = []

        # List all pairs of faces that share an edge
        edge2faces = {}
        for i,face in enumerate(faces):
            a,b,c = sorted(int(v) for v in face)
            for edge in [(a,b),(a,c),(b,c)]:
                edge2faces.setdefault(edge,[]).append(i)

        facesPairs = set()
        for pair in sorted(tuple(f) for f in edge2faces.values() if len(f) == 2):
            facesPairs.add(pair)

        for facePair in facesPairs:
            face1 = faces[facePair[0]]
            face2 = faces[facePair[1]]

            common = set(face1).intersection(set(face2))

            if len(common) == 2:
                face1Id = list(set(face1).difference(common))[0]
                face2Id = list(set(face2).difference(common))[0]

                i = int(face1Id)
                j = int(common.pop())
                k = int(common.pop())
                l = int(face2Id)

                dihedrals.append([i,j,k,l])
            else:
                self.logger.error("Faces do not share an edge, faces: {} {}".format(face1,face2))
                raise Exception("Faces do not share an edge")

        return dihedrals

    def __generateExclusions(self,bonds):

        exclusionsTmp = {}

        for bnd in bonds:
            i,j = bnd
            exclusionsTmp[i] = []
            exclusionsTmp[j] = []
        for bnd in bonds:
            i,j = bnd
            exclusionsTmp[i].append(j)
            exclusionsTmp[j].append(i)

        exclusionsTmp = {i:sorted(list(set(data))) for i,data in exclusionsTmp.items()}

        exclusions = []
        for i,excl in exclusionsTmp.items():
            exclusions.append([i,excl.copy()])

        #Sort according i
        exclusions = sorted(exclusions,key=lambda x: x[0])

        return exclusions

    def __init__(self,name,**params):
        super().__init__(_type = self.__class__.__name__,
                         _name= name,
                         availableParameters = self.availableParameters,
                         requiredParameters  = self.requiredParameters,
                         definedSelections   = self.definedSelections,
                         **params)

        ############################################################

        particleName = params["particleName"]

        particleMass   = params.get("particleMass",1.0)
        particleRadius = params.get("particleRadius",1.0)
        particleCharge = params.get("particleCharge",0.0)

        types = self.getTypes()
        types.addType(name = particleName,
                      mass = particleMass,
                      radius = particleRadius,
                      charge = particleCharge)

        position = params.get("position",np.array([0.0,0.0,0.0]))

        self.resolution = params.get("resolution",1)
        radius          = params.get("radius",1.0)

        Kb = params.get("Kb",1.0)
        Kd = params.get("Kd",0.0)

        steric = params.get("steric",False)

        ############################################################

        vertices,faces = icosphere.icosphere(nu = self.resolution)

        #Update the vertices
        for i in range(len(vertices)):
            vertices[i] = radius*vertices[i]+position

        state = {}
        state["labels"] = ["id","position"]

        state["data"] = []
        for i,vertex in enumerate(vertices):
            x,y,z = vertex
            state["data"].append([i,[x,y,z]])

        structure = {}
        structure["labels"] = ["id","type"]

        structure["data"] = []
        for i,face in enumerate(vertices):
            structure["data"].append([i,particleName])

        forceField = {}

        forceField["bonds"] = {}
        forceField["bonds"]["type"]       = ["Bond2","Harmonic"]
        forceField["bonds"]["labels"]     = ["id_i","id_j","r0","K"]
        forceField["bonds"]["parameters"] = {}
        forceField["bonds"]["data"]       = []

        bonds = self.__generateBonds(faces)

        for bond in bonds:
            dst = np.linalg.norm(vertices[bond[0]]-vertices[bond[1]])
            forceField["bonds"]["data"].append([bond[0],bond[1],dst,Kb])

        if Kd > 0.0:

            forceField["dihedrals"] = {}
            forceField["dihedrals"]["type"]       = ["Bond4","Dihedral"]
            forceField["dihedrals"]["labels"]     = ["id_i","id_j","id_k","id_l","phi0","K","n"]
            forceField["dihedrals"]["parameters"] = {}
            forceField["dihedrals"]["data"]       = []

            dihedrals = self.__generateDihedrals(faces)

            for dihedral in dihedrals:
                i,j,k,l = dihedral
                forceField["dihedrals"]["data"].append([i,j,k,l,0.0,Kd,1])

        if steric:

            exclusions = self.__generateExclusions(bonds)

            forceField["verletList"] = {}
            forceField["verletList"]["type"]       = ["VerletConditionalListSet", "nonExclIntra_nonExclInter"]
            forceField["verletList"]["parameters"] = {"cutOffVerletFactor":1.2}
            forceField["verletList"]["labels"]     = ["id","id_list"]
            forceField["verletList"]["data"]       = []

            for i,excl in exclusions:
                forceField["verletList"]["data"].append([i,excl])

            forceField["steric"] = {}
            forceField["steric"]["type"] = ["NonBonded", "WCAType2"]
            forceField["steric"]["parameters"] = {"cutOffFactor": 2.5,"condition":"intra"}
            forceField["steric"]["labels"] = ["name_i", "name_j", "epsilon", "sigma"]
            forceField["steric"]["data"]   = []

            forceField["steric"]["data"].append([particleName,particleName,1.0,pow(2.0,1.0/6.0)*particleRadius])

        ############################################################

        self.setState(state)
        self.setStructure(structure)
        self.setForceField(forceField)

    def processSelection(self,selectionType,selectionOptions):
        return None

